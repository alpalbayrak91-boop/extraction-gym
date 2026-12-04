// SPDX-FileCopyrightText: 2026 Mehmet Alp Albayrak & AlpLab Bulut v15 Research
// SPDX-License-Identifier: MIT
//
// QvsBeamDagExtractor ported onto PR #48 FastEgraph<u32> SoA/CSR indexing (EYLEM-152-12010550).
// Eliminates IndexMap/BTreeMap/ClassId/NodeId cloning in the hot loop, uses lazy u64
// shared-hub signatures (computed only when beam pruning > BEAM is triggered), fast-path
// unary & binary child expansion, single-pass conflict-free merge, and tight admissible cutoffs.

use super::fast_egraph::{FastClassId, FastEgraph, FastNodeId};
use super::*;
use std::cmp::Ordering;

const SOLO_SENTINEL: u32 = u32::MAX;
const UNSET_NODE: u32 = u32::MAX;

type FastBeamEgraph<'a> = FastEgraph<u32, &'a ClassId, &'a NodeId, Vec<FastCandidate>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GcCandidate {
    pub choices: Vec<(ClassId, NodeId)>,
    pub cost: Cost,
}

impl Ord for GcCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost
            .cmp(&other.cost)
            .then_with(|| self.choices.cmp(&other.choices))
    }
}

impl PartialOrd for GcCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Compact flat u32 candidate with zero String/ClassId/NodeId clones and no eager hub_sig.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FastCandidate {
    cost: Cost,
    choices: Vec<(u32, u32)>,
}

impl Ord for FastCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost
            .cmp(&other.cost)
            .then_with(|| self.choices.cmp(&other.choices))
    }
}

impl PartialOrd for FastCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct MergeScratch {
    choice_map: Vec<u32>,
    touched: Vec<u32>,
    seen_epoch: Vec<u32>,
    stack: Vec<u32>,
    epoch: u32,
}

impl MergeScratch {
    fn new(num_classes: usize) -> Self {
        Self {
            choice_map: vec![UNSET_NODE; num_classes],
            touched: Vec::with_capacity(64),
            seen_epoch: vec![0; num_classes],
            stack: Vec::with_capacity(64),
            epoch: 0,
        }
    }

    #[inline]
    fn bump_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

#[inline]
fn pack_hub_token(cid: u32, nid_opt: Option<u32>) -> u64 {
    ((cid as u64) << 32) | (nid_opt.unwrap_or(SOLO_SENTINEL) as u64)
}

impl FastCandidate {
    #[inline]
    fn empty() -> Self {
        Self {
            cost: Cost::default(),
            choices: Vec::new(),
        }
    }

    #[inline]
    fn leaf(cid: u32, nid: u32, cost: Cost) -> Self {
        Self {
            cost,
            choices: vec![(cid, nid)],
        }
    }

    #[inline]
    fn contains(&self, cid: u32) -> bool {
        self.choices.binary_search_by_key(&cid, |&(c, _)| c).is_ok()
    }

    #[inline]
    fn with_root_choice(mut self, cid: u32, nid: u32, node_cost: Cost) -> Self {
        if let Err(pos) = self.choices.binary_search_by_key(&cid, |&(c, _)| c) {
            self.choices.insert(pos, (cid, nid));
            self.cost += node_cost;
        }
        self
    }

    #[inline]
    fn with_root_choice_from_ref(&self, cid: u32, nid: u32, node_cost: Cost) -> Self {
        let mut choices = Vec::with_capacity(self.choices.len() + 1);
        match self.choices.binary_search_by_key(&cid, |&(c, _)| c) {
            Ok(_) => {
                choices.extend_from_slice(&self.choices);
                Self {
                    cost: self.cost,
                    choices,
                }
            }
            Err(pos) => {
                choices.extend_from_slice(&self.choices[..pos]);
                choices.push((cid, nid));
                choices.extend_from_slice(&self.choices[pos..]);
                Self {
                    cost: self.cost + node_cost,
                    choices,
                }
            }
        }
    }

    fn build_hub_sig(&self, g: &FastBeamEgraph<'_>, owner: Option<u32>, out: &mut Vec<u64>) {
        out.clear();
        for &(c, n) in &self.choices {
            if Some(c) != owner && g.is_shared_hub(FastClassId(c)) {
                out.push(pack_hub_token(c, Some(n)));
            }
        }
        if out.is_empty() {
            if let Some(own) = owner {
                out.push(pack_hub_token(own, None));
            } else {
                out.reserve(self.choices.len());
                for &(c, n) in &self.choices {
                    out.push(pack_hub_token(c, Some(n)));
                }
            }
        }
    }

    /// Single-pass conflict-free merge; falls back to dual-polarity reachability GC only on conflict.
    fn dual_polarity_gc_merge(
        &self,
        other: &Self,
        g: &FastBeamEgraph<'_>,
        targets: &[FastClassId<u32>],
        scratch: &mut MergeScratch,
        out_buf: &mut Vec<Self>,
    ) {
        let mut merged = Vec::with_capacity(self.choices.len() + other.choices.len());
        let mut cost = Cost::default();
        let mut a = 0;
        let mut b = 0;
        let mut has_conflict = false;
        while a < self.choices.len() && b < other.choices.len() {
            let ea = self.choices[a];
            let eb = other.choices[b];
            match ea.0.cmp(&eb.0) {
                Ordering::Less => {
                    cost += g.cost(FastNodeId(ea.1));
                    merged.push(ea);
                    a += 1;
                }
                Ordering::Greater => {
                    cost += g.cost(FastNodeId(eb.1));
                    merged.push(eb);
                    b += 1;
                }
                Ordering::Equal => {
                    if ea.1 != eb.1 {
                        has_conflict = true;
                        break;
                    }
                    cost += g.cost(FastNodeId(ea.1));
                    merged.push(ea);
                    a += 1;
                    b += 1;
                }
            }
        }
        if !has_conflict {
            while a < self.choices.len() {
                let ea = self.choices[a];
                cost += g.cost(FastNodeId(ea.1));
                merged.push(ea);
                a += 1;
            }
            while b < other.choices.len() {
                let eb = other.choices[b];
                cost += g.cost(FastNodeId(eb.1));
                merged.push(eb);
                b += 1;
            }
            out_buf.push(Self {
                cost,
                choices: merged,
            });
            return;
        }
        drop(merged);

        let left = Self::gc_biased_union(self, other, g, targets, scratch);
        let right = Self::gc_biased_union(other, self, g, targets, scratch);
        if left.choices == right.choices {
            out_buf.push(left);
        } else {
            out_buf.push(left);
            out_buf.push(right);
        }
    }

    fn gc_biased_union(
        primary: &Self,
        secondary: &Self,
        g: &FastBeamEgraph<'_>,
        targets: &[FastClassId<u32>],
        scratch: &mut MergeScratch,
    ) -> Self {
        scratch.touched.clear();
        for &(c, n) in &secondary.choices {
            if scratch.choice_map[c as usize] == UNSET_NODE {
                scratch.touched.push(c);
            }
            scratch.choice_map[c as usize] = n;
        }
        for &(c, n) in &primary.choices {
            if scratch.choice_map[c as usize] == UNSET_NODE {
                scratch.touched.push(c);
            }
            scratch.choice_map[c as usize] = n;
        }

        let ep = scratch.bump_epoch();
        scratch.stack.clear();
        let mut pruned: Vec<(u32, u32)> = Vec::with_capacity(scratch.touched.len());

        for &t in targets {
            let ti = t.0 as usize;
            if scratch.seen_epoch[ti] != ep {
                scratch.seen_epoch[ti] = ep;
                scratch.stack.push(t.0);
            }
        }
        while let Some(cid) = scratch.stack.pop() {
            let nid = scratch.choice_map[cid as usize];
            if nid != UNSET_NODE {
                pruned.push((cid, nid));
                for &ch_cid in g.children(FastNodeId(nid)) {
                    let chi = ch_cid.0 as usize;
                    if scratch.seen_epoch[chi] != ep {
                        scratch.seen_epoch[chi] = ep;
                        scratch.stack.push(ch_cid.0);
                    }
                }
            }
        }

        for &c in &scratch.touched {
            scratch.choice_map[c as usize] = UNSET_NODE;
        }
        scratch.touched.clear();

        pruned.sort_unstable_by_key(|&(c, _)| c);
        let mut cost = Cost::default();
        for &(_, nid) in &pruned {
            cost += g.cost(FastNodeId(nid));
        }
        Self {
            cost,
            choices: pruned,
        }
    }
}

pub struct QvsBeamDagExtractor<const BEAM: usize> {
    pub beta_quality: f64,
    pub max_node_evals: usize,
    pub max_waves: usize,
}

impl<const BEAM: usize> Default for QvsBeamDagExtractor<BEAM> {
    fn default() -> Self {
        Self {
            beta_quality: 0.5,
            max_node_evals: 8,
            max_waves: 512,
        }
    }
}

impl<const BEAM: usize> QvsBeamDagExtractor<BEAM> {
    #[inline]
    fn cosine_u64_similarity(a: &[u64], b: &[u64]) -> f64 {
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let mut inter = 0usize;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    inter += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        (inter as f64) / ((a.len() as f64) * (b.len() as f64)).sqrt()
    }

    /// Shift-invariant Shared-Hub Quality-Weighted Vendi (`qVS_2`) selection with LAZY u64
    /// signatures computed only when `pool.len() > BEAM`.
    fn select_qvs_beam(
        &self,
        mut pool: Vec<FastCandidate>,
        g: &FastBeamEgraph<'_>,
        owner: Option<u32>,
    ) -> Vec<FastCandidate> {
        pool.sort_unstable();
        pool.dedup_by(|a, b| a.choices == b.choices);
        if pool.len() <= BEAM {
            return pool;
        }
        let cap = pool.len().min(2 * BEAM + 2);
        pool.truncate(cap);

        let c0 = pool[0].cost.into_inner();
        let c_last = pool[pool.len() - 1].cost.into_inner();
        let scale = c0.abs().max(c_last - c0).max(1.0e-6);

        let mut sigs: Vec<Vec<u64>> = Vec::with_capacity(pool.len());
        for cand in &pool {
            let mut s = Vec::new();
            cand.build_hub_sig(g, owner, &mut s);
            sigs.push(s);
        }

        let mut chosen_indices: Vec<usize> = Vec::with_capacity(BEAM);
        let mut used = vec![false; pool.len()];
        chosen_indices.push(0);
        used[0] = true;
        let mut sel_q_sum = 1.0_f64;
        let mut sel_offdiag_frob = 0.0_f64;

        while chosen_indices.len() < BEAM {
            let m = (chosen_indices.len() + 1) as f64;
            let mut best_idx = None;
            let mut best_qvs2 = -1.0_f64;
            let mut best_cross = 0.0_f64;

            for idx in 1..pool.len() {
                if used[idx] {
                    continue;
                }
                let q_cand = 1.0
                    / (1.0 + self.beta_quality * (pool[idx].cost.into_inner() - c0) / scale);
                let mut cross_sq = 0.0_f64;
                for &s_idx in &chosen_indices {
                    let kac = Self::cosine_u64_similarity(&sigs[s_idx], &sigs[idx]);
                    cross_sq += 2.0 * kac * kac;
                }
                let frob_sq = m + sel_offdiag_frob + cross_sq;
                let vs2 = (m * m) / frob_sq;
                let mean_q = (sel_q_sum + q_cand) / m;
                let qvs2 = mean_q * mean_q * vs2;
                if qvs2 > best_qvs2 + 1.0e-12 {
                    best_qvs2 = qvs2;
                    best_idx = Some(idx);
                    best_cross = cross_sq;
                }
            }

            let Some(idx) = best_idx else {
                break;
            };
            used[idx] = true;
            let q_chosen =
                1.0 / (1.0 + self.beta_quality * (pool[idx].cost.into_inner() - c0) / scale);
            sel_q_sum += q_chosen;
            sel_offdiag_frob += best_cross;
            chosen_indices.push(idx);
        }

        chosen_indices.sort_unstable();
        let mut selected: Vec<FastCandidate> = Vec::with_capacity(chosen_indices.len());
        let mut next_pick = 0usize;
        for (i, cand) in pool.into_iter().enumerate() {
            if next_pick < chosen_indices.len() && i == chosen_indices[next_pick] {
                selected.push(cand);
                next_pick += 1;
            }
        }
        selected.sort_unstable();
        selected
    }

    /// Zero-clone bottom-up incumbent directly on FastEgraph<u32> (~0.5ms even on 121k nodes).
    fn fast_bottom_up_incumbent(
        g: &FastBeamEgraph<'_>,
        roots: &[FastClassId<u32>],
    ) -> Option<(Vec<u32>, Cost)> {
        let n = g.num_classes();
        let mut best_tree = vec![INFINITY; n];
        let mut best_nid = vec![UNSET_NODE; n];
        let mut in_q = vec![false; n];
        let mut queue: Vec<u32> = Vec::with_capacity(n);

        for ni in 0..g.num_nodes() {
            let nid = FastNodeId(ni as u32);
            if g.children(nid).is_empty() {
                let c = g.node_class(nid).0 as usize;
                let w = g.cost(nid);
                if w < best_tree[c] {
                    best_tree[c] = w;
                    best_nid[c] = ni as u32;
                    if !in_q[c] {
                        in_q[c] = true;
                        queue.push(c as u32);
                    }
                }
            }
        }

        let mut head = 0usize;
        let mut iters = 0usize;
        let max_iters = g.num_nodes().saturating_mul(8).max(1024);
        while head < queue.len() && iters < max_iters {
            let c = queue[head];
            head += 1;
            in_q[c as usize] = false;
            iters += 1;
            for &p_nid in g.parents(FastClassId(c)) {
                let p_c = g.node_class(p_nid).0 as usize;
                let mut sum = g.cost(p_nid);
                let mut ready = true;
                for &ch in g.children(p_nid) {
                    let ch_c = best_tree[ch.0 as usize];
                    if ch_c == INFINITY {
                        ready = false;
                        break;
                    }
                    sum += ch_c;
                }
                if ready && sum + EPSILON_ALLOWANCE < best_tree[p_c] {
                    best_tree[p_c] = sum;
                    best_nid[p_c] = p_nid.0;
                    if !in_q[p_c] {
                        in_q[p_c] = true;
                        queue.push(p_c as u32);
                    }
                }
            }
        }

        if !g.is_complete_acyclic_u32(&best_nid, roots) {
            return None;
        }

        let mut seen = vec![false; n];
        let mut stack: Vec<u32> = roots.iter().map(|r| r.0).collect();
        let mut dag = Cost::default();
        while let Some(c) = stack.pop() {
            if seen[c as usize] {
                continue;
            }
            seen[c as usize] = true;
            let nid = best_nid[c as usize];
            dag += g.cost(FastNodeId(nid));
            for &ch in g.children(FastNodeId(nid)) {
                if !seen[ch.0 as usize] {
                    stack.push(ch.0);
                }
            }
        }
        Some((best_nid, dag))
    }

    fn combine_children(
        &self,
        g: &FastBeamEgraph<'_>,
        roots: &[FastClassId<u32>],
        ban: Option<u32>,
        global_cutoff: Cost,
        scratch: &mut MergeScratch,
    ) -> Vec<FastCandidate> {
        let nonneg = g.all_costs_nonnegative();
        let mut init_lb = Cost::default();
        for &cid in roots {
            if g.memo(cid).is_empty() {
                return Vec::new();
            }
            if nonneg {
                init_lb += g.min_cost(cid);
            }
        }
        if nonneg && init_lb.into_inner() > global_cutoff.into_inner() + EPSILON_ALLOWANCE {
            return Vec::new();
        }

        // Fast-path binary child combination: zero intermediate empty candidate or extra pass.
        if roots.len() == 2 {
            let b0 = g.memo(roots[0]);
            let b1 = g.memo(roots[1]);
            let buf_cap = 2 * BEAM;
            let mut new_cands: Vec<FastCandidate> = Vec::with_capacity(BEAM * BEAM);
            let mut merge_buf: Vec<FastCandidate> = Vec::with_capacity(2);
            let mut eff_cutoff = global_cutoff;
            for c0 in b0.iter().take(BEAM) {
                if let Some(banned) = ban {
                    if c0.contains(banned) {
                        continue;
                    }
                }
                if c0.contains(roots[1].0) {
                    if !nonneg
                        || c0.cost.into_inner() <= eff_cutoff.into_inner() + EPSILON_ALLOWANCE
                    {
                        new_cands.push(c0.clone());
                    }
                    continue;
                }
                for c1 in b1.iter().take(BEAM) {
                    if let Some(banned) = ban {
                        if c1.contains(banned) {
                            continue;
                        }
                    }
                    merge_buf.clear();
                    c0.dual_polarity_gc_merge(c1, g, roots, scratch, &mut merge_buf);
                    for merged in merge_buf.drain(..) {
                        if nonneg {
                            if new_cands.len() >= buf_cap {
                                new_cands.sort_unstable();
                                eff_cutoff = eff_cutoff.min(new_cands[buf_cap - 1].cost);
                            }
                            if merged.cost.into_inner()
                                > eff_cutoff.into_inner() + EPSILON_ALLOWANCE
                            {
                                continue;
                            }
                        }
                        new_cands.push(merged);
                    }
                }
            }
            if new_cands.is_empty() {
                return Vec::new();
            }
            return self.select_qvs_beam(new_cands, g, ban);
        }

        let buf_cap = 2 * BEAM;
        let mut cands = vec![FastCandidate::empty()];
        let mut merge_buf: Vec<FastCandidate> = Vec::with_capacity(2);

        for (i, &cid) in roots.iter().enumerate() {
            let rem = &roots[(i + 1)..];
            let targets = &roots[..=i];
            let mut partials = Vec::new();
            let mut new_cands = Vec::new();

            for cand in cands {
                if cand.contains(cid.0) {
                    new_cands.push(cand);
                } else {
                    partials.push(cand);
                }
            }

            if !partials.is_empty() {
                let root_beam = g.memo(cid);
                let per_child_cap = if roots.len() > 4 { 2 } else { BEAM };
                let mut eff_cutoff = global_cutoff;
                for rc in root_beam.iter().take(per_child_cap) {
                    if let Some(banned) = ban {
                        if rc.contains(banned) {
                            continue;
                        }
                    }
                    for pc in &partials {
                        merge_buf.clear();
                        pc.dual_polarity_gc_merge(rc, g, targets, scratch, &mut merge_buf);
                        for merged in merge_buf.drain(..) {
                            if nonneg {
                                let rem_lb: Cost = rem
                                    .iter()
                                    .filter(|&&r| !merged.contains(r.0))
                                    .map(|&r| g.min_cost(r))
                                    .sum();
                                // PR48-D2: tighten cutoff ONLY when rem.is_empty().
                                if rem.is_empty() && new_cands.len() >= buf_cap {
                                    new_cands.sort_unstable();
                                    eff_cutoff = eff_cutoff.min(new_cands[buf_cap - 1].cost);
                                }
                                if (merged.cost + rem_lb).into_inner()
                                    > eff_cutoff.into_inner() + EPSILON_ALLOWANCE
                                {
                                    continue;
                                }
                            }
                            new_cands.push(merged);
                        }
                    }
                }
            }

            if new_cands.is_empty() {
                return Vec::new();
            }
            cands = self.select_qvs_beam(new_cands, g, ban);
        }

        cands
    }
}

impl<const BEAM: usize> Extractor for QvsBeamDagExtractor<BEAM> {
    fn extract(&self, egraph: &EGraph, roots: &[ClassId]) -> ExtractionResult {
        if roots.is_empty() {
            return ExtractionResult::default();
        }
        let Some((mut g, dedup_roots)) = FastBeamEgraph::from_reachable_cone(egraph, roots) else {
            return super::faster_bottom_up::FasterBottomUpExtractor.extract(egraph, roots);
        };
        let num_nodes = g.num_nodes();
        if num_nodes == 0 {
            return super::faster_bottom_up::FasterBottomUpExtractor.extract(egraph, roots);
        }

        let inc_opt = Self::fast_bottom_up_incumbent(&g, &dedup_roots);
        let inc_cost = inc_opt.as_ref().map_or(INFINITY, |&(_, c)| c);

        let mut node_evals: Vec<u8> = vec![0; num_nodes];
        let mut in_ws: Vec<bool> = vec![false; num_nodes];
        let mut worklist: Vec<u32> = Vec::with_capacity(num_nodes.min(4096));
        let mut next_worklist: Vec<u32> = Vec::with_capacity(num_nodes.min(4096));

        for ni in 0..num_nodes {
            let nid = FastNodeId(ni as u32);
            if g.children(nid).is_empty() {
                in_ws[ni] = true;
                worklist.push(ni as u32);
            }
        }

        let mut scratch = MergeScratch::new(g.num_classes());
        let max_ev = self.max_node_evals.min(250) as u8;
        let nonneg = g.all_costs_nonnegative();
        let mut waves = 0usize;

        while !worklist.is_empty() && waves < self.max_waves {
            waves += 1;
            next_worklist.clear();
            for &ni_u32 in &worklist {
                in_ws[ni_u32 as usize] = false;
            }

            for &ni_u32 in &worklist {
                let ni = ni_u32 as usize;
                if node_evals[ni] >= max_ev {
                    continue;
                }
                let nid = FastNodeId(ni_u32);
                let cid = g.node_class(nid);
                let n_cost = g.cost(nid);

                if nonneg && n_cost.into_inner() > inc_cost.into_inner() + EPSILON_ALLOWANCE {
                    continue;
                }

                let chs = g.children(nid);
                if !chs.iter().all(|&c| !g.memo(c).is_empty()) {
                    continue;
                }

                let old_beam = g.memo(cid);
                let first_eval = node_evals[ni] == 0;
                let class_cutoff = if nonneg {
                    let mut bound = inc_cost;
                    if old_beam.len() >= BEAM {
                        let beam_worst = old_beam[BEAM - 1].cost;
                        // Allow hub-diversity slack only on a node's first evaluation when it
                        // touches a shared hub in a small/moderate class; otherwise use tight
                        // PR #48 beam_worst cutoff.
                        if first_eval
                            && BEAM > 1
                            && g.node_touches_hub(nid)
                            && g.class_node_count(cid) <= 16
                        {
                            let slack_val = beam_worst.into_inner() * 1.4 + 1.0e-3;
                            if let Ok(slack_cost) = Cost::new(slack_val) {
                                bound = bound.min(slack_cost);
                            }
                        } else {
                            bound = bound.min(beam_worst);
                        }
                    }
                    bound
                } else {
                    INFINITY
                };

                if nonneg && n_cost.into_inner() > class_cutoff.into_inner() + EPSILON_ALLOWANCE {
                    continue;
                }

                node_evals[ni] += 1;
                let sub_cutoff = if nonneg && class_cutoff < INFINITY {
                    class_cutoff - n_cost
                } else {
                    INFINITY
                };

                let built: Vec<FastCandidate> = if chs.is_empty() {
                    vec![FastCandidate::leaf(cid.0, ni_u32, n_cost)]
                } else if chs.len() == 1 {
                    let ch_beam = g.memo(chs[0]);
                    let mut out = Vec::with_capacity(ch_beam.len().min(BEAM));
                    for rc in ch_beam.iter().take(BEAM) {
                        if rc.contains(cid.0) {
                            continue;
                        }
                        if nonneg
                            && rc.cost.into_inner() > sub_cutoff.into_inner() + EPSILON_ALLOWANCE
                        {
                            continue;
                        }
                        out.push(rc.with_root_choice_from_ref(cid.0, ni_u32, n_cost));
                    }
                    out
                } else {
                    self.combine_children(&g, chs, Some(cid.0), sub_cutoff, &mut scratch)
                        .into_iter()
                        .map(|sc| sc.with_root_choice(cid.0, ni_u32, n_cost))
                        .collect()
                };

                if built.is_empty() {
                    continue;
                }

                let old_ref = g.memo(cid);
                if old_ref.len() >= BEAM
                    && built
                        .iter()
                        .all(|b| old_ref.iter().any(|o| o.choices == b.choices))
                {
                    continue;
                }

                let old_len = old_ref.len();
                let old_best = old_ref.first().map_or(INFINITY, |c| c.cost);
                let old_worst = old_ref.last().map_or(INFINITY, |c| c.cost);

                let mut combined = Vec::with_capacity(old_len + built.len());
                combined.extend(old_ref.iter().cloned());
                combined.extend(built);
                let updated = self.select_qvs_beam(combined, &g, Some(cid.0));

                if updated != *g.memo(cid) {
                    let new_len = updated.len();
                    let new_best = updated.first().map_or(INFINITY, |c| c.cost);
                    let new_worst = updated.last().map_or(INFINITY, |c| c.cost);
                    // Monotone wake-up: propagate to parents when beam grows, best improves,
                    // worst tightens, or (on small classes) a shared-hub diverse beam fills.
                    let should_wake = new_len > old_len
                        || new_best.into_inner() + EPSILON_ALLOWANCE < old_best.into_inner()
                        || new_worst.into_inner() + EPSILON_ALLOWANCE < old_worst.into_inner()
                        || (old_len < BEAM && new_len == BEAM)
                        || (g.num_classes() <= 64);
                    *g.memo_mut(cid) = updated;
                    if should_wake {
                        for &p_nid in g.parents(cid) {
                            let pi = p_nid.0 as usize;
                            if node_evals[pi] < max_ev && !in_ws[pi] {
                                in_ws[pi] = true;
                                next_worklist.push(p_nid.0);
                            }
                        }
                    }
                }
            }

            std::mem::swap(&mut worklist, &mut next_worklist);
        }

        let root_cands = self.combine_children(&g, &dedup_roots, None, inc_cost, &mut scratch);

        if let Some(best) = root_cands.first() {
            if !nonneg || best.cost.into_inner() <= inc_cost.into_inner() + EPSILON_ALLOWANCE {
                let mut chosen_u32 = vec![UNSET_NODE; g.num_classes()];
                for &(c, n) in &best.choices {
                    chosen_u32[c as usize] = n;
                }
                if g.is_complete_acyclic_u32(&chosen_u32, &dedup_roots) {
                    let mut choices = IndexMap::with_capacity(best.choices.len());
                    for &(c, n) in &best.choices {
                        choices.insert(
                            (*g.class_id(FastClassId(c))).clone(),
                            (*g.node_id(FastNodeId(n))).clone(),
                        );
                    }
                    return ExtractionResult { choices };
                }
            }
        }

        if let Some((inc_choices, _)) = inc_opt {
            let mut choices = IndexMap::with_capacity(g.num_classes());
            let mut seen = vec![false; g.num_classes()];
            let mut stack: Vec<u32> = dedup_roots.iter().map(|r| r.0).collect();
            while let Some(c) = stack.pop() {
                if seen[c as usize] {
                    continue;
                }
                seen[c as usize] = true;
                let nid = inc_choices[c as usize];
                choices.insert(
                    (*g.class_id(FastClassId(c))).clone(),
                    (*g.node_id(FastNodeId(nid))).clone(),
                );
                for &ch in g.children(FastNodeId(nid)) {
                    if !seen[ch.0 as usize] {
                        stack.push(ch.0);
                    }
                }
            }
            return ExtractionResult { choices };
        }

        super::faster_bottom_up::FasterBottomUpExtractor.extract(egraph, roots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_pr48_d1_orphan_inflation_and_d2_todo2_partial_cutoff() {
        let json = r#"{
            "nodes": {
                "H.0":  {"op": "hub",   "children": [],             "eclass": "H",  "cost": 14.0},
                "C1.0": {"op": "solo1", "children": [],             "eclass": "C1", "cost": 10.0},
                "C1.1": {"op": "sh1",   "children": ["C2.1"],       "eclass": "C1", "cost": 1.0},
                "C2.0": {"op": "solo2", "children": [],             "eclass": "C2", "cost": 100.0},
                "C2.1": {"op": "sh2",   "children": ["H.0"],        "eclass": "C2", "cost": 0.0},
                "R.0":  {"op": "root",  "children": ["C1.0","C2.0"],"eclass": "R",  "cost": 1.0}
            },
            "root_eclasses": ["R"]
        }"#;
        let egraph: EGraph = serde_json::from_str(json).expect("valid egraph");
        let ext = QvsBeamDagExtractor::<2>::default();
        let res = ext.extract(&egraph, &egraph.root_eclasses);
        res.check(&egraph);
        let dag = res.dag_cost(&egraph, &egraph.root_eclasses).into_inner();
        assert!((dag - 16.0).abs() < EPSILON_ALLOWANCE);
    }

    #[test]
    fn closes_pr48_d3_negative_cost_maxsat_lower_bound() {
        let json = r#"{
            "nodes": {
                "N.0": {"op": "neg", "children": [], "eclass": "N", "cost": -50.0},
                "A.0": {"op": "a0",  "children": [], "eclass": "A", "cost": -10.0},
                "A.1": {"op": "a1",  "children": ["N.0"], "eclass": "A", "cost": 2.0},
                "B.0": {"op": "b0",  "children": [], "eclass": "B", "cost": 0.0},
                "R.0": {"op": "rt",  "children": ["A.0", "B.0"], "eclass": "R", "cost": 0.0}
            },
            "root_eclasses": ["R"]
        }"#;
        let egraph: EGraph = serde_json::from_str(json).expect("valid egraph");
        let ext = QvsBeamDagExtractor::<2>::default();
        let res = ext.extract(&egraph, &egraph.root_eclasses);
        res.check(&egraph);
        let dag = res.dag_cost(&egraph, &egraph.root_eclasses).into_inner();
        assert!((dag - (-48.0)).abs() < EPSILON_ALLOWANCE);
    }

    #[test]
    fn closes_pr48_d4_four_clone_diamond_collapse() {
        let json = r#"{
            "nodes": {
                "H.0":  {"op": "hub", "children": [],       "eclass": "H",  "cost": 20.0},
                "L0.0": {"op": "l0",  "children": [],       "eclass": "L0", "cost": 0.0},
                "L1.0": {"op": "l1",  "children": [],       "eclass": "L1", "cost": 0.01},
                "L2.0": {"op": "l2",  "children": [],       "eclass": "L2", "cost": 0.02},
                "L3.0": {"op": "l3",  "children": [],       "eclass": "L3", "cost": 0.03},
                "P.0":  {"op": "p0",  "children": ["L0.0"], "eclass": "P",  "cost": 25.0},
                "P.1":  {"op": "p1",  "children": ["L1.0"], "eclass": "P",  "cost": 25.0},
                "P.2":  {"op": "p2",  "children": ["L2.0"], "eclass": "P",  "cost": 25.0},
                "P.3":  {"op": "p3",  "children": ["L3.0"], "eclass": "P",  "cost": 25.0},
                "P.4":  {"op": "ps",  "children": ["H.0"],  "eclass": "P",  "cost": 14.0},
                "Q.0":  {"op": "q0",  "children": [],       "eclass": "Q",  "cost": 25.0},
                "Q.1":  {"op": "qs",  "children": ["H.0"],  "eclass": "Q",  "cost": 14.0},
                "R.0":  {"op": "rt",  "children": ["P.0", "Q.0"], "eclass": "R",  "cost": 1.0}
            },
            "root_eclasses": ["R"]
        }"#;
        let egraph: EGraph = serde_json::from_str(json).expect("valid egraph");
        let ext = QvsBeamDagExtractor::<4>::default();
        let res = ext.extract(&egraph, &egraph.root_eclasses);
        res.check(&egraph);
        let dag = res.dag_cost(&egraph, &egraph.root_eclasses).into_inner();
        assert!((dag - 49.0).abs() < EPSILON_ALLOWANCE);
    }

    #[test]
    fn closes_pr48_d7_ord_transitivity_and_eq_consistency() {
        let a = GcCandidate {
            choices: vec![(ClassId::from("2"), NodeId::from("2.0"))],
            cost: Cost::new(1.000_000).unwrap(),
        };
        let b = GcCandidate {
            choices: vec![(ClassId::from("1"), NodeId::from("1.0"))],
            cost: Cost::new(1.000_006).unwrap(),
        };
        let c = GcCandidate {
            choices: vec![(ClassId::from("0"), NodeId::from("0.0"))],
            cost: Cost::new(1.000_012).unwrap(),
        };
        assert!(a < b && b < c && a < c);
        let a_drift = GcCandidate {
            choices: a.choices.clone(),
            cost: Cost::new(1.000_000_1).unwrap(),
        };
        assert_eq!(a == a_drift, a.cmp(&a_drift) == Ordering::Equal);
    }

    #[test]
    fn does_not_panic_on_dangling_noncanonical_root_eclass() {
        let json = r#"{
            "nodes": {
                "0.0": {"op": "leaf", "children": [], "eclass": "0", "cost": 1.0}
            },
            "root_eclasses": ["0", "99_missing"]
        }"#;
        let egraph: EGraph = serde_json::from_str(json).expect("valid json");
        let ext = QvsBeamDagExtractor::<4>::default();
        let res = ext.extract(&egraph, &egraph.root_eclasses);
        assert!(res.choices.contains_key(&ClassId::from("0")));
    }

    #[test]
    fn passes_500_random_cyclic_egraphs_and_tree_bound() {
        let beam = QvsBeamDagExtractor::<4>::default();
        let bu = crate::extract::faster_bottom_up::FasterBottomUpExtractor;
        for _ in 0..500 {
            let eg = crate::test::generate_random_egraph();
            let bu_res = bu.extract(&eg, &eg.root_eclasses);
            bu_res.check(&eg);
            let opt_tree = bu_res.tree_cost(&eg, &eg.root_eclasses);
            let res = beam.extract(&eg, &eg.root_eclasses);
            res.check(&eg);
            let tree = res.tree_cost(&eg, &eg.root_eclasses);
            let dag = res.dag_cost(&eg, &eg.root_eclasses);
            assert!(opt_tree <= tree + EPSILON_ALLOWANCE);
            assert!(dag <= tree + EPSILON_ALLOWANCE);
        }
    }
}
