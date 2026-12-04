// SPDX-FileCopyrightText: 2026 Mehmet Alp Albayrak & AlpLab Bulut v15 Research
// SPDX-License-Identifier: MIT
//
// PR #48 FastEgraph<U> SoA/CSR representation with PR48-D3/D6 repairs and zero-clone
// reachable-cone indexing for QvsBeamDagExtractor (EYLEM-152-12010550).

use crate::{Cost, INFINITY};
use egraph_serialize::{ClassId as ExtClassId, EGraph as ExtEGraph, NodeId as ExtNodeId};
use ordered_float::NotNan;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::fmt::Debug;
use std::hash::Hash;
use std::ops::Range;

pub trait UInt: Copy + Ord + TryInto<usize> + TryFrom<usize> + Hash + Debug
where
    <Self as TryInto<usize>>::Error: Debug,
    <Self as TryFrom<usize>>::Error: Debug,
    Range<Self>: Iterator<Item = Self> + ExactSizeIterator + DoubleEndedIterator + Clone + Debug,
{
}

impl UInt for u16 {}
impl UInt for u32 {}
impl UInt for usize {}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FastNodeId<U>(pub U);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FastClassId<U>(pub U);

/// Compact SoA/CSR e-graph representation modeled directly on PR #48 `FastEgraph<U, C, N, M>`.
/// Fixes PR48-D6 (O(1) explicit `node_eclass` table), PR48-D3 (`all_costs_nonnegative`),
/// and adds `shared_hub` / `node_touches_hub` metadata for zero-allocation qVS_2 beam search.
#[derive(Clone, Debug)]
pub struct FastEgraph<U, C, N, M> {
    class_ids: Vec<C>,
    memo: Vec<M>,
    min_cost: Vec<Cost>,
    nodes_start: Vec<FastNodeId<U>>,
    shared_hub: Vec<bool>,

    node_ids: Vec<N>,
    node_eclass: Vec<FastClassId<U>>,
    node_cost: Vec<NotNan<f64>>,
    node_touches_hub: Vec<bool>,
    all_costs_nonnegative: bool,

    children_start: Vec<U>,
    children: Vec<FastClassId<U>>,

    parents_start: Vec<U>,
    parents: Vec<FastNodeId<U>>,
}

impl<U: UInt, C, N, M> FastEgraph<U, C, N, M>
where
    <U as TryInto<usize>>::Error: Debug,
    <U as TryFrom<usize>>::Error: Debug,
    Range<U>: Iterator<Item = U> + ExactSizeIterator + DoubleEndedIterator + Clone + Debug,
{
    #[inline]
    pub fn num_classes(&self) -> usize {
        self.class_ids.len()
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.node_ids.len()
    }

    #[inline]
    pub fn class_id(&self, class: FastClassId<U>) -> &C {
        let idx: usize = class.0.try_into().unwrap();
        &self.class_ids[idx]
    }

    #[inline]
    pub fn node_id(&self, node: FastNodeId<U>) -> &N {
        let idx: usize = node.0.try_into().unwrap();
        &self.node_ids[idx]
    }

    #[inline]
    pub fn memo(&self, class: FastClassId<U>) -> &M {
        let idx: usize = class.0.try_into().unwrap();
        &self.memo[idx]
    }

    #[inline]
    pub fn memo_mut(&mut self, class: FastClassId<U>) -> &mut M {
        let idx: usize = class.0.try_into().unwrap();
        &mut self.memo[idx]
    }

    #[inline]
    pub fn memo_slice(&self) -> &[M] {
        &self.memo
    }

    #[inline]
    pub fn node_class(&self, node: FastNodeId<U>) -> FastClassId<U> {
        let idx: usize = node.0.try_into().unwrap();
        self.node_eclass[idx]
    }

    #[inline]
    pub fn all_costs_nonnegative(&self) -> bool {
        self.all_costs_nonnegative
    }

    #[inline]
    pub fn min_cost(&self, class: FastClassId<U>) -> Cost {
        let idx: usize = class.0.try_into().unwrap();
        self.min_cost[idx]
    }

    #[inline]
    pub fn is_shared_hub(&self, class: FastClassId<U>) -> bool {
        let idx: usize = class.0.try_into().unwrap();
        self.shared_hub[idx]
    }

    #[inline]
    pub fn node_touches_hub(&self, node: FastNodeId<U>) -> bool {
        let idx: usize = node.0.try_into().unwrap();
        self.node_touches_hub[idx]
    }

    #[inline]
    pub fn class_node_count(&self, class: FastClassId<U>) -> usize {
        let idx: usize = class.0.try_into().unwrap();
        let start: usize = self.nodes_start[idx].0.try_into().unwrap();
        let end: usize = self.nodes_start[idx + 1].0.try_into().unwrap();
        end - start
    }

    #[inline]
    pub fn nodes(&self, class: FastClassId<U>) -> impl Iterator<Item = FastNodeId<U>> {
        let idx: usize = class.0.try_into().unwrap();
        let start = self.nodes_start[idx].0;
        let end = self.nodes_start[idx + 1].0;
        (start..end).map(FastNodeId)
    }

    #[inline]
    pub fn cost(&self, node: FastNodeId<U>) -> NotNan<f64> {
        let idx: usize = node.0.try_into().unwrap();
        self.node_cost[idx]
    }

    #[inline]
    pub fn children(&self, node: FastNodeId<U>) -> &[FastClassId<U>] {
        let idx: usize = node.0.try_into().unwrap();
        let start: usize = self.children_start[idx].try_into().unwrap();
        let end: usize = self.children_start[idx + 1].try_into().unwrap();
        &self.children[start..end]
    }

    #[inline]
    pub fn parents(&self, class: FastClassId<U>) -> &[FastNodeId<U>] {
        let idx: usize = class.0.try_into().unwrap();
        let start: usize = self.parents_start[idx].try_into().unwrap();
        let end: usize = self.parents_start[idx + 1].try_into().unwrap();
        &self.parents[start..end]
    }
}

impl<'a, M: Default> FastEgraph<u32, &'a ExtClassId, &'a ExtNodeId, M> {
    /// Compiles only the reachable cone from `roots` into a flat `FastEgraph<u32>` SoA/CSR
    /// with ZERO `ClassId` or `NodeId` string/key cloning.
    pub fn from_reachable_cone(
        egraph: &'a ExtEGraph,
        roots: &'a [ExtClassId],
    ) -> Option<(Self, Vec<FastClassId<u32>>)> {
        let mut visited: FxHashSet<&'a ExtClassId> = FxHashSet::default();
        let mut queue: VecDeque<&'a ExtClassId> = VecDeque::new();
        let mut valid_roots: Vec<&'a ExtClassId> = Vec::with_capacity(roots.len());

        for rt in roots {
            if egraph.classes().contains_key(rt) {
                valid_roots.push(rt);
                if visited.insert(rt) {
                    queue.push_back(rt);
                }
            }
        }
        if valid_roots.is_empty() {
            return None;
        }

        while let Some(cid) = queue.pop_front() {
            if let Some(cls) = egraph.classes().get(cid) {
                for nid in &cls.nodes {
                    for ch in &egraph[nid].children {
                        let ch_cid = egraph.nid_to_cid(ch);
                        if egraph.classes().contains_key(ch_cid) && visited.insert(ch_cid) {
                            queue.push_back(ch_cid);
                        }
                    }
                }
            }
        }

        let mut class_ids: Vec<&'a ExtClassId> = visited.into_iter().collect();
        class_ids.sort_unstable();
        let num_classes = class_ids.len();
        if num_classes == 0 || num_classes >= (u32::MAX as usize - 16) {
            return None;
        }

        let mut cid_map: FxHashMap<&'a ExtClassId, u32> =
            FxHashMap::with_capacity_and_hasher(num_classes, Default::default());
        for (i, &c) in class_ids.iter().enumerate() {
            cid_map.insert(c, i as u32);
        }

        let mut dedup_roots: Vec<FastClassId<u32>> = Vec::with_capacity(valid_roots.len());
        for &rt in &valid_roots {
            dedup_roots.push(FastClassId(cid_map[rt]));
        }
        dedup_roots.sort_unstable();
        dedup_roots.dedup();

        let est_nodes = egraph.nodes.len().min(num_classes.saturating_mul(8).max(16));
        let mut nodes_start: Vec<FastNodeId<u32>> = Vec::with_capacity(num_classes + 1);
        let mut node_ids: Vec<&'a ExtNodeId> = Vec::with_capacity(est_nodes);
        let mut node_eclass: Vec<FastClassId<u32>> = Vec::with_capacity(est_nodes);
        let mut node_cost: Vec<NotNan<f64>> = Vec::with_capacity(est_nodes);
        let mut children_start: Vec<u32> = Vec::with_capacity(est_nodes + 1);
        let mut children: Vec<FastClassId<u32>> = Vec::with_capacity(est_nodes * 2);
        let mut min_cost: Vec<Cost> = vec![INFINITY; num_classes];
        let mut all_costs_nonnegative = true;

        let mut parents_vec: Vec<Vec<FastNodeId<u32>>> = vec![Vec::new(); num_classes];
        let mut consumer_first: Vec<u32> = vec![u32::MAX; num_classes];
        let mut consumer_multi: Vec<bool> = vec![false; num_classes];
        let mut raw_nodes: Vec<(&'a ExtNodeId, NotNan<f64>, Vec<FastClassId<u32>>)> = Vec::new();

        for (ci, &cid) in class_ids.iter().enumerate() {
            let owner_cid = FastClassId(ci as u32);
            nodes_start.push(FastNodeId(node_ids.len() as u32));
            let Some(cls) = egraph.classes().get(cid) else {
                continue;
            };
            raw_nodes.clear();
            raw_nodes.reserve(cls.nodes.len());

            for nid in &cls.nodes {
                let nd = &egraph[nid];
                if nd.cost.into_inner() < 0.0 {
                    all_costs_nonnegative = false;
                }
                if nd.cost < min_cost[ci] {
                    min_cost[ci] = nd.cost;
                }
                let mut chs: Vec<FastClassId<u32>> = Vec::with_capacity(nd.children.len());
                let mut skip = false;
                for ch in &nd.children {
                    let ch_cid = egraph.nid_to_cid(ch);
                    let Some(&chi) = cid_map.get(ch_cid) else {
                        skip = true;
                        break;
                    };
                    if chi == owner_cid.0 {
                        skip = true;
                        break;
                    }
                    chs.push(FastClassId(chi));
                }
                if skip {
                    continue;
                }
                chs.sort_unstable();
                chs.dedup();
                raw_nodes.push((nid, nd.cost, chs));
            }

            raw_nodes.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));

            for (nid, c_val, chs) in raw_nodes.drain(..) {
                let dn = FastNodeId(node_ids.len() as u32);
                for &ch in &chs {
                    let chi = ch.0 as usize;
                    parents_vec[chi].push(dn);
                    if consumer_first[chi] == u32::MAX {
                        consumer_first[chi] = owner_cid.0;
                    } else if consumer_first[chi] != owner_cid.0 {
                        consumer_multi[chi] = true;
                    }
                }
                node_ids.push(nid);
                node_eclass.push(owner_cid);
                node_cost.push(c_val);
                children_start.push(children.len() as u32);
                children.extend(chs);
            }
        }
        nodes_start.push(FastNodeId(node_ids.len() as u32));
        children_start.push(children.len() as u32);

        let mut parents_start: Vec<u32> = Vec::with_capacity(num_classes + 1);
        let mut parents: Vec<FastNodeId<u32>> = Vec::with_capacity(children.len());
        for mut ps in parents_vec {
            ps.sort_unstable();
            ps.dedup();
            parents_start.push(parents.len() as u32);
            parents.extend(ps);
        }
        parents_start.push(parents.len() as u32);

        let mut is_root = vec![false; num_classes];
        for &r in &dedup_roots {
            is_root[r.0 as usize] = true;
        }
        let shared_hub: Vec<bool> = (0..num_classes)
            .map(|ci| {
                consumer_multi[ci]
                    || (consumer_first[ci] != u32::MAX && is_root[ci] && dedup_roots.len() >= 2)
            })
            .collect();

        let num_nodes = node_ids.len();
        let mut node_touches_hub = vec![false; num_nodes];
        for ni in 0..num_nodes {
            let s = children_start[ni] as usize;
            let e = children_start[ni + 1] as usize;
            for &ch in &children[s..e] {
                if shared_hub[ch.0 as usize] {
                    node_touches_hub[ni] = true;
                    break;
                }
            }
        }

        let memo = (0..num_classes).map(|_| M::default()).collect();

        Some((
            Self {
                class_ids,
                memo,
                min_cost,
                nodes_start,
                shared_hub,
                node_ids,
                node_eclass,
                node_cost,
                node_touches_hub,
                all_costs_nonnegative,
                children_start,
                children,
                parents_start,
                parents,
            },
            dedup_roots,
        ))
    }

    /// Zero-allocation O(V+E) acyclicity & completeness check over `FastEgraph<u32>` choices.
    pub fn is_complete_acyclic_u32(&self, choices: &[u32], roots: &[FastClassId<u32>]) -> bool {
        let n = self.num_classes();
        let mut color = vec![0u8; n];
        let mut stack: Vec<(u32, usize)> = Vec::with_capacity(64);
        for &rt in roots {
            let r = rt.0 as usize;
            if color[r] == 2 {
                continue;
            }
            if choices[r] == u32::MAX {
                return false;
            }
            color[r] = 1;
            stack.push((rt.0, 0));
            while let Some((cid, idx)) = stack.last_mut() {
                let c = *cid as usize;
                let nid = choices[c];
                let chs = self.children(FastNodeId(nid));
                if *idx < chs.len() {
                    let ch = chs[*idx].0 as usize;
                    *idx += 1;
                    match color[ch] {
                        1 => return false,
                        2 => {}
                        _ => {
                            if choices[ch] == u32::MAX {
                                return false;
                            }
                            color[ch] = 1;
                            stack.push((ch as u32, 0));
                        }
                    }
                } else {
                    color[c] = 2;
                    stack.pop();
                }
            }
        }
        true
    }
}
