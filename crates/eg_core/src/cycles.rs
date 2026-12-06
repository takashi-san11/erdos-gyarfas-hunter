//! Strictly zero-allocation 3-level cascade cycle evaluator:
//! - Level 1: Exact incremental C4 and C8 delta for 2-switches (4+3 / 3+4 MITM around modified edges).
//! - Level 2: Exact fast C16 via Meet-in-the-Middle (7+8 per edge, 7+7 vertex-canonical for full count).
//! - Level 3: Lazy witness finder for C32, C64, C128 via randomized bounded iterative DFS with
//!   static & dynamic distance/component pruning.

use crate::bitset::BitSet256;
use crate::graph::{CubicGraph, TwoSwitchUndo};

/// Fast xorshift64* PRNG step (zero-allocation, inline).
#[inline(always)]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

#[inline(always)]
fn is_forbidden_edge(x: u16, y: u16, fa: u16, fb: u16) -> bool {
    (x == fa && y == fb) || (x == fb && y == fa)
}

/// Pre-allocated fixed-size workspace reused across all cycle evaluations.
/// Fits comfortably inside L1 data cache (~10 KB) and guarantees zero heap allocations in hot loops.
pub struct Scratchpad {
    // ---- Level 2 (C16 MITM) buffers ----
    bucket_head: [i16; 256],
    touched: [u16; 128],
    touched_len: usize,
    left_masks: [BitSet256; 128],
    left_next: [i16; 128],
    left_len: usize,

    // ---- Level 3 (C32/C64/C128 lazy DFS witness) buffers ----
    dist_static: [u16; 256],
    bfs_queue: [u16; 256],
    reach_queue: [u16; 256],
    reach_dist: [u16; 256],
    dfs_path: [u16; 256],
    dfs_nbrs: [[u16; 3]; 256],
    dfs_deg: [u8; 256],
    dfs_idx: [u8; 256],
    rng_state: u64,

    // ---- Last witness cycle found (vertices in cycle order) ----
    pub witness_verts: [u16; 256],
    pub witness_len: usize,
}

impl Default for Scratchpad {
    fn default() -> Self {
        Self::new()
    }
}

impl Scratchpad {
    /// Allocates and initializes a reusable `Scratchpad` (call once outside hot loops).
    pub fn new() -> Self {
        Self {
            bucket_head: [-1; 256],
            touched: [0; 128],
            touched_len: 0,
            left_masks: [BitSet256::empty(); 128],
            left_next: [-1; 128],
            left_len: 0,
            dist_static: [u16::MAX; 256],
            bfs_queue: [0; 256],
            reach_queue: [0; 256],
            reach_dist: [u16::MAX; 256],
            dfs_path: [0; 256],
            dfs_nbrs: [[0; 3]; 256],
            dfs_deg: [0; 256],
            dfs_idx: [0; 256],
            rng_state: 0x1234_5678_9abc_def0,
            witness_verts: [0; 256],
            witness_len: 0,
        }
    }

    /// Returns the vertices of the last Level-3 witness found.
    #[inline(always)]
    pub fn witness_slice(&self) -> &[u16] {
        &self.witness_verts[..self.witness_len]
    }

    /// Allocates and returns the edge list of the last Level-3 witness (for external callers/Python).
    pub fn witness_edges(&self) -> Vec<(u16, u16)> {
        let len = self.witness_len;
        let mut edges = Vec::with_capacity(len);
        for i in 0..len {
            let u = self.witness_verts[i];
            let v = self.witness_verts[(i + 1) % len];
            edges.push(if u < v { (u, v) } else { (v, u) });
        }
        edges
    }

    #[inline(always)]
    fn push_left_path(&mut self, endpoint: u16, mid_mask: BitSet256) {
        let idx = self.left_len;
        debug_assert!(idx < 128);
        unsafe {
            *self.left_masks.get_unchecked_mut(idx) = mid_mask;
            let head_slot = self.bucket_head.get_unchecked_mut(endpoint as usize);
            let prev = *head_slot;
            if prev == -1 {
                *self.touched.get_unchecked_mut(self.touched_len) = endpoint;
                self.touched_len += 1;
            }
            *self.left_next.get_unchecked_mut(idx) = prev;
            *head_slot = idx as i16;
        }
        self.left_len = idx + 1;
    }

    #[inline(always)]
    fn clear_mitm_buckets(&mut self) {
        for i in 0..self.touched_len {
            unsafe {
                let w = *self.touched.get_unchecked(i) as usize;
                *self.bucket_head.get_unchecked_mut(w) = -1;
            }
        }
        self.touched_len = 0;
        self.left_len = 0;
    }
}

/// Configuration for the 3-level cascade evaluator.
#[derive(Copy, Clone, Debug)]
pub struct CascadeConfig {
    /// Level 2 (exact C16) runs only when `c4 == 0 && c8 <= c8_threshold`. Default: 2.
    pub c8_threshold: u64,
    /// Node budget for Level 3 randomized DFS per length check (C32, C64, C128). Default: 50_000.
    pub l3_node_budget: u64,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            c8_threshold: 2,
            l3_node_budget: 50_000,
        }
    }
}

/// Result of a 3-level cascade evaluation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CascadeEval {
    pub c4: u64,
    pub c8: u64,
    pub c16: Option<u64>,
    pub witness_len: Option<usize>,
    pub l3_checked: bool,
}

// ============================================================================
// LEVEL 1: Exact incremental C4 and C8 (strictly zero-allocation)
// ============================================================================

/// Const-specialized Level-1 kernel eliminating forbidden-edge branches when `HAS_FORBID == false`.
#[inline(always)]
fn count_c4_c8_through_edge_impl<const HAS_FORBID: bool>(
    g: &CubicGraph,
    u: u16,
    v: u16,
    fa: u16,
    fb: u16,
) -> (u32, u32) {
    let adj = g.adj.as_slice();
    let mut left_end = [0u16; 8];
    let mut left_p1 = [0u16; 8];
    let mut left_p2 = [0u16; 8];
    let mut left_len = 0usize;
    let mut left_end_mask = BitSet256::empty();
    let mut c4: u32 = 0;

    // Left expansion from u: length 3 (u -> p1 -> p2 -> p3), avoiding v and optional (fa, fb)
    let nbrs_u = unsafe { *adj.get_unchecked(u as usize) };
    for &p1 in &nbrs_u {
        if p1 == v || (HAS_FORBID && is_forbidden_edge(u, p1, fa, fb)) {
            continue;
        }
        let nbrs_p1 = unsafe { *adj.get_unchecked(p1 as usize) };
        for &p2 in &nbrs_p1 {
            if p2 == u || p2 == v || (HAS_FORBID && is_forbidden_edge(p1, p2, fa, fb)) {
                continue;
            }
            let nbrs_p2 = unsafe { *adj.get_unchecked(p2 as usize) };
            for &p3 in &nbrs_p2 {
                if p3 == p1 || p3 == u || (HAS_FORBID && is_forbidden_edge(p2, p3, fa, fb)) {
                    continue;
                }
                if p3 == v {
                    c4 += 1;
                } else {
                    unsafe {
                        *left_end.get_unchecked_mut(left_len) = p3;
                        *left_p1.get_unchecked_mut(left_len) = p1;
                        *left_p2.get_unchecked_mut(left_len) = p2;
                    }
                    left_end_mask.set(p3 as usize);
                    left_len += 1;
                }
            }
        }
    }

    if left_len == 0 {
        return (c4, 0);
    }

    // Right expansion from v: length 4 (v -> q1 -> q2 -> q3 -> q4), avoiding u and optional (fa, fb)
    let mut c8: u32 = 0;
    let nbrs_v = unsafe { *adj.get_unchecked(v as usize) };
    for &q1 in &nbrs_v {
        if q1 == u || (HAS_FORBID && is_forbidden_edge(v, q1, fa, fb)) {
            continue;
        }
        let nbrs_q1 = unsafe { *adj.get_unchecked(q1 as usize) };
        for &q2 in &nbrs_q1 {
            if q2 == v || q2 == u || (HAS_FORBID && is_forbidden_edge(q1, q2, fa, fb)) {
                continue;
            }
            let nbrs_q2 = unsafe { *adj.get_unchecked(q2 as usize) };
            for &q3 in &nbrs_q2 {
                if q3 == q1
                    || q3 == v
                    || q3 == u
                    || (HAS_FORBID && is_forbidden_edge(q2, q3, fa, fb))
                {
                    continue;
                }
                let nbrs_q3 = unsafe { *adj.get_unchecked(q3 as usize) };
                for &q4 in &nbrs_q3 {
                    if q4 == q2
                        || q4 == q1
                        || q4 == v
                        || q4 == u
                        || (HAS_FORBID && is_forbidden_edge(q3, q4, fa, fb))
                    {
                        continue;
                    }
                    if left_end_mask.contains(q4 as usize) {
                        for i in 0..left_len {
                            unsafe {
                                if *left_end.get_unchecked(i) == q4 {
                                    let p1 = *left_p1.get_unchecked(i);
                                    let p2 = *left_p2.get_unchecked(i);
                                    if p1 != q1
                                        && p1 != q2
                                        && p1 != q3
                                        && p2 != q1
                                        && p2 != q2
                                        && p2 != q3
                                    {
                                        c8 += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (c4, c8)
}

/// Counts exact undirected C4 and C8 passing through edge `(u, v)` with an optional forbidden edge.
#[inline(always)]
pub fn count_c4_c8_through_edge(
    g: &CubicGraph,
    u: u16,
    v: u16,
    forbid: Option<(u16, u16)>,
) -> (u32, u32) {
    match forbid {
        None => count_c4_c8_through_edge_impl::<false>(g, u, v, u16::MAX, u16::MAX),
        Some((fa, fb)) => count_c4_c8_through_edge_impl::<true>(g, u, v, fa, fb),
    }
}

/// Computes exact total `(C4, C8)` counts across the entire graph from scratch.
pub fn count_c4_c8_all(g: &CubicGraph) -> (u64, u64) {
    let mut sum_c4: u64 = 0;
    let mut sum_c8: u64 = 0;
    for &(u, v) in &g.edges {
        let (c4, c8) = count_c4_c8_through_edge_impl::<false>(g, u, v, u16::MAX, u16::MAX);
        sum_c4 += c4 as u64;
        sum_c8 += c8 as u64;
    }
    debug_assert_eq!(sum_c4 % 4, 0, "sum_c4={sum_c4} not divisible by 4");
    debug_assert_eq!(sum_c8 % 8, 0, "sum_c8={sum_c8} not divisible by 8");
    (sum_c4 / 4, sum_c8 / 8)
}

/// Evaluates and applies a candidate 2-switch `(e1_idx, e2_idx, flip)` in-place, returning
/// `Some((undo, delta_c4, delta_c8))` if valid.
///
/// The caller keeps the move or calls `g.undo_two_switch(&undo)` in O(1) to reject.
/// Strictly zero heap allocations.
#[inline(always)]
pub fn apply_and_delta_c4_c8_two_switch(
    g: &mut CubicGraph,
    e1_idx: usize,
    e2_idx: usize,
    flip: bool,
) -> Option<(TwoSwitchUndo, i64, i64)> {
    let undo = g.prepare_two_switch(e1_idx, e2_idx, flip)?;
    let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);

    // Exact inclusion-exclusion for removed cycles in G:
    //   removed = cycles(G, (a,b)) + cycles(G \ {(a,b)}, (c,d))
    let (rem1_c4, rem1_c8) = count_c4_c8_through_edge_impl::<false>(g, a, b, u16::MAX, u16::MAX);
    let (rem2_c4, rem2_c8) = count_c4_c8_through_edge_impl::<true>(g, c, d, a, b);

    g.apply_two_switch(&undo);

    // Exact inclusion-exclusion for added cycles in G':
    //   added = cycles(G', (a,c)) + cycles(G' \ {(a,c)}, (b,d))
    let (add1_c4, add1_c8) = count_c4_c8_through_edge_impl::<false>(g, a, c, u16::MAX, u16::MAX);
    let (add2_c4, add2_c8) = count_c4_c8_through_edge_impl::<true>(g, b, d, a, c);

    let delta_c4 = (add1_c4 as i64 + add2_c4 as i64) - (rem1_c4 as i64 + rem2_c4 as i64);
    let delta_c8 = (add1_c8 as i64 + add2_c8 as i64) - (rem1_c8 as i64 + rem2_c8 as i64);

    Some((undo, delta_c4, delta_c8))
}

/// Counts exact triangles (C3) containing edge `(u, v)` in O(1) (9 integer comparisons).
#[inline(always)]
pub fn count_c3_through_edge(g: &CubicGraph, u: u16, v: u16) -> u32 {
    let au = unsafe { *g.adj.get_unchecked(u as usize) };
    let av = unsafe { *g.adj.get_unchecked(v as usize) };
    let mut c = 0u32;
    if au[0] == av[0] || au[0] == av[1] || au[0] == av[2] {
        c += 1;
    }
    if au[1] == av[0] || au[1] == av[1] || au[1] == av[2] {
        c += 1;
    }
    if au[2] == av[0] || au[2] == av[1] || au[2] == av[2] {
        c += 1;
    }
    c
}

/// Computes exact total triangle count `C3` across the entire graph.
pub fn count_c3_all(g: &CubicGraph) -> u64 {
    let mut sum: u64 = 0;
    for &(u, v) in &g.edges {
        sum += count_c3_through_edge(g, u, v) as u64;
    }
    debug_assert_eq!(sum % 3, 0, "sum_c3={sum} not divisible by 3");
    sum / 3
}

/// Evaluates and applies a candidate 2-switch `(e1_idx, e2_idx, flip)` in-place, returning
/// `Some((undo, delta_c3, delta_c4, delta_c8))` in strict zero-allocation O(1) extra work.
#[inline(always)]
pub fn apply_and_delta_c3_c4_c8_two_switch(
    g: &mut CubicGraph,
    e1_idx: usize,
    e2_idx: usize,
    flip: bool,
) -> Option<(TwoSwitchUndo, i64, i64, i64)> {
    let undo = g.prepare_two_switch(e1_idx, e2_idx, flip)?;
    let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);

    // No triangle can contain two disjoint edges (a,b) and (c,d) simultaneously!
    let rem_c3 = count_c3_through_edge(g, a, b) + count_c3_through_edge(g, c, d);
    let (rem1_c4, rem1_c8) = count_c4_c8_through_edge_impl::<false>(g, a, b, u16::MAX, u16::MAX);
    let (rem2_c4, rem2_c8) = count_c4_c8_through_edge_impl::<true>(g, c, d, a, b);

    g.apply_two_switch(&undo);

    let add_c3 = count_c3_through_edge(g, a, c) + count_c3_through_edge(g, b, d);
    let (add1_c4, add1_c8) = count_c4_c8_through_edge_impl::<false>(g, a, c, u16::MAX, u16::MAX);
    let (add2_c4, add2_c8) = count_c4_c8_through_edge_impl::<true>(g, b, d, a, c);

    let delta_c3 = add_c3 as i64 - rem_c3 as i64;
    let delta_c4 = (add1_c4 as i64 + add2_c4 as i64) - (rem1_c4 as i64 + rem2_c4 as i64);
    let delta_c8 = (add1_c8 as i64 + add2_c8 as i64) - (rem1_c8 as i64 + rem2_c8 as i64);

    Some((undo, delta_c3, delta_c4, delta_c8))
}

// ============================================================================
// LEVEL 2: Exact fast C16 via Meet-in-the-Middle (strictly zero-allocation)
// ============================================================================

/// Recursive zero-allocation enumeration of simple paths of exact remaining length `rem_depth`
/// from `cur`, storing `(endpoint, mid_mask)` into `scratch`'s buckets.
#[inline(always)]
fn mitm_enum_left_edge(
    adj: &[[u16; 3]],
    cur: u16,
    rem_depth: u8,
    visited: BitSet256,
    mid_mask: BitSet256,
    fa: u16,
    fb: u16,
    scratch: &mut Scratchpad,
) {
    let nbrs = unsafe { *adj.get_unchecked(cur as usize) };
    if rem_depth == 1 {
        for &nxt in &nbrs {
            if !visited.contains(nxt as usize) && !is_forbidden_edge(cur, nxt, fa, fb) {
                scratch.push_left_path(nxt, mid_mask);
            }
        }
        return;
    }
    let next_depth = rem_depth - 1;
    for &nxt in &nbrs {
        if !visited.contains(nxt as usize) && !is_forbidden_edge(cur, nxt, fa, fb) {
            mitm_enum_left_edge(
                adj,
                nxt,
                next_depth,
                visited.with_set(nxt as usize),
                mid_mask.with_set(nxt as usize),
                fa,
                fb,
                scratch,
            );
        }
    }
}

/// Recursive zero-allocation enumeration of right paths of exact remaining length `rem_depth`,
/// joining at the endpoint against `scratch`'s left buckets via `BitSet256::intersects`.
#[inline(always)]
fn mitm_enum_right_edge(
    adj: &[[u16; 3]],
    cur: u16,
    rem_depth: u8,
    visited: BitSet256,
    mid_mask: BitSet256,
    fa: u16,
    fb: u16,
    scratch: &Scratchpad,
    count: &mut u64,
) {
    let nbrs = unsafe { *adj.get_unchecked(cur as usize) };
    if rem_depth == 1 {
        for &nxt in &nbrs {
            if !visited.contains(nxt as usize) && !is_forbidden_edge(cur, nxt, fa, fb) {
                let mut idx = unsafe { *scratch.bucket_head.get_unchecked(nxt as usize) };
                while idx != -1 {
                    let i = idx as usize;
                    unsafe {
                        if !scratch.left_masks.get_unchecked(i).intersects(&mid_mask) {
                            *count += 1;
                        }
                        idx = *scratch.left_next.get_unchecked(i);
                    }
                }
            }
        }
        return;
    }
    let next_depth = rem_depth - 1;
    for &nxt in &nbrs {
        if !visited.contains(nxt as usize) && !is_forbidden_edge(cur, nxt, fa, fb) {
            mitm_enum_right_edge(
                adj,
                nxt,
                next_depth,
                visited.with_set(nxt as usize),
                mid_mask.with_set(nxt as usize),
                fa,
                fb,
                scratch,
                count,
            );
        }
    }
}

/// Counts exact undirected C16 passing through edge `(u, v)`, optionally forbidding edge `forbid`.
///
/// Uses 7+8 Meet-in-the-Middle:
/// - Left: all simple paths of length 7 from `u` (<= 128 in cubic graphs), 6 intermediate vertices.
/// - Right: all simple paths of length 8 from `v` (<= 256 in cubic graphs), 7 intermediate vertices.
/// - Joins at `p7 == q8` checking `!left_mid_mask.intersects(&right_mid_mask)`.
pub fn count_c16_through_edge(
    g: &CubicGraph,
    u: u16,
    v: u16,
    forbid: Option<(u16, u16)>,
    scratch: &mut Scratchpad,
) -> u64 {
    if g.n < 16 {
        return 0;
    }
    let (fa, fb) = forbid.unwrap_or((u16::MAX, u16::MAX));
    let mut visited = BitSet256::empty();
    visited.set(u as usize);
    visited.set(v as usize);

    mitm_enum_left_edge(
        &g.adj,
        u,
        7,
        visited,
        BitSet256::empty(),
        fa,
        fb,
        scratch,
    );

    if scratch.left_len == 0 {
        scratch.clear_mitm_buckets();
        return 0;
    }

    let mut count: u64 = 0;
    mitm_enum_right_edge(
        &g.adj,
        v,
        8,
        visited,
        BitSet256::empty(),
        fa,
        fb,
        scratch,
        &mut count,
    );

    scratch.clear_mitm_buckets();
    count
}

/// Computes exact delta C16 for a 2-switch (using 7+8 MITM on the 2 removed and 2 added edges).
/// Assumes `g` is currently in the PRE-switch state, applies the switch, and returns `(undo, delta_c16)`.
pub fn apply_and_delta_c16_two_switch(
    g: &mut CubicGraph,
    e1_idx: usize,
    e2_idx: usize,
    flip: bool,
    scratch: &mut Scratchpad,
) -> Option<(TwoSwitchUndo, i64)> {
    let undo = g.prepare_two_switch(e1_idx, e2_idx, flip)?;
    let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);

    let rem1 = count_c16_through_edge(g, a, b, None, scratch);
    let rem2 = count_c16_through_edge(g, c, d, Some((a, b)), scratch);

    g.apply_two_switch(&undo);

    let add1 = count_c16_through_edge(g, a, c, None, scratch);
    let add2 = count_c16_through_edge(g, b, d, Some((a, c)), scratch);

    let delta = (add1 as i64 + add2 as i64) - (rem1 as i64 + rem2 as i64);
    Some((undo, delta))
}

#[inline(always)]
fn mitm_enum_left_canon(
    adj: &[[u16; 3]],
    cur: u16,
    min_v: u16,
    rem_depth: u8,
    visited: BitSet256,
    mid_mask: BitSet256,
    scratch: &mut Scratchpad,
) {
    let nbrs = unsafe { *adj.get_unchecked(cur as usize) };
    if rem_depth == 1 {
        for &nxt in &nbrs {
            if nxt > min_v && !visited.contains(nxt as usize) {
                scratch.push_left_path(nxt, mid_mask);
            }
        }
        return;
    }
    let next_depth = rem_depth - 1;
    for &nxt in &nbrs {
        if nxt > min_v && !visited.contains(nxt as usize) {
            mitm_enum_left_canon(
                adj,
                nxt,
                min_v,
                next_depth,
                visited.with_set(nxt as usize),
                mid_mask.with_set(nxt as usize),
                scratch,
            );
        }
    }
}

#[inline(always)]
fn mitm_enum_right_canon(
    adj: &[[u16; 3]],
    cur: u16,
    min_v: u16,
    rem_depth: u8,
    visited: BitSet256,
    mid_mask: BitSet256,
    scratch: &Scratchpad,
    count: &mut u64,
) {
    let nbrs = unsafe { *adj.get_unchecked(cur as usize) };
    if rem_depth == 1 {
        for &nxt in &nbrs {
            if nxt > min_v && !visited.contains(nxt as usize) {
                let mut idx = unsafe { *scratch.bucket_head.get_unchecked(nxt as usize) };
                while idx != -1 {
                    let i = idx as usize;
                    unsafe {
                        if !scratch.left_masks.get_unchecked(i).intersects(&mid_mask) {
                            *count += 1;
                        }
                        idx = *scratch.left_next.get_unchecked(i);
                    }
                }
            }
        }
        return;
    }
    let next_depth = rem_depth - 1;
    for &nxt in &nbrs {
        if nxt > min_v && !visited.contains(nxt as usize) {
            mitm_enum_right_canon(
                adj,
                nxt,
                min_v,
                next_depth,
                visited.with_set(nxt as usize),
                mid_mask.with_set(nxt as usize),
                scratch,
                count,
            );
        }
    }
}

/// Computes exact total undirected C16 count across the entire graph via vertex-canonical
/// 7+7 Meet-in-the-Middle (every 16-cycle counted exactly once at its minimum vertex `u`).
/// Strictly zero heap allocations.
pub fn count_c16_all(g: &CubicGraph, scratch: &mut Scratchpad) -> u64 {
    if g.n < 16 {
        return 0;
    }
    let mut total: u64 = 0;
    let max_u = (g.n - 15) as u16;

    for u in 0..max_u {
        let raw_nbrs = g.adj[u as usize];
        let mut gt = [0u16; 3];
        let mut cnt = 0usize;
        for &w in &raw_nbrs {
            if w > u {
                gt[cnt] = w;
                cnt += 1;
            }
        }
        if cnt < 2 {
            continue;
        }
        for i in 0..cnt {
            for j in (i + 1)..cnt {
                let a = gt[i];
                let b = gt[j];
                let mut visited = BitSet256::empty();
                visited.set(u as usize);
                visited.set(a as usize);
                visited.set(b as usize);

                mitm_enum_left_canon(
                    &g.adj,
                    a,
                    u,
                    7,
                    visited,
                    BitSet256::empty(),
                    scratch,
                );

                if scratch.left_len > 0 {
                    mitm_enum_right_canon(
                        &g.adj,
                        b,
                        u,
                        7,
                        visited,
                        BitSet256::empty(),
                        scratch,
                        &mut total,
                    );
                }
                scratch.clear_mitm_buckets();
            }
        }
    }
    total
}

// ============================================================================
// LEVEL 3: Lazy witness search for C32, C64, C128 (strictly zero-allocation)
// ============================================================================

/// Zero-allocation BFS filling `scratch.dist_static[..g.n]` with shortest-path distances to `start`.
fn compute_static_dist(g: &CubicGraph, start: u16, scratch: &mut Scratchpad) {
    let n = g.n;
    scratch.dist_static[..n].fill(u16::MAX);
    let mut head = 0usize;
    let mut tail = 0usize;
    scratch.dist_static[start as usize] = 0;
    scratch.bfs_queue[tail] = start;
    tail += 1;

    while head < tail {
        let u = scratch.bfs_queue[head];
        head += 1;
        let next_d = scratch.dist_static[u as usize] + 1;
        for &v in &g.adj[u as usize] {
            if scratch.dist_static[v as usize] == u16::MAX {
                scratch.dist_static[v as usize] = next_d;
                scratch.bfs_queue[tail] = v;
                tail += 1;
            }
        }
    }
}

/// Zero-allocation dynamic reachability & component-size check in `G[(V \ visited) U {start, cur}]`.
/// Returns `false` if it is mathematically impossible to reach `start` from `cur` in `rem` steps
/// through unvisited vertices.
fn dynamic_can_close(
    g: &CubicGraph,
    start: u16,
    cur: u16,
    rem: usize,
    visited: &BitSet256,
    scratch: &mut Scratchpad,
) -> bool {
    let n = g.n;
    scratch.reach_dist[..n].fill(u16::MAX);
    let mut head = 0usize;
    let mut tail = 0usize;

    scratch.reach_dist[start as usize] = 0;
    scratch.reach_queue[tail] = start;
    tail += 1;

    let mut unvisited_reachable: usize = 0;
    let mut dist_to_cur = u16::MAX;

    while head < tail {
        let u = scratch.reach_queue[head];
        head += 1;
        let du = scratch.reach_dist[u as usize];
        let next_d = du + 1;

        for &v in &g.adj[u as usize] {
            if v == cur {
                if next_d < dist_to_cur {
                    dist_to_cur = next_d;
                }
                continue;
            }
            if !visited.contains(v as usize) && scratch.reach_dist[v as usize] == u16::MAX {
                scratch.reach_dist[v as usize] = next_d;
                scratch.reach_queue[tail] = v;
                tail += 1;
                unvisited_reachable += 1;
            }
        }
    }

    dist_to_cur as usize <= rem && unvisited_reachable >= rem - 1
}

/// Counts available neighbors of `v` in `(V \ visited) U {start}` (zero-allocation, 3 bit tests).
#[inline(always)]
fn avail_degree(g: &CubicGraph, v: u16, start: u16, visited: &BitSet256) -> u8 {
    let nbrs = unsafe { *g.adj.get_unchecked(v as usize) };
    let mut deg = 0u8;
    for &w in &nbrs {
        if w == start || !visited.contains(w as usize) {
            deg += 1;
        }
    }
    deg
}

/// Randomized bounded iterative DFS searching for a SINGLE simple cycle witness of exact length
/// `target_len`. Returns `(found, nodes_visited)` and stores witness vertices in `scratch`.
///
/// Strictly zero heap allocations.
pub fn find_cycle_witness_of_length_counted(
    g: &CubicGraph,
    target_len: usize,
    scratch: &mut Scratchpad,
    node_budget: u64,
    seed: u64,
) -> (bool, u64) {
    if target_len < 3 || target_len > g.n || node_budget == 0 {
        return (false, 0);
    }

    scratch.rng_state = seed ^ ((target_len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let n = g.n;
    let is_hamiltonian = target_len == n;
    let near_hamiltonian = target_len * 4 >= n * 3;

    // Split budget across multiple randomized restarts so dead-end subtrees are escaped rapidly.
    let per_restart_budget = (node_budget / 16).clamp(512, 8_192);
    let mut remaining_budget = node_budget;
    let mut nodes_used: u64 = 0;

    while remaining_budget > 0 {
        let start = (xorshift64(&mut scratch.rng_state) as usize % n) as u16;
        compute_static_dist(g, start, scratch);

        let mut restart_budget = remaining_budget.min(per_restart_budget);
        remaining_budget -= restart_budget;

        let mut visited = BitSet256::empty();
        visited.set(start as usize);
        scratch.dfs_path[0] = start;

        // Shuffle neighbors of `start`
        let mut s_nbrs = g.adj[start as usize];
        let r = xorshift64(&mut scratch.rng_state);
        if (r & 1) != 0 {
            s_nbrs.swap(0, 1);
        }
        if (r & 2) != 0 {
            s_nbrs.swap(1, 2);
        }
        if (r & 4) != 0 {
            s_nbrs.swap(0, 2);
        }
        scratch.dfs_nbrs[0] = s_nbrs;
        scratch.dfs_deg[0] = 3;
        scratch.dfs_idx[0] = 0;

        let mut depth: usize = 0;

        while restart_budget > 0 {
            let idx = scratch.dfs_idx[depth] as usize;
            let deg = scratch.dfs_deg[depth] as usize;

            if idx >= deg {
                if depth == 0 {
                    break;
                }
                let popped = scratch.dfs_path[depth];
                visited.clear(popped as usize);
                depth -= 1;
                continue;
            }

            let cur = scratch.dfs_path[depth];
            let nxt = scratch.dfs_nbrs[depth][idx];
            scratch.dfs_idx[depth] = (idx + 1) as u8;

            if visited.contains(nxt as usize) {
                continue;
            }

            let next_depth = depth + 1;
            let rem = target_len - next_depth;

            // Exact static distance lower bound
            if scratch.dist_static[nxt as usize] as usize > rem {
                continue;
            }

            // Exact cubic Hamiltonian dead-end pruning
            if is_hamiltonian && depth >= 1 {
                let mut dead = false;
                for &other in &g.adj[cur as usize] {
                    if other != nxt && !visited.contains(other as usize) {
                        if avail_degree(g, other, start, &visited) < 2 {
                            dead = true;
                            break;
                        }
                    }
                }
                if dead {
                    continue;
                }
            }

            restart_budget -= 1;
            nodes_used += 1;

            // Check closure at final vertex
            if next_depth == target_len - 1 {
                if g.has_edge(nxt, start) {
                    scratch.dfs_path[next_depth] = nxt;
                    scratch.witness_verts[..target_len]
                        .copy_from_slice(&scratch.dfs_path[..target_len]);
                    scratch.witness_len = target_len;
                    return (true, nodes_used);
                }
                continue;
            }

            // Periodic dynamic reachability + component-size check for long cycles
            visited.set(nxt as usize);
            if target_len >= 64
                && next_depth >= 8
                && (next_depth & 7) == 0
                && !dynamic_can_close(g, start, nxt, rem, &visited, scratch)
            {
                visited.clear(nxt as usize);
                continue;
            }

            scratch.dfs_path[next_depth] = nxt;

            // Populate valid unvisited children of `nxt` (at most 2 in a cubic graph)
            let raw = g.adj[nxt as usize];
            let mut c_nbrs = [0u16; 3];
            let mut c_deg = 0usize;
            let next_rem = rem - 1;
            for &w in &raw {
                if !visited.contains(w as usize)
                    && (scratch.dist_static[w as usize] as usize) <= next_rem
                {
                    c_nbrs[c_deg] = w;
                    c_deg += 1;
                }
            }

            if c_deg == 0 {
                visited.clear(nxt as usize);
                continue;
            }

            if c_deg == 2 {
                if near_hamiltonian {
                    let d0 = avail_degree(g, c_nbrs[0], start, &visited);
                    let d1 = avail_degree(g, c_nbrs[1], start, &visited);
                    if d1 < d0 || (d1 == d0 && (xorshift64(&mut scratch.rng_state) & 1) != 0) {
                        c_nbrs.swap(0, 1);
                    }
                } else if (xorshift64(&mut scratch.rng_state) & 1) != 0 {
                    c_nbrs.swap(0, 1);
                }
            }

            scratch.dfs_nbrs[next_depth] = c_nbrs;
            scratch.dfs_deg[next_depth] = c_deg as u8;
            scratch.dfs_idx[next_depth] = 0;
            depth = next_depth;
        }
    }

    (false, nodes_used)
}

/// Randomized bounded iterative DFS searching for a SINGLE simple cycle witness of exact length
/// `target_len`. Stops immediately upon finding the first witness.
#[inline(always)]
pub fn find_cycle_witness_of_length(
    g: &CubicGraph,
    target_len: usize,
    scratch: &mut Scratchpad,
    node_budget: u64,
    seed: u64,
) -> bool {
    find_cycle_witness_of_length_counted(g, target_len, scratch, node_budget, seed).0
}

/// Level 3 lazy witness search over forbidden power-of-two lengths `[32, 64, 128]`.
/// Stops immediately on the FIRST witness found and returns `Some(len)` (vertices stored in `scratch`).
pub fn find_long_cycle_witness(
    g: &CubicGraph,
    scratch: &mut Scratchpad,
    node_budget: u64,
    seed: u64,
) -> Option<usize> {
    scratch.witness_len = 0;
    for &len in &[32usize, 64, 128] {
        if len > g.n {
            break;
        }
        if find_cycle_witness_of_length(g, len, scratch, node_budget, seed ^ (len as u64)) {
            return Some(len);
        }
    }
    None
}

/// Full 3-level cascade evaluator given already-known `(c4, c8)`.
/// - Level 2 (exact C16) runs ONLY if `c4 == 0 && c8 <= cfg.c8_threshold`.
/// - Level 3 (lazy C32/C64/C128 witness) runs ONLY if `c4 == 0 && c8 == 0 && c16 == 0`.
pub fn evaluate_cascade(
    g: &CubicGraph,
    c4: u64,
    c8: u64,
    cfg: &CascadeConfig,
    scratch: &mut Scratchpad,
    seed: u64,
) -> CascadeEval {
    if c4 > 0 || c8 > cfg.c8_threshold {
        return CascadeEval {
            c4,
            c8,
            c16: None,
            witness_len: None,
            l3_checked: false,
        };
    }

    let c16 = count_c16_all(g, scratch);
    if c8 == 0 && c16 == 0 {
        let witness_len = find_long_cycle_witness(g, scratch, cfg.l3_node_budget, seed);
        CascadeEval {
            c4,
            c8,
            c16: Some(c16),
            witness_len,
            l3_checked: true,
        }
    } else {
        CascadeEval {
            c4,
            c8,
            c16: Some(c16),
            witness_len: None,
            l3_checked: false,
        }
    }
}

// ============================================================================
// Short cycles C3..C8 incremental evaluator (for high-girth cubic construction)
// ============================================================================

/// Counts exact undirected `[C3, C4, C5, C6, C7, C8]` passing through edge `(u, v)` in one
/// zero-allocation 3+4 MITM pass.
#[inline(always)]
fn count_c3_to_c8_through_edge_impl<const HAS_FORBID: bool>(
    g: &CubicGraph,
    u: u16,
    v: u16,
    fa: u16,
    fb: u16,
) -> [u32; 6] {
    let adj = g.adj.as_slice();
    let mut left2_end = [0u16; 4];
    let mut left2_p1 = [0u16; 4];
    let mut left2_len = 0usize;
    let mut left2_mask = BitSet256::empty();

    let mut left3_end = [0u16; 8];
    let mut left3_p1 = [0u16; 8];
    let mut left3_p2 = [0u16; 8];
    let mut left3_len = 0usize;
    let mut left3_mask = BitSet256::empty();

    let mut counts = [0u32; 6]; // [C3, C4, C5, C6, C7, C8]

    let nbrs_u = unsafe { *adj.get_unchecked(u as usize) };
    for &p1 in &nbrs_u {
        if p1 == v || (HAS_FORBID && is_forbidden_edge(u, p1, fa, fb)) {
            continue;
        }
        let nbrs_p1 = unsafe { *adj.get_unchecked(p1 as usize) };
        for &p2 in &nbrs_p1 {
            if p2 == u || (HAS_FORBID && is_forbidden_edge(p1, p2, fa, fb)) {
                continue;
            }
            if p2 == v {
                counts[0] += 1; // C3: u - p1 - v - u
                continue;
            }
            left2_end[left2_len] = p2;
            left2_p1[left2_len] = p1;
            left2_mask.set(p2 as usize);
            left2_len += 1;

            let nbrs_p2 = unsafe { *adj.get_unchecked(p2 as usize) };
            for &p3 in &nbrs_p2 {
                if p3 == p1 || p3 == u || (HAS_FORBID && is_forbidden_edge(p2, p3, fa, fb)) {
                    continue;
                }
                if p3 == v {
                    counts[1] += 1; // C4: u - p1 - p2 - v - u
                    continue;
                }
                left3_end[left3_len] = p3;
                left3_p1[left3_len] = p1;
                left3_p2[left3_len] = p2;
                left3_mask.set(p3 as usize);
                left3_len += 1;
            }
        }
    }

    if left2_len == 0 && left3_len == 0 {
        return counts;
    }

    let nbrs_v = unsafe { *adj.get_unchecked(v as usize) };
    for &q1 in &nbrs_v {
        if q1 == u || (HAS_FORBID && is_forbidden_edge(v, q1, fa, fb)) {
            continue;
        }
        let nbrs_q1 = unsafe { *adj.get_unchecked(q1 as usize) };
        for &q2 in &nbrs_q1 {
            if q2 == v || q2 == u || (HAS_FORBID && is_forbidden_edge(q1, q2, fa, fb)) {
                continue;
            }
            // C5: join q2 with left2 (u - p1 - (p2=q2) - q1 - v - u)
            if left2_mask.contains(q2 as usize) {
                for i in 0..left2_len {
                    if left2_end[i] == q2 && left2_p1[i] != q1 {
                        counts[2] += 1;
                    }
                }
            }
            // C6: join q2 with left3 (u - p1 - p2 - (p3=q2) - q1 - v - u)
            if left3_mask.contains(q2 as usize) {
                for i in 0..left3_len {
                    if left3_end[i] == q2 && left3_p1[i] != q1 && left3_p2[i] != q1 {
                        counts[3] += 1;
                    }
                }
            }

            let nbrs_q2 = unsafe { *adj.get_unchecked(q2 as usize) };
            for &q3 in &nbrs_q2 {
                if q3 == q1
                    || q3 == v
                    || q3 == u
                    || (HAS_FORBID && is_forbidden_edge(q2, q3, fa, fb))
                {
                    continue;
                }
                // C7: join q3 with left3
                if left3_mask.contains(q3 as usize) {
                    for i in 0..left3_len {
                        if left3_end[i] == q3 {
                            let p1 = left3_p1[i];
                            let p2 = left3_p2[i];
                            if p1 != q1 && p1 != q2 && p2 != q1 && p2 != q2 {
                                counts[4] += 1;
                            }
                        }
                    }
                }

                let nbrs_q3 = unsafe { *adj.get_unchecked(q3 as usize) };
                for &q4 in &nbrs_q3 {
                    if q4 == q2
                        || q4 == q1
                        || q4 == v
                        || q4 == u
                        || (HAS_FORBID && is_forbidden_edge(q3, q4, fa, fb))
                    {
                        continue;
                    }
                    // C8: join q4 with left3
                    if left3_mask.contains(q4 as usize) {
                        for i in 0..left3_len {
                            if left3_end[i] == q4 {
                                let p1 = left3_p1[i];
                                let p2 = left3_p2[i];
                                if p1 != q1
                                    && p1 != q2
                                    && p1 != q3
                                    && p2 != q1
                                    && p2 != q2
                                    && p2 != q3
                                {
                                    counts[5] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    counts
}

/// Computes exact total `[C3, C4, C5, C6, C7, C8]` across the entire graph.
pub fn count_c3_to_c8_all(g: &CubicGraph) -> [u64; 6] {
    let mut sums = [0u64; 6];
    for &(u, v) in &g.edges {
        let c = count_c3_to_c8_through_edge_impl::<false>(g, u, v, u16::MAX, u16::MAX);
        for k in 0..6 {
            sums[k] += c[k] as u64;
        }
    }
    for k in 0..6 {
        let div = (k + 3) as u64;
        debug_assert_eq!(sums[k] % div, 0);
        sums[k] /= div;
    }
    sums
}

/// Applies a valid 2-switch in-place and returns `(undo, [dC3, dC4, dC5, dC6, dC7, dC8])`.
#[inline(always)]
pub fn apply_and_delta_c3_to_c8_two_switch(
    g: &mut CubicGraph,
    e1_idx: usize,
    e2_idx: usize,
    flip: bool,
) -> Option<(TwoSwitchUndo, [i64; 6])> {
    let undo = g.prepare_two_switch(e1_idx, e2_idx, flip)?;
    let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);

    let r1 = count_c3_to_c8_through_edge_impl::<false>(g, a, b, u16::MAX, u16::MAX);
    let r2 = count_c3_to_c8_through_edge_impl::<true>(g, c, d, a, b);
    g.apply_two_switch(&undo);
    let a1 = count_c3_to_c8_through_edge_impl::<false>(g, a, c, u16::MAX, u16::MAX);
    let a2 = count_c3_to_c8_through_edge_impl::<true>(g, b, d, a, c);

    let mut delta = [0i64; 6];
    for k in 0..6 {
        delta[k] = (a1[k] as i64 + a2[k] as i64) - (r1[k] as i64 + r2[k] as i64);
    }
    Some((undo, delta))
}

/// Finds distinct witness cycles of exact length `target_len` across `num_trials` randomized
/// Level-3 runs (deduplicated by canonicalized undirected edge set).
pub fn find_distinct_witnesses(
    g: &CubicGraph,
    target_len: usize,
    num_trials: usize,
    budget_per_trial: u64,
    seed: u64,
) -> Vec<Vec<u16>> {
    use std::collections::HashSet;
    let mut scratch = Scratchpad::new();
    let mut seen: HashSet<Vec<(u16, u16)>> = HashSet::new();
    let mut out = Vec::new();

    for t in 0..num_trials {
        let s = seed.wrapping_add((t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        if find_cycle_witness_of_length(g, target_len, &mut scratch, budget_per_trial, s) {
            let mut edges = scratch.witness_edges();
            edges.sort_unstable();
            if seen.insert(edges) {
                out.push(scratch.witness_slice().to_vec());
            }
        }
    }
    out
}

/// C32 (or general C_k) pressure thermometer: measures mean DFS nodes to first witness and
/// distinct witnesses discovered across `num_trials` randomized seeds.
#[derive(Clone, Debug)]
pub struct CycleThermometer {
    pub target_len: usize,
    pub num_trials: usize,
    pub budget_per_trial: u64,
    pub hits: usize,
    pub distinct_witnesses: usize,
    pub mean_nodes_all: f64,
    pub mean_nodes_hits: f64,
    pub median_nodes: u64,
}

/// Measures C_k pressure across `num_trials` independent randomized DFS seeds.
pub fn measure_cycle_thermometer(
    g: &CubicGraph,
    target_len: usize,
    num_trials: usize,
    budget_per_trial: u64,
    seed: u64,
) -> CycleThermometer {
    use std::collections::HashSet;
    let mut scratch = Scratchpad::new();
    let mut seen: HashSet<Vec<(u16, u16)>> = HashSet::new();
    let mut all_nodes = Vec::with_capacity(num_trials);
    let mut hit_nodes_sum: u64 = 0;
    let mut hits: usize = 0;

    for t in 0..num_trials {
        let s = seed.wrapping_add((t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (found, used) =
            find_cycle_witness_of_length_counted(g, target_len, &mut scratch, budget_per_trial, s);
        all_nodes.push(used);
        if found {
            hits += 1;
            hit_nodes_sum += used;
            let mut edges = scratch.witness_edges();
            edges.sort_unstable();
            seen.insert(edges);
        }
    }

    let total_nodes: u64 = all_nodes.iter().sum();
    let mean_nodes_all = if num_trials > 0 {
        total_nodes as f64 / num_trials as f64
    } else {
        0.0
    };
    let mean_nodes_hits = if hits > 0 {
        hit_nodes_sum as f64 / hits as f64
    } else {
        0.0
    };
    all_nodes.sort_unstable();
    let median_nodes = if all_nodes.is_empty() {
        0
    } else {
        all_nodes[all_nodes.len() / 2]
    };

    CycleThermometer {
        target_len,
        num_trials,
        budget_per_trial,
        hits,
        distinct_witnesses: seen.len(),
        mean_nodes_all,
        mean_nodes_hits,
        median_nodes,
    }
}

/// Zero-allocation micro-thermometer for Level-3 SA guidance on C32.
/// Returns `(hits, mean_nodes, energy_penalty)` and leaves the last discovered C32 witness in `scratch`.
pub fn fast_c32_pressure(
    g: &CubicGraph,
    scratch: &mut Scratchpad,
    k_trials: usize,
    budget_per_trial: u64,
    seed: u64,
) -> (usize, f64, f64) {
    let mut hits = 0usize;
    let mut nodes_sum = 0u64;
    let mut last_witness = [0u16; 32];
    let mut has_saved_witness = false;

    for t in 0..k_trials {
        let s = seed.wrapping_add((t as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        let (found, used) =
            find_cycle_witness_of_length_counted(g, 32, scratch, budget_per_trial, s);
        nodes_sum += used;
        if found {
            hits += 1;
            last_witness.copy_from_slice(&scratch.witness_verts[..32]);
            has_saved_witness = true;
        }
    }

    if has_saved_witness {
        scratch.witness_verts[..32].copy_from_slice(&last_witness);
        scratch.witness_len = 32;
    } else {
        scratch.witness_len = 0;
    }

    let mean_nodes = nodes_sum as f64 / (k_trials.max(1) as f64);
    let penalty = if hits == 0 {
        0.0
    } else {
        // Smoothly decreasing energy as mean_nodes increases and hit rate drops
        (60.0 / (mean_nodes + 2.0).ln()) + 4.0 * (hits as f64)
    };
    (hits, mean_nodes, penalty)
}

/// Result of zero-allocation joint C32 + C64 micro-thermometer evaluation.
#[derive(Copy, Clone, Debug)]
pub struct JointLongPressure {
    pub hits32: usize,
    pub mean32: f64,
    pub hits64: usize,
    pub mean64: f64,
    pub total_penalty: f64,
    pub has_w32: bool,
    pub w32: [u16; 32],
    pub has_w64: bool,
    pub w64: [u16; 64],
}

/// Zero-allocation joint C32 + C64 pressure evaluator for Level-3 manifold guidance on `n >= 64`.
/// Evaluates `k_trials` randomized DFS probes for C32 and (if `check_c64`) `k_trials` probes for C64,
/// returning smooth combined energy penalty and the last witness of each length for GLS targeting.
pub fn fast_c32_c64_pressure(
    g: &CubicGraph,
    scratch: &mut Scratchpad,
    check_c64: bool,
    k_trials: usize,
    budget32: u64,
    budget64: u64,
    seed: u64,
) -> JointLongPressure {
    let mut hits32 = 0usize;
    let mut sum32 = 0u64;
    let mut w32 = [0u16; 32];
    let mut has_w32 = false;

    for t in 0..k_trials {
        let s = seed.wrapping_add((t as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        let (found, used) = find_cycle_witness_of_length_counted(g, 32, scratch, budget32, s);
        sum32 += used;
        if found {
            hits32 += 1;
            w32.copy_from_slice(&scratch.witness_verts[..32]);
            has_w32 = true;
        }
    }

    let mut hits64 = 0usize;
    let mut sum64 = 0u64;
    let mut w64 = [0u16; 64];
    let mut has_w64 = false;

    if check_c64 && g.n >= 64 {
        for t in 0..k_trials {
            let s = seed
                .wrapping_add(0x9e37_79b9_7f4a_7c15)
                .wrapping_add((t as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            let (found, used) = find_cycle_witness_of_length_counted(g, 64, scratch, budget64, s);
            sum64 += used;
            if found {
                hits64 += 1;
                w64.copy_from_slice(&scratch.witness_verts[..64]);
                has_w64 = true;
            }
        }
    }

    let denom = k_trials.max(1) as f64;
    let mean32 = sum32 as f64 / denom;
    let mean64 = if check_c64 && g.n >= 64 {
        sum64 as f64 / denom
    } else {
        0.0
    };

    let pen32 = if hits32 == 0 {
        0.0
    } else {
        (60.0 / (mean32 + 2.0).ln()) + 4.0 * (hits32 as f64)
    };
    let pen64 = if hits64 == 0 {
        0.0
    } else {
        (60.0 / (mean64 + 2.0).ln()) + 4.0 * (hits64 as f64)
    };

    JointLongPressure {
        hits32,
        mean32,
        hits64,
        mean64,
        total_penalty: pen32 + pen64,
        has_w32,
        w32,
        has_w64,
        w64,
    }
}

/// Pre-allocated zero-allocation workspace for simultaneously counting `[C11, C12, C13, C14, C15, C16]`.
pub struct Mitm11To16Scratch {
    // 4 length buckets: slot 0 = len 4 (<=16), slot 1 = len 5 (<=32), slot 2 = len 6 (<=64), slot 3 = len 7 (<=128)
    head: [[i16; 256]; 4],
    touched: [[u16; 128]; 4],
    touched_len: [usize; 4],
    masks: [BitSet256; 256],
    next: [i16; 256],
    pool_len: usize,
}

impl Default for Mitm11To16Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Mitm11To16Scratch {
    pub fn new() -> Self {
        Self {
            head: [[-1; 256]; 4],
            touched: [[0; 128]; 4],
            touched_len: [0; 4],
            masks: [BitSet256::empty(); 256],
            next: [-1; 256],
            pool_len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, bucket: usize, endpoint: u16, mid_mask: BitSet256) {
        let idx = self.pool_len;
        debug_assert!(idx < 256);
        unsafe {
            *self.masks.get_unchecked_mut(idx) = mid_mask;
            let h = self
                .head
                .get_unchecked_mut(bucket)
                .get_unchecked_mut(endpoint as usize);
            let prev = *h;
            if prev == -1 {
                let tl = *self.touched_len.get_unchecked(bucket);
                *self.touched.get_unchecked_mut(bucket).get_unchecked_mut(tl) = endpoint;
                *self.touched_len.get_unchecked_mut(bucket) = tl + 1;
            }
            *self.next.get_unchecked_mut(idx) = prev;
            *h = idx as i16;
        }
        self.pool_len = idx + 1;
    }

    #[inline(always)]
    fn clear(&mut self) {
        for b in 0..4 {
            let tl = self.touched_len[b];
            for i in 0..tl {
                unsafe {
                    let w = *self.touched.get_unchecked(b).get_unchecked(i) as usize;
                    *self.head.get_unchecked_mut(b).get_unchecked_mut(w) = -1;
                }
            }
            self.touched_len[b] = 0;
        }
        self.pool_len = 0;
    }

    #[inline(always)]
    fn count_disjoint(&self, bucket: usize, endpoint: u16, right_mid: &BitSet256) -> u64 {
        let mut idx = unsafe {
            *self
                .head
                .get_unchecked(bucket)
                .get_unchecked(endpoint as usize)
        };
        let mut cnt = 0u64;
        while idx != -1 {
            let i = idx as usize;
            unsafe {
                if !self.masks.get_unchecked(i).intersects(right_mid) {
                    cnt += 1;
                }
                idx = *self.next.get_unchecked(i);
            }
        }
        cnt
    }
}

#[inline(always)]
fn mitm11_16_left(
    adj: &[[u16; 3]],
    cur: u16,
    min_v: u16,
    depth: u8,
    visited: BitSet256,
    mid_mask: BitSet256,
    scratch: &mut Mitm11To16Scratch,
) {
    let nbrs = unsafe { *adj.get_unchecked(cur as usize) };
    for &nxt in &nbrs {
        if nxt > min_v && !visited.contains(nxt as usize) {
            if depth >= 4 {
                scratch.push((depth - 4) as usize, nxt, mid_mask);
            }
            if depth < 7 {
                mitm11_16_left(
                    adj,
                    nxt,
                    min_v,
                    depth + 1,
                    visited.with_set(nxt as usize),
                    mid_mask.with_set(nxt as usize),
                    scratch,
                );
            }
        }
    }
}

#[inline(always)]
fn mitm11_16_right(
    adj: &[[u16; 3]],
    cur: u16,
    min_v: u16,
    depth: u8,
    visited: BitSet256,
    mid_mask: BitSet256,
    scratch: &Mitm11To16Scratch,
    counts: &mut [u64; 6],
) {
    let nbrs = unsafe { *adj.get_unchecked(cur as usize) };
    for &nxt in &nbrs {
        if nxt > min_v && !visited.contains(nxt as usize) {
            match depth {
                5 => {
                    // C11 = 2 + L4 + R5, C12 = 2 + L5 + R5
                    counts[0] += scratch.count_disjoint(0, nxt, &mid_mask);
                    counts[1] += scratch.count_disjoint(1, nxt, &mid_mask);
                }
                6 => {
                    // C13 = 2 + L5 + R6, C14 = 2 + L6 + R6
                    counts[2] += scratch.count_disjoint(1, nxt, &mid_mask);
                    counts[3] += scratch.count_disjoint(2, nxt, &mid_mask);
                }
                7 => {
                    // C15 = 2 + L6 + R7, C16 = 2 + L7 + R7
                    counts[4] += scratch.count_disjoint(2, nxt, &mid_mask);
                    counts[5] += scratch.count_disjoint(3, nxt, &mid_mask);
                }
                _ => {}
            }
            if depth < 7 {
                mitm11_16_right(
                    adj,
                    nxt,
                    min_v,
                    depth + 1,
                    visited.with_set(nxt as usize),
                    mid_mask.with_set(nxt as usize),
                    scratch,
                    counts,
                );
            }
        }
    }
}

/// Computes exact `[C11, C12, C13, C14, C15, C16]` across the entire graph in one zero-allocation
/// vertex-canonical MITM pass (used by Strategy B to eliminate C32 in truncated graphs).
pub fn count_c11_to_c16_all(g: &CubicGraph, scratch: &mut Mitm11To16Scratch) -> [u64; 6] {
    let mut counts = [0u64; 6];
    if g.n < 11 {
        return counts;
    }
    let max_u = (g.n - 10) as u16;
    for u in 0..max_u {
        let raw_nbrs = g.adj[u as usize];
        let mut gt = [0u16; 3];
        let mut cnt = 0usize;
        for &w in &raw_nbrs {
            if w > u {
                gt[cnt] = w;
                cnt += 1;
            }
        }
        if cnt < 2 {
            continue;
        }
        for i in 0..cnt {
            for j in (i + 1)..cnt {
                let a = gt[i];
                let b = gt[j];
                let mut visited = BitSet256::empty();
                visited.set(u as usize);
                visited.set(a as usize);
                visited.set(b as usize);

                mitm11_16_left(
                    &g.adj,
                    a,
                    u,
                    1,
                    visited,
                    BitSet256::empty(),
                    scratch,
                );
                if scratch.pool_len > 0 {
                    mitm11_16_right(
                        &g.adj,
                        b,
                        u,
                        1,
                        visited,
                        BitSet256::empty(),
                        scratch,
                        &mut counts,
                    );
                }
                scratch.clear();
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_reference_graphs_c4_c8() {
        assert_eq!(count_c4_c8_all(&CubicGraph::k4()), (3, 0));
        assert_eq!(count_c4_c8_all(&CubicGraph::triangular_prism()).0, 3);
        assert_eq!(count_c4_c8_all(&CubicGraph::triangular_prism()).1, 0);
        assert_eq!(count_c4_c8_all(&CubicGraph::cube_q3()), (6, 6));
        assert_eq!(count_c4_c8_all(&CubicGraph::petersen()), (0, 15));
        assert_eq!(count_c4_c8_all(&CubicGraph::heawood()), (0, 21));
    }

    #[test]
    fn test_incremental_c4_c8_1000_random_two_switches() {
        let mut rng = SmallRng::seed_from_u64(2026_1130);
        for &n in &[16usize, 32, 64] {
            let mut g = CubicGraph::random_connected(n, &mut rng).unwrap();
            let (mut cur_c4, mut cur_c8) = count_c4_c8_all(&g);
            let m = g.num_edges();
            let mut applied = 0usize;

            while applied < 1000 {
                let e1 = rng.gen_range(0..m);
                let e2 = rng.gen_range(0..m);
                let flip = rng.gen_bool(0.5);
                if let Some((_undo, d4, d8)) =
                    apply_and_delta_c4_c8_two_switch(&mut g, e1, e2, flip)
                {
                    cur_c4 = (cur_c4 as i64 + d4) as u64;
                    cur_c8 = (cur_c8 as i64 + d8) as u64;
                    applied += 1;

                    // Periodically verify mid-stream as well as at the end
                    if applied % 100 == 0 || applied == 1000 {
                        let (exact_c4, exact_c8) = count_c4_c8_all(&g);
                        assert_eq!(
                            (cur_c4, cur_c8),
                            (exact_c4, exact_c8),
                            "Mismatch at n={n}, step={applied}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_c16_edge_sum_and_incremental_consistency() {
        let mut rng = SmallRng::seed_from_u64(9999);
        let mut scratch = Scratchpad::new();

        for g in [
            CubicGraph::mobius_kantor(),
            CubicGraph::dodecahedron(),
            CubicGraph::random_connected(20, &mut rng).unwrap(),
            CubicGraph::random_connected(32, &mut rng).unwrap(),
        ] {
            let canon = count_c16_all(&g, &mut scratch);
            let mut edge_sum: u64 = 0;
            for &(u, v) in &g.edges {
                edge_sum += count_c16_through_edge(&g, u, v, None, &mut scratch);
            }
            assert_eq!(edge_sum % 16, 0);
            assert_eq!(canon, edge_sum / 16);
        }

        // Test incremental C16 delta across 50 random 2-switches on n=24
        let mut g = CubicGraph::random_connected(24, &mut rng).unwrap();
        let mut cur_c16 = count_c16_all(&g, &mut scratch);
        let m = g.num_edges();
        let mut applied = 0;
        while applied < 50 {
            let e1 = rng.gen_range(0..m);
            let e2 = rng.gen_range(0..m);
            let flip = rng.gen_bool(0.5);
            if let Some((_undo, d16)) =
                apply_and_delta_c16_two_switch(&mut g, e1, e2, flip, &mut scratch)
            {
                cur_c16 = (cur_c16 as i64 + d16) as u64;
                let exact = count_c16_all(&g, &mut scratch);
                assert_eq!(cur_c16, exact, "C16 delta mismatch at step {applied}");
                applied += 1;
            }
        }
    }

    #[test]
    fn test_level3_witness_is_valid_simple_cycle() {
        let mut rng = SmallRng::seed_from_u64(777);
        let mut scratch = Scratchpad::new();
        for &(n, target) in &[(50usize, 32usize), (64, 32), (64, 64), (100, 64), (140, 128)] {
            let g = CubicGraph::random_connected(n, &mut rng).unwrap();
            let found = find_cycle_witness_of_length(&g, target, &mut scratch, 200_000, 42);
            assert!(
                found,
                "Expected to find a C{target} witness in random cubic graph n={n}"
            );
            let w = scratch.witness_slice();
            assert_eq!(w.len(), target);
            let mut seen = BitSet256::empty();
            for i in 0..target {
                let u = w[i];
                let v = w[(i + 1) % target];
                assert!(!seen.contains(u as usize), "duplicate vertex in witness");
                seen.set(u as usize);
                assert!(g.has_edge(u, v), "non-edge ({u}, {v}) in witness");
            }
        }
    }
}
