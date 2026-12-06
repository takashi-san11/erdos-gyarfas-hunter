//! Phase 4 structural strategies:
//! - Strategy A: `BridgeBlock` (odd-order quasi-cubic block with 1 degree-2 root and `n_b - 1`
//!   degree-3 vertices) whose bridge-doubling yields a simple connected cubic graph of order
//!   `2 * n_b` with NO cycle of length `> n_b`. Includes parallel SA+GLS for Zone 1 (`n_b <= 31`)
//!   and Zone 2 (`33 <= n_b <= 63`, hard-capped `C16 <= l3_max_c16` with double-2-switch & 3-switch).
//! - Strategy B: `search_base_for_truncation` searching base cubic graphs or base bridge blocks
//!   where `C5` is ALLOWED, Level 1 minimizes `C3 + C4 + C6 + C7 + C8 -> 0` (guaranteeing
//!   `C4 = C8 = C16 = 0` after Y-Delta truncation), and Level 2 minimizes `C11..C16` (killing C32).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngCore, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bitset::BitSet256;
use crate::cycles::{
    apply_and_delta_c3_to_c8_two_switch, apply_and_delta_c4_c8_two_switch, count_c11_to_c16_all,
    count_c16_all, count_c16_through_edge, count_c3_to_c8_all, count_c4_c8_all,
    fast_c32_c64_pressure, find_cycle_witness_of_length_counted, JointLongPressure,
    Mitm11To16Scratch, Scratchpad,
};
use crate::graph::{analyze_cuts_on_adj, canonical_edge, CubicGraph, InternalCutStats};
use crate::verifier::{save_candidate_to_dir, verify_graph};

/// Simple connected quasi-cubic block of ODD order `n_b`:
/// - Vertex `0` (root) has degree 2.
/// - Vertices `1..n_b` have degree 3.
///
/// Internally stored as a `CubicGraph` of order `n_b + 1` with a virtual dead-end leaf
/// `D = n_b` attached to vertex `0` (`adj[0][2] = D`, `adj[D] = [0, 0, 0]`) while `edges`
/// contains ONLY the `(3 * n_b - 1) / 2` real edges. This preserves exact degrees under O(1)
/// `two_switch` / `three_switch` and lets every zero-allocation `cycles.rs` kernel execute
/// natively with zero extra branches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeBlock {
    pub n_b: usize,
    pub inner: CubicGraph,
}

impl BridgeBlock {
    /// Constructs and validates a `BridgeBlock` from its `(3 * n_b - 1) / 2` real edges.
    pub fn from_edges(n_b: usize, raw_edges: &[(u16, u16)]) -> Result<Self, String> {
        if !(5..=255).contains(&n_b) || n_b % 2 != 1 {
            return Err(format!("n_b must be odd in [5, 255], got {n_b}"));
        }
        let expected_m = (3 * n_b - 1) / 2;
        if raw_edges.len() != expected_m {
            return Err(format!(
                "expected {expected_m} edges for n_b={n_b}, got {}",
                raw_edges.len()
            ));
        }

        let dummy = n_b as u16;
        let mut adj = vec![[u16::MAX; 3]; n_b + 1];
        let mut deg = vec![0usize; n_b];
        let mut edges = Vec::with_capacity(expected_m);

        for &(u, v) in raw_edges {
            if u as usize >= n_b || v as usize >= n_b {
                return Err(format!("edge ({u}, {v}) out of range for n_b={n_b}"));
            }
            if u == v {
                return Err(format!("self-loop at vertex {u}"));
            }
            for k in 0..deg[u as usize] {
                if adj[u as usize][k] == v {
                    return Err(format!("duplicate edge ({u}, {v})"));
                }
            }
            let max_du = if u == 0 { 2 } else { 3 };
            let max_dv = if v == 0 { 2 } else { 3 };
            if deg[u as usize] >= max_du || deg[v as usize] >= max_dv {
                return Err(format!("degree exceeded on edge ({u}, {v})"));
            }
            adj[u as usize][deg[u as usize]] = v;
            deg[u as usize] += 1;
            adj[v as usize][deg[v as usize]] = u;
            deg[v as usize] += 1;
            edges.push(canonical_edge(u, v));
        }

        if deg[0] != 2 {
            return Err(format!("root vertex 0 has degree {}, expected 2", deg[0]));
        }
        for (i, &d) in deg.iter().enumerate().skip(1) {
            if d != 3 {
                return Err(format!("vertex {i} has degree {d}, expected 3"));
            }
        }

        // Attach dead-end virtual leaf D = n_b to root 0
        adj[0][2] = dummy;
        adj[n_b] = [0, 0, 0];

        Ok(Self {
            n_b,
            inner: CubicGraph {
                n: n_b + 1,
                adj,
                edges,
            },
        })
    }

    /// Generates a uniformly random simple connected `BridgeBlock` via configuration model.
    pub fn random_connected<R: Rng + ?Sized>(n_b: usize, rng: &mut R) -> Result<Self, String> {
        if !(5..=255).contains(&n_b) || n_b % 2 != 1 {
            return Err(format!("n_b must be odd in [5, 255], got {n_b}"));
        }
        let num_stubs = 3 * n_b - 1;
        let num_edges = num_stubs / 2;
        let mut stubs = Vec::with_capacity(num_stubs);
        // Root 0 gets 2 stubs; vertices 1..n_b get 3 stubs each
        stubs.push(0);
        stubs.push(0);
        for v in 1..n_b as u16 {
            stubs.push(v);
            stubs.push(v);
            stubs.push(v);
        }

        let dummy = n_b as u16;
        let mut adj = vec![[0u16; 3]; n_b + 1];
        let mut deg = vec![0usize; n_b];
        let mut edges = Vec::with_capacity(num_edges);

        loop {
            stubs.shuffle(rng);
            deg.fill(0);
            edges.clear();
            let mut simple = true;

            for i in 0..num_edges {
                let u = stubs[2 * i];
                let v = stubs[2 * i + 1];
                if u == v {
                    simple = false;
                    break;
                }
                let du = deg[u as usize];
                let mut dup = false;
                for k in 0..du {
                    if adj[u as usize][k] == v {
                        dup = true;
                        break;
                    }
                }
                if dup {
                    simple = false;
                    break;
                }
                adj[u as usize][du] = v;
                deg[u as usize] = du + 1;
                let dv = deg[v as usize];
                adj[v as usize][dv] = u;
                deg[v as usize] = dv + 1;
                edges.push(canonical_edge(u, v));
            }
            if !simple {
                continue;
            }
            adj[0][2] = dummy;
            adj[n_b] = [0, 0, 0];

            let block = Self {
                n_b,
                inner: CubicGraph {
                    n: n_b + 1,
                    adj: adj.clone(),
                    edges: edges.clone(),
                },
            };
            if block.is_connected() {
                return Ok(block);
            }
        }
    }

    #[inline(always)]
    pub fn num_edges(&self) -> usize {
        self.inner.edges.len()
    }

    /// Zero-allocation connectivity check over real vertices `0..n_b` (ignoring dummy leaf `n_b`).
    pub fn is_connected(&self) -> bool {
        let dummy = self.n_b as u16;
        let mut visited = BitSet256::empty();
        let mut queue = [0u16; 256];
        let mut head = 0usize;
        let mut tail = 0usize;

        visited.set(0);
        queue[tail] = 0;
        tail += 1;

        while head < tail {
            let u = queue[head];
            head += 1;
            for &v in &self.inner.adj[u as usize] {
                if v != dummy && !visited.contains(v as usize) {
                    visited.set(v as usize);
                    queue[tail] = v;
                    tail += 1;
                }
            }
        }
        tail == self.n_b
    }

    /// Exact girth over real vertices `0..n_b`.
    pub fn girth(&self) -> usize {
        let dummy = self.n_b as u16;
        let mut best = usize::MAX;
        let mut dist = [u16::MAX; 256];
        let mut parent = [u16::MAX; 256];
        let mut queue = [0u16; 256];

        for start in 0..self.n_b as u16 {
            dist[..self.n_b].fill(u16::MAX);
            parent[..self.n_b].fill(u16::MAX);
            let mut head = 0usize;
            let mut tail = 0usize;

            dist[start as usize] = 0;
            queue[tail] = start;
            tail += 1;

            while head < tail {
                let u = queue[head];
                head += 1;
                let du = dist[u as usize] as usize;
                if 2 * du + 1 >= best {
                    break;
                }
                for &v in &self.inner.adj[u as usize] {
                    if v == dummy {
                        continue;
                    }
                    if dist[v as usize] == u16::MAX {
                        dist[v as usize] = (du + 1) as u16;
                        parent[v as usize] = u;
                        queue[tail] = v;
                        tail += 1;
                    } else if parent[u as usize] != v {
                        let cl = du + dist[v as usize] as usize + 1;
                        if cl < best {
                            best = cl;
                        }
                    }
                }
            }
            if best == 3 {
                return 3;
            }
        }
        best
    }

    /// Validates all structural invariants of the `BridgeBlock`.
    pub fn validate(&self) -> Result<(), String> {
        let dummy = self.n_b as u16;
        if self.inner.n != self.n_b + 1 {
            return Err("inner.n != n_b + 1".to_string());
        }
        if self.inner.edges.len() != (3 * self.n_b - 1) / 2 {
            return Err("unexpected edge count".to_string());
        }
        if self.inner.adj[0][2] != dummy || self.inner.adj[self.n_b] != [0, 0, 0] {
            return Err("corrupted virtual root sentinel".to_string());
        }
        if self.inner.adj[0][0] == self.inner.adj[0][1]
            || self.inner.adj[0][0] == 0
            || self.inner.adj[0][1] == 0
            || self.inner.adj[0][0] >= dummy
            || self.inner.adj[0][1] >= dummy
        {
            return Err(format!("invalid root neighbors {:?}", self.inner.adj[0]));
        }
        for u in 1..self.n_b as u16 {
            let a = self.inner.adj[u as usize];
            if a[0] == a[1] || a[0] == a[2] || a[1] == a[2] {
                return Err(format!("duplicate neighbor at {u}: {a:?}"));
            }
            for &v in &a {
                if v >= dummy || v == u {
                    return Err(format!("invalid neighbor {v} of {u}"));
                }
                if !self.inner.has_edge(v, u) {
                    return Err(format!("asymmetric edge ({u}, {v})"));
                }
            }
        }
        for &(u, v) in &self.inner.edges {
            if u >= v || v >= dummy {
                return Err(format!("invalid edge ({u}, {v})"));
            }
            if !self.inner.has_edge(u, v) || !self.inner.has_edge(v, u) {
                return Err(format!("edge ({u}, {v}) missing from adj"));
            }
        }
        Ok(())
    }

    /// Connects two disjoint copies of `self` via bridge edge `(0, n_b)`, producing a genuine
    /// simple connected `CubicGraph` of order `2 * n_b` with NO cycle of length `> n_b`.
    pub fn double_with_bridge(&self) -> Result<CubicGraph, String> {
        let total_n = 2 * self.n_b;
        if total_n > 256 {
            return Err(format!("2 * n_b = {total_n} exceeds 256"));
        }
        let off = self.n_b as u16;
        let mut edges = Vec::with_capacity(2 * self.inner.edges.len() + 1);
        for &(u, v) in &self.inner.edges {
            edges.push((u, v));
            edges.push((u + off, v + off));
        }
        // Bridge connecting the two degree-2 roots
        edges.push((0, off));
        CubicGraph::from_edges(total_n, &edges)
    }

    /// Y-Delta truncation of all `n_b - 1` degree-3 vertices (`1..n_b`), keeping root `0`
    /// as a degree-2 vertex. Produces a new `BridgeBlock` of odd order `3 * n_b - 2`.
    pub fn truncate_non_root(&self) -> Result<Self, String> {
        let new_nb = 3 * self.n_b - 2;
        if new_nb > 255 {
            return Err(format!("truncated bridge block order {new_nb} exceeds 255"));
        }
        let mut new_edges = Vec::with_capacity((3 * new_nb - 1) / 2);

        // Internal triangles for each degree-3 vertex v in 1..n_b -> vertices (3v-2, 3v-1, 3v)
        for v in 1..self.n_b as u16 {
            let base = 3 * v - 2;
            new_edges.push((base, base + 1));
            new_edges.push((base + 1, base + 2));
            new_edges.push((base + 2, base));
        }

        // Map original edges to triangle corners (or root 0 directly)
        let find_slot = |u: u16, target: u16| -> u16 {
            let a = self.inner.adj[u as usize];
            if a[0] == target {
                0
            } else if a[1] == target {
                1
            } else {
                debug_assert_eq!(a[2], target);
                2
            }
        };

        for &(u, v) in &self.inner.edges {
            let eu = if u == 0 {
                0
            } else {
                3 * u - 2 + find_slot(u, v)
            };
            let ev = if v == 0 {
                0
            } else {
                3 * v - 2 + find_slot(v, u)
            };
            new_edges.push((eu, ev));
        }

        Self::from_edges(new_nb, &new_edges)
    }

    /// Generates a simple connected `BridgeBlock` of odd order `n1 + n2` (`n1 >= 5` odd,
    /// `n2 >= 4` even) composed of two connected sub-blocks `S1 = 0..n1` and `S2 = n1..n1+n2`
    /// joined by an exact 2-edge-cut `(1, n1)` and `(2, n1 + 1)`.
    pub fn with_internal_2cut<R: Rng + ?Sized>(
        n1: usize,
        n2: usize,
        rng: &mut R,
    ) -> Result<Self, String> {
        if n1 < 5 || n1 % 2 != 1 {
            return Err(format!("n1 must be odd >= 5, got {n1}"));
        }
        if n2 < 4 || n2 % 2 != 0 {
            return Err(format!("n2 must be even >= 4, got {n2}"));
        }
        let n_b = n1 + n2;
        if n_b > 255 {
            return Err(format!("n1 + n2 = {n_b} exceeds 255"));
        }

        // Helper: random simple connected graph with specified degree sequence
        let build_sub = |n_sub: usize, deg_seq: &[usize], rng: &mut R| -> Vec<(u16, u16)> {
            let mut stubs: Vec<u16> = Vec::new();
            for (v, &d) in deg_seq.iter().enumerate() {
                for _ in 0..d {
                    stubs.push(v as u16);
                }
            }
            let num_e = stubs.len() / 2;
            let mut adj = vec![[u16::MAX; 3]; n_sub];
            let mut deg = vec![0usize; n_sub];
            let mut edges = Vec::with_capacity(num_e);
            loop {
                stubs.shuffle(rng);
                deg.fill(0);
                edges.clear();
                let mut ok = true;
                for i in 0..num_e {
                    let u = stubs[2 * i];
                    let v = stubs[2 * i + 1];
                    if u == v {
                        ok = false;
                        break;
                    }
                    let du = deg[u as usize];
                    for k in 0..du {
                        if adj[u as usize][k] == v {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    adj[u as usize][du] = v;
                    deg[u as usize] = du + 1;
                    let dv = deg[v as usize];
                    adj[v as usize][dv] = u;
                    deg[v as usize] = dv + 1;
                    edges.push(canonical_edge(u, v));
                }
                if !ok {
                    continue;
                }
                // Check connectivity of sub-block
                let mut vis = BitSet256::empty();
                let mut q = [0u16; 256];
                let (mut h, mut t) = (0usize, 0usize);
                vis.set(0);
                q[t] = 0;
                t += 1;
                while h < t {
                    let u = q[h];
                    h += 1;
                    for k in 0..deg[u as usize] {
                        let v = adj[u as usize][k];
                        if !vis.contains(v as usize) {
                            vis.set(v as usize);
                            q[t] = v;
                            t += 1;
                        }
                    }
                }
                if t == n_sub {
                    return edges;
                }
            }
        };

        // S1: root 0 (deg 2), cut endpoints 1 & 2 (deg 2), rest deg 3
        let mut d1 = vec![3usize; n1];
        d1[0] = 2;
        d1[1] = 2;
        d1[2] = 2;
        let e1 = build_sub(n1, &d1, rng);

        // S2: cut endpoints 0 & 1 (offset by n1, deg 2), rest deg 3
        let mut d2 = vec![3usize; n2];
        d2[0] = 2;
        d2[1] = 2;
        let e2 = build_sub(n2, &d2, rng);

        let mut all_edges = Vec::with_capacity(e1.len() + e2.len() + 2);
        all_edges.extend(e1);
        let off = n1 as u16;
        for (u, v) in e2 {
            all_edges.push((u + off, v + off));
        }
        // Exact 2-edge-cut joining S1 and S2
        all_edges.push((1, off));
        all_edges.push((2, off + 1));

        Self::from_edges(n_b, &all_edges)
    }

    /// Extracts one `BridgeBlock` half from a bridge-doubled `CubicGraph` of order `2 * n_b`
    /// (expects bridge edge `(0, n_b)` separating `0..n_b` from `n_b..2*n_b`).
    pub fn extract_from_doubled(g: &CubicGraph) -> Result<Self, String> {
        if g.n % 2 != 0 || (g.n / 2) % 2 != 1 {
            return Err(format!("doubled graph order {} must be 2 * odd", g.n));
        }
        let n_b = g.n / 2;
        let off = n_b as u16;
        if !g.has_edge(0, off) {
            return Err(format!("expected bridge edge (0, {off}) in doubled graph"));
        }
        let mut edges = Vec::with_capacity((3 * n_b - 1) / 2);
        for &(u, v) in &g.edges {
            if u < off && v < off {
                edges.push((u, v));
            }
        }
        Self::from_edges(n_b, &edges)
    }

    /// Exact analysis of internal bridges (1-edge-cuts) and minimal internal 2-edge-cuts
    /// over real vertices `0..n_b` (excluding the trivial 2-edge-cut isolating degree-2 root `0`).
    pub fn analyze_internal_cuts(&self) -> InternalCutStats {
        analyze_cuts_on_adj(&self.inner.adj, self.n_b, &self.inner.edges)
    }

    /// Generates connected `(n_b - 2)`-vertex `BridgeBlock`s via Delta-to-Y contractions on
    /// non-root triangles or non-root edge-pair deletions (preserving root `0` of degree 2).
    pub fn shrink_by_2_candidates(&self) -> Vec<BridgeBlock> {
        let mut out = Vec::new();
        if self.n_b < 7 {
            return out;
        }
        let n_b = self.n_b;
        let new_nb = n_b - 2;

        // 1. Delta -> Y on triangles disjoint from root 0
        for u in 1..n_b as u16 {
            let au = self.inner.adj[u as usize];
            for i in 0..3 {
                let v = au[i];
                if v <= u || v as usize >= n_b {
                    continue;
                }
                for j in (i + 1)..3 {
                    let w = au[j];
                    if w <= v || w as usize >= n_b || !self.inner.has_edge(v, w) {
                        continue;
                    }
                    let xu = au[3 - i - j];
                    let xv = self.inner.adj[v as usize]
                        .iter()
                        .copied()
                        .find(|&x| x != u && x != w)
                        .unwrap();
                    let xw = self.inner.adj[w as usize]
                        .iter()
                        .copied()
                        .find(|&x| x != u && x != v)
                        .unwrap();
                    if xu == xv || xu == xw || xv == xw {
                        continue;
                    }
                    let mut map = [u16::MAX; 256];
                    map[0] = 0; // preserve root 0
                    let mut next_id = 1u16;
                    for k in 1..n_b as u16 {
                        if k != u && k != v && k != w {
                            map[k as usize] = next_id;
                            next_id += 1;
                        }
                    }
                    let center = next_id;
                    let mut edges = Vec::with_capacity((3 * new_nb - 1) / 2);
                    for &(a, b) in &self.inner.edges {
                        let ma = map[a as usize];
                        let mb = map[b as usize];
                        if ma != u16::MAX && mb != u16::MAX {
                            edges.push((ma, mb));
                        }
                    }
                    edges.push((center, map[xu as usize]));
                    edges.push((center, map[xv as usize]));
                    edges.push((center, map[xw as usize]));
                    if let Ok(b2) = BridgeBlock::from_edges(new_nb, &edges) {
                        if b2.is_connected() {
                            out.push(b2);
                        }
                    }
                }
            }
        }

        // 2. Non-root edge-pair deletion
        for &(u, v) in &self.inner.edges {
            if u == 0 || v == 0 {
                continue;
            }
            let mut nu = [0u16; 2];
            let mut k = 0;
            for &x in &self.inner.adj[u as usize] {
                if x != v {
                    nu[k] = x;
                    k += 1;
                }
            }
            let mut nv = [0u16; 2];
            let mut k2 = 0;
            for &x in &self.inner.adj[v as usize] {
                if x != u {
                    nv[k2] = x;
                    k2 += 1;
                }
            }
            let (a, b, c, d) = (nu[0], nu[1], nv[0], nv[1]);
            if a == c || a == d || b == c || b == d {
                continue;
            }
            let mut map = [u16::MAX; 256];
            map[0] = 0;
            let mut next_id = 1u16;
            for idx in 1..n_b as u16 {
                if idx != u && idx != v {
                    map[idx as usize] = next_id;
                    next_id += 1;
                }
            }
            let pairings = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))];
            for &((p1, q1), (p2, q2)) in &pairings {
                if self.inner.has_edge(p1, q1) || self.inner.has_edge(p2, q2) {
                    continue;
                }
                let mut edges = Vec::with_capacity((3 * new_nb - 1) / 2);
                for &(x, y) in &self.inner.edges {
                    let mx = map[x as usize];
                    let my = map[y as usize];
                    if mx != u16::MAX && my != u16::MAX {
                        edges.push((mx, my));
                    }
                }
                edges.push((map[p1 as usize], map[q1 as usize]));
                edges.push((map[p2 as usize], map[q2 as usize]));
                if let Ok(b2) = BridgeBlock::from_edges(new_nb, &edges) {
                    if b2.is_connected() {
                        out.push(b2);
                    }
                }
            }
        }
        out
    }

    /// Iteratively shrinks a `BridgeBlock` down to `target_nb` (odd, `< self.n_b`), choosing at
    /// each `-2` step the connected reduction minimizing `(C4, C8, C16)`.
    pub fn shrink_bridge_block(
        &self,
        target_nb: usize,
        trials: usize,
        seed: u64,
    ) -> Result<BridgeBlock, String> {
        if target_nb < 5 || target_nb % 2 != 1 || target_nb >= self.n_b {
            return Err(format!(
                "target_nb must be odd in [5, {}), got {target_nb}",
                self.n_b
            ));
        }
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut scratch = Scratchpad::new();
        let mut cur = self.clone();

        while cur.n_b > target_nb {
            let mut cands = cur.shrink_by_2_candidates();
            if cands.is_empty() {
                return Err(format!("no valid -2 shrink move at n_b={}", cur.n_b));
            }
            if trials > 0 && cands.len() > trials {
                cands.shuffle(&mut rng);
                cands.truncate(trials);
            }
            let mut best_idx = 0usize;
            let mut best_key = (u64::MAX, u64::MAX, u64::MAX);
            for (i, b) in cands.iter().enumerate() {
                let (c4, c8) = count_c4_c8_all(&b.inner);
                let c16 = if c4 == 0 && c8 <= 4 {
                    count_c16_all(&b.inner, &mut scratch)
                } else {
                    u64::MAX
                };
                let key = (c4, c8, c16);
                if key < best_key {
                    best_key = key;
                    best_idx = i;
                }
            }
            cur = cands.swap_remove(best_idx);
        }
        Ok(cur)
    }
}

// ============================================================================
// Strategy A: BridgeBlock SA + GLS (Zone 1: n_b <= 31, Zone 2: n_b = 33..127)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BridgeSearchConfig {
    pub n_b: usize,
    pub threads: usize,
    pub restarts: usize,
    pub time_budget_secs: f64,
    pub c8_threshold: u64,
    pub l3_node_budget: u64,
    /// Hard cap on `C16` once the chain has reached `C4=0, C8=0, C16=0` in Zone 2 (`0` or `1`).
    pub l3_max_c16: u64,
    /// If `Some(n1)`, preserves an internal 2-edge-cut between `0..n1` and `n1..n_b` by restricting
    /// moves strictly inside `S1` or strictly inside `S2`.
    pub preserve_2cut_split: Option<usize>,
    pub t_start: f64,
    pub t_end: f64,
    pub gls_weight_inc: f64,
    pub gls_evaporation: f64,
    pub gls_bias_prob: f64,
    pub candidate_dir: Option<String>,
    pub seed: u64,
}

impl Default for BridgeSearchConfig {
    fn default() -> Self {
        Self {
            n_b: 31,
            threads: 0,
            restarts: 2,
            time_budget_secs: 60.0,
            c8_threshold: 3,
            l3_node_budget: 40_000,
            l3_max_c16: 1,
            preserve_2cut_split: None,
            t_start: 1_500.0,
            t_end: 6.0,
            gls_weight_inc: 5.0,
            gls_evaporation: 0.90,
            gls_bias_prob: 0.75,
            candidate_dir: Some("results/candidates".to_string()),
            seed: 42,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BridgeSearchResult {
    pub n_b: usize,
    pub doubled_n: usize,
    pub best_doubled_graph6: String,
    pub block_edges: Vec<(u16, u16)>,
    pub final_chain_block_edges: Vec<Vec<(u16, u16)>>,
    pub girth: usize,
    pub c4: u64,
    pub c8: u64,
    pub c16: Option<u64>,
    pub has_c32_witness: bool,
    pub has_c64_witness: bool,
    pub min_forbidden_cycle_len: usize,
    pub is_potential_counterexample: bool,
    pub total_moves_evaluated: u64,
    pub total_l2_evals: u64,
    pub total_l3_evals: u64,
    pub c4_c8_c16_free_hits: u64,
    pub l3_neutral_c16_zero_moves: u64,
    pub l3_c16_one_tunnel_moves: u64,
    pub l3_best_mean_nodes: f64,
    pub l3_best_mean64_nodes: f64,
    pub l3_best_penalty: f64,
    pub elapsed_secs: f64,
    pub moves_per_sec: f64,
    pub saved_files: Vec<String>,
}

#[inline(always)]
fn fast_range(rng: &mut SmallRng, bound: usize) -> usize {
    (((rng.next_u32() as u64) * (bound as u64)) >> 32) as usize
}

#[inline(always)]
fn fast_f64(rng: &mut SmallRng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline(always)]
fn sample_weighted(weights: &[f64], sum: f64, rng: &mut SmallRng) -> usize {
    if sum <= 1e-9 {
        return fast_range(rng, weights.len());
    }
    let mut t = fast_f64(rng) * sum;
    for (i, &w) in weights.iter().enumerate() {
        t -= w;
        if t <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// Witness severity tier: 0 = no witness (CE candidate!), 1 = C64 only, 2 = C32 present.
#[inline(always)]
fn witness_tier(has_c32: bool, has_c64: bool) -> u8 {
    if has_c32 {
        2
    } else if has_c64 {
        1
    } else {
        0
    }
}

#[inline(always)]
fn bridge_rank_key(
    c4: u64,
    c8: u64,
    c16: Option<u64>,
    has_c32: bool,
    has_c64: bool,
    girth: usize,
) -> (u64, u64, u64, u8, i64) {
    (
        c4,
        c8,
        c16.unwrap_or(u64::MAX),
        witness_tier(has_c32, has_c64),
        -(girth as i64),
    )
}

struct BridgeShared {
    best_rank: (u64, u64, u64, u8, i64),
    saved_files: Vec<String>,
    saved_counter: u64,
}

fn refresh_block_c16_hot(block: &BridgeBlock, scratch: &mut Scratchpad, hot: &mut [f64]) -> f64 {
    let mut sum = 0.0;
    for (idx, &(u, v)) in block.inner.edges.iter().enumerate() {
        let c = count_c16_through_edge(&block.inner, u, v, None, scratch) as f64;
        hot[idx] = c;
        sum += c;
    }
    sum
}

/// Evaluates Level-3 joint C32 (+ C64 if `need_c64`) pressure with deep fallback when micro-probes hit 0.
#[inline]
fn eval_l3_joint(
    g: &CubicGraph,
    scratch: &mut Scratchpad,
    need_c32: bool,
    need_c64: bool,
    deep_budget: u64,
    rng: &mut SmallRng,
) -> (bool, bool, JointLongPressure) {
    if !need_c32 {
        return (
            false,
            false,
            JointLongPressure {
                hits32: 0,
                mean32: 0.0,
                hits64: 0,
                mean64: 0.0,
                total_penalty: 0.0,
                has_w32: false,
                w32: [0; 32],
                has_w64: false,
                w64: [0; 64],
            },
        );
    }
    let k_trials = if need_c64 { 6 } else { 8 };
    let mut jp = fast_c32_c64_pressure(
        g,
        scratch,
        need_c64,
        k_trials,
        4_000,
        6_000,
        rng.next_u64(),
    );
    let mut has32 = jp.hits32 > 0;
    if !has32 {
        let (found, _used) =
            find_cycle_witness_of_length_counted(g, 32, scratch, deep_budget, rng.next_u64());
        if found {
            has32 = true;
            jp.w32.copy_from_slice(&scratch.witness_verts[..32]);
            jp.has_w32 = true;
            jp.total_penalty += 1.0;
        }
    }
    let mut has64 = need_c64 && jp.hits64 > 0;
    if need_c64 && !has64 {
        let (found, _used) =
            find_cycle_witness_of_length_counted(g, 64, scratch, deep_budget, rng.next_u64());
        if found {
            has64 = true;
            jp.w64.copy_from_slice(&scratch.witness_verts[..64]);
            jp.has_w64 = true;
            jp.total_penalty += 1.0;
        }
    }
    (has32, has64, jp)
}

/// Runs parallel SA + GLS on `BridgeBlock`s of odd order `cfg.n_b` (Zone 1 or Zone 2/3).
pub fn run_bridge_block_search(
    cfg: &BridgeSearchConfig,
    seed_blocks: &[BridgeBlock],
) -> Result<BridgeSearchResult, String> {
    if !(5..=127).contains(&cfg.n_b) || cfg.n_b % 2 != 1 {
        return Err(format!("n_b must be odd in [5, 127], got {}", cfg.n_b));
    }
    let restarts = cfg.restarts.max(1);
    let mut init_blocks = Vec::with_capacity(restarts);
    for i in 0..restarts {
        if !seed_blocks.is_empty() {
            init_blocks.push(seed_blocks[i % seed_blocks.len()].clone());
        } else {
            let mut rng = SmallRng::seed_from_u64(
                cfg.seed
                    .wrapping_add((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95)),
            );
            init_blocks.push(BridgeBlock::random_connected(cfg.n_b, &mut rng)?);
        }
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Mutex::new(BridgeShared {
        best_rank: (u64::MAX, u64::MAX, u64::MAX, 2, i64::MAX),
        saved_files: Vec::new(),
        saved_counter: 0,
    }));

    let wall_start = Instant::now();
    let deadline = wall_start + Duration::from_secs_f64(cfg.time_budget_secs.max(0.1));
    let need_c32_check = cfg.n_b >= 32;
    let need_c64_check = cfg.n_b >= 64;

    let run_work = || {
        init_blocks
            .into_par_iter()
            .enumerate()
            .map(|(cid, mut block)| {
                let mut rng = SmallRng::seed_from_u64(
                    cfg.seed
                        .wrapping_add((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );
                let mut scratch = Scratchpad::new();
                let m = block.num_edges();

                let (mut cur_c4, mut cur_c8) = count_c4_c8_all(&block.inner);
                let mut in_l2 = cur_c4 == 0 && cur_c8 <= cfg.c8_threshold;
                let mut cur_c16: u64 = if in_l2 {
                    count_c16_all(&block.inner, &mut scratch)
                } else {
                    0
                };
                let (mut cur_has_c32, mut cur_has_c64, mut cur_jp) =
                    if in_l2 && cur_c8 == 0 && cur_c16 == 0 && need_c32_check {
                        eval_l3_joint(
                            &block.inner,
                            &mut scratch,
                            need_c32_check,
                            need_c64_check,
                            cfg.l3_node_budget,
                            &mut rng,
                        )
                    } else {
                        (
                            false,
                            false,
                            JointLongPressure {
                                hits32: 0,
                                mean32: 0.0,
                                hits64: 0,
                                mean64: 0.0,
                                total_penalty: 0.0,
                                has_w32: false,
                                w32: [0; 32],
                                has_w64: false,
                                w64: [0; 64],
                            },
                        )
                    };

                // Precompute side partitions if preserving an internal 2-edge-cut (0..n1 vs n1..n_b)
                let (side1_edges, side2_edges, edge_side) =
                    if let Some(split) = cfg.preserve_2cut_split {
                        let s = split as u16;
                        let mut s1 = Vec::new();
                        let mut s2 = Vec::new();
                        let mut es = vec![0u8; m]; // 1 = S1, 2 = S2, 0 = crossing cut
                        for (idx, &(u, v)) in block.inner.edges.iter().enumerate() {
                            if u < s && v < s {
                                s1.push(idx);
                                es[idx] = 1;
                            } else if u >= s && v >= s {
                                s2.push(idx);
                                es[idx] = 2;
                            }
                        }
                        (s1, s2, es)
                    } else {
                        (Vec::new(), Vec::new(), Vec::new())
                    };
                let preserve_cut = cfg.preserve_2cut_split.is_some();

                let mut in_l3_manifold = in_l2 && cur_c8 == 0 && cur_c16 == 0;

                let mut gls_w = vec![0.0f64; m];
                let mut gls_sum = 0.0f64;
                let mut gls_hits = 0u32;

                let mut hot_w = vec![0.0f64; m];
                let mut hot_sum = 0.0f64;
                let mut l2_since_hot = 0u64;

                let mut best_block = block.clone();
                let mut best_c4 = cur_c4;
                let mut best_c8 = cur_c8;
                let mut best_c16 = if in_l2 { Some(cur_c16) } else { None };
                let mut best_has_c32 = cur_has_c32;
                let mut best_has_c64 = cur_has_c64;
                let mut best_girth = block.girth();
                let mut best_ce = false;
                let mut best_mean32 = cur_jp.mean32;
                let mut best_mean64 = cur_jp.mean64;
                let mut best_l3_pen = if in_l3_manifold {
                    cur_jp.total_penalty
                } else {
                    f64::INFINITY
                };
                let mut best_rank = bridge_rank_key(
                    best_c4,
                    best_c8,
                    best_c16,
                    best_has_c32,
                    best_has_c64,
                    best_girth,
                );

                let mut moves_eval = 0u64;
                let mut l2_evals = 0u64;
                let mut l3_evals = 0u64;
                let mut free_hits = 0u64;
                let mut l3_neutral = 0u64;
                let mut l3_tunnel = 0u64;

                let log_ratio = (cfg.t_end.max(1e-3) / cfg.t_start.max(1e-3)).ln();
                let mut temp = cfg.t_start;

                // Helper to verify & persist a C4=C8=C16=0 bridge block
                #[allow(clippy::too_many_arguments)]
                let check_and_save_free = |blk: &BridgeBlock,
                                           found_c32: bool,
                                           found_c64: bool,
                                           jp: &JointLongPressure,
                                           gls_w: &mut [f64],
                                           gls_sum: &mut f64,
                                           best_block: &mut BridgeBlock,
                                           best_c4: &mut u64,
                                           best_c8: &mut u64,
                                           best_c16: &mut Option<u64>,
                                           best_has_c32: &mut bool,
                                           best_has_c64: &mut bool,
                                           best_girth: &mut usize,
                                           best_ce: &mut bool,
                                           best_mean32: &mut f64,
                                           best_mean64: &mut f64,
                                           best_l3_pen: &mut f64,
                                           best_rank: &mut (u64, u64, u64, u8, i64)| {
                    if let Ok(doubled) = blk.double_with_bridge() {
                        let any_long = found_c32 || found_c64;
                        let (seeds, budget) =
                            if !any_long { (64, 250_000) } else { (16, 60_000) };
                        let rep = verify_graph(&doubled, seeds, budget);
                        if !rep.is_c4_c8_c16_free {
                            return;
                        }
                        let has32 = found_c32 || rep.witness_len == Some(32);
                        let has64 = found_c64 || rep.witness_len == Some(64);
                        if let Some(ref w_edges) = rep.witness_edges {
                            let off = blk.n_b as u16;
                            for &(u, v) in w_edges {
                                let ec = canonical_edge(u % off, v % off);
                                if let Some(ei) = blk.inner.edges.iter().position(|&e| e == ec) {
                                    gls_w[ei] += cfg.gls_weight_inc * 2.0;
                                    *gls_sum += cfg.gls_weight_inc * 2.0;
                                }
                            }
                        }
                        let rk = bridge_rank_key(0, 0, Some(0), has32, has64, rep.girth);
                        let better_pressure = *best_c4 == 0
                            && *best_c8 == 0
                            && *best_c16 == Some(0)
                            && jp.total_penalty < *best_l3_pen;
                        if rk < *best_rank || rep.is_potential_counterexample || better_pressure {
                            if rk < *best_rank {
                                *best_rank = rk;
                            }
                            *best_block = blk.clone();
                            *best_c4 = 0;
                            *best_c8 = 0;
                            *best_c16 = Some(0);
                            *best_has_c32 = has32;
                            *best_has_c64 = has64;
                            *best_girth = rep.girth;
                            *best_ce = rep.is_potential_counterexample;
                            if jp.total_penalty < *best_l3_pen {
                                *best_l3_pen = jp.total_penalty;
                                *best_mean32 = jp.mean32;
                                *best_mean64 = jp.mean64;
                            }
                        }
                        let mut guard = shared.lock().unwrap();
                        if rk < guard.best_rank || rep.is_potential_counterexample {
                            if rk < guard.best_rank {
                                guard.best_rank = rk;
                            }
                            if let Some(ref dir) = cfg.candidate_dir {
                                guard.saved_counter += 1;
                                let tag = if rep.is_potential_counterexample {
                                    format!(
                                        "COUNTEREXAMPLE_bridge_nb{}_n{}_g{}_{}",
                                        blk.n_b,
                                        doubled.n,
                                        rep.girth,
                                        guard.saved_counter
                                    )
                                } else {
                                    format!(
                                        "bridge_nb{}_n{}_minC{}_g{}_{}",
                                        blk.n_b,
                                        doubled.n,
                                        rep.witness_len.unwrap_or(0),
                                        rep.girth,
                                        guard.saved_counter
                                    )
                                };
                                if let Ok((jp_path, gp_path)) =
                                    save_candidate_to_dir(&doubled, &rep, Path::new(dir), &tag)
                                {
                                    guard
                                        .saved_files
                                        .push(jp_path.to_string_lossy().into_owned());
                                    guard
                                        .saved_files
                                        .push(gp_path.to_string_lossy().into_owned());
                                }
                            }
                            if rep.is_potential_counterexample {
                                stop_flag.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                };

                if in_l2 && cur_c4 == 0 && cur_c8 == 0 && cur_c16 == 0 {
                    free_hits += 1;
                    check_and_save_free(
                        &block,
                        cur_has_c32,
                        cur_has_c64,
                        &cur_jp,
                        &mut gls_w,
                        &mut gls_sum,
                        &mut best_block,
                        &mut best_c4,
                        &mut best_c8,
                        &mut best_c16,
                        &mut best_has_c32,
                        &mut best_has_c64,
                        &mut best_girth,
                        &mut best_ce,
                        &mut best_mean32,
                        &mut best_mean64,
                        &mut best_l3_pen,
                        &mut best_rank,
                    );
                }

                // Helper to pick a partner edge on the same side when `preserve_cut` is enabled
                let pick_partner = |e1: usize, rng: &mut SmallRng| -> Option<usize> {
                    if !preserve_cut {
                        return Some(fast_range(rng, m));
                    }
                    match edge_side[e1] {
                        1 => Some(side1_edges[fast_range(rng, side1_edges.len())]),
                        2 => Some(side2_edges[fast_range(rng, side2_edges.len())]),
                        _ => None, // crossing cut edge cannot be switched
                    }
                };

                while !stop_flag.load(Ordering::Relaxed) {
                    if (moves_eval & 1023) == 0 {
                        if Instant::now() >= deadline {
                            break;
                        }
                        let cycle_len = 250_000.0f64;
                        let phase = ((moves_eval as f64) % cycle_len) / cycle_len;
                        if in_l3_manifold {
                            // Controlled temperature for joint C32+C64 thermometer hill-climbing
                            temp = if cfg.l3_max_c16 == 0 { 12.0 } else { 42.0 };
                        } else if in_l2 && cur_c4 == 0 && cur_c8 == 0 {
                            let l2_hi = if cur_c16 <= 15 {
                                75.0
                            } else if cur_c16 <= 35 {
                                120.0
                            } else {
                                220.0
                            };
                            let l2_lo = cfg.t_end.max(2.5);
                            temp = l2_hi * ((l2_lo / l2_hi).ln() * phase).exp();
                        } else {
                            temp = cfg.t_start * (log_ratio * phase).exp();
                        }
                    }

                    let hot_refresh_period = if cur_c16 <= 25 { 600 } else { 2_000 };
                    if !in_l3_manifold
                        && in_l2
                        && cur_c4 == 0
                        && cur_c8 == 0
                        && cur_c16 > 0
                        && cur_c16 <= 80
                        && (hot_sum <= 0.0 || l2_since_hot >= hot_refresh_period)
                    {
                        hot_sum = refresh_block_c16_hot(&block, &mut scratch, &mut hot_w);
                        if preserve_cut {
                            for (i, &sd) in edge_side.iter().enumerate() {
                                if sd == 0 {
                                    hot_sum -= hot_w[i];
                                    hot_w[i] = 0.0;
                                }
                            }
                            if hot_sum < 0.0 {
                                hot_sum = 0.0;
                            }
                        }
                        l2_since_hot = 0;
                    }

                    let pick_e1 = |rng: &mut SmallRng| -> usize {
                        if gls_sum > 1e-6 && fast_f64(rng) < cfg.gls_bias_prob {
                            let e = sample_weighted(&gls_w, gls_sum, rng);
                            if !preserve_cut || edge_side[e] != 0 {
                                return e;
                            }
                        }
                        if in_l2
                            && cur_c4 == 0
                            && cur_c8 == 0
                            && cur_c16 > 0
                            && cur_c16 <= 80
                            && hot_sum > 0.0
                            && fast_f64(rng) < 0.80
                        {
                            return sample_weighted(&hot_w, hot_sum, rng);
                        }
                        if preserve_cut {
                            if (rng.next_u32() & 1) == 0 {
                                side1_edges[fast_range(rng, side1_edges.len())]
                            } else {
                                side2_edges[fast_range(rng, side2_edges.len())]
                            }
                        } else {
                            fast_range(rng, m)
                        }
                    };

                    // Move mix:
                    // - In L3 manifold: 60% 2-switch, 25% double-2-switch, 15% 3-switch
                    // - In low-C16 polish (0 < cur_c16 <= 15): 94% 2-switch, 6% double-2-switch
                    let move_roll = fast_f64(&mut rng);
                    let do_l3_compound = in_l3_manifold && move_roll < 0.40;
                    let do_low_c16_double = !in_l3_manifold
                        && in_l2
                        && cur_c4 == 0
                        && cur_c8 == 0
                        && cur_c16 > 0
                        && cur_c16 <= 15
                        && move_roll < 0.06;

                    if do_l3_compound || do_low_c16_double {
                        let e1 = pick_e1(&mut rng);
                        let Some(e2) = pick_partner(e1, &mut rng) else {
                            continue;
                        };
                        if do_low_c16_double || move_roll < 0.25 {
                            // Double 2-switch compound move
                            let f1 = (rng.next_u32() & 1) != 0;
                            if block.inner.is_trivial_triangle_swap_edges(e1, e2, f1) {
                                continue;
                            }
                            let Some(u1) = block.inner.two_switch(e1, e2, f1) else {
                                continue;
                            };
                            let e3 = if do_low_c16_double {
                                pick_e1(&mut rng)
                            } else if preserve_cut {
                                pick_partner(e1, &mut rng).unwrap_or(e1)
                            } else {
                                fast_range(&mut rng, m)
                            };
                            let Some(e4) = pick_partner(e3, &mut rng) else {
                                block.inner.undo_two_switch(&u1);
                                continue;
                            };
                            let f2 = (rng.next_u32() & 1) != 0;
                            if block.inner.is_trivial_triangle_swap_edges(e3, e4, f2) {
                                block.inner.undo_two_switch(&u1);
                                continue;
                            }
                            let Some(u2) = block.inner.two_switch(e3, e4, f2) else {
                                block.inner.undo_two_switch(&u1);
                                continue;
                            };
                            moves_eval += 1;
                            let (nc4, nc8) = count_c4_c8_all(&block.inner);
                            if nc4 > 0 || nc8 > 0 || !block.is_connected() {
                                block.inner.undo_two_switch(&u2);
                                block.inner.undo_two_switch(&u1);
                                continue;
                            }
                            l2_evals += 1;
                            l2_since_hot += 1;
                            let nc16 = count_c16_all(&block.inner, &mut scratch);
                            if in_l3_manifold && nc16 > cfg.l3_max_c16 {
                                block.inner.undo_two_switch(&u2);
                                block.inner.undo_two_switch(&u1);
                                continue;
                            }
                            let (nhas32, nhas64, njp) = if nc16 == 0 && need_c32_check {
                                l3_evals += 1;
                                eval_l3_joint(
                                    &block.inner,
                                    &mut scratch,
                                    need_c32_check,
                                    need_c64_check,
                                    cfg.l3_node_budget,
                                    &mut rng,
                                )
                            } else {
                                (
                                    false,
                                    false,
                                    JointLongPressure {
                                        hits32: 0,
                                        mean32: 0.0,
                                        hits64: 0,
                                        mean64: 0.0,
                                        total_penalty: 0.0,
                                        has_w32: false,
                                        w32: [0; 32],
                                        has_w64: false,
                                        w64: [0; 64],
                                    },
                                )
                            };
                            let bonus = (gls_w[u1.e1_idx]
                                + gls_w[u1.e2_idx]
                                + gls_w[u2.e1_idx]
                                + gls_w[u2.e2_idx])
                                .min(80.0);
                            let de = 100.0 * (nc16 as f64 - cur_c16 as f64)
                                + (njp.total_penalty - cur_jp.total_penalty)
                                - bonus;
                            if de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp() {
                                for &ei in &[u1.e1_idx, u1.e2_idx, u2.e1_idx, u2.e2_idx] {
                                    gls_sum -= gls_w[ei];
                                    gls_w[ei] = 0.0;
                                    hot_sum -= hot_w[ei];
                                    hot_w[ei] = 0.0;
                                }
                                if gls_sum < 0.0 {
                                    gls_sum = 0.0;
                                }
                                if hot_sum < 0.0 {
                                    hot_sum = 0.0;
                                }
                                if cur_c16 == 0 && nc16 == 0 {
                                    l3_neutral += 1;
                                } else if cur_c16 == 0 && nc16 > 0 {
                                    l3_tunnel += 1;
                                }
                                cur_c4 = 0;
                                cur_c8 = 0;
                                cur_c16 = nc16;
                                cur_has_c32 = nhas32;
                                cur_has_c64 = nhas64;
                                cur_jp = njp;
                            } else {
                                block.inner.undo_two_switch(&u2);
                                block.inner.undo_two_switch(&u1);
                                continue;
                            }
                        } else {
                            // 3-switch on C16 <= l3_max_c16 manifold
                            let Some(e3) = pick_partner(e1, &mut rng) else {
                                continue;
                            };
                            let mask = (rng.next_u32() & 7) as u8;
                            let Some(u3) = block.inner.three_switch(e1, e2, e3, mask) else {
                                continue;
                            };
                            moves_eval += 1;
                            let (nc4, nc8) = count_c4_c8_all(&block.inner);
                            if nc4 > 0 || nc8 > 0 || !block.is_connected() {
                                block.inner.undo_three_switch(&u3);
                                continue;
                            }
                            l2_evals += 1;
                            let nc16 = count_c16_all(&block.inner, &mut scratch);
                            if nc16 > cfg.l3_max_c16 {
                                block.inner.undo_three_switch(&u3);
                                continue;
                            }
                            let (nhas32, nhas64, njp) = if nc16 == 0 && need_c32_check {
                                l3_evals += 1;
                                eval_l3_joint(
                                    &block.inner,
                                    &mut scratch,
                                    need_c32_check,
                                    need_c64_check,
                                    cfg.l3_node_budget,
                                    &mut rng,
                                )
                            } else {
                                (
                                    false,
                                    false,
                                    JointLongPressure {
                                        hits32: 0,
                                        mean32: 0.0,
                                        hits64: 0,
                                        mean64: 0.0,
                                        total_penalty: 0.0,
                                        has_w32: false,
                                        w32: [0; 32],
                                        has_w64: false,
                                        w64: [0; 64],
                                    },
                                )
                            };
                            let bonus =
                                (gls_w[u3.e1_idx] + gls_w[u3.e2_idx] + gls_w[u3.e3_idx]).min(80.0);
                            let de = 100.0 * (nc16 as f64 - cur_c16 as f64)
                                + (njp.total_penalty - cur_jp.total_penalty)
                                - bonus;
                            if de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp() {
                                for &ei in &[u3.e1_idx, u3.e2_idx, u3.e3_idx] {
                                    gls_sum -= gls_w[ei];
                                    gls_w[ei] = 0.0;
                                }
                                if gls_sum < 0.0 {
                                    gls_sum = 0.0;
                                }
                                if cur_c16 == 0 && nc16 == 0 {
                                    l3_neutral += 1;
                                } else if cur_c16 == 0 && nc16 > 0 {
                                    l3_tunnel += 1;
                                }
                                cur_c4 = 0;
                                cur_c8 = 0;
                                cur_c16 = nc16;
                                cur_has_c32 = nhas32;
                                cur_has_c64 = nhas64;
                                cur_jp = njp;
                            } else {
                                block.inner.undo_three_switch(&u3);
                                continue;
                            }
                        }
                    } else {
                        // Standard hot-path 2-switch
                        let e1 = pick_e1(&mut rng);
                        let Some(e2) = pick_partner(e1, &mut rng) else {
                            continue;
                        };
                        let flip = (rng.next_u32() & 1) != 0;
                        if block.inner.is_trivial_triangle_swap_edges(e1, e2, flip) {
                            continue;
                        }
                        let Some((undo, d4, d8)) =
                            apply_and_delta_c4_c8_two_switch(&mut block.inner, e1, e2, flip)
                        else {
                            continue;
                        };
                        moves_eval += 1;

                        let nc4 = (cur_c4 as i64 + d4) as u64;
                        let nc8 = (cur_c8 as i64 + d8) as u64;

                        if in_l3_manifold && (nc4 > 0 || nc8 > 0) {
                            block.inner.undo_two_switch(&undo);
                            continue;
                        }

                        let new_in_l2 = nc4 == 0 && nc8 <= cfg.c8_threshold;
                        let mut nc16 = 0u64;
                        let mut nhas32 = false;
                        let mut nhas64 = false;
                        let mut njp = JointLongPressure {
                            hits32: 0,
                            mean32: 0.0,
                            hits64: 0,
                            mean64: 0.0,
                            total_penalty: 0.0,
                            has_w32: false,
                            w32: [0; 32],
                            has_w64: false,
                            w64: [0; 64],
                        };
                        let bonus = if gls_sum > 1e-6 {
                            (gls_w[undo.e1_idx] + gls_w[undo.e2_idx]).min(80.0)
                        } else {
                            0.0
                        };

                        let accept = if !in_l2 && new_in_l2 {
                            block.is_connected()
                        } else if in_l2 && new_in_l2 {
                            l2_evals += 1;
                            l2_since_hot += 1;
                            let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);
                            let add1 =
                                count_c16_through_edge(&block.inner, a, c, None, &mut scratch);
                            let add2 = count_c16_through_edge(
                                &block.inner,
                                b,
                                d,
                                Some((a, c)),
                                &mut scratch,
                            );
                            block.inner.undo_two_switch(&undo);
                            let rem1 =
                                count_c16_through_edge(&block.inner, a, b, None, &mut scratch);
                            let rem2 = count_c16_through_edge(
                                &block.inner,
                                c,
                                d,
                                Some((a, b)),
                                &mut scratch,
                            );
                            block.inner.apply_two_switch(&undo);

                            let d16 = (add1 as i64 + add2 as i64) - (rem1 as i64 + rem2 as i64);
                            nc16 = (cur_c16 as i64 + d16) as u64;

                            if in_l3_manifold && nc16 > cfg.l3_max_c16 {
                                false
                            } else {
                                if nc8 == 0 && nc16 == 0 && need_c32_check {
                                    l3_evals += 1;
                                    let (h32, h64, jp) = eval_l3_joint(
                                        &block.inner,
                                        &mut scratch,
                                        need_c32_check,
                                        need_c64_check,
                                        cfg.l3_node_budget,
                                        &mut rng,
                                    );
                                    nhas32 = h32;
                                    nhas64 = h64;
                                    njp = jp;
                                }
                                let de = 10_000.0 * (d4 as f64)
                                    + 1_000.0 * (d8 as f64)
                                    + 100.0 * (d16 as f64)
                                    + (njp.total_penalty - cur_jp.total_penalty)
                                    - bonus;
                                (de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp())
                                    && block.is_connected()
                            }
                        } else {
                            let de = 10_000.0 * (d4 as f64) + 1_000.0 * (d8 as f64) - bonus;
                            (de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp())
                                && block.is_connected()
                        };

                        if accept {
                            for &ei in &[undo.e1_idx, undo.e2_idx] {
                                gls_sum -= gls_w[ei];
                                gls_w[ei] = 0.0;
                                hot_sum -= hot_w[ei];
                                hot_w[ei] = 0.0;
                            }
                            if gls_sum < 0.0 {
                                gls_sum = 0.0;
                            }
                            if hot_sum < 0.0 {
                                hot_sum = 0.0;
                            }

                            let prev_c16_zero =
                                in_l2 && cur_c4 == 0 && cur_c8 == 0 && cur_c16 == 0;
                            cur_c4 = nc4;
                            cur_c8 = nc8;
                            if !in_l2 && new_in_l2 {
                                l2_evals += 1;
                                cur_c16 = count_c16_all(&block.inner, &mut scratch);
                                in_l2 = true;
                                hot_sum = 0.0;
                                if cur_c8 == 0 && cur_c16 == 0 && need_c32_check {
                                    l3_evals += 1;
                                    let (h32, h64, jp) = eval_l3_joint(
                                        &block.inner,
                                        &mut scratch,
                                        need_c32_check,
                                        need_c64_check,
                                        cfg.l3_node_budget,
                                        &mut rng,
                                    );
                                    cur_has_c32 = h32;
                                    cur_has_c64 = h64;
                                    cur_jp = jp;
                                } else {
                                    cur_has_c32 = false;
                                    cur_has_c64 = false;
                                    cur_jp.total_penalty = 0.0;
                                    cur_jp.mean32 = 0.0;
                                    cur_jp.mean64 = 0.0;
                                    cur_jp.has_w32 = false;
                                    cur_jp.has_w64 = false;
                                }
                            } else if new_in_l2 {
                                cur_c16 = nc16;
                                cur_has_c32 = nhas32;
                                cur_has_c64 = nhas64;
                                cur_jp = njp;
                                if prev_c16_zero && nc8 == 0 && nc16 == 0 {
                                    l3_neutral += 1;
                                } else if prev_c16_zero && nc16 > 0 {
                                    l3_tunnel += 1;
                                }
                            } else {
                                in_l2 = false;
                                cur_c16 = 0;
                                cur_has_c32 = false;
                                cur_has_c64 = false;
                                cur_jp.total_penalty = 0.0;
                                cur_jp.mean32 = 0.0;
                                cur_jp.mean64 = 0.0;
                                cur_jp.has_w32 = false;
                                cur_jp.has_w64 = false;
                                hot_sum = 0.0;
                            }
                        } else {
                            block.inner.undo_two_switch(&undo);
                            continue;
                        }
                    }

                    // Post-accept tracking
                    if in_l2 && cur_c4 == 0 && cur_c8 == 0 && cur_c16 == 0 {
                        free_hits += 1;
                        in_l3_manifold = true;
                        let mut updated_gls = false;
                        if cur_jp.has_w32 {
                            for i in 0..32 {
                                let ec =
                                    canonical_edge(cur_jp.w32[i], cur_jp.w32[(i + 1) % 32]);
                                if let Some(ei) = block.inner.edges.iter().position(|&e| e == ec) {
                                    if !preserve_cut || edge_side[ei] != 0 {
                                        gls_w[ei] += cfg.gls_weight_inc;
                                        gls_sum += cfg.gls_weight_inc;
                                    }
                                }
                            }
                            updated_gls = true;
                        }
                        if cur_jp.has_w64 {
                            // 0.5x per edge across 64 edges gives equal total GLS mass as 32 edges
                            let inc64 = 0.5 * cfg.gls_weight_inc;
                            for i in 0..64 {
                                let ec =
                                    canonical_edge(cur_jp.w64[i], cur_jp.w64[(i + 1) % 64]);
                                if let Some(ei) = block.inner.edges.iter().position(|&e| e == ec) {
                                    if !preserve_cut || edge_side[ei] != 0 {
                                        gls_w[ei] += inc64;
                                        gls_sum += inc64;
                                    }
                                }
                            }
                            updated_gls = true;
                        }
                        if updated_gls {
                            gls_hits += 1;
                            if gls_hits >= 16 {
                                gls_hits = 0;
                                gls_sum = 0.0;
                                for w in &mut gls_w {
                                    *w *= cfg.gls_evaporation;
                                    gls_sum += *w;
                                }
                            }
                        }

                        let cur_g = block.girth();
                        let rk =
                            bridge_rank_key(0, 0, Some(0), cur_has_c32, cur_has_c64, cur_g);
                        let any_long = cur_has_c32 || cur_has_c64;
                        if !any_long || rk < best_rank {
                            check_and_save_free(
                                &block,
                                cur_has_c32,
                                cur_has_c64,
                                &cur_jp,
                                &mut gls_w,
                                &mut gls_sum,
                                &mut best_block,
                                &mut best_c4,
                                &mut best_c8,
                                &mut best_c16,
                                &mut best_has_c32,
                                &mut best_has_c64,
                                &mut best_girth,
                                &mut best_ce,
                                &mut best_mean32,
                                &mut best_mean64,
                                &mut best_l3_pen,
                                &mut best_rank,
                            );
                        } else if best_c4 == 0
                            && best_c8 == 0
                            && best_c16 == Some(0)
                            && cur_jp.total_penalty < best_l3_pen
                        {
                            best_l3_pen = cur_jp.total_penalty;
                            best_mean32 = cur_jp.mean32;
                            best_mean64 = cur_jp.mean64;
                            best_block = block.clone();
                            best_girth = cur_g;
                            best_has_c32 = cur_has_c32;
                            best_has_c64 = cur_has_c64;
                        }
                    } else {
                        let c16_opt = if in_l2 { Some(cur_c16) } else { None };
                        if (cur_c4, cur_c8, c16_opt.unwrap_or(u64::MAX))
                            <= (best_rank.0, best_rank.1, best_rank.2)
                        {
                            let cur_g = block.girth();
                            let rk =
                                bridge_rank_key(cur_c4, cur_c8, c16_opt, false, false, cur_g);
                            if rk < best_rank {
                                best_rank = rk;
                                best_block = block.clone();
                                best_c4 = cur_c4;
                                best_c8 = cur_c8;
                                best_c16 = c16_opt;
                                best_has_c32 = false;
                                best_has_c64 = false;
                                best_girth = cur_g;
                                best_ce = false;
                            }
                        }
                    }
                }

                (
                    best_rank,
                    best_block,
                    block,
                    best_c4,
                    best_c8,
                    best_c16,
                    best_has_c32,
                    best_has_c64,
                    best_girth,
                    best_ce,
                    moves_eval,
                    l2_evals,
                    l3_evals,
                    free_hits,
                    l3_neutral,
                    l3_tunnel,
                    best_mean32,
                    best_mean64,
                    best_l3_pen,
                )
            })
            .collect::<Vec<_>>()
    };

    let outs = if cfg.threads > 0 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .build()
            .map_err(|e| format!("failed to build rayon pool: {e}"))?;
        pool.install(run_work)
    } else {
        run_work()
    };

    let elapsed_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
    let total_moves: u64 = outs.iter().map(|o| o.10).sum();
    let total_l2: u64 = outs.iter().map(|o| o.11).sum();
    let total_l3: u64 = outs.iter().map(|o| o.12).sum();
    let total_free: u64 = outs.iter().map(|o| o.13).sum();
    let total_neutral: u64 = outs.iter().map(|o| o.14).sum();
    let total_tunnel: u64 = outs.iter().map(|o| o.15).sum();
    let final_chain_block_edges: Vec<Vec<(u16, u16)>> =
        outs.iter().map(|o| o.2.inner.edges.clone()).collect();

    let best = outs
        .into_iter()
        .min_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.18.partial_cmp(&b.18).unwrap_or(std::cmp::Ordering::Equal))
        })
        .unwrap();
    let doubled = best.1.double_with_bridge()?;
    let min_forb = if best.3 > 0 {
        4
    } else if best.4 > 0 {
        8
    } else if best.5.unwrap_or(1) > 0 {
        16
    } else if best.6 {
        32
    } else if best.7 {
        64
    } else {
        0
    };
    let saved_files = shared.lock().unwrap().saved_files.clone();

    Ok(BridgeSearchResult {
        n_b: cfg.n_b,
        doubled_n: doubled.n,
        best_doubled_graph6: doubled.to_graph6(),
        block_edges: best.1.inner.edges.clone(),
        final_chain_block_edges,
        girth: best.8,
        c4: best.3,
        c8: best.4,
        c16: best.5,
        has_c32_witness: best.6,
        has_c64_witness: best.7,
        min_forbidden_cycle_len: min_forb,
        is_potential_counterexample: best.9,
        total_moves_evaluated: total_moves,
        total_l2_evals: total_l2,
        total_l3_evals: total_l3,
        c4_c8_c16_free_hits: total_free,
        l3_neutral_c16_zero_moves: total_neutral,
        l3_c16_one_tunnel_moves: total_tunnel,
        l3_best_mean_nodes: best.16,
        l3_best_mean64_nodes: best.17,
        l3_best_penalty: if best.18.is_finite() { best.18 } else { -1.0 },
        elapsed_secs,
        moves_per_sec: (total_moves as f64) / elapsed_secs,
        saved_files,
    })
}

// ============================================================================
// Strategy B: Base-space search for Y-Delta truncation allowing C5
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaseTruncationResult {
    pub is_bridge_block: bool,
    pub base_n: usize,
    pub truncated_cubic_n: usize,
    pub base_short_cycles: [u64; 6], // [C3, C4, C5, C6, C7, C8]
    pub base_bad_short: u64,         // C3 + C4 + C6 + C7 + C8 (0 => C4=C8=C16=0 after truncation!)
    pub base_c5: u64,
    pub base_c11_to_c16: Option<[u64; 6]>,
    pub base_c11_to_c16_sum: Option<u64>,
    pub truncated_graph6: Option<String>,
    pub truncated_c4: Option<u64>,
    pub truncated_c8: Option<u64>,
    pub truncated_c16: Option<u64>,
    pub truncated_min_forbidden: Option<usize>,
    pub is_potential_counterexample: bool,
    pub total_moves: u64,
    pub elapsed_secs: f64,
    pub saved_files: Vec<String>,
}

/// Strategy B optimizer: searches base cubic graphs (`is_bridge_block = false`, even `n0`)
/// OR base bridge blocks (`is_bridge_block = true`, odd `n0`) where `C5` is ALLOWED:
/// - Level 1: minimizes `C3 + C4 + C6 + C7 + C8 -> 0` (guarantees `C4 = C8 = C16 = 0` after Y-Delta).
/// - Level 2 (once Level 1 == 0): minimizes `sum(C11..C16)` to kill `C32` in the truncated graph!
pub fn search_base_for_truncation(
    base_n: usize,
    is_bridge_block: bool,
    threads: usize,
    restarts: usize,
    time_budget_secs: f64,
    candidate_dir: Option<&str>,
    seed: u64,
) -> Result<BaseTruncationResult, String> {
    if is_bridge_block {
        if !(7..=41).contains(&base_n) || base_n % 2 != 1 {
            return Err(format!("bridge base_n must be odd in [7, 41], got {base_n}"));
        }
    } else if !(10..=84).contains(&base_n) || base_n % 2 != 0 {
        return Err(format!("cubic base_n must be even in [10, 84], got {base_n}"));
    }

    let restarts = restarts.max(1);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let wall_start = Instant::now();
    let deadline = wall_start + Duration::from_secs_f64(time_budget_secs.max(0.1));

    // Weights for [C3, C4, C5, C6, C7, C8]: C5 has weight 0.0 (ALLOWED!)
    let w_short: [f64; 6] = [1000.0, 800.0, 0.0, 300.0, 200.0, 120.0];

    let run_work = || {
        (0..restarts)
            .into_par_iter()
            .map(|cid| {
                let mut rng = SmallRng::seed_from_u64(
                    seed.wrapping_add((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );
                let mut mitm = Mitm11To16Scratch::new();

                let (mut g, mut blk_opt) = if is_bridge_block {
                    let b = BridgeBlock::random_connected(base_n, &mut rng).unwrap();
                    let inner = b.inner.clone();
                    (inner, Some(b))
                } else {
                    (CubicGraph::random_connected(base_n, &mut rng).unwrap(), None)
                };

                let is_conn = |g_cur: &CubicGraph| -> bool {
                    if is_bridge_block {
                        let dummy = base_n as u16;
                        let mut vis = BitSet256::empty();
                        let mut q = [0u16; 256];
                        let (mut h, mut t) = (0usize, 0usize);
                        vis.set(0);
                        q[t] = 0;
                        t += 1;
                        while h < t {
                            let u = q[h];
                            h += 1;
                            for &v in &g_cur.adj[u as usize] {
                                if v != dummy && !vis.contains(v as usize) {
                                    vis.set(v as usize);
                                    q[t] = v;
                                    t += 1;
                                }
                            }
                        }
                        t == base_n
                    } else {
                        g_cur.is_connected()
                    }
                };

                let mut short = count_c3_to_c8_all(&g);
                let bad_short_fn = |c: &[u64; 6]| c[0] + c[1] + c[3] + c[4] + c[5];
                let short_e_fn = |c: &[u64; 6]| -> f64 {
                    let mut s = 0.0;
                    for k in 0..6 {
                        s += w_short[k] * (c[k] as f64);
                    }
                    s
                };

                let mut cur_bad = bad_short_fn(&short);
                let mut cur_mid: Option<[u64; 6]> = if cur_bad == 0 {
                    Some(count_c11_to_c16_all(&g, &mut mitm))
                } else {
                    None
                };
                let mut cur_mid_sum: u64 = cur_mid.map(|a| a.iter().sum()).unwrap_or(u64::MAX);

                let mut best_g = g.clone();
                let mut best_short = short;
                let mut best_bad = cur_bad;
                let mut best_mid = cur_mid;
                let mut best_mid_sum = cur_mid_sum;

                let m = g.num_edges();
                let mut moves = 0u64;
                let t_start = 150.0f64;
                let t_end = 1.0f64;
                let log_ratio = (t_end / t_start).ln();
                let mut temp = t_start;

                while !stop_flag.load(Ordering::Relaxed) {
                    if (moves & 1023) == 0 {
                        if Instant::now() >= deadline {
                            break;
                        }
                        let phase = ((moves % 250_000) as f64) / 250_000.0;
                        if cur_bad == 0 {
                            let hi = 40.0f64;
                            let lo = 1.0f64;
                            temp = hi * ((lo / hi).ln() * phase).exp();
                        } else {
                            temp = t_start * (log_ratio * phase).exp();
                        }
                    }

                    let e1 = fast_range(&mut rng, m);
                    let e2 = fast_range(&mut rng, m);
                    let flip = (rng.next_u32() & 1) != 0;

                    let Some((undo, delta)) = apply_and_delta_c3_to_c8_two_switch(&mut g, e1, e2, flip)
                    else {
                        continue;
                    };
                    moves += 1;

                    let mut nshort = [0u64; 6];
                    for k in 0..6 {
                        nshort[k] = (short[k] as i64 + delta[k]) as u64;
                    }
                    let nbad = bad_short_fn(&nshort);

                    let (accept, nmid, nmid_sum) = if cur_bad > 0 && nbad == 0 {
                        // Entering Level 2 (bad_short == 0)! Always accept if connected
                        if is_conn(&g) {
                            let mid = count_c11_to_c16_all(&g, &mut mitm);
                            let ms = mid.iter().sum();
                            (true, Some(mid), ms)
                        } else {
                            (false, None, u64::MAX)
                        }
                    } else if cur_bad == 0 && nbad == 0 {
                        // Stay strictly inside Level 2: minimize C11..C16!
                        let mid = count_c11_to_c16_all(&g, &mut mitm);
                        let ms: u64 = mid.iter().sum();
                        let de = 10.0 * (ms as f64 - cur_mid_sum as f64);
                        let ok = (de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp()) && is_conn(&g);
                        (ok, Some(mid), ms)
                    } else if cur_bad == 0 && nbad > 0 {
                        // Gently allow small L1=1 escape only at upper phase of sawtooth (never > 2)
                        if nbad <= 1 {
                            let de = short_e_fn(&nshort);
                            let ok = fast_f64(&mut rng) < (-de / (temp * 3.0)).exp() && is_conn(&g);
                            (ok, None, u64::MAX)
                        } else {
                            (false, None, u64::MAX)
                        }
                    } else {
                        // Pure Level 1 descent toward bad_short == 0
                        let de = short_e_fn(&nshort) - short_e_fn(&short);
                        let ok = (de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp()) && is_conn(&g);
                        (ok, None, u64::MAX)
                    };

                    if accept {
                        short = nshort;
                        cur_bad = nbad;
                        cur_mid = nmid;
                        cur_mid_sum = nmid_sum;

                        if (cur_bad, cur_mid_sum) < (best_bad, best_mid_sum) {
                            best_bad = cur_bad;
                            best_mid = cur_mid;
                            best_mid_sum = cur_mid_sum;
                            best_short = short;
                            best_g = g.clone();
                            if best_bad == 0 && best_mid_sum == 0 {
                                stop_flag.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    } else {
                        g.undo_two_switch(&undo);
                    }
                }

                if let Some(ref mut b) = blk_opt {
                    b.inner = best_g.clone();
                }
                (best_bad, best_mid_sum, best_short, best_mid, best_g, blk_opt, moves)
            })
            .collect::<Vec<_>>()
    };

    let outs = if threads > 0 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("failed to build rayon pool: {e}"))?;
        pool.install(run_work)
    } else {
        run_work()
    };

    let elapsed_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
    let total_moves: u64 = outs.iter().map(|o| o.6).sum();
    let best = outs.into_iter().min_by_key(|o| (o.0, o.1)).unwrap();

    let (best_bad, best_mid_sum, best_short, best_mid, best_g, best_blk_opt, _) = best;
    let trunc_n = if is_bridge_block {
        2 * (3 * base_n - 2)
    } else {
        3 * base_n
    };

    let mut truncated_graph6 = None;
    let mut truncated_c4 = None;
    let mut truncated_c8 = None;
    let mut truncated_c16 = None;
    let mut truncated_min_forbidden = None;
    let mut is_ce = false;
    let mut saved_files = Vec::new();

    if best_bad == 0 {
        let trunc_cubic = if let Some(blk) = best_blk_opt {
            blk.truncate_non_root()?.double_with_bridge()?
        } else {
            best_g.truncate_cubic()?
        };
        let rep = verify_graph(&trunc_cubic, 32, 80_000);
        truncated_graph6 = Some(trunc_cubic.to_graph6());
        truncated_c4 = Some(rep.c4);
        truncated_c8 = Some(rep.c8);
        truncated_c16 = Some(rep.c16);
        truncated_min_forbidden = Some(if rep.c4 > 0 {
            4
        } else if rep.c8 > 0 {
            8
        } else if rep.c16 > 0 {
            16
        } else {
            rep.witness_len.unwrap_or(0)
        });
        is_ce = rep.is_potential_counterexample;

        if rep.is_c4_c8_c16_free {
            if let Some(dir) = candidate_dir {
                let kind = if is_bridge_block { "base_bridge" } else { "base_cubic" };
                let stem = if is_ce {
                    format!("COUNTEREXAMPLE_{kind}_n0_{base_n}_n{trunc_n}")
                } else {
                    format!(
                        "{kind}_c5ok_n0_{base_n}_n{trunc_n}_mid{}_minC{}",
                        best_mid_sum,
                        rep.witness_len.unwrap_or(0)
                    )
                };
                if let Ok((jp, gp)) = save_candidate_to_dir(&trunc_cubic, &rep, Path::new(dir), &stem) {
                    saved_files.push(jp.to_string_lossy().into_owned());
                    saved_files.push(gp.to_string_lossy().into_owned());
                }
            }
        }
    }

    Ok(BaseTruncationResult {
        is_bridge_block,
        base_n,
        truncated_cubic_n: trunc_n,
        base_short_cycles: best_short,
        base_bad_short: best_bad,
        base_c5: best_short[2],
        base_c11_to_c16: best_mid,
        base_c11_to_c16_sum: if best_mid.is_some() {
            Some(best_mid_sum)
        } else {
            None
        },
        truncated_graph6,
        truncated_c4,
        truncated_c8,
        truncated_c16,
        truncated_min_forbidden,
        is_potential_counterexample: is_ce,
        total_moves,
        elapsed_secs,
        saved_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cycles::find_cycle_witness_of_length;
    use crate::verifier::count_cycles_exact_dfs;

    #[test]
    fn test_bridge_block_double_and_cycle_invariance() {
        let mut rng = SmallRng::seed_from_u64(4242);
        let mut scratch = Scratchpad::new();
        let mut mitm = Mitm11To16Scratch::new();

        for &n_b in &[7usize, 11, 15, 25] {
            let block = BridgeBlock::random_connected(n_b, &mut rng).unwrap();
            block.validate().unwrap();
            assert!(block.is_connected());

            let doubled = block.double_with_bridge().unwrap();
            doubled.validate().unwrap();
            assert_eq!(doubled.n, 2 * n_b);
            assert!(doubled.is_connected());
            assert_eq!(doubled.edge_connectivity(), 1); // bridge!

            // Cycle counts on doubled graph must be EXACTLY 2 * block counts
            let (bc4, bc8) = count_c4_c8_all(&block.inner);
            let (dc4, dc8) = count_c4_c8_all(&doubled);
            assert_eq!(dc4, 2 * bc4);
            assert_eq!(dc8, 2 * bc8);

            let bc16 = count_c16_all(&block.inner, &mut scratch);
            let dc16 = count_c16_all(&doubled, &mut scratch);
            assert_eq!(dc16, 2 * bc16);

            // Cross-check C3..C8 and C11..C16 on smaller n_b against independent DFS
            if n_b <= 15 {
                let short = count_c3_to_c8_all(&block.inner);
                for (i, &c) in short.iter().enumerate() {
                    let k = i + 3;
                    assert_eq!(
                        2 * c,
                        count_cycles_exact_dfs(&doubled, k),
                        "C{k} mismatch on BridgeBlock n_b={n_b}"
                    );
                }
                let mid = count_c11_to_c16_all(&block.inner, &mut mitm);
                for (i, &c) in mid.iter().enumerate() {
                    let k = i + 11;
                    assert_eq!(
                        2 * c,
                        count_cycles_exact_dfs(&doubled, k),
                        "C{k} mismatch on BridgeBlock n_b={n_b}"
                    );
                }
            }

            // No cycle of length > n_b can exist in doubled graph!
            assert_eq!(
                count_cycles_exact_dfs(&doubled, n_b + 1),
                0,
                "Found impossible cycle of length {} > n_b={n_b} across bridge!",
                n_b + 1
            );
            if n_b == 25 {
                assert!(
                    !find_cycle_witness_of_length(&doubled, 32, &mut scratch, 20_000, 99),
                    "C32 must be impossible on doubled n_b=25 (n=50)"
                );
            }
        }
    }

    #[test]
    fn test_c5_allowed_base_truncation_guarantees_c4_c8_c16_zero() {
        // Above the ~40-vertex pentagon Moore bound, C3=C4=C6=C7=C8=0 with C5>0 is achievable below the (3,9)-cage (58)!
        let res = search_base_for_truncation(54, false, 2, 4, 6.0, None, 123).unwrap();
        assert_eq!(res.base_bad_short, 0, "expected C3=C4=C6=C7=C8=0 at n0=54");
        assert!(res.base_c5 > 0, "expected C5 > 0 below the (3,9)-cage size 58!");
        assert_eq!(res.truncated_c4, Some(0));
        assert_eq!(res.truncated_c8, Some(0));
        assert_eq!(res.truncated_c16, Some(0));

        // Also test BridgeBlock base truncation invariant when bad_short == 0
        let res_b = search_base_for_truncation(39, true, 2, 2, 2.0, None, 456).unwrap();
        if res_b.base_bad_short == 0 {
            assert_eq!(res_b.truncated_c4, Some(0));
            assert_eq!(res_b.truncated_c8, Some(0));
            assert_eq!(res_b.truncated_c16, Some(0));
        }
    }

    #[test]
    fn test_bridge_block_with_internal_2cut() {
        let mut rng = SmallRng::seed_from_u64(555);
        let blk = BridgeBlock::with_internal_2cut(31, 32, &mut rng).unwrap();
        blk.validate().unwrap();
        assert_eq!(blk.n_b, 63);
        assert!(blk.is_connected());

        // Exactly 2 crossing edges between 0..31 and 31..63
        let crossing = blk
            .inner
            .edges
            .iter()
            .filter(|&&(u, v)| (u < 31 && v >= 31) || (v < 31 && u >= 31))
            .count();
        assert_eq!(crossing, 2);

        let doubled = blk.double_with_bridge().unwrap();
        doubled.validate().unwrap();
        assert_eq!(doubled.n, 126);
        assert_eq!(doubled.edge_connectivity(), 1);

        let extracted = BridgeBlock::extract_from_doubled(&doubled).unwrap();
        extracted.validate().unwrap();
        assert_eq!(extracted.n_b, 63);
        assert_eq!(extracted.inner.edges.len(), blk.inner.edges.len());

        let cuts = blk.analyze_internal_cuts();
        assert!(
            cuts.nontrivial_2cuts >= 1,
            "expected at least 1 nontrivial 2-edge-cut, got {cuts:?}"
        );
        assert_eq!(
            cuts.max_bottleneck_small_side, 31,
            "expected max bottleneck small side 31 for 31|32 split, got {cuts:?}"
        );
    }
}
