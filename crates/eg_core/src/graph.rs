//! Simple cubic graph representation, configuration-model generator, O(1) 2-switch/3-switch moves,
//! graph6 codec, and standard reference graphs.

use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::bitset::BitSet256;

/// Canonicalize an undirected edge as `(min, max)`.
#[inline(always)]
pub const fn canonical_edge(u: u16, v: u16) -> (u16, u16) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Pre-validated plan for a 2-switch replacing `(a, b)` and `(c, d)` with `(a, c)` and `(b, d)`.
#[derive(Copy, Clone, Debug)]
pub struct TwoSwitchUndo {
    pub e1_idx: usize,
    pub e2_idx: usize,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub d: u16,
    pub old_e1: (u16, u16),
    pub old_e2: (u16, u16),
    pub slot_ab: u8,
    pub slot_ba: u8,
    pub slot_cd: u8,
    pub slot_dc: u8,
}

/// Undo record for a 3-switch replacing `(a, b), (c, d), (e, f)` with `(a, d), (c, f), (e, b)`.
#[derive(Copy, Clone, Debug)]
pub struct ThreeSwitchUndo {
    pub e1_idx: usize,
    pub e2_idx: usize,
    pub e3_idx: usize,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub d: u16,
    pub e: u16,
    pub f: u16,
    pub old_e1: (u16, u16),
    pub old_e2: (u16, u16),
    pub old_e3: (u16, u16),
    pub slot_ab: u8,
    pub slot_ba: u8,
    pub slot_cd: u8,
    pub slot_dc: u8,
    pub slot_ef: u8,
    pub slot_fe: u8,
}

/// Simple 3-regular (cubic) graph on `n` vertices (`4 <= n <= 256`, `n` even).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CubicGraph {
    pub n: usize,
    pub adj: Vec<[u16; 3]>,
    pub edges: Vec<(u16, u16)>,
}

impl CubicGraph {
    /// Constructs a `CubicGraph` from an edge list and validates simplicity and 3-regularity.
    pub fn from_edges(n: usize, raw_edges: &[(u16, u16)]) -> Result<Self, String> {
        if !(4..=256).contains(&n) || n % 2 != 0 {
            return Err(format!("n must be even and in [4, 256], got {n}"));
        }
        let expected_m = 3 * n / 2;
        if raw_edges.len() != expected_m {
            return Err(format!(
                "expected {expected_m} edges for n={n}, got {}",
                raw_edges.len()
            ));
        }

        let mut adj = vec![[u16::MAX; 3]; n];
        let mut deg = vec![0usize; n];
        let mut edges = Vec::with_capacity(expected_m);

        for &(u, v) in raw_edges {
            if u as usize >= n || v as usize >= n {
                return Err(format!("edge ({u}, {v}) out of range for n={n}"));
            }
            if u == v {
                return Err(format!("self-loop at vertex {u}"));
            }
            // Check duplicate edge
            for k in 0..deg[u as usize] {
                if adj[u as usize][k] == v {
                    return Err(format!("duplicate edge ({u}, {v})"));
                }
            }
            if deg[u as usize] >= 3 || deg[v as usize] >= 3 {
                return Err(format!("vertex degree exceeds 3 on edge ({u}, {v})"));
            }
            adj[u as usize][deg[u as usize]] = v;
            deg[u as usize] += 1;
            adj[v as usize][deg[v as usize]] = u;
            deg[v as usize] += 1;
            edges.push(canonical_edge(u, v));
        }

        for (i, &d) in deg.iter().enumerate() {
            if d != 3 {
                return Err(format!("vertex {i} has degree {d}, expected 3"));
            }
        }

        Ok(Self { n, adj, edges })
    }

    /// Generates a uniformly random simple connected cubic graph via the configuration model.
    pub fn random_connected<R: Rng + ?Sized>(n: usize, rng: &mut R) -> Result<Self, String> {
        if !(4..=256).contains(&n) || n % 2 != 0 {
            return Err(format!("n must be even and in [4, 256], got {n}"));
        }

        let num_stubs = 3 * n;
        let num_edges = num_stubs / 2;
        let mut stubs = Vec::with_capacity(num_stubs);
        for v in 0..n as u16 {
            stubs.push(v);
            stubs.push(v);
            stubs.push(v);
        }

        let mut adj = vec![[0u16; 3]; n];
        let mut deg = vec![0usize; n];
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

            let g = Self {
                n,
                adj: adj.clone(),
                edges: edges.clone(),
            };
            if g.is_connected() {
                return Ok(g);
            }
        }
    }

    /// Number of edges (`3 * n / 2`).
    #[inline(always)]
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// O(1) adjacency test.
    #[inline(always)]
    pub fn has_edge(&self, u: u16, v: u16) -> bool {
        let a = unsafe { *self.adj.get_unchecked(u as usize) };
        a[0] == v || a[1] == v || a[2] == v
    }

    /// Finds the slot index (`0..3`) of neighbor `v` in `adj[u]`.
    #[inline(always)]
    fn find_slot(&self, u: u16, v: u16) -> u8 {
        let a = unsafe { *self.adj.get_unchecked(u as usize) };
        if a[0] == v {
            0
        } else if a[1] == v {
            1
        } else {
            debug_assert_eq!(a[2], v);
            2
        }
    }

    /// Checks whether a 2-switch on edges `(e1_idx, e2_idx)` with orientation `flip` is valid
    /// (preserves simplicity), and if so returns its `TwoSwitchUndo` plan without mutating `self`.
    #[inline(always)]
    pub fn prepare_two_switch(
        &self,
        e1_idx: usize,
        e2_idx: usize,
        flip: bool,
    ) -> Option<TwoSwitchUndo> {
        if e1_idx == e2_idx {
            return None;
        }
        let old_e1 = unsafe { *self.edges.get_unchecked(e1_idx) };
        let old_e2 = unsafe { *self.edges.get_unchecked(e2_idx) };
        let (a, b) = old_e1;
        let (c, d) = if flip {
            (old_e2.1, old_e2.0)
        } else {
            old_e2
        };

        // 4 vertices must be distinct
        if a == c || a == d || b == c || b == d {
            return None;
        }
        // New edges (a, c) and (b, d) must not already exist
        if self.has_edge(a, c) || self.has_edge(b, d) {
            return None;
        }

        let slot_ab = self.find_slot(a, b);
        let slot_ba = self.find_slot(b, a);
        let slot_cd = self.find_slot(c, d);
        let slot_dc = self.find_slot(d, c);

        Some(TwoSwitchUndo {
            e1_idx,
            e2_idx,
            a,
            b,
            c,
            d,
            old_e1,
            old_e2,
            slot_ab,
            slot_ba,
            slot_cd,
            slot_dc,
        })
    }

    /// Strict O(1) check whether a 2-switch replacing `(a, b), (c, d)` with `(a, c), (b, d)`
    /// is a trivial triangle automorphism (swapping two vertices of a common triangle
    /// `{a, d, w}` or `{b, c, w}` and merely exchanging their external neighbors).
    /// Returns the same result both before and after applying the 2-switch.
    #[inline(always)]
    pub fn is_trivial_triangle_swap(&self, a: u16, b: u16, c: u16, d: u16) -> bool {
        #[inline(always)]
        fn share_triangle(adj: &[[u16; 3]], u: u16, v: u16) -> bool {
            let au = unsafe { *adj.get_unchecked(u as usize) };
            if au[0] != v && au[1] != v && au[2] != v {
                return false;
            }
            let av = unsafe { *adj.get_unchecked(v as usize) };
            (au[0] == av[0] || au[0] == av[1] || au[0] == av[2])
                || (au[1] == av[0] || au[1] == av[1] || au[1] == av[2])
                || (au[2] == av[0] || au[2] == av[1] || au[2] == av[2])
        }
        share_triangle(&self.adj, a, d) || share_triangle(&self.adj, b, c)
    }

    /// Convenience O(1) wrapper checking `is_trivial_triangle_swap` directly from edge indices + flip.
    #[inline(always)]
    pub fn is_trivial_triangle_swap_edges(&self, e1_idx: usize, e2_idx: usize, flip: bool) -> bool {
        if e1_idx == e2_idx {
            return false;
        }
        let (a, b) = unsafe { *self.edges.get_unchecked(e1_idx) };
        let (x, y) = unsafe { *self.edges.get_unchecked(e2_idx) };
        let (c, d) = if flip { (y, x) } else { (x, y) };
        self.is_trivial_triangle_swap(a, b, c, d)
    }

    /// Applies a previously validated `TwoSwitchUndo` in O(1).
    #[inline(always)]
    pub fn apply_two_switch(&mut self, undo: &TwoSwitchUndo) {
        unsafe {
            self.adj.get_unchecked_mut(undo.a as usize)[undo.slot_ab as usize] = undo.c;
            self.adj.get_unchecked_mut(undo.b as usize)[undo.slot_ba as usize] = undo.d;
            self.adj.get_unchecked_mut(undo.c as usize)[undo.slot_cd as usize] = undo.a;
            self.adj.get_unchecked_mut(undo.d as usize)[undo.slot_dc as usize] = undo.b;
            *self.edges.get_unchecked_mut(undo.e1_idx) = canonical_edge(undo.a, undo.c);
            *self.edges.get_unchecked_mut(undo.e2_idx) = canonical_edge(undo.b, undo.d);
        }
    }

    /// Validates and performs a 2-switch replacing `(a, b), (c, d)` with `(a, c), (b, d)`.
    /// Returns `Some(undo)` if valid and applied, `None` otherwise (graph unchanged).
    #[inline(always)]
    pub fn two_switch(
        &mut self,
        e1_idx: usize,
        e2_idx: usize,
        flip: bool,
    ) -> Option<TwoSwitchUndo> {
        let undo = self.prepare_two_switch(e1_idx, e2_idx, flip)?;
        self.apply_two_switch(&undo);
        Some(undo)
    }

    /// Reverts a 2-switch in strict O(1).
    #[inline(always)]
    pub fn undo_two_switch(&mut self, undo: &TwoSwitchUndo) {
        unsafe {
            self.adj.get_unchecked_mut(undo.a as usize)[undo.slot_ab as usize] = undo.b;
            self.adj.get_unchecked_mut(undo.b as usize)[undo.slot_ba as usize] = undo.a;
            self.adj.get_unchecked_mut(undo.c as usize)[undo.slot_cd as usize] = undo.d;
            self.adj.get_unchecked_mut(undo.d as usize)[undo.slot_dc as usize] = undo.c;
            *self.edges.get_unchecked_mut(undo.e1_idx) = undo.old_e1;
            *self.edges.get_unchecked_mut(undo.e2_idx) = undo.old_e2;
        }
    }

    /// Performs a 3-switch replacing oriented edges `(a, b), (c, d), (e, f)` with
    /// `(a, d), (c, f), (e, b)`. `orientation_mask` bits 0..2 flip edges 1..3 respectively.
    /// Returns `Some(undo)` if simple and applied, `None` otherwise.
    pub fn three_switch(
        &mut self,
        e1_idx: usize,
        e2_idx: usize,
        e3_idx: usize,
        orientation_mask: u8,
    ) -> Option<ThreeSwitchUndo> {
        if e1_idx == e2_idx || e1_idx == e3_idx || e2_idx == e3_idx {
            return None;
        }
        let old_e1 = self.edges[e1_idx];
        let old_e2 = self.edges[e2_idx];
        let old_e3 = self.edges[e3_idx];

        let (a, b) = if (orientation_mask & 1) != 0 {
            (old_e1.1, old_e1.0)
        } else {
            old_e1
        };
        let (c, d) = if (orientation_mask & 2) != 0 {
            (old_e2.1, old_e2.0)
        } else {
            old_e2
        };
        let (e, f) = if (orientation_mask & 4) != 0 {
            (old_e3.1, old_e3.0)
        } else {
            old_e3
        };

        // Check all 6 vertices are pairwise distinct
        let verts = [a, b, c, d, e, f];
        for i in 0..6 {
            for j in (i + 1)..6 {
                if verts[i] == verts[j] {
                    return None;
                }
            }
        }

        // Check none of the 3 new edges already exist
        if self.has_edge(a, d) || self.has_edge(c, f) || self.has_edge(e, b) {
            return None;
        }

        let slot_ab = self.find_slot(a, b);
        let slot_ba = self.find_slot(b, a);
        let slot_cd = self.find_slot(c, d);
        let slot_dc = self.find_slot(d, c);
        let slot_ef = self.find_slot(e, f);
        let slot_fe = self.find_slot(f, e);

        self.adj[a as usize][slot_ab as usize] = d;
        self.adj[d as usize][slot_dc as usize] = a;
        self.adj[c as usize][slot_cd as usize] = f;
        self.adj[f as usize][slot_fe as usize] = c;
        self.adj[e as usize][slot_ef as usize] = b;
        self.adj[b as usize][slot_ba as usize] = e;

        self.edges[e1_idx] = canonical_edge(a, d);
        self.edges[e2_idx] = canonical_edge(c, f);
        self.edges[e3_idx] = canonical_edge(e, b);

        Some(ThreeSwitchUndo {
            e1_idx,
            e2_idx,
            e3_idx,
            a,
            b,
            c,
            d,
            e,
            f,
            old_e1,
            old_e2,
            old_e3,
            slot_ab,
            slot_ba,
            slot_cd,
            slot_dc,
            slot_ef,
            slot_fe,
        })
    }

    /// Reverts a 3-switch in O(1).
    #[inline(always)]
    pub fn undo_three_switch(&mut self, undo: &ThreeSwitchUndo) {
        self.adj[undo.a as usize][undo.slot_ab as usize] = undo.b;
        self.adj[undo.b as usize][undo.slot_ba as usize] = undo.a;
        self.adj[undo.c as usize][undo.slot_cd as usize] = undo.d;
        self.adj[undo.d as usize][undo.slot_dc as usize] = undo.c;
        self.adj[undo.e as usize][undo.slot_ef as usize] = undo.f;
        self.adj[undo.f as usize][undo.slot_fe as usize] = undo.e;
        self.edges[undo.e1_idx] = undo.old_e1;
        self.edges[undo.e2_idx] = undo.old_e2;
        self.edges[undo.e3_idx] = undo.old_e3;
    }

    /// Zero-allocation BFS connectivity check.
    pub fn is_connected(&self) -> bool {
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
            for &v in &self.adj[u as usize] {
                if !visited.contains(v as usize) {
                    visited.set(v as usize);
                    queue[tail] = v;
                    tail += 1;
                }
            }
        }
        tail == self.n
    }

    /// Zero-allocation computation of the smallest connected component size.
    /// Returns `self.n` iff the graph is connected.
    pub fn min_component_size(&self) -> usize {
        let mut visited = BitSet256::empty();
        let mut queue = [0u16; 256];
        let mut min_comp = self.n;
        let mut total_seen = 0usize;

        for start in 0..self.n as u16 {
            if visited.contains(start as usize) {
                continue;
            }
            let mut head = 0usize;
            let mut tail = 0usize;
            visited.set(start as usize);
            queue[tail] = start;
            tail += 1;

            while head < tail {
                let u = queue[head];
                head += 1;
                for &v in &self.adj[u as usize] {
                    if !visited.contains(v as usize) {
                        visited.set(v as usize);
                        queue[tail] = v;
                        tail += 1;
                    }
                }
            }
            if tail < min_comp {
                min_comp = tail;
            }
            total_seen += tail;
            if total_seen == self.n {
                break;
            }
        }
        min_comp
    }

    /// Returns `true` if the graph has a bridge when ignoring optional removed edge `skip`.
    fn has_bridge_excluding(&self, skip: Option<(u16, u16)>) -> bool {
        let n = self.n;
        let mut tin = [0u16; 256];
        let mut low = [0u16; 256];
        let mut timer = 1u16;

        fn dfs(
            g: &CubicGraph,
            u: u16,
            parent: u16,
            skip: Option<(u16, u16)>,
            tin: &mut [u16; 256],
            low: &mut [u16; 256],
            timer: &mut u16,
        ) -> bool {
            tin[u as usize] = *timer;
            low[u as usize] = *timer;
            *timer += 1;
            for &v in &g.adj[u as usize] {
                if let Some((su, sv)) = skip {
                    if (u == su && v == sv) || (u == sv && v == su) {
                        continue;
                    }
                }
                if v == parent {
                    continue;
                }
                if tin[v as usize] != 0 {
                    if tin[v as usize] < low[u as usize] {
                        low[u as usize] = tin[v as usize];
                    }
                } else {
                    if dfs(g, v, u, skip, tin, low, timer) {
                        return true;
                    }
                    if low[v as usize] < low[u as usize] {
                        low[u as usize] = low[v as usize];
                    }
                    if low[v as usize] > tin[u as usize] {
                        return true;
                    }
                }
            }
            false
        }

        if dfs(self, 0, u16::MAX, skip, &mut tin, &mut low, &mut timer) {
            return true;
        }
        // If skipping an edge disconnected the graph, that edge was a bridge
        (timer as usize - 1) < n
    }

    /// Exact edge connectivity lambda(G) in {0, 1, 2, 3} for a cubic graph.
    pub fn edge_connectivity(&self) -> usize {
        if !self.is_connected() {
            return 0;
        }
        if self.has_bridge_excluding(None) {
            return 1;
        }
        for &(u, v) in &self.edges {
            if self.has_bridge_excluding(Some((u, v))) {
                return 2;
            }
        }
        3
    }

    /// Exact Tarjan analysis of bridges and minimal 2-edge-cuts on this cubic graph.
    pub fn analyze_internal_cuts(&self) -> InternalCutStats {
        analyze_cuts_on_adj(&self.adj, self.n, &self.edges)
    }

    /// Generates connected `(n - 2)`-vertex simple cubic graphs via Delta-to-Y triangle
    /// contractions and non-triangle edge-pair deletions.
    pub fn shrink_by_2_candidates(&self) -> Vec<CubicGraph> {
        let mut out = Vec::new();
        if self.n < 6 {
            return out;
        }
        let n = self.n;
        let new_n = n - 2;

        // 1. Delta -> Y triangle contractions (preferred: preserves surrounding cycle geometry)
        for u in 0..n as u16 {
            let au = self.adj[u as usize];
            for i in 0..3 {
                let v = au[i];
                if v <= u {
                    continue;
                }
                for j in (i + 1)..3 {
                    let w = au[j];
                    if w <= v || !self.has_edge(v, w) {
                        continue;
                    }
                    // External neighbor of each corner of triangle (u, v, w)
                    let xu = au[3 - i - j];
                    let xv = self.adj[v as usize]
                        .iter()
                        .copied()
                        .find(|&x| x != u && x != w)
                        .unwrap();
                    let xw = self.adj[w as usize]
                        .iter()
                        .copied()
                        .find(|&x| x != u && x != v)
                        .unwrap();
                    if xu == xv || xu == xw || xv == xw {
                        continue;
                    }
                    // Remap vertices except {u, v, w} -> 0..new_n-1, contracted vertex -> new_n-1
                    let mut map = [u16::MAX; 256];
                    let mut next_id = 0u16;
                    for k in 0..n as u16 {
                        if k != u && k != v && k != w {
                            map[k as usize] = next_id;
                            next_id += 1;
                        }
                    }
                    let center = next_id;
                    let mut edges = Vec::with_capacity(3 * new_n / 2);
                    for &(a, b) in &self.edges {
                        let ma = map[a as usize];
                        let mb = map[b as usize];
                        if ma != u16::MAX && mb != u16::MAX {
                            edges.push((ma, mb));
                        }
                    }
                    edges.push((center, map[xu as usize]));
                    edges.push((center, map[xv as usize]));
                    edges.push((center, map[xw as usize]));
                    if let Ok(g2) = CubicGraph::from_edges(new_n, &edges) {
                        if g2.is_connected() {
                            out.push(g2);
                        }
                    }
                }
            }
        }

        // 2. Edge-pair deletion (delete edge (u, v) not in any triangle and reconnect 4 neighbors)
        for &(u, v) in &self.edges {
            let mut nu = [0u16; 2];
            let mut k = 0;
            for &x in &self.adj[u as usize] {
                if x != v {
                    nu[k] = x;
                    k += 1;
                }
            }
            let mut nv = [0u16; 2];
            let mut k2 = 0;
            for &x in &self.adj[v as usize] {
                if x != u {
                    nv[k2] = x;
                    k2 += 1;
                }
            }
            let (a, b, c, d) = (nu[0], nu[1], nv[0], nv[1]);
            if a == c || a == d || b == c || b == d {
                continue; // edge belongs to a triangle
            }
            let mut map = [u16::MAX; 256];
            let mut next_id = 0u16;
            for idx in 0..n as u16 {
                if idx != u && idx != v {
                    map[idx as usize] = next_id;
                    next_id += 1;
                }
            }
            let pairings = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))];
            for &((p1, q1), (p2, q2)) in &pairings {
                if self.has_edge(p1, q1) || self.has_edge(p2, q2) {
                    continue;
                }
                let mut edges = Vec::with_capacity(3 * new_n / 2);
                for &(x, y) in &self.edges {
                    let mx = map[x as usize];
                    let my = map[y as usize];
                    if mx != u16::MAX && my != u16::MAX {
                        edges.push((mx, my));
                    }
                }
                edges.push((map[p1 as usize], map[q1 as usize]));
                edges.push((map[p2 as usize], map[q2 as usize]));
                if let Ok(g2) = CubicGraph::from_edges(new_n, &edges) {
                    if g2.is_connected() {
                        out.push(g2);
                    }
                }
            }
        }
        out
    }

    /// Iteratively reduces a cubic graph down to `target_n` (even, `< self.n`) in `-2` steps,
    /// sampling up to `trials` valid Delta->Y / edge-deletion candidates per step and picking
    /// the connected reduction minimizing `(C4, C8, C16)`.
    pub fn shrink_cubic(
        &self,
        target_n: usize,
        trials: usize,
        seed: u64,
    ) -> Result<CubicGraph, String> {
        use crate::cycles::{count_c16_all, count_c4_c8_all, Scratchpad};
        use rand::rngs::SmallRng;
        use rand::SeedableRng;

        if target_n < 4 || target_n % 2 != 0 || target_n >= self.n {
            return Err(format!(
                "target_n must be even in [4, {}), got {target_n}",
                self.n
            ));
        }
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut scratch = Scratchpad::new();
        let mut cur = self.clone();

        while cur.n > target_n {
            let mut cands = cur.shrink_by_2_candidates();
            if cands.is_empty() {
                return Err(format!("no valid -2 shrink move found at n={}", cur.n));
            }
            if trials > 0 && cands.len() > trials {
                cands.shuffle(&mut rng);
                cands.truncate(trials);
            }
            let mut best_idx = 0usize;
            let mut best_key = (u64::MAX, u64::MAX, u64::MAX);
            for (i, g) in cands.iter().enumerate() {
                let (c4, c8) = count_c4_c8_all(g);
                let c16 = if c4 == 0 && c8 <= 4 {
                    count_c16_all(g, &mut scratch)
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

    /// Y-Delta vertex truncation (blowup): replaces every vertex `v` by a triangle
    /// `(3v, 3v+1, 3v+2)` and connects the 3 triangle corners along the original incident edges.
    ///
    /// Yields a simple cubic graph of order `3 * n` (`n <= 84` so `3 * n <= 252 <= 256`).
    /// Every original cycle of length `L` expands into cycles of lengths `[2L, 3L]`, so any
    /// base graph with `girth >= 9` guarantees `C4 = C8 = C16 = 0` in the truncated graph.
    pub fn truncate_cubic(&self) -> Result<Self, String> {
        let new_n = self.n * 3;
        if new_n > 256 {
            return Err(format!(
                "truncated order 3 * {} = {} exceeds BitSet256 limit 256",
                self.n, new_n
            ));
        }
        let mut new_edges = Vec::with_capacity(3 * new_n / 2);
        // Internal triangles
        for v in 0..self.n as u16 {
            let b = 3 * v;
            new_edges.push((b, b + 1));
            new_edges.push((b + 1, b + 2));
            new_edges.push((b + 2, b));
        }
        // External edges mapped to distinct triangle corners
        for &(u, v) in &self.edges {
            let su = self.find_slot(u, v) as u16;
            let sv = self.find_slot(v, u) as u16;
            new_edges.push((3 * u + su, 3 * v + sv));
        }
        Self::from_edges(new_n, &new_edges)
    }

    /// Zero-allocation exact girth computation via BFS from every vertex.
    pub fn girth(&self) -> usize {
        let mut best = usize::MAX;
        let mut dist = [u16::MAX; 256];
        let mut parent = [u16::MAX; 256];
        let mut queue = [0u16; 256];

        for start in 0..self.n as u16 {
            dist[..self.n].fill(u16::MAX);
            parent[..self.n].fill(u16::MAX);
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
                for &v in &self.adj[u as usize] {
                    if dist[v as usize] == u16::MAX {
                        dist[v as usize] = (du + 1) as u16;
                        parent[v as usize] = u;
                        queue[tail] = v;
                        tail += 1;
                    } else if parent[u as usize] != v {
                        let cycle_len = du + dist[v as usize] as usize + 1;
                        if cycle_len < best {
                            best = cycle_len;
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

    /// Validates all structural invariants of the cubic graph (used in tests/verification).
    pub fn validate(&self) -> Result<(), String> {
        if !(4..=256).contains(&self.n) || self.n % 2 != 0 {
            return Err(format!("invalid n={}", self.n));
        }
        if self.adj.len() != self.n {
            return Err("adj.len() != n".to_string());
        }
        if self.edges.len() != 3 * self.n / 2 {
            return Err("edges.len() != 3n/2".to_string());
        }
        for u in 0..self.n as u16 {
            let a = self.adj[u as usize];
            if a[0] == a[1] || a[0] == a[2] || a[1] == a[2] {
                return Err(format!("duplicate neighbor at vertex {u}: {a:?}"));
            }
            for &v in &a {
                if v as usize >= self.n || v == u {
                    return Err(format!("invalid neighbor {v} of {u}"));
                }
                if !self.has_edge(v, u) {
                    return Err(format!("asymmetric adjacency ({u}, {v})"));
                }
            }
        }
        // Check edges list matches adj exactly
        let mut seen = vec![[false; 256]; self.n];
        for &(u, v) in &self.edges {
            if u >= v || v as usize >= self.n {
                return Err(format!("non-canonical or out-of-range edge ({u}, {v})"));
            }
            if !self.has_edge(u, v) || !self.has_edge(v, u) {
                return Err(format!("edge ({u}, {v}) missing from adj"));
            }
            if seen[u as usize][v as usize] {
                return Err(format!("duplicate edge ({u}, {v}) in edges list"));
            }
            seen[u as usize][v as usize] = true;
        }
        Ok(())
    }

    /// Encodes the graph in standard Brendan McKay `graph6` ASCII format.
    pub fn to_graph6(&self) -> String {
        let mut out = String::new();
        if self.n <= 62 {
            out.push((self.n as u8 + 63) as char);
        } else {
            out.push(126 as char);
            out.push((((self.n >> 12) & 63) as u8 + 63) as char);
            out.push((((self.n >> 6) & 63) as u8 + 63) as char);
            out.push(((self.n & 63) as u8 + 63) as char);
        }

        let mut acc: u8 = 0;
        let mut bits: u8 = 0;
        for j in 1..self.n as u16 {
            for i in 0..j {
                acc = (acc << 1) | u8::from(self.has_edge(i, j));
                bits += 1;
                if bits == 6 {
                    out.push((acc + 63) as char);
                    acc = 0;
                    bits = 0;
                }
            }
        }
        if bits > 0 {
            acc <<= 6 - bits;
            out.push((acc + 63) as char);
        }
        out
    }

    /// Decodes a `CubicGraph` from standard `graph6` ASCII format.
    pub fn from_graph6(s: &str) -> Result<Self, String> {
        let s = s.trim();
        let s = s.strip_prefix(">>graph6<<").unwrap_or(s);
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Err("empty graph6 string".to_string());
        }
        let (n, mut idx) = if bytes[0] == 126 {
            if bytes.len() < 4 {
                return Err("truncated graph6 header".to_string());
            }
            let n = (((bytes[1] - 63) as usize) << 12)
                | (((bytes[2] - 63) as usize) << 6)
                | ((bytes[3] - 63) as usize);
            (n, 4usize)
        } else {
            ((bytes[0] - 63) as usize, 1usize)
        };

        let mut edges = Vec::new();
        let mut bit_pos: u8 = 0;
        let mut cur_val: u8 = 0;

        for j in 1..n as u16 {
            for i in 0..j {
                if bit_pos == 0 {
                    if idx >= bytes.len() {
                        return Err("truncated graph6 payload".to_string());
                    }
                    cur_val = bytes[idx].checked_sub(63).ok_or("invalid graph6 byte")?;
                    idx += 1;
                    bit_pos = 6;
                }
                bit_pos -= 1;
                if ((cur_val >> bit_pos) & 1) != 0 {
                    edges.push((i, j));
                }
            }
        }

        Self::from_edges(n, &edges)
    }

    // ---- Standard reference cubic graphs ----

    /// Complete graph K4 (n=4; C4=3, C8=0).
    pub fn k4() -> Self {
        Self::from_edges(4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]).unwrap()
    }

    /// Triangular prism (n=6; C4=3, C8=0).
    pub fn triangular_prism() -> Self {
        Self::from_edges(
            6,
            &[
                (0, 1),
                (1, 2),
                (2, 0),
                (3, 4),
                (4, 5),
                (5, 3),
                (0, 3),
                (1, 4),
                (2, 5),
            ],
        )
        .unwrap()
    }

    /// 3-dimensional hypercube Q3 (n=8; C4=6, C8=6).
    pub fn cube_q3() -> Self {
        let mut edges = Vec::new();
        for u in 0..8u16 {
            for bit in 0..3 {
                let v = u ^ (1 << bit);
                if u < v {
                    edges.push((u, v));
                }
            }
        }
        Self::from_edges(8, &edges).unwrap()
    }

    /// Petersen graph (n=10; girth=5, C4=0, C8=15).
    pub fn petersen() -> Self {
        Self::from_edges(
            10,
            &[
                // Outer 5-cycle
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 0),
                // Inner 5-star
                (5, 7),
                (7, 9),
                (9, 6),
                (6, 8),
                (8, 5),
                // Spokes
                (0, 5),
                (1, 6),
                (2, 7),
                (3, 8),
                (4, 9),
            ],
        )
        .unwrap()
    }

    /// Heawood graph (n=14; LCF [5, -5]^7; girth=6, C4=0, C8=21).
    pub fn heawood() -> Self {
        let mut edges = Vec::new();
        for i in 0..14u16 {
            edges.push((i, (i + 1) % 14));
        }
        for k in 0..7u16 {
            let u = 2 * k;
            let v = (u + 5) % 14;
            edges.push((u, v));
        }
        Self::from_edges(14, &edges).unwrap()
    }

    /// Möbius–Kantor graph GP(8, 3) (n=16; LCF [5, -5]^8; girth=6).
    pub fn mobius_kantor() -> Self {
        let mut edges = Vec::new();
        for i in 0..16u16 {
            edges.push((i, (i + 1) % 16));
        }
        for k in 0..8u16 {
            let u = 2 * k;
            let v = (u + 5) % 16;
            edges.push((u, v));
        }
        Self::from_edges(16, &edges).unwrap()
    }

    /// Dodecahedron graph (n=20; girth=5).
    pub fn dodecahedron() -> Self {
        // LCF [10, 7, 4, -4, -7, 10, -4, 7, -7, 4]^2 -> even simpler: standard 3-layer construction
        Self::from_edges(
            20,
            &[
                // Outer pentagon 0..4
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 0),
                // Spokes to middle 10-cycle 5..14
                (0, 5),
                (1, 7),
                (2, 9),
                (3, 11),
                (4, 13),
                // Middle 10-cycle
                (5, 6),
                (6, 7),
                (7, 8),
                (8, 9),
                (9, 10),
                (10, 11),
                (11, 12),
                (12, 13),
                (13, 14),
                (14, 5),
                // Spokes to inner pentagon 15..19
                (6, 15),
                (8, 16),
                (10, 17),
                (12, 18),
                (14, 19),
                // Inner pentagon
                (15, 16),
                (16, 17),
                (17, 18),
                (18, 19),
                (19, 15),
            ],
        )
        .unwrap()
    }
}

/// Exact internal bridge and minimal 2-edge-cut statistics for a cubic graph or `BridgeBlock`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InternalCutStats {
    pub internal_bridges: usize,
    pub total_2cuts: usize,
    pub nontrivial_2cuts: usize,
    pub max_bottleneck_small_side: usize,
    pub cut_side_histogram: Vec<(usize, usize)>,
}

/// Exact Tarjan analysis of bridges (1-edge-cuts) and minimal 2-edge-cuts on vertices `0..real_n`
/// (ignoring any dummy sentinel `>= real_n`, and excluding trivial `small_side <= 1` cuts).
pub fn analyze_cuts_on_adj(
    adj: &[[u16; 3]],
    real_n: usize,
    edges: &[(u16, u16)],
) -> InternalCutStats {
    let dummy = real_n as u16;

    fn tarjan_bridges(
        adj: &[[u16; 3]],
        real_n: usize,
        dummy: u16,
        ignored: Option<(u16, u16)>,
        out: &mut Vec<((u16, u16), usize)>,
    ) {
        let mut disc = [0u16; 256];
        let mut low = [0u16; 256];
        let mut sub = [0usize; 256];
        let mut timer = 0u16;

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            u: u16,
            parent: u16,
            adj: &[[u16; 3]],
            real_n: usize,
            dummy: u16,
            ignored: Option<(u16, u16)>,
            disc: &mut [u16; 256],
            low: &mut [u16; 256],
            sub: &mut [usize; 256],
            timer: &mut u16,
            out: &mut Vec<((u16, u16), usize)>,
        ) {
            *timer += 1;
            disc[u as usize] = *timer;
            low[u as usize] = *timer;
            sub[u as usize] = 1;

            for &v in &adj[u as usize] {
                if v >= dummy {
                    continue;
                }
                let ce = canonical_edge(u, v);
                if ignored == Some(ce) {
                    continue;
                }
                if disc[v as usize] == 0 {
                    dfs(v, u, adj, real_n, dummy, ignored, disc, low, sub, timer, out);
                    sub[u as usize] += sub[v as usize];
                    if low[v as usize] < low[u as usize] {
                        low[u as usize] = low[v as usize];
                    }
                    if low[v as usize] > disc[u as usize] {
                        let small = sub[v as usize].min(real_n - sub[v as usize]);
                        out.push((ce, small));
                    }
                } else if v != parent && disc[v as usize] < low[u as usize] {
                    low[u as usize] = disc[v as usize];
                }
            }
        }

        dfs(
            0,
            u16::MAX,
            adj,
            real_n,
            dummy,
            ignored,
            &mut disc,
            &mut low,
            &mut sub,
            &mut timer,
            out,
        );
    }

    let mut base_bridges = Vec::new();
    tarjan_bridges(adj, real_n, dummy, None, &mut base_bridges);
    let bridge_edges: Vec<(u16, u16)> = base_bridges.iter().map(|&(e, _)| e).collect();

    let mut total_2cuts = 0usize;
    let mut nontrivial_2cuts = 0usize;
    let mut max_bottleneck_small_side = 0usize;
    let mut hist = [0usize; 129];
    let mut tmp = Vec::new();

    for &e1 in edges {
        if bridge_edges.contains(&e1) {
            continue;
        }
        tmp.clear();
        tarjan_bridges(adj, real_n, dummy, Some(e1), &mut tmp);
        for &(e2, small) in &tmp {
            if e2 <= e1 || bridge_edges.contains(&e2) {
                continue;
            }
            if small <= 1 {
                continue;
            }
            total_2cuts += 1;
            if small >= 4 {
                nontrivial_2cuts += 1;
            }
            if small > max_bottleneck_small_side {
                max_bottleneck_small_side = small;
            }
            if small < hist.len() {
                hist[small] += 1;
            }
        }
    }

    let mut cut_side_histogram = Vec::new();
    for (sz, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            cut_side_histogram.push((sz, cnt));
        }
    }

    InternalCutStats {
        internal_bridges: bridge_edges.len(),
        total_2cuts,
        nontrivial_2cuts,
        max_bottleneck_small_side,
        cut_side_histogram,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn test_reference_graphs_valid_and_girth() {
        let k4 = CubicGraph::k4();
        k4.validate().unwrap();
        assert!(k4.is_connected());
        assert_eq!(k4.girth(), 3);
        assert_eq!(k4.to_graph6(), "C~");

        let prism = CubicGraph::triangular_prism();
        prism.validate().unwrap();
        assert_eq!(prism.girth(), 3);

        let q3 = CubicGraph::cube_q3();
        q3.validate().unwrap();
        assert_eq!(q3.girth(), 4);

        let pet = CubicGraph::petersen();
        pet.validate().unwrap();
        assert_eq!(pet.girth(), 5);

        let hea = CubicGraph::heawood();
        hea.validate().unwrap();
        assert_eq!(hea.girth(), 6);

        let mk = CubicGraph::mobius_kantor();
        mk.validate().unwrap();
        assert_eq!(mk.girth(), 6);

        let dod = CubicGraph::dodecahedron();
        dod.validate().unwrap();
        assert_eq!(dod.girth(), 5);
    }

    #[test]
    fn test_graph6_roundtrip() {
        let mut rng = SmallRng::seed_from_u64(42);
        for &n in &[4usize, 10, 14, 50, 64, 128] {
            let g = CubicGraph::random_connected(n, &mut rng).unwrap();
            let g6 = g.to_graph6();
            let g2 = CubicGraph::from_graph6(&g6).unwrap();
            g2.validate().unwrap();
            assert_eq!(g.n, g2.n);
            for &(u, v) in &g.edges {
                assert!(g2.has_edge(u, v));
            }
        }
    }

    #[test]
    fn test_two_switch_and_three_switch_undo() {
        let mut rng = SmallRng::seed_from_u64(12345);
        let mut g = CubicGraph::random_connected(64, &mut rng).unwrap();
        let orig = g.clone();
        let m = g.num_edges();

        let mut performed = 0;
        for _ in 0..500 {
            let e1 = rng.gen_range(0..m);
            let e2 = rng.gen_range(0..m);
            let flip = rng.gen_bool(0.5);
            if let Some(undo) = g.two_switch(e1, e2, flip) {
                g.validate().unwrap();
                g.undo_two_switch(&undo);
                assert_eq!(g, orig);
                performed += 1;
            }
        }
        assert!(performed > 200);

        let mut performed3 = 0;
        for _ in 0..500 {
            let e1 = rng.gen_range(0..m);
            let e2 = rng.gen_range(0..m);
            let e3 = rng.gen_range(0..m);
            let mask = rng.gen_range(0..8u8);
            if let Some(undo) = g.three_switch(e1, e2, e3, mask) {
                g.validate().unwrap();
                g.undo_three_switch(&undo);
                assert_eq!(g, orig);
                performed3 += 1;
            }
        }
        assert!(performed3 > 100);
    }

    #[test]
    fn test_shrink_cubic_and_cuts() {
        let dod = CubicGraph::dodecahedron();
        let cuts_dod = dod.analyze_internal_cuts();
        assert_eq!(cuts_dod.internal_bridges, 0);
        assert_eq!(cuts_dod.nontrivial_2cuts, 0);

        let trunc_pet = CubicGraph::petersen().truncate_cubic().unwrap();
        assert_eq!(trunc_pet.n, 30);
        let shrunk = trunc_pet.shrink_cubic(26, 32, 42).unwrap();
        shrunk.validate().unwrap();
        assert_eq!(shrunk.n, 26);
        assert!(shrunk.is_connected());
    }

    #[test]
    fn test_is_trivial_triangle_swap_exact() {
        use crate::cycles::{count_c16_all, count_c4_c8_all, Scratchpad};

        // Truncated Petersen (n = 30, 10 vertex-disjoint triangles, 45 edges):
        // Each triangle has 3 external edges -> 3 pairs of external edges per triangle = 30 pairs,
        // and for each unordered pair there are 2 orientations (e1, e2) vs (e2, e1) -> 60 ordered
        // swapping 2-switches!
        let g = CubicGraph::petersen().truncate_cubic().unwrap();
        let m = g.num_edges();
        let (base_c4, base_c8) = count_c4_c8_all(&g);
        let mut scratch = Scratchpad::new();
        let base_c16 = count_c16_all(&g, &mut scratch);

        let mut flagged = 0usize;
        let mut genuine = 0usize;
        let mut genuine_changing_cycles = 0usize;

        for e1 in 0..m {
            for e2 in (e1 + 1)..m {
                for &flip in &[false, true] {
                    let (a, b) = g.edges[e1];
                    let (x, y) = g.edges[e2];
                    let (c, d) = if flip { (y, x) } else { (x, y) };

                    let mut g2 = g.clone();
                    let Some(_undo) = g2.two_switch(e1, e2, flip) else {
                        continue;
                    };

                    let is_triv = g.is_trivial_triangle_swap(a, b, c, d);
                    assert_eq!(is_triv, g.is_trivial_triangle_swap_edges(e1, e2, flip));
                    // Symmetric invariant: same result after applying the switch
                    assert_eq!(is_triv, g2.is_trivial_triangle_swap(a, b, c, d));

                    // Verify exact isomorphism under transposition pi = (a d) or pi = (b c)
                    let is_transposition_iso = |u: u16, v: u16| -> bool {
                        let map = |z: u16| if z == u { v } else if z == v { u } else { z };
                        for &(p, q) in &g.edges {
                            if !g2.has_edge(map(p), map(q)) {
                                return false;
                            }
                        }
                        true
                    };
                    let exact_tri_iso = is_transposition_iso(a, d) || is_transposition_iso(b, c);

                    assert_eq!(
                        is_triv, exact_tri_iso,
                        "Filter mismatch on e1=({a},{b}), e2=({c},{d}): is_triv={is_triv}, exact_iso={exact_tri_iso}"
                    );

                    if is_triv {
                        flagged += 1;
                        let (c4, c8) = count_c4_c8_all(&g2);
                        assert_eq!((c4, c8), (base_c4, base_c8));
                        assert_eq!(count_c16_all(&g2, &mut scratch), base_c16);
                    } else {
                        genuine += 1;
                        let (c4, c8) = count_c4_c8_all(&g2);
                        if (c4, c8) != (base_c4, base_c8) {
                            genuine_changing_cycles += 1;
                        }
                    }
                }
            }
        }

        // Exactly 10 triangles * 3 pairs of external edges = 30 trivial triangle-corner swaps!
        assert_eq!(flagged, 30, "expected exactly 30 trivial triangle swaps on truncated Petersen");
        assert!(genuine > 1000, "expected >1000 genuine 2-switches, got {genuine}");
        assert!(
            genuine_changing_cycles > 500,
            "expected >500 genuine cycle-changing 2-switches, got {genuine_changing_cycles}"
        );
    }
}
