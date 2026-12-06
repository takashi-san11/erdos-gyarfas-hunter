//! Algebraic Voltage Graph generator and parallel SA optimizer over finite groups
//! (`Z_m`, dihedral `D_k`, and direct products `Z_a x Z_b`).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cycles::{count_c16_all, count_c4_c8_all, find_long_cycle_witness, Scratchpad};
use crate::graph::{canonical_edge, CubicGraph};
use crate::verifier::{save_candidate_to_dir, verify_graph};

/// Supported finite voltage groups.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FiniteGroup {
    /// Cyclic group `Z_m` of order `m` (`m >= 2`).
    Cyclic(u16),
    /// Non-abelian dihedral group `D_k` of order `2k` (`k >= 3`).
    /// Elements `0..k` represent rotations `r^i`; elements `k..2k` represent reflections `s * r^i`.
    Dihedral(u16),
    /// Direct product `Z_a x Z_b` of order `a * b` (`a >= 2, b >= 2`).
    DirectProduct(u16, u16),
}

impl FiniteGroup {
    /// Parses a group specification string such as `"Z25"`, `"D16"`, or `"Z5xZ5"`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim();
        if let Some(rest) = s.strip_prefix('D') {
            let k: u16 = rest.parse().map_err(|_| format!("invalid dihedral group: {s}"))?;
            if k < 3 {
                return Err(format!("D_k requires k >= 3, got {k}"));
            }
            return Ok(Self::Dihedral(k));
        }
        if let Some(rest) = s.strip_prefix('Z') {
            if let Some((a_str, b_str)) = rest.split_once('x') {
                let b_str = b_str.strip_prefix('Z').unwrap_or(b_str);
                let a: u16 = a_str
                    .parse()
                    .map_err(|_| format!("invalid direct product group: {s}"))?;
                let b: u16 = b_str
                    .parse()
                    .map_err(|_| format!("invalid direct product group: {s}"))?;
                if a < 2 || b < 2 {
                    return Err(format!("Z_a x Z_b requires a, b >= 2, got {a}, {b}"));
                }
                return Ok(Self::DirectProduct(a, b));
            }
            let m: u16 = rest.parse().map_err(|_| format!("invalid cyclic group: {s}"))?;
            if m < 2 {
                return Err(format!("Z_m requires m >= 2, got {m}"));
            }
            return Ok(Self::Cyclic(m));
        }
        Err(format!(
            "unrecognized group spec '{s}' (expected Z<m>, D<k>, or Z<a>xZ<b>)"
        ))
    }

    /// Canonical string representation.
    pub fn name(&self) -> String {
        match *self {
            Self::Cyclic(m) => format!("Z{m}"),
            Self::Dihedral(k) => format!("D{k}"),
            Self::DirectProduct(a, b) => format!("Z{a}xZ{b}"),
        }
    }

    /// Group order `|G|`.
    #[inline(always)]
    pub const fn order(&self) -> usize {
        match *self {
            Self::Cyclic(m) => m as usize,
            Self::Dihedral(k) => 2 * (k as usize),
            Self::DirectProduct(a, b) => (a as usize) * (b as usize),
        }
    }

    /// Group identity element (always `0`).
    #[inline(always)]
    pub const fn identity(&self) -> u16 {
        0
    }

    /// Group multiplication `a * b`.
    #[inline(always)]
    pub const fn mul(&self, a: u16, b: u16) -> u16 {
        match *self {
            Self::Cyclic(m) => ((a as u32 + b as u32) % (m as u32)) as u16,
            Self::Dihedral(k) => {
                let k32 = k as u32;
                let a_ref = a >= k;
                let b_ref = b >= k;
                let ai = if a_ref { (a - k) as u32 } else { a as u32 };
                let bi = if b_ref { (b - k) as u32 } else { b as u32 };
                match (a_ref, b_ref) {
                    // r^ai * r^bi = r^(ai + bi)
                    (false, false) => ((ai + bi) % k32) as u16,
                    // r^ai * (s r^bi) = s r^(bi - ai)
                    (false, true) => k + (((bi + k32 - ai) % k32) as u16),
                    // (s r^ai) * r^bi = s r^(ai + bi)
                    (true, false) => k + (((ai + bi) % k32) as u16),
                    // (s r^ai) * (s r^bi) = r^(bi - ai)
                    (true, true) => ((bi + k32 - ai) % k32) as u16,
                }
            }
            Self::DirectProduct(a_mod, b_mod) => {
                let ax = a / b_mod;
                let ay = a % b_mod;
                let bx = b / b_mod;
                let by = b % b_mod;
                let rx = ((ax as u32 + bx as u32) % (a_mod as u32)) as u16;
                let ry = ((ay as u32 + by as u32) % (b_mod as u32)) as u16;
                rx * b_mod + ry
            }
        }
    }

    /// Group inverse `a^{-1}`.
    #[inline(always)]
    pub const fn inv(&self, a: u16) -> u16 {
        match *self {
            Self::Cyclic(m) => {
                if a == 0 {
                    0
                } else {
                    m - a
                }
            }
            Self::Dihedral(k) => {
                if a >= k {
                    // Every reflection s * r^i has order 2
                    a
                } else if a == 0 {
                    0
                } else {
                    k - a
                }
            }
            Self::DirectProduct(a_mod, b_mod) => {
                let ax = a / b_mod;
                let ay = a % b_mod;
                let ix = if ax == 0 { 0 } else { a_mod - ax };
                let iy = if ay == 0 { 0 } else { b_mod - ay };
                ix * b_mod + iy
            }
        }
    }
}

/// A small connected cubic base multigraph (loops and parallel edges permitted).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BaseGraph {
    pub name: String,
    pub n_base: usize,
    /// Oriented base darts `(u, v)` with `u <= v`; `u == v` denotes a self-loop (contributes +2 to deg(u)).
    pub edges: Vec<(u16, u16)>,
    /// Indices of edges outside a fixed spanning tree (gauge-free optimization variables).
    pub free_edge_indices: Vec<usize>,
}

impl BaseGraph {
    /// Builds and validates a cubic base multigraph and computes a spanning-tree gauge basis.
    pub fn new(name: impl Into<String>, n_base: usize, raw_edges: &[(u16, u16)]) -> Result<Self, String> {
        let name = name.into();
        if n_base == 0 || n_base % 2 != 0 {
            return Err(format!("n_base must be positive even, got {n_base}"));
        }
        let mut deg = vec![0usize; n_base];
        let mut edges = Vec::with_capacity(raw_edges.len());
        for &(u, v) in raw_edges {
            if u as usize >= n_base || v as usize >= n_base {
                return Err(format!("base edge ({u}, {v}) out of range for n_base={n_base}"));
            }
            let (a, b) = canonical_edge(u, v);
            edges.push((a, b));
            if a == b {
                deg[a as usize] += 2;
            } else {
                deg[a as usize] += 1;
                deg[b as usize] += 1;
            }
        }
        for (i, &d) in deg.iter().enumerate() {
            if d != 3 {
                return Err(format!(
                    "base graph '{name}': vertex {i} has degree {d}, expected 3"
                ));
            }
        }

        // Compute spanning tree via union-find on non-loop edges
        let mut parent: Vec<usize> = (0..n_base).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }

        let mut tree_count = 0usize;
        let mut free_edge_indices = Vec::new();
        for (idx, &(u, v)) in edges.iter().enumerate() {
            if u != v {
                let ru = find(&mut parent, u as usize);
                let rv = find(&mut parent, v as usize);
                if ru != rv {
                    parent[ru] = rv;
                    tree_count += 1;
                    continue;
                }
            }
            free_edge_indices.push(idx);
        }
        if tree_count + 1 != n_base {
            return Err(format!("base graph '{name}' is not connected"));
        }

        Ok(Self {
            name,
            n_base,
            edges,
            free_edge_indices,
        })
    }

    /// Built-in library of cubic base multigraphs covering sizes 2, 4, 6, 8, 10, 14.
    pub fn library() -> Vec<Self> {
        vec![
            // 2 vertices (covers ALL even n = 50..200)
            Self::new("theta_2", 2, &[(0, 1), (0, 1), (0, 1)]).unwrap(),
            Self::new("dumbbell_2", 2, &[(0, 0), (1, 1), (0, 1)]).unwrap(),
            // 4 vertices
            Self::new("k4_4", 4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]).unwrap(),
            Self::new(
                "double_dipole_4",
                4,
                &[(0, 1), (0, 1), (2, 3), (2, 3), (0, 2), (1, 3)],
            )
            .unwrap(),
            Self::new(
                "loop_chain_4",
                4,
                &[(0, 0), (3, 3), (0, 1), (1, 2), (1, 2), (2, 3)],
            )
            .unwrap(),
            // 6 vertices
            Self::new("prism_6", 6, &CubicGraph::triangular_prism().edges).unwrap(),
            Self::new(
                "k33_6",
                6,
                &[
                    (0, 3),
                    (0, 4),
                    (0, 5),
                    (1, 3),
                    (1, 4),
                    (1, 5),
                    (2, 3),
                    (2, 4),
                    (2, 5),
                ],
            )
            .unwrap(),
            Self::new(
                "theta_ring_6",
                6,
                &[
                    (0, 1),
                    (0, 1),
                    (2, 3),
                    (2, 3),
                    (4, 5),
                    (4, 5),
                    (1, 2),
                    (3, 4),
                    (5, 0),
                ],
            )
            .unwrap(),
            // 8 vertices
            Self::new("cube_q3_8", 8, &CubicGraph::cube_q3().edges).unwrap(),
            Self::new(
                "wagner_8",
                8,
                &[
                    (0, 1),
                    (1, 2),
                    (2, 3),
                    (3, 4),
                    (4, 5),
                    (5, 6),
                    (6, 7),
                    (7, 0),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ],
            )
            .unwrap(),
            // 10 vertices (girth 5 => every simple lift is automatically C4-free!)
            Self::new("petersen_10", 10, &CubicGraph::petersen().edges).unwrap(),
            // 14 vertices (girth 6 => every simple lift has girth >= 6, automatically C4-free!)
            Self::new("heawood_14", 14, &CubicGraph::heawood().edges).unwrap(),
        ]
    }

    /// Look up a built-in base graph by name.
    pub fn by_name(name: &str) -> Result<Self, String> {
        Self::library()
            .into_iter()
            .find(|b| b.name == name)
            .ok_or_else(|| format!("unknown base graph '{name}'"))
    }
}

/// Lifts `(base, group, voltages)` into a simple `CubicGraph` of order `base.n_base * group.order()`.
///
/// Automatically rejects assignments that produce:
/// - self-loops or multi-edges,
/// - any connected component of size `<= min_component_size` (or disconnected if `n <= min_component_size`).
pub fn lift_voltage_graph(
    base: &BaseGraph,
    group: FiniteGroup,
    voltages: &[u16],
    min_component_size: usize,
) -> Option<CubicGraph> {
    if voltages.len() != base.edges.len() {
        return None;
    }
    let m = group.order();
    let n = base.n_base * m;
    if !(4..=256).contains(&n) || n % 2 != 0 {
        return None;
    }

    let num_edges = 3 * n / 2;
    let mut adj = vec![[u16::MAX; 3]; n];
    let mut deg = vec![0usize; n];
    let mut edges = Vec::with_capacity(num_edges);

    for (e_idx, &(u, v)) in base.edges.iter().enumerate() {
        let alpha = voltages[e_idx];
        if (alpha as usize) >= m {
            return None;
        }
        if u == v {
            // Self-loop must have order >= 3 in `group` to avoid self-loops or double edges
            if alpha == 0 || group.mul(alpha, alpha) == 0 {
                return None;
            }
            let base_u = (u as usize) * m;
            for g in 0..m as u16 {
                let x = (base_u + g as usize) as u16;
                let y = (base_u + group.mul(g, alpha) as usize) as u16;
                if x == y {
                    return None;
                }
                // Check duplicate edge in x's adj
                let dx = deg[x as usize];
                for k in 0..dx {
                    if adj[x as usize][k] == y {
                        return None;
                    }
                }
                let dy = deg[y as usize];
                if dx >= 3 || dy >= 3 {
                    return None;
                }
                adj[x as usize][dx] = y;
                deg[x as usize] = dx + 1;
                adj[y as usize][dy] = x;
                deg[y as usize] = dy + 1;
                edges.push(canonical_edge(x, y));
            }
        } else {
            let base_u = (u as usize) * m;
            let base_v = (v as usize) * m;
            for g in 0..m as u16 {
                let x = (base_u + g as usize) as u16;
                let y = (base_v + group.mul(g, alpha) as usize) as u16;
                if x == y {
                    return None;
                }
                let dx = deg[x as usize];
                for k in 0..dx {
                    if adj[x as usize][k] == y {
                        return None;
                    }
                }
                let dy = deg[y as usize];
                if dx >= 3 || dy >= 3 {
                    return None;
                }
                adj[x as usize][dx] = y;
                deg[x as usize] = dx + 1;
                adj[y as usize][dy] = x;
                deg[y as usize] = dy + 1;
                edges.push(canonical_edge(x, y));
            }
        }
    }

    if edges.len() != num_edges {
        return None;
    }

    let g = CubicGraph { n, adj, edges };
    if n <= min_component_size {
        if !g.is_connected() {
            return None;
        }
    } else if g.min_component_size() <= min_component_size {
        return None;
    }

    Some(g)
}

/// Configuration for the parallel voltage-vector SA optimizer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoltageSearchConfig {
    pub base_name: String,
    pub group_spec: String,
    pub threads: usize,
    pub restarts: usize,
    pub time_budget_secs: f64,
    pub max_evals_per_chain: u64,
    pub c8_threshold: u64,
    pub l3_node_budget: u64,
    pub min_component_size: usize,
    pub candidate_dir: Option<String>,
    pub seed: u64,
}

impl Default for VoltageSearchConfig {
    fn default() -> Self {
        Self {
            base_name: "k4_4".to_string(),
            group_spec: "Z16".to_string(),
            threads: 0,
            restarts: 4,
            time_budget_secs: 1.0,
            max_evals_per_chain: 5_000,
            c8_threshold: 2,
            l3_node_budget: 40_000,
            min_component_size: 48,
            candidate_dir: Some("results/candidates".to_string()),
            seed: 42,
        }
    }
}

/// Result of optimizing voltages on a `(BaseGraph, FiniteGroup)` pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoltageSearchResult {
    pub base_name: String,
    pub group_name: String,
    pub n: usize,
    pub found_valid: bool,
    pub voltages: Vec<u16>,
    pub graph: Option<CubicGraph>,
    pub graph6: Option<String>,
    pub girth: usize,
    pub c4: u64,
    pub c8: u64,
    pub c16: Option<u64>,
    pub witness_len: Option<usize>,
    pub min_forbidden_cycle_len: usize,
    pub energy: f64,
    pub is_potential_counterexample: bool,
    pub valid_lifts_evaluated: u64,
    pub elapsed_secs: f64,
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
fn rank_key(
    c4: u64,
    c8: u64,
    c16: Option<u64>,
    witness_len: Option<usize>,
    girth: usize,
) -> (u64, u64, u64, i64, i64) {
    let c16_v = c16.unwrap_or(u64::MAX);
    let min_forb = if c4 > 0 {
        4i64
    } else if c8 > 0 {
        8i64
    } else if c16_v > 0 {
        16i64
    } else {
        witness_len.map(|w| w as i64).unwrap_or(10_000)
    };
    (c4, c8, c16_v, -min_forb, -(girth as i64))
}

#[inline(always)]
fn voltage_energy(c4: u64, c8: u64, c16: Option<u64>, witness_len: Option<usize>) -> f64 {
    let l3_pen = match witness_len {
        Some(32) => 50.0,
        Some(64) => 25.0,
        Some(128) => 10.0,
        Some(_) => 5.0,
        None => 0.0,
    };
    10_000.0 * (c4 as f64) + 1_000.0 * (c8 as f64) + 100.0 * (c16.unwrap_or(0) as f64) + l3_pen
}

struct VoltageChainOut {
    found_valid: bool,
    voltages: Vec<u16>,
    graph: Option<CubicGraph>,
    girth: usize,
    c4: u64,
    c8: u64,
    c16: Option<u64>,
    witness_len: Option<usize>,
    is_potential_counterexample: bool,
    valid_evals: u64,
}

struct SharedVoltageState {
    best_rank: (u64, u64, u64, i64, i64),
    saved_files: Vec<String>,
    saved_counter: u64,
}

/// Evaluates a single lifted graph via the 3-level cascade.
fn eval_lifted(
    g: &CubicGraph,
    cfg: &VoltageSearchConfig,
    scratch: &mut Scratchpad,
    rng: &mut SmallRng,
) -> (u64, u64, Option<u64>, Option<usize>) {
    let (c4, c8) = count_c4_c8_all(g);
    if c4 > 0 || c8 > cfg.c8_threshold {
        return (c4, c8, None, None);
    }
    let c16 = count_c16_all(g, scratch);
    if c8 == 0 && c16 == 0 {
        let w = find_long_cycle_witness(g, scratch, cfg.l3_node_budget, rng.next_u64());
        (c4, c8, Some(c16), w)
    } else {
        (c4, c8, Some(c16), None)
    }
}

/// Runs a parallel SA / mutation optimizer over the spanning-tree-normalized voltage vector
/// of `(base, group)` using `rayon`.
pub fn optimize_voltage(cfg: &VoltageSearchConfig) -> Result<VoltageSearchResult, String> {
    let base = BaseGraph::by_name(&cfg.base_name)?;
    let group = FiniteGroup::parse(&cfg.group_spec)?;
    let m = group.order();
    let n = base.n_base * m;
    if !(4..=256).contains(&n) || n % 2 != 0 {
        return Err(format!(
            "lifted size n={} ({} x {}) must be even in [4, 256]",
            n, base.name, group.name()
        ));
    }

    let restarts = cfg.restarts.max(1);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Mutex::new(SharedVoltageState {
        best_rank: (u64::MAX, u64::MAX, u64::MAX, i64::MAX, i64::MAX),
        saved_files: Vec::new(),
        saved_counter: 0,
    }));

    let wall_start = Instant::now();
    let deadline = if cfg.time_budget_secs > 0.0 {
        Some(wall_start + Duration::from_secs_f64(cfg.time_budget_secs))
    } else {
        None
    };

    let run_work = || {
        (0..restarts)
            .into_par_iter()
            .map(|cid| {
                let mut rng = SmallRng::seed_from_u64(
                    cfg.seed
                        .wrapping_add((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        .wrapping_add((n as u64) << 16),
                );
                let mut scratch = Scratchpad::new();
                let num_base_edges = base.edges.len();
                let free = &base.free_edge_indices;
                let n_free = free.len();

                let mut best_out = VoltageChainOut {
                    found_valid: false,
                    voltages: vec![0u16; num_base_edges],
                    graph: None,
                    girth: 0,
                    c4: u64::MAX,
                    c8: u64::MAX,
                    c16: None,
                    witness_len: None,
                    is_potential_counterexample: false,
                    valid_evals: 0,
                };
                let mut best_rank = (u64::MAX, u64::MAX, u64::MAX, i64::MAX, i64::MAX);

                // Find an initial valid voltage vector (tree edges fixed at 0)
                let mut cur_v = vec![0u16; num_base_edges];
                let mut cur_state: Option<(u64, u64, Option<u64>, Option<usize>, f64)> = None;

                for _ in 0..2_000 {
                    for &ei in free {
                        cur_v[ei] = fast_range(&mut rng, m) as u16;
                    }
                    if let Some(g) = lift_voltage_graph(&base, group, &cur_v, cfg.min_component_size) {
                        let (c4, c8, c16, w) = eval_lifted(&g, cfg, &mut scratch, &mut rng);
                        let girth = g.girth();
                        let rk = rank_key(c4, c8, c16, w, girth);
                        let e = voltage_energy(c4, c8, c16, w);
                        best_out.valid_evals += 1;
                        best_out.found_valid = true;
                        best_out.voltages = cur_v.clone();
                        best_out.graph = Some(g.clone());
                        best_out.girth = girth;
                        best_out.c4 = c4;
                        best_out.c8 = c8;
                        best_out.c16 = c16;
                        best_out.witness_len = w;
                        best_rank = rk;
                        cur_state = Some((c4, c8, c16, w, e));
                        if c4 == 0 && c8 == 0 && c16 == Some(0) {
                            verify_and_save_voltage(
                                &g,
                                &base.name,
                                &group.name(),
                                cfg,
                                &shared,
                                &stop_flag,
                                &mut best_out,
                                &mut best_rank,
                            );
                        }
                        break;
                    }
                }

                let Some((mut cur_c4, mut cur_c8, mut cur_c16, mut cur_w, mut cur_e)) = cur_state
                else {
                    return best_out;
                };

                let t_start = 4_000.0f64;
                let t_end = 10.0f64;
                let log_ratio = (t_end / t_start).ln();
                let mut cand_v = cur_v.clone();
                let max_evals = if cfg.max_evals_per_chain > 0 {
                    cfg.max_evals_per_chain
                } else {
                    u64::MAX
                };
                let mut invalid_streak = 0u32;

                while best_out.valid_evals < max_evals {
                    if (best_out.valid_evals & 63) == 0 {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Some(dl) = deadline {
                            if Instant::now() >= dl {
                                break;
                            }
                        }
                    }

                    // Propose mutation on 1 (80%) or 2 (20%) free edges (or full random restart if stuck)
                    cand_v.copy_from_slice(&cur_v);
                    if invalid_streak > 64 {
                        for &ei in free {
                            cand_v[ei] = fast_range(&mut rng, m) as u16;
                        }
                        invalid_streak = 0;
                    } else {
                        let k_mut = if n_free >= 2 && fast_f64(&mut rng) < 0.25 {
                            2
                        } else {
                            1
                        };
                        for _ in 0..k_mut {
                            let ei = free[fast_range(&mut rng, n_free)];
                            cand_v[ei] = fast_range(&mut rng, m) as u16;
                        }
                    }

                    let Some(g) = lift_voltage_graph(&base, group, &cand_v, cfg.min_component_size)
                    else {
                        invalid_streak += 1;
                        if invalid_streak > 500 {
                            break;
                        }
                        continue;
                    };
                    invalid_streak = 0;
                    best_out.valid_evals += 1;

                    let (nc4, nc8, nc16, nw) = eval_lifted(&g, cfg, &mut scratch, &mut rng);
                    let ne = voltage_energy(nc4, nc8, nc16, nw);

                    // Boundary-safe SA acceptance (do not penalize entering L2 when c16 turns on)
                    let old_in_l2 = cur_c16.is_some();
                    let new_in_l2 = nc16.is_some();
                    let phase = ((best_out.valid_evals % 2000) as f64) / 2000.0;
                    let temp = t_start * (log_ratio * phase).exp();

                    let accept = if !old_in_l2 && new_in_l2 {
                        true
                    } else if old_in_l2 && !new_in_l2 {
                        let delta_l1 = 10_000.0 * (nc4 as f64 - cur_c4 as f64)
                            + 1_000.0 * (nc8 as f64 - cur_c8 as f64);
                        delta_l1 <= 0.0 || fast_f64(&mut rng) < (-delta_l1 / temp).exp()
                    } else {
                        let de = ne - cur_e;
                        de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp()
                    };

                    if accept {
                        cur_v.copy_from_slice(&cand_v);
                        cur_c4 = nc4;
                        cur_c8 = nc8;
                        cur_c16 = nc16;
                        cur_w = nw;
                        cur_e = ne;
                    }

                    // Check if this graph beats chain best
                    let quick_old = (best_rank.0, best_rank.1, best_rank.2);
                    let quick_new = (nc4, nc8, nc16.unwrap_or(u64::MAX));
                    if quick_new <= quick_old {
                        let girth = g.girth();
                        let rk = rank_key(nc4, nc8, nc16, nw, girth);
                        if rk < best_rank {
                            best_rank = rk;
                            best_out.voltages = cand_v.clone();
                            best_out.graph = Some(g.clone());
                            best_out.girth = girth;
                            best_out.c4 = nc4;
                            best_out.c8 = nc8;
                            best_out.c16 = nc16;
                            best_out.witness_len = nw;
                        }
                        if nc4 == 0 && nc8 == 0 && nc16 == Some(0) {
                            verify_and_save_voltage(
                                &g,
                                &base.name,
                                &group.name(),
                                cfg,
                                &shared,
                                &stop_flag,
                                &mut best_out,
                                &mut best_rank,
                            );
                        }
                    }
                }

                // Suppress unused warning on cur_w
                let _ = cur_w;
                best_out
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
    let total_evals: u64 = outs.iter().map(|o| o.valid_evals).sum();

    let best = outs
        .into_iter()
        .filter(|o| o.found_valid)
        .min_by_key(|o| rank_key(o.c4, o.c8, o.c16, o.witness_len, o.girth));

    let saved_files = shared.lock().unwrap().saved_files.clone();

    if let Some(mut b) = best {
        // Ensure exact C16 is reported if c4 == 0 && c8 <= threshold
        if b.c16.is_none() && b.c4 == 0 && b.c8 <= cfg.c8_threshold {
            if let Some(ref g) = b.graph {
                let mut scratch = Scratchpad::new();
                b.c16 = Some(count_c16_all(g, &mut scratch));
            }
        }
        let min_forb = if b.c4 > 0 {
            4
        } else if b.c8 > 0 {
            8
        } else if b.c16.unwrap_or(1) > 0 {
            16
        } else {
            b.witness_len.unwrap_or(0)
        };
        let energy = voltage_energy(b.c4, b.c8, b.c16, b.witness_len);
        let g6 = b.graph.as_ref().map(|g| g.to_graph6());

        Ok(VoltageSearchResult {
            base_name: base.name,
            group_name: group.name(),
            n,
            found_valid: true,
            voltages: b.voltages,
            graph: b.graph,
            graph6: g6,
            girth: b.girth,
            c4: b.c4,
            c8: b.c8,
            c16: b.c16,
            witness_len: b.witness_len,
            min_forbidden_cycle_len: min_forb,
            energy,
            is_potential_counterexample: b.is_potential_counterexample,
            valid_lifts_evaluated: total_evals,
            elapsed_secs,
            saved_files,
        })
    } else {
        Ok(VoltageSearchResult {
            base_name: base.name,
            group_name: group.name(),
            n,
            found_valid: false,
            voltages: Vec::new(),
            graph: None,
            graph6: None,
            girth: 0,
            c4: u64::MAX,
            c8: u64::MAX,
            c16: None,
            witness_len: None,
            min_forbidden_cycle_len: 0,
            energy: f64::INFINITY,
            is_potential_counterexample: false,
            valid_lifts_evaluated: total_evals,
            elapsed_secs,
            saved_files,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_and_save_voltage(
    g: &CubicGraph,
    base_name: &str,
    group_name: &str,
    cfg: &VoltageSearchConfig,
    shared: &Mutex<SharedVoltageState>,
    stop_flag: &AtomicBool,
    best_out: &mut VoltageChainOut,
    best_rank: &mut (u64, u64, u64, i64, i64),
) {
    let deep = best_out.witness_len.is_none();
    let (seeds, budget) = if deep { (64, 250_000) } else { (16, 80_000) };
    let rep = verify_graph(g, seeds, budget);
    if !rep.is_c4_c8_c16_free {
        return;
    }

    let rk = rank_key(rep.c4, rep.c8, Some(rep.c16), rep.witness_len, rep.girth);
    if rk < *best_rank || rep.is_potential_counterexample {
        *best_rank = rk;
        best_out.graph = Some(g.clone());
        best_out.girth = rep.girth;
        best_out.c4 = rep.c4;
        best_out.c8 = rep.c8;
        best_out.c16 = Some(rep.c16);
        best_out.witness_len = rep.witness_len;
        best_out.is_potential_counterexample = rep.is_potential_counterexample;
    }

    let mut guard = shared.lock().unwrap();
    if rk < guard.best_rank || rep.is_potential_counterexample {
        if rk < guard.best_rank {
            guard.best_rank = rk;
        }
        if let Some(ref dir) = cfg.candidate_dir {
            guard.saved_counter += 1;
            let stem = if rep.is_potential_counterexample {
                format!(
                    "COUNTEREXAMPLE_volt_n{}_{}_{}_{}",
                    g.n, base_name, group_name, guard.saved_counter
                )
            } else {
                format!(
                    "volt_n{}_{}_{}_minC{}_g{}_{}",
                    g.n,
                    base_name,
                    group_name,
                    rep.witness_len.unwrap_or(0),
                    rep.girth,
                    guard.saved_counter
                )
            };
            if let Ok((jp, gp)) = save_candidate_to_dir(g, &rep, Path::new(dir), &stem) {
                guard.saved_files.push(jp.to_string_lossy().into_owned());
                guard.saved_files.push(gp.to_string_lossy().into_owned());
            }
        }
        if rep.is_potential_counterexample {
            stop_flag.store(true, Ordering::Relaxed);
        }
    }
}

/// Enumerates all sensible `(base_name, group_spec)` pairs whose lifted order equals `n`.
pub fn enumerate_voltage_pairs_for_n(n: usize) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    if !(4..=256).contains(&n) || n % 2 != 0 {
        return pairs;
    }
    for base in BaseGraph::library() {
        if n % base.n_base != 0 {
            continue;
        }
        let m = n / base.n_base;
        if m < 3 {
            continue;
        }
        // Cyclic Z_m
        pairs.push((base.name.clone(), format!("Z{m}")));
        // Dihedral D_k when m = 2k with k >= 3
        if m % 2 == 0 && m / 2 >= 3 {
            pairs.push((base.name.clone(), format!("D{}", m / 2)));
        }
        // Direct products Z_a x Z_b with 2 <= a <= b and a * b == m
        let mut a = 2usize;
        while a * a <= m {
            if m % a == 0 {
                let b = m / a;
                // Only add if non-cyclic (gcd(a, b) > 1), since gcd(a, b) == 1 => Z_a x Z_b ~= Z_m
                fn gcd(mut x: usize, mut y: usize) -> usize {
                    while y != 0 {
                        let t = x % y;
                        x = y;
                        y = t;
                    }
                    x
                }
                if gcd(a, b) > 1 {
                    pairs.push((base.name.clone(), format!("Z{a}xZ{b}")));
                }
            }
            a += 1;
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_group_axioms_cyclic_dihedral_product() {
        let groups = [
            FiniteGroup::Cyclic(13),
            FiniteGroup::Dihedral(7),
            FiniteGroup::DirectProduct(4, 6),
        ];
        for g in groups {
            let m = g.order() as u16;
            for a in 0..m {
                assert_eq!(g.mul(a, g.identity()), a);
                assert_eq!(g.mul(g.identity(), a), a);
                assert_eq!(g.mul(a, g.inv(a)), g.identity());
                assert_eq!(g.mul(g.inv(a), a), g.identity());
            }
            // Spot-check associativity
            for a in (0..m).step_by(3) {
                for b in (0..m).step_by(5) {
                    for c in (0..m).step_by(4) {
                        assert_eq!(g.mul(g.mul(a, b), c), g.mul(a, g.mul(b, c)));
                    }
                }
            }
        }
        // Verify D_k is genuinely non-abelian
        let d5 = FiniteGroup::Dihedral(5);
        assert_ne!(d5.mul(1, 5), d5.mul(5, 1));
    }

    #[test]
    fn test_voltage_lifts_simple_cubic_connected() {
        // Test lifts across all built-in base graphs and all 3 group families
        let cases = [
            ("theta_2", "Z25", vec![0, 1, 7]),
            ("dumbbell_2", "Z25", vec![1, 7, 0]),
            ("k4_4", "Z16", vec![0, 0, 0, 1, 5, 11]),
            ("double_dipole_4", "D8", vec![0, 1, 0, 3, 0, 9]),
            ("loop_chain_4", "Z4xZ4", vec![1, 6, 0, 0, 5, 0]),
            ("prism_6", "Z10", vec![0, 0, 1, 0, 0, 3, 0, 2, 7]),
            ("petersen_10", "Z6", vec![0, 0, 0, 0, 1, 0, 0, 2, 0, 3, 0, 1, 2, 4, 5]),
            ("petersen_10", "D3", vec![0, 0, 0, 0, 1, 0, 0, 2, 0, 3, 0, 4, 5, 1, 2]),
        ];

        for (bname, gspec, volts) in cases {
            let base = BaseGraph::by_name(bname).unwrap();
            let grp = FiniteGroup::parse(gspec).unwrap();
            let lifted = lift_voltage_graph(&base, grp, &volts, 48)
                .unwrap_or_else(|| panic!("expected valid lift for {bname} x {gspec}"));
            lifted.validate().unwrap();
            assert_eq!(lifted.n, base.n_base * grp.order());
            assert!(lifted.is_connected());
            if bname == "petersen_10" {
                let (c4, _) = count_c4_c8_all(&lifted);
                assert_eq!(c4, 0, "Any simple lift of Petersen must be C4-free!");
            }
        }
    }

    #[test]
    fn test_voltage_optimizer_finds_c4_free_lift() {
        let cfg = VoltageSearchConfig {
            base_name: "petersen_10".to_string(),
            group_spec: "Z6".to_string(),
            threads: 2,
            restarts: 2,
            time_budget_secs: 0.5,
            max_evals_per_chain: 500,
            c8_threshold: 2,
            l3_node_budget: 10_000,
            min_component_size: 48,
            candidate_dir: None,
            seed: 42,
        };
        let res = optimize_voltage(&cfg).unwrap();
        assert!(res.found_valid);
        assert_eq!(res.n, 60);
        assert_eq!(res.c4, 0);
        let g = res.graph.unwrap();
        g.validate().unwrap();
        assert!(g.is_connected());
    }
}
