//! Spectral algebraic connectivity (`lambda_2`, Fiedler value & vector) via zero-allocation
//! Lanczos tridiagonalization + Sturm-sequence bisection, plus Fiedler-guided SA on the
//! strict `C4 = C8 = C16 = 0` manifold.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bitset::BitSet256;
use crate::bridge::BridgeBlock;
use crate::cycles::{
    apply_and_delta_c4_c8_two_switch, count_c16_all, count_c16_through_edge, count_c4_c8_all,
    fast_c32_c64_pressure, find_cycle_witness_of_length_counted, Scratchpad,
};
use crate::graph::{analyze_cuts_on_adj, CubicGraph, InternalCutStats};
use crate::verifier::{save_candidate_to_dir, verify_graph};

pub const LANCZOS_MAX_K: usize = 36;

/// Pre-allocated zero-allocation workspace for Lanczos Fiedler computation.
pub struct LanczosScratch {
    q: [[f64; 256]; LANCZOS_MAX_K],
    w: [f64; 256],
    alpha: [f64; LANCZOS_MAX_K],
    beta: [f64; LANCZOS_MAX_K],
    y: [f64; LANCZOS_MAX_K],
    pub fiedler: [f64; 256],
}

impl Default for LanczosScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl LanczosScratch {
    pub fn new() -> Self {
        Self {
            q: [[0.0; 256]; LANCZOS_MAX_K],
            w: [0.0; 256],
            alpha: [0.0; LANCZOS_MAX_K],
            beta: [0.0; LANCZOS_MAX_K],
            y: [0.0; LANCZOS_MAX_K],
            fiedler: [0.0; 256],
        }
    }
}

/// Counts eigenvalues strictly `< x` of symmetric tridiagonal `(alpha[0..m], beta[0..m-1])`
/// via Sturm sequence.
#[inline(always)]
fn sturm_count_lt(alpha: &[f64], beta: &[f64], m: usize, x: f64) -> usize {
    let mut count = 0usize;
    let mut d = alpha[0] - x;
    if d < 0.0 {
        count += 1;
    }
    for i in 1..m {
        let b2 = beta[i - 1] * beta[i - 1];
        let denom = if d.abs() < 1e-30 {
            if d >= 0.0 {
                1e-30
            } else {
                -1e-30
            }
        } else {
            d
        };
        d = (alpha[i] - x) - b2 / denom;
        if d < 0.0 {
            count += 1;
        }
    }
    count
}

/// Solves `(T - shift * I) x = rhs` for symmetric tridiagonal `T` (`m x m`) using
/// Gaussian elimination with partial pivoting (numerically safe even for singular/decoupled `T`).
fn solve_tridiag_pivoted(
    alpha: &[f64],
    beta: &[f64],
    m: usize,
    shift: f64,
    rhs: &[f64],
    out: &mut [f64],
) {
    let mut diag = [0.0f64; LANCZOS_MAX_K];
    let mut sup1 = [0.0f64; LANCZOS_MAX_K];
    let mut sup2 = [0.0f64; LANCZOS_MAX_K];
    let mut b = [0.0f64; LANCZOS_MAX_K];

    for i in 0..m {
        diag[i] = alpha[i] - shift;
        sup1[i] = if i + 1 < m { beta[i] } else { 0.0 };
        sup2[i] = 0.0;
        b[i] = rhs[i];
    }

    for i in 0..(m - 1) {
        let sub = beta[i];
        if sub.abs() > diag[i].abs() {
            // Pivot row i and row i+1
            let d_next = diag[i + 1];
            let s1_next = sup1[i + 1];
            let b_next = b[i + 1];

            let old_d = diag[i];
            let old_s1 = sup1[i];
            let old_b = b[i];

            diag[i] = sub;
            sup1[i] = d_next;
            sup2[i] = s1_next;
            b[i] = b_next;

            let factor = old_d / diag[i];
            diag[i + 1] = old_s1 - factor * sup1[i];
            sup1[i + 1] = -factor * sup2[i];
            b[i + 1] = old_b - factor * b[i];
        } else {
            let piv = if diag[i].abs() < 1e-18 {
                if diag[i] >= 0.0 {
                    1e-18
                } else {
                    -1e-18
                }
            } else {
                diag[i]
            };
            let factor = sub / piv;
            diag[i + 1] -= factor * sup1[i];
            b[i + 1] -= factor * b[i];
        }
    }

    // Back substitution
    for i in (0..m).rev() {
        let mut s = b[i];
        if i + 1 < m {
            s -= sup1[i] * out[i + 1];
        }
        if i + 2 < m {
            s -= sup2[i] * out[i + 2];
        }
        let piv = if diag[i].abs() < 1e-18 {
            if diag[i] >= 0.0 {
                1e-18
            } else {
                -1e-18
            }
        } else {
            diag[i]
        };
        out[i] = s / piv;
    }
}

/// Computes the algebraic connectivity `lambda_2` (second smallest Laplacian eigenvalue) and
/// writes the corresponding unit Fiedler vector into `scratch.fiedler[0..real_n]`.
///
/// Works on both `CubicGraph` (`real_n == g.n`) and `BridgeBlock.inner` (`real_n == n_b`,
/// ignoring dummy leaf `>= real_n`). Zero heap allocations; `steps` typically `28..34`.
pub fn compute_fiedler(
    g: &CubicGraph,
    real_n: usize,
    steps: usize,
    scratch: &mut LanczosScratch,
) -> f64 {
    if real_n <= 1 {
        return 0.0;
    }
    let m_target = steps.min(LANCZOS_MAX_K - 1).min(real_n - 1).max(1);
    let inv_n = 1.0 / (real_n as f64);

    // Deterministic irrational-phase initial vector orthogonal to 1
    let mut sum = 0.0f64;
    for i in 0..real_n {
        let fi = (i + 1) as f64;
        let val = (fi * 1.618_033_988_749_895 + fi * fi * 0.137_193_7).sin();
        scratch.q[0][i] = val;
        sum += val;
    }
    let mean = sum * inv_n;
    let mut norm2 = 0.0f64;
    for i in 0..real_n {
        scratch.q[0][i] -= mean;
        norm2 += scratch.q[0][i] * scratch.q[0][i];
    }
    let inv_norm = 1.0 / norm2.sqrt().max(1e-30);
    for i in 0..real_n {
        scratch.q[0][i] *= inv_norm;
    }

    let mut actual_m = 0usize;
    let dummy = real_n as u16;

    for j in 0..m_target {
        // w = L * q[j]
        for u in 0..real_n {
            let mut deg = 0.0f64;
            let mut nb_sum = 0.0f64;
            for &v in &g.adj[u] {
                if v < dummy {
                    deg += 1.0;
                    nb_sum += scratch.q[j][v as usize];
                }
            }
            scratch.w[u] = deg * scratch.q[j][u] - nb_sum;
        }

        // alpha[j] = q[j]^T w
        let mut aj = 0.0f64;
        for i in 0..real_n {
            aj += scratch.q[j][i] * scratch.w[i];
        }
        scratch.alpha[j] = aj;

        // Three-term update
        let prev_b = if j > 0 { scratch.beta[j - 1] } else { 0.0 };
        for i in 0..real_n {
            let mut val = scratch.w[i] - aj * scratch.q[j][i];
            if j > 0 {
                val -= prev_b * scratch.q[j - 1][i];
            }
            scratch.w[i] = val;
        }

        // Full reorthogonalization against 1 and q[0..=j] (2 passes when needed for DGKS accuracy)
        for pass in 0..2 {
            let mut s = 0.0f64;
            for i in 0..real_n {
                s += scratch.w[i];
            }
            let mu = s * inv_n;
            for i in 0..real_n {
                scratch.w[i] -= mu;
            }
            let mut max_proj = 0.0f64;
            for k in 0..=j {
                let mut dot = 0.0f64;
                for i in 0..real_n {
                    dot += scratch.q[k][i] * scratch.w[i];
                }
                if dot.abs() > max_proj {
                    max_proj = dot.abs();
                }
                for i in 0..real_n {
                    scratch.w[i] -= dot * scratch.q[k][i];
                }
            }
            if pass == 0 && max_proj < 1e-6 {
                break;
            }
        }

        let mut wn2 = 0.0f64;
        for i in 0..real_n {
            wn2 += scratch.w[i] * scratch.w[i];
        }
        let b = wn2.sqrt();
        actual_m = j + 1;

        if j + 1 >= m_target {
            break;
        }

        if b < 1e-10 {
            // Invariant subspace reached: decouple block and restart with orthogonal deterministic vector
            scratch.beta[j] = 0.0;
            let mut found_restart = false;
            for attempt in 0..3 {
                let seed_k = (j + 2 + attempt * 7) as f64;
                let mut s = 0.0f64;
                for i in 0..real_n {
                    let fi = (i + 1) as f64;
                    let val = (fi * (2.718_281_828 + 0.19 * seed_k) + fi * fi * 0.071 * seed_k).cos();
                    scratch.w[i] = val;
                    s += val;
                }
                let mu = s * inv_n;
                for i in 0..real_n {
                    scratch.w[i] -= mu;
                }
                for _ in 0..2 {
                    for k in 0..=j {
                        let mut dot = 0.0f64;
                        for i in 0..real_n {
                            dot += scratch.q[k][i] * scratch.w[i];
                        }
                        for i in 0..real_n {
                            scratch.w[i] -= dot * scratch.q[k][i];
                        }
                    }
                }
                let mut rn2 = 0.0f64;
                for i in 0..real_n {
                    rn2 += scratch.w[i] * scratch.w[i];
                }
                let rn = rn2.sqrt();
                if rn > 1e-8 {
                    let inv_rn = 1.0 / rn;
                    for i in 0..real_n {
                        scratch.q[j + 1][i] = scratch.w[i] * inv_rn;
                    }
                    found_restart = true;
                    break;
                }
            }
            if !found_restart {
                break;
            }
        } else {
            scratch.beta[j] = b;
            let inv_b = 1.0 / b;
            for i in 0..real_n {
                scratch.q[j + 1][i] = scratch.w[i] * inv_b;
            }
        }
    }

    // Bisection via Sturm sequence to get smallest eigenvalue of T in [0.0, 6.0]
    let mut lo = 0.0f64;
    let mut hi = 6.0f64;
    for _ in 0..34 {
        let mid = 0.5 * (lo + hi);
        if sturm_count_lt(&scratch.alpha, &scratch.beta, actual_m, mid) >= 1 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lam2 = 0.5 * (lo + hi);

    // Extract Fiedler eigenvector via 3 steps of pivoted shifted inverse iteration on T
    let mut rhs = [0.0f64; LANCZOS_MAX_K];
    let mut sol = [0.0f64; LANCZOS_MAX_K];
    for i in 0..actual_m {
        rhs[i] = 1.0 + 0.13 * ((i + 1) as f64).sin();
    }
    let shift = (lam2 - 1e-6).max(-1e-6);
    for _ in 0..3 {
        solve_tridiag_pivoted(&scratch.alpha, &scratch.beta, actual_m, shift, &rhs, &mut sol);
        let mut n2 = 0.0f64;
        for i in 0..actual_m {
            n2 += sol[i] * sol[i];
        }
        let inv = 1.0 / n2.sqrt().max(1e-30);
        for i in 0..actual_m {
            rhs[i] = sol[i] * inv;
        }
    }
    scratch.y[..actual_m].copy_from_slice(&rhs[..actual_m]);

    // Reconstruct Fiedler vector in vertex space: fiedler = Q * y
    for i in 0..real_n {
        let mut acc = 0.0f64;
        for j in 0..actual_m {
            acc += scratch.y[j] * scratch.q[j][i];
        }
        scratch.fiedler[i] = acc;
    }
    // Enforce exact zero mean and unit norm
    let mut fsum = 0.0f64;
    for i in 0..real_n {
        fsum += scratch.fiedler[i];
    }
    let fmean = fsum * inv_n;
    let mut fn2 = 0.0f64;
    for i in 0..real_n {
        scratch.fiedler[i] -= fmean;
        fn2 += scratch.fiedler[i] * scratch.fiedler[i];
    }
    let finv = 1.0 / fn2.sqrt().max(1e-30);
    for i in 0..real_n {
        scratch.fiedler[i] *= finv;
    }

    lam2
}

/// Convenience one-shot Fiedler `lambda_2` computation for any `CubicGraph` or `BridgeBlock`.
pub fn fiedler_lambda2(g: &CubicGraph, real_n: usize) -> f64 {
    let mut scratch = Box::new(LanczosScratch::new());
    compute_fiedler(g, real_n, 34, &mut scratch)
}

// ============================================================================
// Phase 7/8: Spectral (lambda_2) + C64 pressure SA on C16 <= max_c16_tunnel
// with O(1) anti-trivial-triangle-swap filter
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralSearchConfig {
    pub is_bridge_block: bool,
    pub real_n: usize,
    pub threads: usize,
    pub restarts: usize,
    pub time_budget_secs: f64,
    pub w_lambda2: f64,
    pub w_l3: f64,
    /// Dedicated weight on C64 micro-thermometer penalty at C16 == 0 (Phase 8 Mission 3).
    pub w_c64: f64,
    /// Maximum allowed C16 during controlled tunneling (`0` = strict manifold, `4` = tunnel C16<=4).
    pub max_c16_tunnel: u64,
    /// Energy penalty per C16 cycle while tunneling (`cur_c16 * c16_tunnel_penalty`).
    pub c16_tunnel_penalty: f64,
    pub t_start: f64,
    pub t_end: f64,
    pub fiedler_bias_prob: f64,
    pub lanczos_steps: usize,
    pub l3_node_budget: u64,
    pub candidate_dir: Option<String>,
    pub seed: u64,
}

impl Default for SpectralSearchConfig {
    fn default() -> Self {
        Self {
            is_bridge_block: false,
            real_n: 82,
            threads: 2,
            restarts: 2,
            time_budget_secs: 30.0,
            w_lambda2: 1000.0,
            w_l3: 0.0,
            w_c64: 1.0,
            max_c16_tunnel: 4,
            c16_tunnel_penalty: 8.0,
            t_start: 14.0,
            t_end: 1.0,
            fiedler_bias_prob: 0.55,
            lanczos_steps: 28,
            l3_node_budget: 60_000,
            candidate_dir: Some("results/candidates".to_string()),
            seed: 8001,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectralSearchResult {
    pub is_bridge_block: bool,
    pub real_n: usize,
    pub cubic_n: usize,
    /// Best `C16 == 0` graph by lowest `lambda_2` encountered (or fallback seed if none).
    pub best_graph6: String,
    pub best_block_edges: Vec<(u16, u16)>,
    /// Best `C16 == 0` graph by lowest C64 pressure (`hits64`, then highest `mean64`).
    pub best_c64_graph6: String,
    pub best_c64_lambda2: f64,
    pub best_c64_mean64: f64,
    pub final_chain_graph6s: Vec<String>,
    pub final_chain_block_edges: Vec<Vec<(u16, u16)>>,
    pub init_lambda2: f64,
    pub best_lambda2: f64,
    pub final_min_lambda2: f64,
    pub best_cuts: InternalCutStats,
    pub is_potential_counterexample: bool,
    pub found_c64_zero: bool,
    pub total_moves_evaluated: u64,
    pub total_l2_evals: u64,
    pub l3_neutral_c16_zero_moves: u64,
    pub c16_tunnel_moves: u64,
    pub distinct_c16_zero_states: usize,
    pub distinct_c16_zero_spectra: usize,
    pub trivial_tri_swaps_filtered: u64,
    pub elapsed_secs: f64,
    pub neutral_moves_per_sec: f64,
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
    if sum <= 1e-12 {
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

/// Zero-allocation BFS connectivity check on vertices `0..real_n`.
#[inline]
fn is_connected_real(g: &CubicGraph, real_n: usize) -> bool {
    let dummy = real_n as u16;
    let mut vis = BitSet256::empty();
    let mut q = [0u16; 256];
    let (mut h, mut t) = (0usize, 0usize);
    vis.set(0);
    q[t] = 0;
    t += 1;
    while h < t {
        let u = q[h];
        h += 1;
        for &v in &g.adj[u as usize] {
            if v < dummy && !vis.contains(v as usize) {
                vis.set(v as usize);
                q[t] = v;
                t += 1;
            }
        }
    }
    t == real_n
}

fn to_export_cubic(g: &CubicGraph, is_bridge: bool, real_n: usize) -> Result<CubicGraph, String> {
    if is_bridge {
        let blk = BridgeBlock::from_edges(real_n, &g.edges)?;
        blk.double_with_bridge()
    } else {
        Ok(g.clone())
    }
}

/// Deterministic order-independent 64-bit hash of the canonical edge set (zero heap alloc).
#[inline]
fn hash_edge_set(edges: &[(u16, u16)]) -> u64 {
    let mut acc1 = 0u64;
    let mut acc2 = 0u64;
    for &(u, v) in edges {
        let key = ((u as u64) << 16) | (v as u64);
        let h = key
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(27)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        acc1 = acc1.wrapping_add(h);
        acc2 ^= h.rotate_left(13);
    }
    acc1 ^ acc2.rotate_left(31)
}

/// Zero-allocation focused C64 micro-thermometer (k trials, budget nodes/trial).
/// Returns `(hits64, mean64_nodes, pen64)`.
#[inline]
fn fast_c64_pressure(
    g: &CubicGraph,
    scratch: &mut Scratchpad,
    k_trials: usize,
    budget64: u64,
    seed: u64,
) -> (usize, f64, f64) {
    let mut hits = 0usize;
    let mut sum_nodes = 0u64;
    for t in 0..k_trials {
        let s = seed.wrapping_add((t as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        let (found, used) = find_cycle_witness_of_length_counted(g, 64, scratch, budget64, s);
        sum_nodes += used;
        if found {
            hits += 1;
        }
    }
    let mean = sum_nodes as f64 / (k_trials.max(1) as f64);
    let pen = if hits == 0 {
        0.0
    } else {
        (60.0 / (mean + 2.0).ln()) + 6.0 * (hits as f64)
    };
    (hits, mean, pen)
}

/// Runs parallel Fiedler-guided SA on `C4 = C8 = 0, C16 <= cfg.max_c16_tunnel` minimizing
/// `E = w_lambda2 * lambda_2 + c16_tunnel_penalty * C16 + w_c64 * pen64 + w_l3 * l3_pen`,
/// with the O(1) anti-trivial-triangle-swap filter active on every 2-switch.
pub fn run_spectral_c16_zero_search(
    cfg: &SpectralSearchConfig,
    seed_graphs: &[CubicGraph],
) -> Result<SpectralSearchResult, String> {
    use std::collections::HashSet;

    if seed_graphs.is_empty() {
        return Err("seed_graphs must be non-empty".to_string());
    }
    let restarts = cfg.restarts.max(1);
    let mut init_graphs = Vec::with_capacity(restarts);
    let mut init_c16s = Vec::with_capacity(restarts);
    for i in 0..restarts {
        let g = seed_graphs[i % seed_graphs.len()].clone();
        if !is_connected_real(&g, cfg.real_n) {
            return Err("seed graph is not connected on 0..real_n".to_string());
        }
        let (c4, c8) = count_c4_c8_all(&g);
        let mut sc = Scratchpad::new();
        let c16 = count_c16_all(&g, &mut sc);
        if c4 != 0 || c8 != 0 || c16 > cfg.max_c16_tunnel {
            return Err(format!(
                "seed graph must satisfy C4=0, C8=0, C16<={}, got C4={c4}, C8={c8}, C16={c16}",
                cfg.max_c16_tunnel
            ));
        }
        init_graphs.push(g);
        init_c16s.push(c16);
    }

    let init_lambda2 = fiedler_lambda2(&init_graphs[0], cfg.real_n);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let saved_files_shared: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let wall_start = Instant::now();
    let deadline = wall_start + Duration::from_secs_f64(cfg.time_budget_secs.max(0.1));
    let real_n = cfg.real_n;
    let need_c32 = real_n >= 32;
    let need_c64 = real_n >= 64;

    let run_work = || {
        init_graphs
            .into_par_iter()
            .zip(init_c16s.into_par_iter())
            .enumerate()
            .map(|(cid, (mut g, init_c16))| {
                let mut rng = SmallRng::seed_from_u64(
                    cfg.seed
                        .wrapping_add((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );
                let mut scratch = Scratchpad::new();
                let mut lscratch = Box::new(LanczosScratch::new());
                let m = g.num_edges();

                let mut cur_c16 = init_c16;
                let mut cur_lam2 = compute_fiedler(&g, real_n, cfg.lanczos_steps, &mut lscratch);
                let mut cur_fvec = lscratch.fiedler;

                let (mut cur_c64_hits, mut cur_c64_mean, mut cur_c64_pen) =
                    if cur_c16 == 0 && cfg.w_c64 > 0.0 && need_c64 {
                        fast_c64_pressure(&g, &mut scratch, 4, 12_000, rng.next_u64())
                    } else {
                        (4, 0.0, 20.0)
                    };
                let mut cur_l3_pen = if cur_c16 == 0 && cfg.w_l3 > 0.0 && need_c32 {
                    fast_c32_c64_pressure(&g, &mut scratch, need_c64, 2, 2_500, 4_000, rng.next_u64())
                        .total_penalty
                } else {
                    0.0
                };
                let mut cur_energy = cfg.w_lambda2 * cur_lam2
                    + cfg.c16_tunnel_penalty * (cur_c16 as f64)
                    + cfg.w_c64 * cur_c64_pen
                    + cfg.w_l3 * cur_l3_pen;

                let mut edge_stretch = vec![0.0f64; m];
                let refresh_stretch =
                    |g_ref: &CubicGraph, fvec: &[f64; 256], weights: &mut [f64]| -> f64 {
                        let mut s = 0.0f64;
                        for (idx, &(u, v)) in g_ref.edges.iter().enumerate() {
                            let d = fvec[u as usize] - fvec[v as usize];
                            let w = d * d + 1e-6;
                            weights[idx] = w;
                            s += w;
                        }
                        s
                    };
                let mut stretch_sum = refresh_stretch(&g, &cur_fvec, &mut edge_stretch);

                // Track distinct C16 == 0 states and distinct spectra visited
                let mut visited_states: HashSet<u64> = HashSet::new();
                let mut visited_spectra: HashSet<u64> = HashSet::new();

                // Best C16 == 0 states strictly guarded against tunnel (C16 > 0) pollution
                let mut has_c16_zero_best = cur_c16 == 0;
                let mut best_g = g.clone();
                let mut best_lam2 = if cur_c16 == 0 { cur_lam2 } else { f64::INFINITY };
                let mut best_c64_g = g.clone();
                let mut best_c64_key = if cur_c16 == 0 {
                    (cur_c64_hits, -cur_c64_mean)
                } else {
                    (usize::MAX, 0.0)
                };
                let mut best_c64_lam2 = cur_lam2;
                let mut best_c64_mean = cur_c64_mean;
                let mut best_ce = false;
                let mut found_c64_zero = false;

                if cur_c16 == 0 {
                    visited_states.insert(hash_edge_set(&g.edges));
                    visited_spectra.insert((cur_lam2 * 100_000.0).round() as u64);
                }

                let mut moves_eval = 0u64;
                let mut l2_evals = 0u64;
                let mut c16_zero_moves = 0u64;
                let mut c16_tunnel_moves = 0u64;
                let mut trivial_filtered = 0u64;

                let log_ratio = (cfg.t_end.max(1e-4) / cfg.t_start.max(1e-4)).ln();
                let mut temp = cfg.t_start;

                #[allow(clippy::too_many_arguments)]
                let eval_candidate_and_accept = |g_cand: &CubicGraph,
                                                 nc16: u64,
                                                 cur_e: f64,
                                                 cur_c64_state: (usize, f64, f64),
                                                 cur_l3_state: f64,
                                                 temp_cur: f64,
                                                 scratch: &mut Scratchpad,
                                                 lscratch: &mut LanczosScratch,
                                                 rng: &mut SmallRng|
                 -> Option<(f64, usize, f64, f64, f64, f64, bool, bool)> {
                    let nlam2 = compute_fiedler(g_cand, real_n, cfg.lanczos_steps, lscratch);
                    let tunnel_cost = cfg.c16_tunnel_penalty * (nc16 as f64);

                    if nc16 > 0 {
                        // Inside tunnel: carry previous C64/L3 penalties so tunneling is never rewarded
                        // for escaping C16 == 0, and stays ultra-fast (~25 us)
                        let ne = cfg.w_lambda2 * nlam2
                            + tunnel_cost
                            + cfg.w_c64 * cur_c64_state.2
                            + cfg.w_l3 * cur_l3_state;
                        let de = ne - cur_e;
                        if de <= 0.0 || fast_f64(rng) < (-de / temp_cur).exp() {
                            return Some((
                                nlam2,
                                cur_c64_state.0,
                                cur_c64_state.1,
                                cur_c64_state.2,
                                cur_l3_state,
                                ne,
                                false,
                                false,
                            ));
                        }
                        return None;
                    }

                    // nc16 == 0: exact evaluation on the C16 == 0 manifold!
                    let mut nh64 = cur_c64_state.0;
                    let mut nm64 = cur_c64_state.1;
                    let mut np64 = 0.0f64;
                    let mut nl3_pen = 0.0f64;
                    let mut maybe_ce = false;
                    let mut maybe_c64_zero = false;

                    // Pre-reject massive spectral jumps if neither C64 nor L3 could compensate
                    let max_possible_gain = cfg.w_c64 * cur_c64_state.2 + cfg.w_l3 * cur_l3_state;
                    if cfg.w_lambda2 * nlam2 - cur_e - max_possible_gain > 20.0 * temp_cur + 15.0 {
                        return None;
                    }

                    if cfg.w_c64 > 0.0 && need_c64 {
                        let (h64, m64, p64) =
                            fast_c64_pressure(g_cand, scratch, 4, 12_000, rng.next_u64());
                        nh64 = h64;
                        nm64 = m64;
                        np64 = p64;
                        if h64 == 0 {
                            // Deep check for genuine C64 = 0!
                            let found64 = find_cycle_witness_of_length_counted(
                                g_cand,
                                64,
                                scratch,
                                cfg.l3_node_budget,
                                rng.next_u64(),
                            )
                            .0;
                            if !found64 {
                                maybe_c64_zero = true;
                                let found32 = find_cycle_witness_of_length_counted(
                                    g_cand,
                                    32,
                                    scratch,
                                    cfg.l3_node_budget,
                                    rng.next_u64(),
                                )
                                .0;
                                if !found32 {
                                    maybe_ce = true;
                                }
                            } else {
                                np64 = 2.0; // very hard C64, still exists
                            }
                        }
                    }

                    if cfg.w_l3 > 0.0 && need_c32 {
                        let jp = fast_c32_c64_pressure(
                            g_cand,
                            scratch,
                            need_c64,
                            2,
                            2_500,
                            4_000,
                            rng.next_u64(),
                        );
                        nl3_pen = jp.total_penalty;
                        if jp.hits32 == 0 && (!need_c64 || jp.hits64 == 0) {
                            let h32 = find_cycle_witness_of_length_counted(
                                g_cand,
                                32,
                                scratch,
                                cfg.l3_node_budget,
                                rng.next_u64(),
                            )
                            .0;
                            let h64 = need_c64
                                && find_cycle_witness_of_length_counted(
                                    g_cand,
                                    64,
                                    scratch,
                                    cfg.l3_node_budget,
                                    rng.next_u64(),
                                )
                                .0;
                            if !h32 && !h64 {
                                maybe_ce = true;
                            }
                        }
                    }

                    let ne = cfg.w_lambda2 * nlam2 + cfg.w_c64 * np64 + cfg.w_l3 * nl3_pen;
                    let de = ne - cur_e;
                    if maybe_ce
                        || maybe_c64_zero
                        || de <= 0.0
                        || fast_f64(rng) < (-de / temp_cur).exp()
                    {
                        Some((nlam2, nh64, nm64, np64, nl3_pen, ne, maybe_ce, maybe_c64_zero))
                    } else {
                        None
                    }
                };

                while !stop_flag.load(Ordering::Relaxed) {
                    if (moves_eval & 511) == 0 {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let frac = (now.duration_since(wall_start).as_secs_f64()
                            / cfg.time_budget_secs.max(0.1))
                        .clamp(0.0, 1.0);
                        temp = cfg.t_start * (log_ratio * frac).exp();
                    }

                    let roll = fast_f64(&mut rng);
                    let mut accepted_step: Option<(u64, f64, usize, f64, f64, f64, f64, bool, bool)> =
                        None;

                    if roll < 0.70 {
                        // Standard 2-switch (with Fiedler-cut orientation + O(1) anti-trivial-triangle filter)
                        let targeted = fast_f64(&mut rng) < cfg.fiedler_bias_prob;
                        let (e1, e2, flip) = if targeted {
                            let e1 = sample_weighted(&edge_stretch, stretch_sum, &mut rng);
                            let e2 = sample_weighted(&edge_stretch, stretch_sum, &mut rng);
                            let (a, b) = g.edges[e1];
                            let (c, d) = g.edges[e2];
                            let s1 = cur_fvec[a as usize] > cur_fvec[b as usize];
                            let s2 = cur_fvec[c as usize] > cur_fvec[d as usize];
                            let opt_flip = s1 != s2;
                            let flip = if fast_f64(&mut rng) < 0.85 {
                                opt_flip
                            } else {
                                !opt_flip
                            };
                            (e1, e2, flip)
                        } else {
                            (
                                fast_range(&mut rng, m),
                                fast_range(&mut rng, m),
                                (rng.next_u32() & 1) != 0,
                            )
                        };

                        if g.is_trivial_triangle_swap_edges(e1, e2, flip) {
                            trivial_filtered += 1;
                            continue;
                        }

                        let Some((undo, d4, d8)) =
                            apply_and_delta_c4_c8_two_switch(&mut g, e1, e2, flip)
                        else {
                            continue;
                        };
                        moves_eval += 1;
                        if d4 != 0 || d8 != 0 {
                            g.undo_two_switch(&undo);
                            continue;
                        }
                        l2_evals += 1;
                        let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);
                        let nc16 = if cur_c16 == 0 && cfg.max_c16_tunnel == 0 {
                            let add1 = count_c16_through_edge(&g, a, c, None, &mut scratch);
                            if add1 > 0 {
                                g.undo_two_switch(&undo);
                                continue;
                            }
                            let add2 = count_c16_through_edge(&g, b, d, Some((a, c)), &mut scratch);
                            if add2 > 0 {
                                g.undo_two_switch(&undo);
                                continue;
                            }
                            0
                        } else {
                            let add1 = count_c16_through_edge(&g, a, c, None, &mut scratch);
                            let add2 = count_c16_through_edge(&g, b, d, Some((a, c)), &mut scratch);
                            let rem_total = if cur_c16 == 0 {
                                0i64
                            } else {
                                g.undo_two_switch(&undo);
                                let rem1 = count_c16_through_edge(&g, a, b, None, &mut scratch);
                                let rem2 =
                                    count_c16_through_edge(&g, c, d, Some((a, b)), &mut scratch);
                                g.apply_two_switch(&undo);
                                rem1 as i64 + rem2 as i64
                            };
                            let d16 = (add1 as i64 + add2 as i64) - rem_total;
                            let v = (cur_c16 as i64 + d16) as u64;
                            if v > cfg.max_c16_tunnel {
                                g.undo_two_switch(&undo);
                                continue;
                            }
                            v
                        };

                        if !is_connected_real(&g, real_n) {
                            g.undo_two_switch(&undo);
                            continue;
                        }
                        if let Some((nlam2, nh64, nm64, np64, nl3p, ne, ce, c64z)) =
                            eval_candidate_and_accept(
                                &g,
                                nc16,
                                cur_energy,
                                (cur_c64_hits, cur_c64_mean, cur_c64_pen),
                                cur_l3_pen,
                                temp,
                                &mut scratch,
                                &mut lscratch,
                                &mut rng,
                            )
                        {
                            accepted_step =
                                Some((nc16, nlam2, nh64, nm64, np64, nl3p, ne, ce, c64z));
                        } else {
                            g.undo_two_switch(&undo);
                        }
                    } else if roll < 0.88 {
                        // Double 2-switch (with anti-trivial-triangle filter on both halves)
                        let e1 = if fast_f64(&mut rng) < cfg.fiedler_bias_prob {
                            sample_weighted(&edge_stretch, stretch_sum, &mut rng)
                        } else {
                            fast_range(&mut rng, m)
                        };
                        let e2 = fast_range(&mut rng, m);
                        let f1 = (rng.next_u32() & 1) != 0;
                        if g.is_trivial_triangle_swap_edges(e1, e2, f1) {
                            trivial_filtered += 1;
                            continue;
                        }
                        let Some(u1) = g.two_switch(e1, e2, f1) else {
                            continue;
                        };
                        let e3 = if fast_f64(&mut rng) < cfg.fiedler_bias_prob {
                            sample_weighted(&edge_stretch, stretch_sum, &mut rng)
                        } else {
                            fast_range(&mut rng, m)
                        };
                        let e4 = fast_range(&mut rng, m);
                        let f2 = (rng.next_u32() & 1) != 0;
                        if g.is_trivial_triangle_swap_edges(e3, e4, f2) {
                            trivial_filtered += 1;
                            g.undo_two_switch(&u1);
                            continue;
                        }
                        let Some(u2) = g.two_switch(e3, e4, f2) else {
                            g.undo_two_switch(&u1);
                            continue;
                        };
                        moves_eval += 1;
                        let (nc4, nc8) = count_c4_c8_all(&g);
                        if nc4 > 0 || nc8 > 0 || !is_connected_real(&g, real_n) {
                            g.undo_two_switch(&u2);
                            g.undo_two_switch(&u1);
                            continue;
                        }
                        l2_evals += 1;
                        let nc16 = count_c16_all(&g, &mut scratch);
                        if nc16 > cfg.max_c16_tunnel {
                            g.undo_two_switch(&u2);
                            g.undo_two_switch(&u1);
                            continue;
                        }
                        if let Some((nlam2, nh64, nm64, np64, nl3p, ne, ce, c64z)) =
                            eval_candidate_and_accept(
                                &g,
                                nc16,
                                cur_energy,
                                (cur_c64_hits, cur_c64_mean, cur_c64_pen),
                                cur_l3_pen,
                                temp,
                                &mut scratch,
                                &mut lscratch,
                                &mut rng,
                            )
                        {
                            accepted_step =
                                Some((nc16, nlam2, nh64, nm64, np64, nl3p, ne, ce, c64z));
                        } else {
                            g.undo_two_switch(&u2);
                            g.undo_two_switch(&u1);
                        }
                    } else {
                        // 3-switch
                        let e1 = if fast_f64(&mut rng) < cfg.fiedler_bias_prob {
                            sample_weighted(&edge_stretch, stretch_sum, &mut rng)
                        } else {
                            fast_range(&mut rng, m)
                        };
                        let e2 = fast_range(&mut rng, m);
                        let e3 = fast_range(&mut rng, m);
                        let mask = (rng.next_u32() & 7) as u8;
                        let Some(u3) = g.three_switch(e1, e2, e3, mask) else {
                            continue;
                        };
                        moves_eval += 1;
                        let (nc4, nc8) = count_c4_c8_all(&g);
                        if nc4 > 0 || nc8 > 0 || !is_connected_real(&g, real_n) {
                            g.undo_three_switch(&u3);
                            continue;
                        }
                        l2_evals += 1;
                        let nc16 = count_c16_all(&g, &mut scratch);
                        if nc16 > cfg.max_c16_tunnel {
                            g.undo_three_switch(&u3);
                            continue;
                        }
                        if let Some((nlam2, nh64, nm64, np64, nl3p, ne, ce, c64z)) =
                            eval_candidate_and_accept(
                                &g,
                                nc16,
                                cur_energy,
                                (cur_c64_hits, cur_c64_mean, cur_c64_pen),
                                cur_l3_pen,
                                temp,
                                &mut scratch,
                                &mut lscratch,
                                &mut rng,
                            )
                        {
                            accepted_step =
                                Some((nc16, nlam2, nh64, nm64, np64, nl3p, ne, ce, c64z));
                        } else {
                            g.undo_three_switch(&u3);
                        }
                    }

                    if let Some((nc16, nlam2, nh64, nm64, np64, nl3p, ne, maybe_ce, maybe_c64z)) =
                        accepted_step
                    {
                        cur_c16 = nc16;
                        cur_lam2 = nlam2;
                        cur_c64_hits = nh64;
                        cur_c64_mean = nm64;
                        cur_c64_pen = np64;
                        cur_l3_pen = nl3p;
                        cur_energy = ne;
                        cur_fvec = lscratch.fiedler;
                        stretch_sum = refresh_stretch(&g, &cur_fvec, &mut edge_stretch);

                        if cur_c16 == 0 {
                            c16_zero_moves += 1;
                            visited_states.insert(hash_edge_set(&g.edges));
                            visited_spectra.insert((cur_lam2 * 100_000.0).round() as u64);

                            if !has_c16_zero_best || cur_lam2 < best_lam2 {
                                has_c16_zero_best = true;
                                best_lam2 = cur_lam2;
                                best_g = g.clone();
                            }
                            let c64_key = (cur_c64_hits, -cur_c64_mean);
                            if c64_key.0 < best_c64_key.0
                                || (c64_key.0 == best_c64_key.0 && c64_key.1 < best_c64_key.1)
                            {
                                best_c64_key = c64_key;
                                best_c64_g = g.clone();
                                best_c64_lam2 = cur_lam2;
                                best_c64_mean = cur_c64_mean;
                            }
                            if maybe_c64z {
                                found_c64_zero = true;
                                if let Ok(exp_g) = to_export_cubic(&g, cfg.is_bridge_block, real_n) {
                                    let rep = verify_graph(&exp_g, 32, 120_000);
                                    if let Some(ref dir) = cfg.candidate_dir {
                                        let stem = format!(
                                            "C64_ZERO_{}_n{}_minC{}_g{}",
                                            if cfg.is_bridge_block { "bridge" } else { "cubic" },
                                            exp_g.n,
                                            rep.witness_len.unwrap_or(0),
                                            rep.girth
                                        );
                                        if let Ok((jp, gp)) =
                                            save_candidate_to_dir(&exp_g, &rep, Path::new(dir), &stem)
                                        {
                                            let mut guard = saved_files_shared.lock().unwrap();
                                            guard.push(jp.to_string_lossy().into_owned());
                                            guard.push(gp.to_string_lossy().into_owned());
                                        }
                                    }
                                }
                            }
                            if maybe_ce {
                                if let Ok(exp_g) = to_export_cubic(&g, cfg.is_bridge_block, real_n) {
                                    let rep = verify_graph(&exp_g, 64, 250_000);
                                    if rep.is_potential_counterexample {
                                        best_ce = true;
                                        best_lam2 = cur_lam2;
                                        best_g = g.clone();
                                        if let Some(ref dir) = cfg.candidate_dir {
                                            let stem = format!(
                                                "COUNTEREXAMPLE_spectral_{}_n{}_g{}",
                                                if cfg.is_bridge_block {
                                                    "bridge"
                                                } else {
                                                    "cubic"
                                                },
                                                exp_g.n,
                                                rep.girth
                                            );
                                            if let Ok((jp, gp)) = save_candidate_to_dir(
                                                &exp_g,
                                                &rep,
                                                Path::new(dir),
                                                &stem,
                                            ) {
                                                let mut guard = saved_files_shared.lock().unwrap();
                                                guard.push(jp.to_string_lossy().into_owned());
                                                guard.push(gp.to_string_lossy().into_owned());
                                            }
                                        }
                                        stop_flag.store(true, Ordering::Relaxed);
                                    }
                                }
                            }
                        } else {
                            c16_tunnel_moves += 1;
                        }
                    }
                }

                (
                    best_ce,
                    found_c64_zero,
                    has_c16_zero_best,
                    best_lam2,
                    best_g,
                    best_c64_key,
                    best_c64_lam2,
                    best_c64_mean,
                    best_c64_g,
                    cur_lam2,
                    g,
                    moves_eval,
                    l2_evals,
                    c16_zero_moves,
                    c16_tunnel_moves,
                    trivial_filtered,
                    visited_states,
                    visited_spectra,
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
    let total_moves: u64 = outs.iter().map(|o| o.11).sum();
    let total_l2: u64 = outs.iter().map(|o| o.12).sum();
    let total_c16_zero: u64 = outs.iter().map(|o| o.13).sum();
    let total_tunnel: u64 = outs.iter().map(|o| o.14).sum();
    let total_triv: u64 = outs.iter().map(|o| o.15).sum();
    let any_c64_zero = outs.iter().any(|o| o.1);
    let final_min_lambda2 = outs.iter().map(|o| o.9).fold(f64::INFINITY, f64::min);

    let mut all_states: HashSet<u64> = HashSet::new();
    let mut all_spectra: HashSet<u64> = HashSet::new();
    let mut final_chain_graph6s = Vec::with_capacity(outs.len());
    let mut final_chain_block_edges = Vec::with_capacity(outs.len());
    for o in &outs {
        all_states.extend(&o.16);
        all_spectra.extend(&o.17);
        let exp = to_export_cubic(&o.10, cfg.is_bridge_block, real_n)?;
        final_chain_graph6s.push(exp.to_graph6());
        final_chain_block_edges.push(o.10.edges.clone());
    }

    // Best C64 state across chains
    let best_c64_ref = outs
        .iter()
        .min_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.5 .0.cmp(&b.5 .0))
                .then_with(|| {
                    a.5 .1
                        .partial_cmp(&b.5 .1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .unwrap();
    let best_c64_exp = to_export_cubic(&best_c64_ref.8, cfg.is_bridge_block, real_n)?;
    let best_c64_graph6 = best_c64_exp.to_graph6();
    let best_c64_lambda2 = best_c64_ref.6;
    let best_c64_mean64 = best_c64_ref.7;

    // Best lambda_2 C16 == 0 state across chains
    let best = outs
        .into_iter()
        .min_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
        })
        .unwrap();

    let best_lam2_exact = fiedler_lambda2(&best.4, real_n);
    let best_cuts = analyze_cuts_on_adj(&best.4.adj, real_n, &best.4.edges);
    let best_exp = to_export_cubic(&best.4, cfg.is_bridge_block, real_n)?;
    let saved_files = saved_files_shared.lock().unwrap().clone();

    Ok(SpectralSearchResult {
        is_bridge_block: cfg.is_bridge_block,
        real_n,
        cubic_n: best_exp.n,
        best_graph6: best_exp.to_graph6(),
        best_block_edges: best.4.edges.clone(),
        best_c64_graph6,
        best_c64_lambda2,
        best_c64_mean64,
        final_chain_graph6s,
        final_chain_block_edges,
        init_lambda2,
        best_lambda2: best_lam2_exact,
        final_min_lambda2,
        best_cuts,
        is_potential_counterexample: best.0,
        found_c64_zero: any_c64_zero,
        total_moves_evaluated: total_moves,
        total_l2_evals: total_l2,
        l3_neutral_c16_zero_moves: total_c16_zero,
        c16_tunnel_moves: total_tunnel,
        distinct_c16_zero_states: all_states.len(),
        distinct_c16_zero_spectra: all_spectra.len(),
        trivial_tri_swaps_filtered: total_triv,
        elapsed_secs,
        neutral_moves_per_sec: (total_c16_zero as f64) / elapsed_secs,
        saved_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fiedler_lambda2_exact_reference_graphs() {
        // K4: Laplacian eigenvalues 0, 4, 4, 4 -> lambda_2 = 4.0
        let k4 = CubicGraph::k4();
        let l_k4 = fiedler_lambda2(&k4, k4.n);
        assert!((l_k4 - 4.0).abs() < 1e-4, "K4 lambda_2={l_k4}, expected 4.0");

        // Cube Q3: eigenvalues 0, 2(x3), 4(x3), 6 -> lambda_2 = 2.0
        let q3 = CubicGraph::cube_q3();
        let l_q3 = fiedler_lambda2(&q3, q3.n);
        assert!((l_q3 - 2.0).abs() < 1e-4, "Q3 lambda_2={l_q3}, expected 2.0");

        // Petersen: adj eigenvalues 3, 1(x5), -2(x4) -> L eigenvalues 0, 2(x5), 5(x4) -> lambda_2 = 2.0
        let pet = CubicGraph::petersen();
        let l_pet = fiedler_lambda2(&pet, pet.n);
        assert!(
            (l_pet - 2.0).abs() < 1e-4,
            "Petersen lambda_2={l_pet}, expected 2.0"
        );

        // Heawood: adj eigenvalues +-3, +-sqrt(2)(x6) -> lambda_2 = 3 - sqrt(2) ~= 1.585786
        let hea = CubicGraph::heawood();
        let l_hea = fiedler_lambda2(&hea, hea.n);
        let exp_hea = 3.0 - 2.0f64.sqrt();
        assert!(
            (l_hea - exp_hea).abs() < 1e-4,
            "Heawood lambda_2={l_hea}, expected {exp_hea}"
        );

        // Dodecahedron: adj max non-trivial = sqrt(5) -> lambda_2 = 3 - sqrt(5) ~= 0.763932
        let dod = CubicGraph::dodecahedron();
        let l_dod = fiedler_lambda2(&dod, dod.n);
        let exp_dod = 3.0 - 5.0f64.sqrt();
        assert!(
            (l_dod - exp_dod).abs() < 1e-4,
            "Dodecahedron lambda_2={l_dod}, expected {exp_dod}"
        );
    }

    #[test]
    fn test_fiedler_detects_internal_2cut_bottleneck() {
        let mut rng = SmallRng::seed_from_u64(777);
        let blk = BridgeBlock::with_internal_2cut(31, 32, &mut rng).unwrap();
        let lam2 = fiedler_lambda2(&blk.inner, blk.n_b);
        // Cheeger/Rayleigh bound for 31|32 cut of size 2: lambda_2 <= 2*(1/31 + 1/32) ~= 0.127
        assert!(
            lam2 > 0.0 && lam2 < 0.14,
            "expected small lambda_2 < 0.14 for 31|32 2-cut block, got {lam2}"
        );

        // Compare against a random expander BridgeBlock of same order 63 (typically lambda_2 > 0.25)
        let rnd = BridgeBlock::random_connected(63, &mut rng).unwrap();
        let lam2_rnd = fiedler_lambda2(&rnd.inner, rnd.n_b);
        assert!(
            lam2 < lam2_rnd,
            "expected 2-cut lambda_2 ({lam2}) < random block lambda_2 ({lam2_rnd})"
        );
    }
}
