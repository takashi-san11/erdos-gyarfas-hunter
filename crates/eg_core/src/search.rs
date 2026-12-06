//! Multi-threaded Simulated Annealing + Guided Local Search (GLS) engine using `rayon`.
//!
//! Operates strictly in cascade:
//! - Level 1: Exact incremental C4 + C8 via 2-switches (with periodic 3-switches to escape local minima).
//! - Level 2: Exact incremental C16 via 7+8 MITM activated only when `c4 == 0 && c8 <= c8_threshold`,
//!   augmented with periodic C16-edge hotness targeting to drive C16 all the way to 0.
//! - Level 3: Lazy witness search for C32, C64, C128 activated only when `c4 == 0 && c8 == 0 && c16 == 0`,
//!   updating GLS edge penalties (with periodic evaporation) and biasing subsequent 2-switches toward
//!   penalized witness edges, with full bottleneck telemetry.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cycles::{
    apply_and_delta_c3_c4_c8_two_switch, apply_and_delta_c3_to_c8_two_switch,
    apply_and_delta_c4_c8_two_switch, count_c16_all, count_c16_through_edge, count_c3_all,
    count_c3_to_c8_all, count_c4_c8_all, find_long_cycle_witness, Scratchpad,
};
use crate::graph::{canonical_edge, CubicGraph};
use crate::verifier::{save_candidate_to_dir, verify_graph, VerificationReport};

/// Configuration for a parallel SA + GLS local search campaign.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchConfig {
    pub n: usize,
    /// Number of worker threads (0 = Rayon default / all available cores).
    pub threads: usize,
    /// Number of independent chains to run in parallel.
    pub restarts: usize,
    /// Wall-clock time budget per chain in seconds (0.0 = use `max_steps` only).
    pub time_budget_secs: f64,
    /// Hard cap on evaluated moves per chain (0 = unlimited while within `time_budget_secs`).
    pub max_steps: u64,
    /// Level-2 activation threshold: exact C16 runs only when `c4 == 0 && c8 <= c8_threshold`
    /// (and `c3 == 0` when `forbid_c3` is enabled).
    pub c8_threshold: u64,
    /// If true, strongly penalizes triangles (`w_c3 = 10_000`, same priority as C4) and
    /// requires `C3 == 0` (girth >= 5) before entering Level 2/3.
    pub forbid_c3: bool,
    /// Node budget for Level-3 lazy witness DFS (per power-of-2 length).
    pub l3_node_budget: u64,
    /// Initial annealing temperature.
    pub t_start: f64,
    /// Minimum annealing temperature for fine C16/L3 descent.
    pub t_end: f64,
    /// Cooling period in evaluated moves when no time/step cap is set.
    pub cool_cycle_steps: u64,
    /// Base probability of proposing a 3-switch instead of a 2-switch (boosted on stagnation).
    pub three_switch_prob: f64,
    /// GLS penalty added to each edge of a discovered Level-3 witness cycle.
    pub gls_weight_inc: f64,
    /// Multiplicative evaporation applied to all GLS edge weights periodically.
    pub gls_evaporation: f64,
    /// Probability of biasing edge `e1` toward penalized/hot edges when weights are non-zero.
    pub gls_bias_prob: f64,
    /// Minimum allowed connected component size (reject any component `<= min_component_size`).
    pub min_component_size: usize,
    /// Directory where verified `C4=0, C8=0, C16=0` candidates are immediately saved (`None` disables).
    pub candidate_dir: Option<String>,
    /// Base PRNG seed.
    pub seed: u64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            n: 64,
            threads: 0,
            restarts: 4,
            time_budget_secs: 5.0,
            max_steps: 0,
            c8_threshold: 2,
            forbid_c3: false,
            l3_node_budget: 50_000,
            t_start: 1_500.0,
            t_end: 8.0,
            cool_cycle_steps: 120_000,
            three_switch_prob: 0.005,
            gls_weight_inc: 4.0,
            gls_evaporation: 0.90,
            gls_bias_prob: 0.70,
            min_component_size: 48,
            candidate_dir: Some("results/candidates".to_string()),
            seed: 42,
        }
    }
}

/// Summary of the best graph discovered by a single chain or across a campaign.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchCandidate {
    pub graph: CubicGraph,
    pub graph6: String,
    pub n: usize,
    pub girth: usize,
    pub c3: u64,
    pub c4: u64,
    pub c8: u64,
    pub c16: Option<u64>,
    pub witness_len: Option<usize>,
    pub min_forbidden_cycle_len: usize,
    pub energy: f64,
    pub is_potential_counterexample: bool,
    pub chain_id: usize,
}

/// Bottleneck telemetry accumulated across all worker threads.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SearchTelemetry {
    pub l2_time_secs: f64,
    pub l3_time_secs: f64,
    pub l3_witness_c32: u64,
    pub l3_witness_c64: u64,
    pub l3_witness_c128: u64,
    pub l3_zero_witness: u64,
    pub l3_neutral_c16_zero_moves: u64,
    pub l3_escapes_to_c16_pos: u64,
}

/// Aggregate result returned by a multi-start parallel search run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResult {
    pub best: SearchCandidate,
    pub chain_bests: Vec<SearchCandidate>,
    pub total_moves_evaluated: u64,
    pub total_moves_accepted: u64,
    pub total_l2_evals: u64,
    pub total_l3_evals: u64,
    pub c4_c8_c16_free_hits: u64,
    pub elapsed_secs: f64,
    pub moves_per_sec: f64,
    pub saved_files: Vec<String>,
    pub telemetry: SearchTelemetry,
}

/// Lexicographic quality key: smaller is strictly better.
/// Priority: (eff_c3 + c4, c4, c8, c16_or_max, neg_min_forbidden, neg_girth) packed as 5-tuple
/// `(eff_c3_plus_c4, c8, c16_or_max, neg_min_forbidden, neg_girth)`.
#[inline(always)]
fn candidate_rank_key(
    c3: u64,
    c4: u64,
    c8: u64,
    c16: Option<u64>,
    witness_len: Option<usize>,
    girth: usize,
    forbid_c3: bool,
) -> (u64, u64, u64, i64, i64) {
    let eff_primary = if forbid_c3 { c3 + c4 } else { c4 };
    let c16_val = c16.unwrap_or(u64::MAX);
    let min_forb = if c4 > 0 {
        4i64
    } else if c8 > 0 {
        8i64
    } else if c16_val > 0 {
        16i64
    } else {
        witness_len.map(|w| w as i64).unwrap_or(10_000)
    };
    (eff_primary, c8, c16_val, -min_forb, -(girth as i64))
}

#[inline(always)]
fn min_forbidden_from_counts(
    c4: u64,
    c8: u64,
    c16: Option<u64>,
    witness_len: Option<usize>,
) -> usize {
    if c4 > 0 {
        4
    } else if c8 > 0 {
        8
    } else if c16.unwrap_or(1) > 0 {
        16
    } else {
        witness_len.unwrap_or(0)
    }
}

#[inline(always)]
fn long_cycle_base_penalty(witness_len: Option<usize>) -> f64 {
    match witness_len {
        Some(32) => 50.0,
        Some(64) => 25.0,
        Some(128) => 10.0,
        Some(_) => 5.0,
        None => 0.0,
    }
}

#[inline(always)]
fn passes_connectivity(g: &CubicGraph, min_comp_size: usize) -> bool {
    if g.n <= min_comp_size {
        g.is_connected()
    } else {
        g.min_component_size() > min_comp_size
    }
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
fn sample_weighted_edge(weights: &[f64], weight_sum: f64, rng: &mut SmallRng) -> usize {
    if weight_sum <= 1e-9 {
        return fast_range(rng, weights.len());
    }
    let mut target = fast_f64(rng) * weight_sum;
    for (i, &w) in weights.iter().enumerate() {
        target -= w;
        if target <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

struct SharedState {
    best_rank: (u64, u64, u64, i64, i64),
    saved_files: Vec<String>,
    saved_counter: u64,
}

struct ChainStats {
    best: SearchCandidate,
    moves_evaluated: u64,
    moves_accepted: u64,
    l2_evals: u64,
    l3_evals: u64,
    c4_c8_c16_free_hits: u64,
    telemetry: SearchTelemetry,
}

/// Refreshes per-edge exact C16 participation counts (used to focus 2-switches on the remaining
/// C16 cycles when `0 < cur_c16 <= 100`).
fn refresh_c16_hot_edges(
    g: &CubicGraph,
    scratch: &mut Scratchpad,
    hot_weights: &mut [f64],
) -> f64 {
    let mut sum = 0.0f64;
    for (idx, &(u, v)) in g.edges.iter().enumerate() {
        let c = count_c16_through_edge(g, u, v, None, scratch) as f64;
        hot_weights[idx] = c;
        sum += c;
    }
    sum
}

/// Runs a single SA + GLS chain starting from `initial_graph`.
fn run_single_chain(
    chain_id: usize,
    mut g: CubicGraph,
    cfg: &SearchConfig,
    stop_flag: &AtomicBool,
    shared: &Mutex<SharedState>,
) -> ChainStats {
    let mut rng = SmallRng::seed_from_u64(
        cfg.seed
            .wrapping_add((chain_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    );
    let mut scratch = Scratchpad::new();
    let m = g.num_edges();

    let mut cur_c3 = count_c3_all(&g);
    let (mut cur_c4, mut cur_c8) = count_c4_c8_all(&g);
    let mut in_l2 = (!cfg.forbid_c3 || cur_c3 == 0) && cur_c4 == 0 && cur_c8 <= cfg.c8_threshold;
    let mut cur_c16: u64 = if in_l2 {
        count_c16_all(&g, &mut scratch)
    } else {
        0
    };
    let mut cur_witness_len: Option<usize> = if in_l2 && cur_c8 == 0 && cur_c16 == 0 {
        find_long_cycle_witness(&g, &mut scratch, cfg.l3_node_budget, rng.next_u64())
    } else {
        None
    };

    // GLS edge penalties indexed by edge slot `0..m` (Level 3 witness targeting)
    let mut gls_weights = vec![0.0f64; m];
    let mut gls_weight_sum = 0.0f64;
    let mut gls_hits_since_evap: u32 = 0;

    // C16 edge hotness weights (Level 2 fine-descent targeting when 0 < cur_c16 <= 100)
    let mut c16_hot_weights = vec![0.0f64; m];
    let mut c16_hot_sum = 0.0f64;
    let mut l2_evals_since_hot_refresh: u64 = 0;

    let mut cur_l3_pen = if in_l2 && cur_c8 == 0 && cur_c16 == 0 {
        long_cycle_base_penalty(cur_witness_len)
    } else {
        0.0
    };

    let init_girth = g.girth();
    let mut best_rank = candidate_rank_key(
        cur_c3,
        cur_c4,
        cur_c8,
        if in_l2 { Some(cur_c16) } else { None },
        cur_witness_len,
        init_girth,
        cfg.forbid_c3,
    );
    let mut best_graph = g.clone();
    let mut best_c3 = cur_c3;
    let mut best_c4 = cur_c4;
    let mut best_c8 = cur_c8;
    let mut best_c16 = if in_l2 { Some(cur_c16) } else { None };
    let mut best_witness = cur_witness_len;
    let mut best_girth = init_girth;
    let mut best_potential_ce = false;

    let mut moves_evaluated: u64 = 0;
    let mut moves_accepted: u64 = 0;
    let mut l2_evals: u64 = 0;
    let mut l3_evals: u64 = 0;
    let mut c4_c8_c16_free_hits: u64 = 0;
    let mut steps_since_best: u64 = 0;
    let mut telemetry = SearchTelemetry::default();

    let start_time = Instant::now();
    let deadline = if cfg.time_budget_secs > 0.0 {
        Some(start_time + Duration::from_secs_f64(cfg.time_budget_secs))
    } else {
        None
    };

    let log_ratio = (cfg.t_end.max(1e-3) / cfg.t_start.max(1e-3)).ln();
    let mut temp = cfg.t_start;

    // Handle initial seed already at (C3=0 if forbid_c3), C4=C8=C16=0
    if (!cfg.forbid_c3 || cur_c3 == 0) && cur_c4 == 0 && cur_c8 == 0 && in_l2 && cur_c16 == 0 {
        c4_c8_c16_free_hits += 1;
        record_l3_witness(&mut telemetry, cur_witness_len);
        let rep = handle_c4_c8_c16_free(
            &g,
            chain_id,
            cur_witness_len.is_none(),
            cfg,
            shared,
            stop_flag,
        );
        cur_l3_pen = long_cycle_base_penalty(rep.witness_len);
        best_witness = rep.witness_len;
        best_potential_ce = rep.is_potential_counterexample;
        best_rank = candidate_rank_key(
            cur_c3,
            0,
            0,
            Some(0),
            rep.witness_len,
            rep.girth,
            cfg.forbid_c3,
        );
        // Seed GLS weights directly from the initial witness so Level-3 runs immediately target it!
        if let Some(ref w_edges) = rep.witness_edges {
            for &ec in w_edges {
                if let Some(e_idx) = g.edges.iter().position(|&e| e == ec) {
                    gls_weights[e_idx] += cfg.gls_weight_inc;
                    gls_weight_sum += cfg.gls_weight_inc;
                }
            }
        }
    }

    loop {
        if (moves_evaluated & 1023) == 0 {
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            let now = Instant::now();
            if let Some(dl) = deadline {
                if now >= dl {
                    break;
                }
            }
            if cfg.max_steps > 0 && moves_evaluated >= cfg.max_steps {
                break;
            }

            let cycle_len = cfg.cool_cycle_steps.max(300_000) as f64;
            let phase = ((moves_evaluated as f64) % cycle_len) / cycle_len;
            if in_l2 && (!cfg.forbid_c3 || cur_c3 == 0) && cur_c4 == 0 && cur_c8 == 0 {
                if cur_c16 == 0 {
                    let l3_hi = 75.0f64;
                    let l3_lo = 15.0f64;
                    temp = l3_hi * ((l3_lo / l3_hi).ln() * phase).exp();
                } else {
                    let l2_hi = if cur_c16 <= 15 {
                        68.0
                    } else if cur_c16 <= 30 {
                        110.0
                    } else {
                        240.0
                    };
                    let l2_lo = cfg.t_end.max(2.0);
                    temp = l2_hi * ((l2_lo / l2_hi).ln() * phase).exp();
                }
            } else {
                temp = cfg.t_start * (log_ratio * phase).exp();
            }
        }

        let hot_refresh_period = if cur_c16 <= 20 { 600 } else { 2_500 };
        if in_l2
            && (!cfg.forbid_c3 || cur_c3 == 0)
            && cur_c4 == 0
            && cur_c8 == 0
            && cur_c16 > 0
            && cur_c16 <= 100
            && (c16_hot_sum <= 0.0 || l2_evals_since_hot_refresh >= hot_refresh_period)
        {
            let t_hot = Instant::now();
            c16_hot_sum = refresh_c16_hot_edges(&g, &mut scratch, &mut c16_hot_weights);
            telemetry.l2_time_secs += t_hot.elapsed().as_secs_f64();
            l2_evals_since_hot_refresh = 0;
        }

        let eff_three_prob = if steps_since_best > 30_000 {
            (cfg.three_switch_prob * 3.0).min(0.04)
        } else {
            cfg.three_switch_prob
        };

        let move_roll = fast_f64(&mut rng);
        let do_three = eff_three_prob > 0.0 && move_roll < eff_three_prob;
        let do_double_two = !do_three
            && in_l2
            && (!cfg.forbid_c3 || cur_c3 == 0)
            && cur_c4 == 0
            && cur_c8 == 0
            && cur_c16 > 0
            && cur_c16 <= 15
            && move_roll < (eff_three_prob + 0.08);
        let was_at_c16_zero =
            in_l2 && (!cfg.forbid_c3 || cur_c3 == 0) && cur_c4 == 0 && cur_c8 == 0 && cur_c16 == 0;

        let pick_e1 = |rng: &mut SmallRng| -> usize {
            if gls_weight_sum > 1e-6 && fast_f64(rng) < cfg.gls_bias_prob {
                sample_weighted_edge(&gls_weights, gls_weight_sum, rng)
            } else if in_l2
                && (!cfg.forbid_c3 || cur_c3 == 0)
                && cur_c4 == 0
                && cur_c8 == 0
                && cur_c16 > 0
                && cur_c16 <= 100
                && c16_hot_sum > 0.0
                && fast_f64(rng) < 0.80
            {
                sample_weighted_edge(&c16_hot_weights, c16_hot_sum, rng)
            } else {
                fast_range(rng, m)
            }
        };

        if do_double_two {
            // Atomic hot-C16-targeted double 2-switch (escapes C16=1..5 local traps across C4/C8 barriers!)
            let e1 = pick_e1(&mut rng);
            let e2 = fast_range(&mut rng, m);
            let f1 = (rng.next_u32() & 1) != 0;
            if g.is_trivial_triangle_swap_edges(e1, e2, f1) {
                continue;
            }
            let Some(u1) = g.two_switch(e1, e2, f1) else {
                continue;
            };
            let e3 = pick_e1(&mut rng);
            let e4 = fast_range(&mut rng, m);
            let f2 = (rng.next_u32() & 1) != 0;
            if g.is_trivial_triangle_swap_edges(e3, e4, f2) {
                g.undo_two_switch(&u1);
                continue;
            }
            let Some(u2) = g.two_switch(e3, e4, f2) else {
                g.undo_two_switch(&u1);
                continue;
            };
            moves_evaluated += 1;
            steps_since_best += 1;
            let new_c3 = if cfg.forbid_c3 { count_c3_all(&g) } else { 0 };
            if new_c3 > 0 {
                g.undo_two_switch(&u2);
                g.undo_two_switch(&u1);
                continue;
            }
            let (new_c4, new_c8) = count_c4_c8_all(&g);
            if new_c4 > 0 || new_c8 > 0 || !passes_connectivity(&g, cfg.min_component_size) {
                g.undo_two_switch(&u2);
                g.undo_two_switch(&u1);
                continue;
            }
            l2_evals += 1;
            l2_evals_since_hot_refresh += 1;
            let t_l2 = Instant::now();
            let new_c16 = count_c16_all(&g, &mut scratch);
            telemetry.l2_time_secs += t_l2.elapsed().as_secs_f64();

            let mut new_witness_len = None;
            let mut new_l3_pen = 0.0f64;
            if new_c16 == 0 {
                l3_evals += 1;
                let t_l3 = Instant::now();
                new_witness_len = find_long_cycle_witness(
                    &g,
                    &mut scratch,
                    cfg.l3_node_budget,
                    rng.next_u64(),
                );
                telemetry.l3_time_secs += t_l3.elapsed().as_secs_f64();
                record_l3_witness(&mut telemetry, new_witness_len);
                new_l3_pen = long_cycle_base_penalty(new_witness_len);
            }
            let d16 = new_c16 as i64 - cur_c16 as i64;
            let delta_e = 100.0 * (d16 as f64) + (new_l3_pen - cur_l3_pen);
            if new_c16 == 0 || delta_e <= 0.0 || fast_f64(&mut rng) < (-delta_e / temp).exp() {
                moves_accepted += 1;
                for &ei in &[u1.e1_idx, u1.e2_idx, u2.e1_idx, u2.e2_idx] {
                    gls_weight_sum -= gls_weights[ei];
                    gls_weights[ei] = 0.0;
                    c16_hot_sum -= c16_hot_weights[ei];
                    c16_hot_weights[ei] = 0.0;
                }
                if gls_weight_sum < 0.0 {
                    gls_weight_sum = 0.0;
                }
                if c16_hot_sum < 0.0 {
                    c16_hot_sum = 0.0;
                }
                if cfg.forbid_c3 {
                    cur_c3 = 0;
                }
                cur_c4 = 0;
                cur_c8 = 0;
                cur_c16 = new_c16;
                cur_witness_len = new_witness_len;
                cur_l3_pen = new_l3_pen;
            } else {
                g.undo_two_switch(&u2);
                g.undo_two_switch(&u1);
                continue;
            }
        } else if do_three {
            let e1 = pick_e1(&mut rng);
            let e2 = if in_l2
                && (!cfg.forbid_c3 || cur_c3 == 0)
                && cur_c4 == 0
                && cur_c8 == 0
                && cur_c16 > 0
                && cur_c16 <= 15
                && c16_hot_sum > 0.0
                && fast_f64(&mut rng) < 0.50
            {
                sample_weighted_edge(&c16_hot_weights, c16_hot_sum, &mut rng)
            } else {
                fast_range(&mut rng, m)
            };
            let e3 = fast_range(&mut rng, m);
            let mask = (rng.next_u32() & 7) as u8;

            if let Some(undo3) = g.three_switch(e1, e2, e3, mask) {
                moves_evaluated += 1;
                steps_since_best += 1;

                let new_c3 = if cfg.forbid_c3 { count_c3_all(&g) } else { 0 };
                let (new_c4, new_c8) = count_c4_c8_all(&g);
                let new_in_l2 =
                    (!cfg.forbid_c3 || new_c3 == 0) && new_c4 == 0 && new_c8 <= cfg.c8_threshold;

                let mut new_c16 = 0u64;
                let mut new_witness_len = None;
                let mut new_l3_pen = 0.0f64;

                let d3 = if cfg.forbid_c3 {
                    new_c3 as i64 - cur_c3 as i64
                } else {
                    0
                };
                let d4 = new_c4 as i64 - cur_c4 as i64;
                let d8 = new_c8 as i64 - cur_c8 as i64;

                let accept = if !in_l2 && new_in_l2 {
                    passes_connectivity(&g, cfg.min_component_size)
                } else if in_l2 && new_in_l2 {
                    l2_evals += 1;
                    l2_evals_since_hot_refresh += 1;
                    let t_l2 = Instant::now();
                    new_c16 = count_c16_all(&g, &mut scratch);
                    telemetry.l2_time_secs += t_l2.elapsed().as_secs_f64();

                    let d16 = new_c16 as i64 - cur_c16 as i64;
                    if new_c8 == 0 && new_c16 == 0 {
                        l3_evals += 1;
                        let t_l3 = Instant::now();
                        new_witness_len = find_long_cycle_witness(
                            &g,
                            &mut scratch,
                            cfg.l3_node_budget,
                            rng.next_u64(),
                        );
                        telemetry.l3_time_secs += t_l3.elapsed().as_secs_f64();
                        record_l3_witness(&mut telemetry, new_witness_len);
                        new_l3_pen = long_cycle_base_penalty(new_witness_len);
                    }
                    let delta_e = 10_000.0 * (d3 as f64)
                        + 10_000.0 * (d4 as f64)
                        + 1_000.0 * (d8 as f64)
                        + 100.0 * (d16 as f64)
                        + (new_l3_pen - cur_l3_pen);
                    (delta_e <= 0.0 || fast_f64(&mut rng) < (-delta_e / temp).exp())
                        && passes_connectivity(&g, cfg.min_component_size)
                } else {
                    let delta_e = 10_000.0 * (d3 as f64)
                        + 10_000.0 * (d4 as f64)
                        + 1_000.0 * (d8 as f64);
                    (delta_e <= 0.0 || fast_f64(&mut rng) < (-delta_e / temp).exp())
                        && passes_connectivity(&g, cfg.min_component_size)
                };

                if accept {
                    moves_accepted += 1;
                    for &ei in &[undo3.e1_idx, undo3.e2_idx, undo3.e3_idx] {
                        gls_weight_sum -= gls_weights[ei];
                        gls_weights[ei] = 0.0;
                        c16_hot_sum -= c16_hot_weights[ei];
                        c16_hot_weights[ei] = 0.0;
                    }
                    if gls_weight_sum < 0.0 {
                        gls_weight_sum = 0.0;
                    }
                    if c16_hot_sum < 0.0 {
                        c16_hot_sum = 0.0;
                    }

                    if cfg.forbid_c3 {
                        cur_c3 = new_c3;
                    }
                    cur_c4 = new_c4;
                    cur_c8 = new_c8;
                    if !in_l2 && new_in_l2 {
                        l2_evals += 1;
                        let t_l2 = Instant::now();
                        cur_c16 = count_c16_all(&g, &mut scratch);
                        telemetry.l2_time_secs += t_l2.elapsed().as_secs_f64();
                        in_l2 = true;
                        c16_hot_sum = 0.0;
                        if cur_c8 == 0 && cur_c16 == 0 {
                            l3_evals += 1;
                            let t_l3 = Instant::now();
                            cur_witness_len = find_long_cycle_witness(
                                &g,
                                &mut scratch,
                                cfg.l3_node_budget,
                                rng.next_u64(),
                            );
                            telemetry.l3_time_secs += t_l3.elapsed().as_secs_f64();
                            record_l3_witness(&mut telemetry, cur_witness_len);
                            cur_l3_pen = long_cycle_base_penalty(cur_witness_len);
                        } else {
                            cur_witness_len = None;
                            cur_l3_pen = 0.0;
                        }
                    } else if new_in_l2 {
                        cur_c16 = new_c16;
                        cur_witness_len = new_witness_len;
                        cur_l3_pen = new_l3_pen;
                    } else {
                        in_l2 = false;
                        cur_c16 = 0;
                        c16_hot_sum = 0.0;
                        cur_witness_len = None;
                        cur_l3_pen = 0.0;
                    }
                } else {
                    g.undo_three_switch(&undo3);
                    continue;
                }
            } else {
                continue;
            }
        } else {
            // ---- HOT PATH: 2-switch ----
            let e1 = pick_e1(&mut rng);
            let e2 = fast_range(&mut rng, m);
            let flip = (rng.next_u32() & 1) != 0;
            if (!cfg.forbid_c3 || cur_c3 > 0) && g.is_trivial_triangle_swap_edges(e1, e2, flip) {
                continue;
            }

            let (undo, d3, d4, d8) = if cfg.forbid_c3 {
                let Some(res) = apply_and_delta_c3_c4_c8_two_switch(&mut g, e1, e2, flip) else {
                    continue;
                };
                res
            } else {
                let Some((u, d4, d8)) = apply_and_delta_c4_c8_two_switch(&mut g, e1, e2, flip)
                else {
                    continue;
                };
                (u, 0, d4, d8)
            };

            moves_evaluated += 1;
            steps_since_best += 1;

            let new_c3 = if cfg.forbid_c3 {
                (cur_c3 as i64 + d3) as u64
            } else {
                cur_c3
            };
            let new_c4 = (cur_c4 as i64 + d4) as u64;
            let new_c8 = (cur_c8 as i64 + d8) as u64;
            let new_in_l2 =
                (!cfg.forbid_c3 || new_c3 == 0) && new_c4 == 0 && new_c8 <= cfg.c8_threshold;

            let mut new_c16 = 0u64;
            let mut new_witness_len = None;
            let mut new_l3_pen = 0.0f64;
            let mut gls_bonus = 0.0f64;

            if gls_weight_sum > 1e-6 {
                gls_bonus = (gls_weights[undo.e1_idx] + gls_weights[undo.e2_idx]).min(80.0);
            }

            let accept = if !in_l2 && new_in_l2 {
                passes_connectivity(&g, cfg.min_component_size)
            } else if in_l2 && new_in_l2 {
                l2_evals += 1;
                l2_evals_since_hot_refresh += 1;
                let t_l2 = Instant::now();
                let (a, b, c, d) = (undo.a, undo.b, undo.c, undo.d);
                let add1 = count_c16_through_edge(&g, a, c, None, &mut scratch);
                let add2 = count_c16_through_edge(&g, b, d, Some((a, c)), &mut scratch);
                g.undo_two_switch(&undo);
                let rem1 = count_c16_through_edge(&g, a, b, None, &mut scratch);
                let rem2 = count_c16_through_edge(&g, c, d, Some((a, b)), &mut scratch);
                g.apply_two_switch(&undo);
                telemetry.l2_time_secs += t_l2.elapsed().as_secs_f64();

                let d16 = (add1 as i64 + add2 as i64) - (rem1 as i64 + rem2 as i64);
                new_c16 = (cur_c16 as i64 + d16) as u64;

                if new_c8 == 0 && new_c16 == 0 {
                    l3_evals += 1;
                    let t_l3 = Instant::now();
                    new_witness_len = find_long_cycle_witness(
                        &g,
                        &mut scratch,
                        cfg.l3_node_budget,
                        rng.next_u64(),
                    );
                    telemetry.l3_time_secs += t_l3.elapsed().as_secs_f64();
                    record_l3_witness(&mut telemetry, new_witness_len);
                    new_l3_pen = long_cycle_base_penalty(new_witness_len);
                }

                let delta_e = 10_000.0 * (d3 as f64)
                    + 10_000.0 * (d4 as f64)
                    + 1_000.0 * (d8 as f64)
                    + 100.0 * (d16 as f64)
                    + (new_l3_pen - cur_l3_pen)
                    - gls_bonus;
                (delta_e <= 0.0 || fast_f64(&mut rng) < (-delta_e / temp).exp())
                    && passes_connectivity(&g, cfg.min_component_size)
            } else {
                let delta_e = 10_000.0 * (d3 as f64)
                    + 10_000.0 * (d4 as f64)
                    + 1_000.0 * (d8 as f64)
                    - gls_bonus;
                (delta_e <= 0.0 || fast_f64(&mut rng) < (-delta_e / temp).exp())
                    && passes_connectivity(&g, cfg.min_component_size)
            };

            if accept {
                moves_accepted += 1;
                gls_weight_sum -= gls_weights[undo.e1_idx] + gls_weights[undo.e2_idx];
                gls_weights[undo.e1_idx] = 0.0;
                gls_weights[undo.e2_idx] = 0.0;
                if gls_weight_sum < 0.0 {
                    gls_weight_sum = 0.0;
                }
                c16_hot_sum -= c16_hot_weights[undo.e1_idx] + c16_hot_weights[undo.e2_idx];
                c16_hot_weights[undo.e1_idx] = 0.0;
                c16_hot_weights[undo.e2_idx] = 0.0;
                if c16_hot_sum < 0.0 {
                    c16_hot_sum = 0.0;
                }

                cur_c3 = new_c3;
                cur_c4 = new_c4;
                cur_c8 = new_c8;
                if !in_l2 && new_in_l2 {
                    l2_evals += 1;
                    let t_l2 = Instant::now();
                    cur_c16 = count_c16_all(&g, &mut scratch);
                    telemetry.l2_time_secs += t_l2.elapsed().as_secs_f64();
                    in_l2 = true;
                    c16_hot_sum = 0.0;
                    if cur_c8 == 0 && cur_c16 == 0 {
                        l3_evals += 1;
                        let t_l3 = Instant::now();
                        cur_witness_len = find_long_cycle_witness(
                            &g,
                            &mut scratch,
                            cfg.l3_node_budget,
                            rng.next_u64(),
                        );
                        telemetry.l3_time_secs += t_l3.elapsed().as_secs_f64();
                        record_l3_witness(&mut telemetry, cur_witness_len);
                        cur_l3_pen = long_cycle_base_penalty(cur_witness_len);
                    } else {
                        cur_witness_len = None;
                        cur_l3_pen = 0.0;
                    }
                } else if new_in_l2 {
                    cur_c16 = new_c16;
                    cur_witness_len = new_witness_len;
                    cur_l3_pen = new_l3_pen;
                } else {
                    in_l2 = false;
                    cur_c16 = 0;
                    c16_hot_sum = 0.0;
                    cur_witness_len = None;
                    cur_l3_pen = 0.0;
                }
            } else {
                g.undo_two_switch(&undo);
                continue;
            }
        }

        // Track Level-3 transition telemetry (did we stay at C16=0 or escape back into C16>0?)
        if was_at_c16_zero {
            if in_l2 && (!cfg.forbid_c3 || cur_c3 == 0) && cur_c4 == 0 && cur_c8 == 0 && cur_c16 == 0
            {
                telemetry.l3_neutral_c16_zero_moves += 1;
            } else {
                telemetry.l3_escapes_to_c16_pos += 1;
            }
        }

        // ---- Post-acceptance GLS update & record/candidate tracking ----
        if in_l2 && (!cfg.forbid_c3 || cur_c3 == 0) && cur_c4 == 0 && cur_c8 == 0 && cur_c16 == 0 {
            c4_c8_c16_free_hits += 1;

            if cur_witness_len.is_some() && scratch.witness_len > 0 {
                let wlen = scratch.witness_len;
                for i in 0..wlen {
                    let e_canon = canonical_edge(
                        scratch.witness_verts[i],
                        scratch.witness_verts[(i + 1) % wlen],
                    );
                    if let Some(e_idx) = g.edges.iter().position(|&e| e == e_canon) {
                        gls_weights[e_idx] += cfg.gls_weight_inc;
                        gls_weight_sum += cfg.gls_weight_inc;
                    }
                }
                gls_hits_since_evap += 1;
                if gls_hits_since_evap >= 16 {
                    gls_hits_since_evap = 0;
                    gls_weight_sum = 0.0;
                    for w in &mut gls_weights {
                        *w *= cfg.gls_evaporation;
                        gls_weight_sum += *w;
                    }
                }
            }

            let cur_girth = g.girth();
            let prelim_rank = candidate_rank_key(
                cur_c3,
                0,
                0,
                Some(0),
                cur_witness_len,
                cur_girth,
                cfg.forbid_c3,
            );
            let should_verify = cur_witness_len.is_none() || prelim_rank < best_rank;

            if should_verify {
                let rep = handle_c4_c8_c16_free(
                    &g,
                    chain_id,
                    cur_witness_len.is_none(),
                    cfg,
                    shared,
                    stop_flag,
                );
                if let Some(ref w_edges) = rep.witness_edges {
                    for &ec in w_edges {
                        if let Some(e_idx) = g.edges.iter().position(|&e| e == ec) {
                            gls_weights[e_idx] += cfg.gls_weight_inc * 2.0;
                            gls_weight_sum += cfg.gls_weight_inc * 2.0;
                        }
                    }
                }
                let rep_c3 = count_c3_all(&g);
                let verified_rank = candidate_rank_key(
                    rep_c3,
                    rep.c4,
                    rep.c8,
                    Some(rep.c16),
                    rep.witness_len,
                    rep.girth,
                    cfg.forbid_c3,
                );
                if verified_rank < best_rank {
                    best_rank = verified_rank;
                    best_graph = g.clone();
                    best_c3 = rep_c3;
                    best_c4 = rep.c4;
                    best_c8 = rep.c8;
                    best_c16 = Some(rep.c16);
                    best_witness = rep.witness_len;
                    best_girth = rep.girth;
                    best_potential_ce = rep.is_potential_counterexample;
                    steps_since_best = 0;
                }
            }
        } else {
            let cur_c16_opt = if in_l2 { Some(cur_c16) } else { None };
            let eff_primary = if cfg.forbid_c3 {
                cur_c3 + cur_c4
            } else {
                cur_c4
            };
            let quick_key = (eff_primary, cur_c8, cur_c16_opt.unwrap_or(u64::MAX));
            let best_quick = (best_rank.0, best_rank.1, best_rank.2);
            if quick_key <= best_quick {
                let cur_girth = g.girth();
                let r = candidate_rank_key(
                    cur_c3,
                    cur_c4,
                    cur_c8,
                    cur_c16_opt,
                    None,
                    cur_girth,
                    cfg.forbid_c3,
                );
                if r < best_rank {
                    best_rank = r;
                    best_graph = g.clone();
                    best_c3 = cur_c3;
                    best_c4 = cur_c4;
                    best_c8 = cur_c8;
                    best_c16 = cur_c16_opt;
                    best_witness = None;
                    best_girth = cur_girth;
                    best_potential_ce = false;
                    steps_since_best = 0;
                }
            }
        }
    }

    if best_c16.is_none()
        && (!cfg.forbid_c3 || best_c3 == 0)
        && best_c4 == 0
        && best_c8 <= cfg.c8_threshold
    {
        best_c16 = Some(count_c16_all(&best_graph, &mut scratch));
    }

    // Ensure reported C3 is exact even when forbid_c3 == false
    best_c3 = count_c3_all(&best_graph);

    let min_forb = min_forbidden_from_counts(best_c4, best_c8, best_c16, best_witness);
    let c3_pen = if cfg.forbid_c3 {
        10_000.0 * (best_c3 as f64)
    } else {
        0.0
    };
    let energy = c3_pen
        + 10_000.0 * (best_c4 as f64)
        + 1_000.0 * (best_c8 as f64)
        + 100.0 * (best_c16.unwrap_or(0) as f64)
        + long_cycle_base_penalty(best_witness);

    let best = SearchCandidate {
        graph6: best_graph.to_graph6(),
        n: best_graph.n,
        graph: best_graph,
        girth: best_girth,
        c3: best_c3,
        c4: best_c4,
        c8: best_c8,
        c16: best_c16,
        witness_len: best_witness,
        min_forbidden_cycle_len: min_forb,
        energy,
        is_potential_counterexample: best_potential_ce,
        chain_id,
    };

    ChainStats {
        best,
        moves_evaluated,
        moves_accepted,
        l2_evals,
        l3_evals,
        c4_c8_c16_free_hits,
        telemetry,
    }
}

#[inline(always)]
fn record_l3_witness(t: &mut SearchTelemetry, w: Option<usize>) {
    match w {
        Some(32) => t.l3_witness_c32 += 1,
        Some(64) => t.l3_witness_c64 += 1,
        Some(128) => t.l3_witness_c128 += 1,
        None => t.l3_zero_witness += 1,
        Some(_) => {}
    }
}

fn handle_c4_c8_c16_free(
    g: &CubicGraph,
    chain_id: usize,
    deep: bool,
    cfg: &SearchConfig,
    shared: &Mutex<SharedState>,
    stop_flag: &AtomicBool,
) -> VerificationReport {
    let (seeds, budget) = if deep { (64, 250_000) } else { (16, 80_000) };
    let rep = verify_graph(g, seeds, budget);
    if !rep.is_c4_c8_c16_free {
        return rep;
    }

    let rep_c3 = count_c3_all(g);
    let rank = candidate_rank_key(
        rep_c3,
        rep.c4,
        rep.c8,
        Some(rep.c16),
        rep.witness_len,
        rep.girth,
        cfg.forbid_c3,
    );
    let mut guard = shared.lock().unwrap();
    let is_new_best = rank < guard.best_rank;
    if is_new_best || rep.is_potential_counterexample {
        if is_new_best {
            guard.best_rank = rank;
        }
        if let Some(ref dir) = cfg.candidate_dir {
            guard.saved_counter += 1;
            let prefix = if cfg.forbid_c3 && rep_c3 == 0 {
                "tf_cand"
            } else {
                "cand"
            };
            let tag = if rep.is_potential_counterexample {
                format!(
                    "COUNTEREXAMPLE_n{}_g{}_c{}_{}",
                    g.n, rep.girth, chain_id, guard.saved_counter
                )
            } else {
                format!(
                    "{}_n{}_minC{}_g{}_c{}_{}",
                    prefix,
                    g.n,
                    rep.witness_len.unwrap_or(0),
                    rep.girth,
                    chain_id,
                    guard.saved_counter
                )
            };
            if let Ok((jp, gp)) = save_candidate_to_dir(g, &rep, Path::new(dir), &tag) {
                guard.saved_files.push(jp.to_string_lossy().into_owned());
                guard.saved_files.push(gp.to_string_lossy().into_owned());
            }
        }
        if rep.is_potential_counterexample {
            stop_flag.store(true, Ordering::Relaxed);
        }
    }
    rep
}

/// Launches a multi-start parallel SA + GLS search campaign via `rayon`.
pub fn run_parallel_search(
    cfg: &SearchConfig,
    seed_graphs: &[CubicGraph],
) -> Result<SearchResult, String> {
    if !(4..=256).contains(&cfg.n) || cfg.n % 2 != 0 {
        return Err(format!("cfg.n must be even in [4, 256], got {}", cfg.n));
    }
    let restarts = cfg.restarts.max(1);

    let mut init_graphs = Vec::with_capacity(restarts);
    for i in 0..restarts {
        if !seed_graphs.is_empty() {
            let sg = &seed_graphs[i % seed_graphs.len()];
            if sg.n != cfg.n {
                return Err(format!(
                    "seed graph size {} does not match cfg.n {}",
                    sg.n, cfg.n
                ));
            }
            init_graphs.push(sg.clone());
        } else {
            let mut rng = SmallRng::seed_from_u64(
                cfg.seed
                    .wrapping_add((i as u64).wrapping_mul(0x517c_c1b7_2722_0a95)),
            );
            init_graphs.push(CubicGraph::random_connected(cfg.n, &mut rng)?);
        }
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Mutex::new(SharedState {
        best_rank: (u64::MAX, u64::MAX, u64::MAX, i64::MAX, i64::MAX),
        saved_files: Vec::new(),
        saved_counter: 0,
    }));

    let wall_start = Instant::now();

    let run_work = || {
        init_graphs
            .into_par_iter()
            .enumerate()
            .map(|(cid, g)| run_single_chain(cid, g, cfg, &stop_flag, &shared))
            .collect::<Vec<_>>()
    };

    let stats_vec = if cfg.threads > 0 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .build()
            .map_err(|e| format!("failed to build rayon pool: {e}"))?;
        pool.install(run_work)
    } else {
        run_work()
    };

    let elapsed_secs = wall_start.elapsed().as_secs_f64().max(1e-9);

    let mut total_moves_evaluated = 0u64;
    let mut total_moves_accepted = 0u64;
    let mut total_l2_evals = 0u64;
    let mut total_l3_evals = 0u64;
    let mut c4_c8_c16_free_hits = 0u64;
    let mut telemetry = SearchTelemetry::default();
    let mut chain_bests = Vec::with_capacity(stats_vec.len());

    for st in stats_vec {
        total_moves_evaluated += st.moves_evaluated;
        total_moves_accepted += st.moves_accepted;
        total_l2_evals += st.l2_evals;
        total_l3_evals += st.l3_evals;
        c4_c8_c16_free_hits += st.c4_c8_c16_free_hits;
        telemetry.l2_time_secs += st.telemetry.l2_time_secs;
        telemetry.l3_time_secs += st.telemetry.l3_time_secs;
        telemetry.l3_witness_c32 += st.telemetry.l3_witness_c32;
        telemetry.l3_witness_c64 += st.telemetry.l3_witness_c64;
        telemetry.l3_witness_c128 += st.telemetry.l3_witness_c128;
        telemetry.l3_zero_witness += st.telemetry.l3_zero_witness;
        telemetry.l3_neutral_c16_zero_moves += st.telemetry.l3_neutral_c16_zero_moves;
        telemetry.l3_escapes_to_c16_pos += st.telemetry.l3_escapes_to_c16_pos;
        chain_bests.push(st.best);
    }

    chain_bests.sort_by_key(|c| {
        candidate_rank_key(
            c.c3,
            c.c4,
            c.c8,
            c.c16,
            c.witness_len,
            c.girth,
            cfg.forbid_c3,
        )
    });

    let best = chain_bests[0].clone();
    let saved_files = shared.lock().unwrap().saved_files.clone();

    Ok(SearchResult {
        best,
        chain_bests,
        total_moves_evaluated,
        total_moves_accepted,
        total_l2_evals,
        total_l3_evals,
        c4_c8_c16_free_hits,
        elapsed_secs,
        moves_per_sec: (total_moves_evaluated as f64) / elapsed_secs,
        saved_files,
        telemetry,
    })
}

// ============================================================================
// High-girth cubic graph builder (minimizes C3..C8 incrementally via 2-switches)
// ============================================================================

/// Result of searching for a high-girth cubic graph of order `n` (target girth up to 9).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HighGirthResult {
    pub graph: CubicGraph,
    pub graph6: String,
    pub n: usize,
    pub girth: usize,
    pub short_cycles: [u64; 6], // [C3, C4, C5, C6, C7, C8]
    pub total_moves: u64,
    pub elapsed_secs: f64,
}

/// Parallel SA search minimizing exact `[C3, C4, C5, C6, C7, C8]` (up to `target_girth - 1`)
/// to build a cubic graph of girth `>= target_girth` (up to `target_girth = 9`).
pub fn search_high_girth_cubic(
    n: usize,
    target_girth: usize,
    threads: usize,
    restarts: usize,
    time_budget_secs: f64,
    seed: u64,
) -> Result<HighGirthResult, String> {
    if !(4..=256).contains(&n) || n % 2 != 0 {
        return Err(format!("n must be even in [4, 256], got {n}"));
    }
    if !(4..=9).contains(&target_girth) {
        return Err(format!("target_girth must be in [4, 9], got {target_girth}"));
    }

    let max_idx = target_girth - 3; // exclusive upper bound in [C3..C8] (for girth 9 => 6 = all 0..6)
    let weights: [f64; 6] = [1000.0, 500.0, 250.0, 100.0, 30.0, 10.0];
    let stop_flag = Arc::new(AtomicBool::new(false));
    let wall_start = Instant::now();
    let deadline = wall_start + Duration::from_secs_f64(time_budget_secs.max(0.1));
    let restarts = restarts.max(1);

    let run_work = || {
        (0..restarts)
            .into_par_iter()
            .map(|cid| {
                let mut rng = SmallRng::seed_from_u64(
                    seed.wrapping_add((cid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );
                let mut g = CubicGraph::random_connected(n, &mut rng).unwrap();
                let mut counts = count_c3_to_c8_all(&g);
                let m = g.num_edges();

                let eval_e = |c: &[u64; 6]| -> f64 {
                    let mut s = 0.0;
                    for k in 0..max_idx {
                        s += weights[k] * (c[k] as f64);
                    }
                    s
                };

                let mut cur_e = eval_e(&counts);
                let mut best_g = g.clone();
                let mut best_counts = counts;
                let mut best_e = cur_e;
                let mut moves = 0u64;

                let t_start = 80.0f64;
                let t_end = 0.5f64;
                let log_ratio = (t_end / t_start).ln();
                let mut temp = t_start;

                while !stop_flag.load(Ordering::Relaxed) {
                    if (moves & 1023) == 0 {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let phase = ((moves % 300_000) as f64) / 300_000.0;
                        temp = t_start * (log_ratio * phase).exp();
                    }

                    let e1 = fast_range(&mut rng, m);
                    let e2 = fast_range(&mut rng, m);
                    let flip = (rng.next_u32() & 1) != 0;

                    let Some((undo, delta)) = apply_and_delta_c3_to_c8_two_switch(&mut g, e1, e2, flip)
                    else {
                        continue;
                    };
                    moves += 1;

                    let mut de = 0.0;
                    for k in 0..max_idx {
                        de += weights[k] * (delta[k] as f64);
                    }

                    if (de <= 0.0 || fast_f64(&mut rng) < (-de / temp).exp()) && g.is_connected() {
                        for k in 0..6 {
                            counts[k] = (counts[k] as i64 + delta[k]) as u64;
                        }
                        cur_e += de;
                        if cur_e < best_e {
                            best_e = cur_e;
                            best_counts = counts;
                            best_g = g.clone();
                            if (0..max_idx).all(|k| counts[k] == 0) {
                                stop_flag.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                    } else {
                        g.undo_two_switch(&undo);
                    }
                }

                (best_e, best_g, best_counts, moves)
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
    let total_moves: u64 = outs.iter().map(|o| o.3).sum();
    let (_, best_g, best_counts, _) = outs
        .into_iter()
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        .unwrap();

    let girth = best_g.girth();
    let graph6 = best_g.to_graph6();

    Ok(HighGirthResult {
        graph: best_g,
        graph6,
        n,
        girth,
        short_cycles: best_counts,
        total_moves,
        elapsed_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sa_gls_drives_c4_c8_to_zero_on_n50_and_n64() {
        for &n in &[50usize, 64usize] {
            let cfg = SearchConfig {
                n,
                threads: 2,
                restarts: 2,
                time_budget_secs: 2.5,
                max_steps: 0,
                c8_threshold: 2,
                l3_node_budget: 20_000,
                candidate_dir: None,
                seed: 1000 + n as u64,
                ..SearchConfig::default()
            };
            let res = run_parallel_search(&cfg, &[]).unwrap();
            res.best.graph.validate().unwrap();
            assert!(res.best.graph.is_connected());
            assert_eq!(res.best.c4, 0);
            assert_eq!(res.best.c8, 0);
            assert_eq!(count_c4_c8_all(&res.best.graph), (res.best.c4, res.best.c8));
            assert!(res.total_moves_evaluated > 50_000);
        }
    }

    #[test]
    fn test_truncate_high_girth_guarantees_c4_c8_c16_zero() {
        // Build a girth>=9 cubic graph on n=64 (fast!), truncate to n=192, verify C4=C8=C16=0
        let hg = search_high_girth_cubic(64, 9, 2, 4, 5.0, 42).unwrap();
        assert!(hg.girth >= 9, "expected girth >= 9 on n=64, got {}", hg.girth);
        let trunc = hg.graph.truncate_cubic().unwrap();
        trunc.validate().unwrap();
        assert_eq!(trunc.n, 192);
        assert!(trunc.is_connected());
        assert_eq!(count_c4_c8_all(&trunc), (0, 0));
        let mut scratch = Scratchpad::new();
        assert_eq!(count_c16_all(&trunc, &mut scratch), 0);
    }

    #[test]
    fn test_forbid_c3_maintains_girth5_and_throughput() {
        let cfg = SearchConfig {
            n: 64,
            threads: 2,
            restarts: 2,
            time_budget_secs: 2.5,
            max_steps: 0,
            c8_threshold: 2,
            forbid_c3: true,
            l3_node_budget: 20_000,
            candidate_dir: None,
            seed: 10_064,
            ..SearchConfig::default()
        };
        let res = run_parallel_search(&cfg, &[]).unwrap();
        res.best.graph.validate().unwrap();
        assert!(res.best.graph.is_connected());
        assert_eq!(res.best.c3, 0, "forbid_c3 must achieve C3 == 0");
        assert_eq!(res.best.c4, 0, "forbid_c3 must achieve C4 == 0");
        assert_eq!(res.best.c8, 0, "forbid_c3 must achieve C8 == 0");
        assert!(res.best.girth >= 5, "expected girth >= 5, got {}", res.best.girth);
        assert_eq!(count_c3_all(&res.best.graph), 0);
        assert_eq!(count_c4_c8_all(&res.best.graph), (0, 0));
        assert!(
            res.moves_per_sec > 30_000.0,
            "expected high throughput in forbid_c3 mode, got {:.0} moves/s",
            res.moves_per_sec
        );
    }
}
