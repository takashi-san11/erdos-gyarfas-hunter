//! Independent, simple, textbook verifier for C4, C8, C16 (exact DFS) and deep multi-seed
//! witness search for C32, C64, C128, plus JSON + graph6 candidate persistence.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bitset::BitSet256;
use crate::graph::CubicGraph;

/// Complete verification report for a cubic graph.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationReport {
    pub n: usize,
    pub girth: usize,
    pub connected: bool,
    pub c4: u64,
    pub c8: u64,
    pub c16: u64,
    pub witness_len: Option<usize>,
    pub witness_edges: Option<Vec<(u16, u16)>>,
    pub is_c4_c8_c16_free: bool,
    pub is_potential_counterexample: bool,
}

/// Independent textbook exact DFS counting all simple undirected cycles of length `k`.
///
/// Counts cycles canonically by requiring `start` to be the minimum vertex in the cycle,
/// then divides by 2 to account for the two orientations around each cycle.
pub fn count_cycles_exact_dfs(g: &CubicGraph, k: usize) -> u64 {
    if k < 3 || k > g.n {
        return 0;
    }

    let n = g.n;
    let mut dist = vec![u16::MAX; n];
    let mut queue = Vec::with_capacity(n);
    let mut total_directed: u64 = 0;

    for start in 0..n as u16 {
        // BFS distances to `start` using only vertices >= start
        dist.fill(u16::MAX);
        queue.clear();
        dist[start as usize] = 0;
        queue.push(start);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let next_d = dist[u as usize] + 1;
            if next_d as usize >= k {
                continue;
            }
            for &v in &g.adj[u as usize] {
                if v > start && dist[v as usize] == u16::MAX {
                    dist[v as usize] = next_d;
                    queue.push(v);
                }
            }
        }

        let mut visited = BitSet256::singleton(start as usize);
        exact_dfs_rec(g, start, start, 0, k, &dist, &mut visited, &mut total_directed);
    }

    debug_assert_eq!(
        total_directed % 2,
        0,
        "directed cycle count {total_directed} must be even"
    );
    total_directed / 2
}

#[allow(clippy::too_many_arguments)]
fn exact_dfs_rec(
    g: &CubicGraph,
    start: u16,
    cur: u16,
    depth: usize,
    k: usize,
    dist: &[u16],
    visited: &mut BitSet256,
    count: &mut u64,
) {
    let rem = k - depth;
    if rem == 1 {
        if g.has_edge(cur, start) {
            *count += 1;
        }
        return;
    }

    let next_rem = rem - 1;
    for &nxt in &g.adj[cur as usize] {
        if nxt > start && !visited.contains(nxt as usize) && (dist[nxt as usize] as usize) <= next_rem
        {
            visited.set(nxt as usize);
            exact_dfs_rec(g, start, nxt, depth + 1, k, dist, visited, count);
            visited.clear(nxt as usize);
        }
    }
}

/// Validates that a vertex sequence `cycle` is a genuine simple cycle of length `expected_len` in `g`.
pub fn validate_witness_cycle(g: &CubicGraph, cycle: &[u16], expected_len: usize) -> bool {
    if cycle.len() != expected_len || expected_len < 3 {
        return false;
    }
    let mut seen = BitSet256::empty();
    for i in 0..expected_len {
        let u = cycle[i];
        let v = cycle[(i + 1) % expected_len];
        if u as usize >= g.n || seen.contains(u as usize) {
            return false;
        }
        seen.set(u as usize);
        if !g.has_edge(u, v) {
            return false;
        }
    }
    true
}

/// Independent PRNG (SplitMix64) for the verifier's multi-seed search.
#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Independent multi-seed deep search for a witness cycle of length `target_len`.
pub fn deep_find_cycle_of_length(
    g: &CubicGraph,
    target_len: usize,
    seeds: usize,
    budget_per_seed: u64,
) -> Option<Vec<u16>> {
    if target_len < 3 || target_len > g.n {
        return None;
    }
    let n = g.n;
    let is_hamiltonian = target_len == n;
    let near_hamiltonian = target_len * 4 >= n * 3;
    let mut dist = vec![u16::MAX; n];
    let mut queue = Vec::with_capacity(n);

    let avail_deg = |v: u16, start: u16, visited: &BitSet256| -> u8 {
        let mut d = 0u8;
        for &w in &g.adj[v as usize] {
            if w == start || !visited.contains(w as usize) {
                d += 1;
            }
        }
        d
    };

    for s_idx in 0..seeds {
        let mut rng_state = 0xd1b5_4a32_d192_ed03u64
            ^ ((s_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((target_len as u64).wrapping_mul(0x517c_c1b7_2722_0a95));

        let start = (s_idx % n) as u16;
        // Static BFS from start
        dist.fill(u16::MAX);
        queue.clear();
        dist[start as usize] = 0;
        queue.push(start);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let nd = dist[u as usize] + 1;
            for &v in &g.adj[u as usize] {
                if dist[v as usize] == u16::MAX {
                    dist[v as usize] = nd;
                    queue.push(v);
                }
            }
        }

        let mut path = vec![0u16; target_len];
        let mut nbrs_stack = vec![[0u16; 3]; target_len];
        let mut deg_stack = vec![0u8; target_len];
        let mut idx_stack = vec![0u8; target_len];
        let mut visited = BitSet256::singleton(start as usize);

        path[0] = start;
        let mut s_nbrs = g.adj[start as usize];
        let r = splitmix64(&mut rng_state);
        if (r & 1) != 0 {
            s_nbrs.swap(0, 1);
        }
        if (r & 2) != 0 {
            s_nbrs.swap(1, 2);
        }
        nbrs_stack[0] = s_nbrs;
        deg_stack[0] = 3;
        idx_stack[0] = 0;

        let mut depth = 0usize;
        let mut budget = budget_per_seed;

        while budget > 0 {
            let idx = idx_stack[depth] as usize;
            let deg = deg_stack[depth] as usize;
            if idx >= deg {
                if depth == 0 {
                    break;
                }
                visited.clear(path[depth] as usize);
                depth -= 1;
                continue;
            }
            let cur = path[depth];
            let nxt = nbrs_stack[depth][idx];
            idx_stack[depth] = (idx + 1) as u8;

            if visited.contains(nxt as usize) {
                continue;
            }
            let next_depth = depth + 1;
            let rem = target_len - next_depth;
            if dist[nxt as usize] as usize > rem {
                continue;
            }
            if is_hamiltonian && depth >= 1 {
                let mut dead = false;
                for &other in &g.adj[cur as usize] {
                    if other != nxt && !visited.contains(other as usize) {
                        if avail_deg(other, start, &visited) < 2 {
                            dead = true;
                            break;
                        }
                    }
                }
                if dead {
                    continue;
                }
            }
            budget -= 1;

            if next_depth == target_len - 1 {
                if g.has_edge(nxt, start) {
                    path[next_depth] = nxt;
                    debug_assert!(validate_witness_cycle(g, &path, target_len));
                    return Some(path);
                }
                continue;
            }

            visited.set(nxt as usize);
            path[next_depth] = nxt;

            let raw = g.adj[nxt as usize];
            let mut c_nbrs = [0u16; 3];
            let mut c_deg = 0usize;
            for &w in &raw {
                if !visited.contains(w as usize) && (dist[w as usize] as usize) <= rem - 1 {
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
                    let d0 = avail_deg(c_nbrs[0], start, &visited);
                    let d1 = avail_deg(c_nbrs[1], start, &visited);
                    if d1 < d0 || (d1 == d0 && (splitmix64(&mut rng_state) & 1) != 0) {
                        c_nbrs.swap(0, 1);
                    }
                } else if (splitmix64(&mut rng_state) & 1) != 0 {
                    c_nbrs.swap(0, 1);
                }
            }

            nbrs_stack[next_depth] = c_nbrs;
            deg_stack[next_depth] = c_deg as u8;
            idx_stack[next_depth] = 0;
            depth = next_depth;
        }
    }

    None
}

/// Runs the full independent verification suite on `g`:
/// - Exact DFS counts for C4, C8, C16.
/// - If `C4 == 0 && C8 == 0 && C16 == 0`, runs deep multi-seed search for C32, C64, C128.
pub fn verify_graph(g: &CubicGraph, seeds: usize, budget_per_seed: u64) -> VerificationReport {
    let connected = g.is_connected();
    let girth = g.girth();
    let c4 = count_cycles_exact_dfs(g, 4);
    let c8 = count_cycles_exact_dfs(g, 8);
    let c16 = count_cycles_exact_dfs(g, 16);

    let is_c4_c8_c16_free = c4 == 0 && c8 == 0 && c16 == 0;
    let mut witness_len = None;
    let mut witness_edges = None;

    if is_c4_c8_c16_free {
        for &len in &[32usize, 64, 128] {
            if len > g.n {
                break;
            }
            if let Some(verts) = deep_find_cycle_of_length(g, len, seeds, budget_per_seed) {
                let edges: Vec<(u16, u16)> = (0..len)
                    .map(|i| {
                        let u = verts[i];
                        let v = verts[(i + 1) % len];
                        if u < v { (u, v) } else { (v, u) }
                    })
                    .collect();
                witness_len = Some(len);
                witness_edges = Some(edges);
                break;
            }
        }
    }

    let is_potential_counterexample = is_c4_c8_c16_free && witness_len.is_none();

    VerificationReport {
        n: g.n,
        girth,
        connected,
        c4,
        c8,
        c16,
        witness_len,
        witness_edges,
        is_c4_c8_c16_free,
        is_potential_counterexample,
    }
}

#[derive(Serialize)]
struct CandidatePayload<'a> {
    n: usize,
    graph6: String,
    edges: &'a [(u16, u16)],
    adj: &'a [[u16; 3]],
    report: &'a VerificationReport,
}

/// Immediately persists a `C4 == 0, C8 == 0, C16 == 0` candidate graph to `dir` in both
/// JSON and `graph6` formats.
pub fn save_candidate_to_dir(
    g: &CubicGraph,
    report: &VerificationReport,
    dir: &Path,
    stem: &str,
) -> Result<(PathBuf, PathBuf), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed to create candidate dir: {e}"))?;
    let g6 = g.to_graph6();

    let json_path = dir.join(format!("{stem}.json"));
    let g6_path = dir.join(format!("{stem}.g6"));

    let payload = CandidatePayload {
        n: g.n,
        graph6: g6.clone(),
        edges: &g.edges,
        adj: &g.adj,
        report,
    };
    let json_str =
        serde_json::to_string_pretty(&payload).map_err(|e| format!("json serialize error: {e}"))?;
    fs::write(&json_path, json_str).map_err(|e| format!("failed writing json: {e}"))?;
    fs::write(&g6_path, format!("{g6}\n")).map_err(|e| format!("failed writing g6: {e}"))?;

    Ok((json_path, g6_path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cycles::{count_c16_all, count_c4_c8_all, Scratchpad};
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn test_verifier_exact_reference_graphs() {
        assert_eq!(count_cycles_exact_dfs(&CubicGraph::k4(), 4), 3);
        assert_eq!(count_cycles_exact_dfs(&CubicGraph::k4(), 8), 0);

        assert_eq!(count_cycles_exact_dfs(&CubicGraph::triangular_prism(), 4), 3);
        assert_eq!(count_cycles_exact_dfs(&CubicGraph::triangular_prism(), 8), 0);

        assert_eq!(count_cycles_exact_dfs(&CubicGraph::cube_q3(), 4), 6);
        assert_eq!(count_cycles_exact_dfs(&CubicGraph::cube_q3(), 8), 6);

        assert_eq!(count_cycles_exact_dfs(&CubicGraph::petersen(), 4), 0);
        assert_eq!(count_cycles_exact_dfs(&CubicGraph::petersen(), 8), 15);

        assert_eq!(count_cycles_exact_dfs(&CubicGraph::heawood(), 4), 0);
        assert_eq!(count_cycles_exact_dfs(&CubicGraph::heawood(), 8), 21);
    }

    #[test]
    fn test_cross_check_mitm_vs_independent_dfs_on_c4_c8_c16() {
        let mut rng = SmallRng::seed_from_u64(314159);
        let mut scratch = Scratchpad::new();

        let graphs = vec![
            CubicGraph::k4(),
            CubicGraph::triangular_prism(),
            CubicGraph::cube_q3(),
            CubicGraph::petersen(),
            CubicGraph::heawood(),
            CubicGraph::mobius_kantor(),
            CubicGraph::dodecahedron(),
            CubicGraph::random_connected(16, &mut rng).unwrap(),
            CubicGraph::random_connected(20, &mut rng).unwrap(),
            CubicGraph::random_connected(24, &mut rng).unwrap(),
        ];

        for g in graphs {
            let (fast_c4, fast_c8) = count_c4_c8_all(&g);
            let fast_c16 = count_c16_all(&g, &mut scratch);

            let ref_c4 = count_cycles_exact_dfs(&g, 4);
            let ref_c8 = count_cycles_exact_dfs(&g, 8);
            let ref_c16 = count_cycles_exact_dfs(&g, 16);

            assert_eq!(fast_c4, ref_c4, "C4 mismatch on n={}", g.n);
            assert_eq!(fast_c8, ref_c8, "C8 mismatch on n={}", g.n);
            assert_eq!(fast_c16, ref_c16, "C16 mismatch on n={}", g.n);
        }
    }
}
