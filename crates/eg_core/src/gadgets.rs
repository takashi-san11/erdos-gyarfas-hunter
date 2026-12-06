//! Phase 9: Exoo's `H_7` gadget, 12-vertex Petersen-triangle base, exact reconstruction of `G_78`
//! (`C4 = C8 = C16 = 0`, world record `f(4) <= 78`), and gadget-surgery seed generators for `n = 76`.

use rayon::prelude::*;

use crate::cycles::{count_c16_all, count_c4_c8_all, Scratchpad};
use crate::graph::CubicGraph;

/// Vertex indices inside the 7-vertex Exoo gadget `H_7`:
/// - Attachment vertices (degree 2): `u = 0, v = 1, w = 2`
/// - Internal vertices (degree 3): `a = 3, b = 4, c = 5, d = 6`
pub const H7_U: u16 = 0;
pub const H7_V: u16 = 1;
pub const H7_W: u16 = 2;
pub const H7_A: u16 = 3;
pub const H7_B: u16 = 4;
pub const H7_C: u16 = 5;
pub const H7_D: u16 = 6;

/// The 9 internal edges of Exoo's 7-vertex gadget `H_7`:
/// `(v,a), (a,b), (b,w), (c,v), (w,d), (a,c), (c,u), (u,d), (d,b)`.
pub const H7_EDGES: [(u16, u16); 9] = [
    (H7_V, H7_A),
    (H7_A, H7_B),
    (H7_B, H7_W),
    (H7_C, H7_V),
    (H7_W, H7_D),
    (H7_A, H7_C),
    (H7_C, H7_U),
    (H7_U, H7_D),
    (H7_D, H7_B),
];

/// 5-vertex surgery gadget `H_5` (`C5` + chord): attachment vertices `u=0, v=1, w=2` (deg 2),
/// internal vertices `a=3, b=4` (deg 3), 6 edges `(a,b), (u,a), (u,b), (a,v), (b,w), (v,w)`.
pub const H5_EDGES: [(u16, u16); 6] = [
    (3, 4),
    (0, 3),
    (0, 4),
    (3, 1),
    (4, 2),
    (1, 2),
];

/// Builds the 12-vertex base graph: Petersen graph (10 vertices) with vertex `0` replaced by
/// a triangle `{0, 10, 11}`. Vertex `0` remains the single unreplaced triangle corner in `G_78`,
/// while vertices `1..=11` are replaced by 11 copies of `H_7` (`11 * 7 + 1 = 78`).
pub fn build_base12_petersen_tri() -> CubicGraph {
    let pet = CubicGraph::petersen();
    let n0 = pet.adj[0]; // 3 original neighbors of vertex 0 in Petersen
    let mut edges = Vec::with_capacity(18);
    // Keep all Petersen edges not incident to vertex 0
    for &(u, v) in &pet.edges {
        if u != 0 && v != 0 {
            edges.push((u, v));
        }
    }
    // Triangle {0, 10, 11}
    edges.push((0, 10));
    edges.push((10, 11));
    edges.push((11, 0));
    // Connect the 3 original neighbors of 0 to the 3 triangle corners 0, 10, 11
    edges.push((0, n0[0]));
    edges.push((10, n0[1]));
    edges.push((11, n0[2]));
    CubicGraph::from_edges(12, &edges).expect("valid 12-vertex Petersen-triangle base")
}

/// Replaces vertices `1..=11` of `base12` by 11 copies of `H_7` (leaving vertex `0` untouched),
/// where `orientations[k] in {0, 1, 2}` selects which adjacency slot of vertex `k + 1` attaches
/// to `H7_U` (the remaining two slots attach to `H7_V` and `H7_W`, which are symmetric in `H_7`).
pub fn build_exoo_g78_with_orientations(
    base12: &CubicGraph,
    orientations: &[u8; 11],
) -> CubicGraph {
    let mut edges = Vec::with_capacity(117); // 3 * 78 / 2 = 117

    // Internal H_7 edges for each replaced vertex b in 1..=11 (vertex block starts at 1 + 7*(b-1))
    for b in 1..=11u16 {
        let off = 1 + 7 * (b - 1);
        for &(x, y) in &H7_EDGES {
            edges.push((off + x, off + y));
        }
    }

    // Map each endpoint of every base12 edge to either vertex 0 or the chosen (u/v/w) port of H_7
    let port_for = |v: u16, nb: u16| -> u16 {
        if v == 0 {
            return 0;
        }
        let b_idx = (v - 1) as usize;
        let off = 1 + 7 * (v - 1);
        let a = base12.adj[v as usize];
        let slot = if a[0] == nb {
            0u8
        } else if a[1] == nb {
            1u8
        } else {
            debug_assert_eq!(a[2], nb);
            2u8
        };
        let u_slot = orientations[b_idx];
        if slot == u_slot {
            off + H7_U
        } else if (slot + 1) % 3 == u_slot {
            off + H7_V
        } else {
            off + H7_W
        }
    };

    for &(x, y) in &base12.edges {
        edges.push((port_for(x, y), port_for(y, x)));
    }

    CubicGraph::from_edges(78, &edges).expect("valid 78-vertex Exoo H_7 expansion")
}

/// Exhaustively scans all `3^11 = 177,147` orientations of the 11 `H_7` gadgets on `base12`
/// in parallel (`rayon`), returning EVERY orientation with exact `C4 = 0, C8 = 0, C16 = 0`.
pub fn find_all_exoo_g78_orientations() -> (Vec<[u8; 11]>, Vec<CubicGraph>) {
    let base12 = build_base12_petersen_tri();
    let total: u32 = 3u32.pow(11); // 177_147

    let mut hits: Vec<([u8; 11], CubicGraph)> = (0..total)
        .into_par_iter()
        .map_init(Scratchpad::new, |scratch, code| {
            let mut orient = [0u8; 11];
            let mut rem = code;
            for slot in &mut orient {
                *slot = (rem % 3) as u8;
                rem /= 3;
            }
            let g = build_exoo_g78_with_orientations(&base12, &orient);
            let (c4, c8) = count_c4_c8_all(&g);
            if c4 != 0 || c8 != 0 {
                return None;
            }
            let c16 = count_c16_all(&g, scratch);
            if c16 == 0 {
                Some((orient, g))
            } else {
                None
            }
        })
        .flatten()
        .collect();

    hits.sort_by_key(|(o, _)| *o);
    let orients = hits.iter().map(|(o, _)| *o).collect();
    let graphs = hits.into_iter().map(|(_, g)| g).collect();
    (orients, graphs)
}

/// Builds `n = 76` gadget-surgery variants of `G_78` by replacing one of the 11 `H_7` copies
/// with the 5-vertex gadget `H_5` (3 attachment orientations per copy -> 33 graphs).
pub fn build_g78_h5_surgery_seeds(orientations: &[u8; 11]) -> Vec<CubicGraph> {
    let base12 = build_base12_petersen_tri();
    let mut out = Vec::with_capacity(33);

    for replace_b in 1..=11u16 {
        for h5_u_slot in 0..3u8 {
            // Vertex offsets: vertex 0 -> 0; vertices b < replace_b get 7 verts; replace_b gets 5 verts; b > replace_b get 7 verts
            let offset_of = |v: u16| -> u16 {
                if v == 0 {
                    0
                } else if v <= replace_b {
                    1 + 7 * (v - 1)
                } else {
                    1 + 7 * (v - 2) + 5
                }
            };

            let mut edges = Vec::with_capacity(114); // 3 * 76 / 2 = 114
            for b in 1..=11u16 {
                let off = offset_of(b);
                if b == replace_b {
                    for &(x, y) in &H5_EDGES {
                        edges.push((off + x, off + y));
                    }
                } else {
                    for &(x, y) in &H7_EDGES {
                        edges.push((off + x, off + y));
                    }
                }
            }

            let port_for = |v: u16, nb: u16| -> u16 {
                if v == 0 {
                    return 0;
                }
                let off = offset_of(v);
                let a = base12.adj[v as usize];
                let slot = if a[0] == nb {
                    0u8
                } else if a[1] == nb {
                    1u8
                } else {
                    2u8
                };
                let u_slot = if v == replace_b {
                    h5_u_slot
                } else {
                    orientations[(v - 1) as usize]
                };
                if slot == u_slot {
                    off
                } else if (slot + 1) % 3 == u_slot {
                    off + 1
                } else {
                    off + 2
                }
            };

            for &(x, y) in &base12.edges {
                edges.push((port_for(x, y), port_for(y, x)));
            }

            if let Ok(g) = CubicGraph::from_edges(76, &edges) {
                if g.is_connected() {
                    out.push(g);
                }
            }
        }
    }
    out
}

/// Counts exact vertex-disjoint/induced copies of the Exoo `H_7` gadget inside a cubic graph
/// (uniquely identified by an edge `(a, b)` joining two disjoint triangles `{v, a, c}` and `{w, b, d}`
/// such that `c` and `d` share a common third neighbor `u` outside both triangles).
pub fn count_h7_gadgets(g: &CubicGraph) -> usize {
    let mut count = 0usize;
    for &(a, b) in &g.edges {
        // Find triangle containing `a` not using `b`
        let na = g.adj[a as usize];
        let (x1, x2) = if na[0] == b {
            (na[1], na[2])
        } else if na[1] == b {
            (na[0], na[2])
        } else {
            (na[0], na[1])
        };
        if !g.has_edge(x1, x2) {
            continue;
        }
        // Find triangle containing `b` not using `a`
        let nb = g.adj[b as usize];
        let (y1, y2) = if nb[0] == a {
            (nb[1], nb[2])
        } else if nb[1] == a {
            (nb[0], nb[2])
        } else {
            (nb[0], nb[1])
        };
        if !g.has_edge(y1, y2) {
            continue;
        }
        // Ensure triangles are vertex-disjoint
        if x1 == y1 || x1 == y2 || x2 == y1 || x2 == y2 || x1 == b || x2 == b || y1 == a || y2 == a
        {
            continue;
        }
        // Check if one of {x1, x2} (= c) and one of {y1, y2} (= d) share a common external neighbor u
        let mut found = false;
        for &c in &[x1, x2] {
            let v = if c == x1 { x2 } else { x1 };
            let uc = g.adj[c as usize]
                .iter()
                .copied()
                .find(|&z| z != a && z != v)
                .unwrap();
            for &d in &[y1, y2] {
                let w = if d == y1 { y2 } else { y1 };
                let ud = g.adj[d as usize]
                    .iter()
                    .copied()
                    .find(|&z| z != b && z != w)
                    .unwrap();
                if uc == ud && uc != a && uc != b && uc != v && uc != w {
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
        if found {
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verifier::{count_cycles_exact_dfs, verify_graph};

    #[test]
    fn test_h7_gadget_invariants() {
        // Verify degrees and absence of C4 and C8 on H_7
        let mut deg = [0usize; 7];
        let mut adj = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for &(u, v) in &H7_EDGES {
            assert_ne!(u, v);
            assert!(!adj[u as usize].contains(&v), "duplicate edge ({u}, {v})");
            adj[u as usize].push(v);
            adj[v as usize].push(u);
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
        // u, v, w have degree 2; a, b, c, d have degree 3
        assert_eq!(deg[H7_U as usize], 2);
        assert_eq!(deg[H7_V as usize], 2);
        assert_eq!(deg[H7_W as usize], 2);
        assert_eq!(deg[H7_A as usize], 3);
        assert_eq!(deg[H7_B as usize], 3);
        assert_eq!(deg[H7_C as usize], 3);
        assert_eq!(deg[H7_D as usize], 3);

        // Exact C4 count in H_7 must be 0 (and C8 impossible on 7 vertices)
        let mut c4_paths = 0usize;
        for u in 0..7usize {
            for v in (u + 1)..7usize {
                let common = adj[u].iter().filter(|x| adj[v].contains(x)).count();
                if common >= 2 {
                    c4_paths += common * (common - 1) / 2;
                }
            }
        }
        assert_eq!(c4_paths, 0, "H_7 must have zero C4 cycles!");
    }

    #[test]
    fn test_reconstruct_exoo_g78_exact() {
        let base12 = build_base12_petersen_tri();
        base12.validate().unwrap();
        assert_eq!(base12.n, 12);
        assert!(base12.is_connected());

        let (orients, graphs) = find_all_exoo_g78_orientations();
        assert_eq!(
            orients.len(),
            16,
            "expected exactly 16 valid C4=C8=C16=0 orientations of Exoo G_78, found {}",
            orients.len()
        );
        let g78 = &graphs[0];
        g78.validate().unwrap();
        assert_eq!(g78.n, 78);
        assert!(g78.is_connected());
        assert_eq!(count_h7_gadgets(g78), 11);

        let rep = verify_graph(g78, 16, 40_000);
        assert!(rep.is_c4_c8_c16_free);
        assert_eq!(rep.c4, 0);
        assert_eq!(rep.c8, 0);
        assert_eq!(rep.c16, 0);
        assert_eq!(count_cycles_exact_dfs(g78, 4), 0);
        assert_eq!(count_cycles_exact_dfs(g78, 8), 0);
        assert_eq!(count_cycles_exact_dfs(g78, 16), 0);

        let h5_seeds = build_g78_h5_surgery_seeds(&orients[0]);
        assert_eq!(h5_seeds.len(), 33);
        for s in &h5_seeds {
            assert_eq!(s.n, 76);
            assert!(s.is_connected());
        }
    }
}
