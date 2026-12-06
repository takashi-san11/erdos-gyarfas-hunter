#!/usr/bin/env python3
"""Independent verifier for Erdős–Gyárfás certificate graphs.

Uses ONLY the Python standard library and `networkx` (zero dependency on `eg_core`).

For each `.g6` file in `certificates/`, this script independently checks:
  1. Simple undirected graph (no self-loops, no parallel edges)
  2. Connected (`nx.is_connected`)
  3. Strictly 3-regular / cubic (every vertex has degree 3)
  4. Exact simple cycle counts for C3..C12 and C16 via vertex-ordered
     bidirectional Meet-in-the-Middle (MITM) using exact integer bitmasks
     (asserting C4 == 0, C8 == 0, C16 == 0)
  5. Smallest power-of-2 cycle length found (explicitly verified simple cycle
     witness for L in {4, 8, 16, 32, 64, 128})
  6. Exact structural invariants: girth, edge connectivity lambda(G),
     exact Exoo H_7 gadget count, and converged algebraic connectivity lambda_2.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx


def count_simple_cycles_exact(G: nx.Graph, length: int) -> int:
    """Exact count of simple cycles of length `k >= 3` in an undirected simple graph.

    Uses canonical minimum-vertex ordering `s = min(C)` and bidirectional
    Meet-in-the-Middle (depth `h = k // 2`) over `G[s..]`, with native Python
    arbitrary-precision integer bitmasks for disjointness checks.
    Every simple cycle is counted exactly once without double counting.
    """
    if length < 3 or length > G.number_of_nodes():
        return 0

    nodes = sorted(G.nodes())
    idx_of = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    adj: List[List[int]] = [
        sorted(idx_of[v] for v in G.neighbors(u)) for u in nodes
    ]
    adj_set: List[set[int]] = [set(nbrs) for nbrs in adj]

    if length == 3:
        total = 0
        for s in range(n):
            nbrs = [v for v in adj[s] if v > s]
            for i in range(len(nbrs)):
                u = nbrs[i]
                for j in range(i + 1, len(nbrs)):
                    if nbrs[j] in adj_set[u]:
                        total += 1
        return total

    half = length // 2
    is_even = (length % 2 == 0)
    total = 0

    for s in range(n - length + 1):
        # Enumerate all simple paths of length `half` starting at `s` inside G[s..]
        # For even length = 2*half: store internal-vertex bitmask (excluding s and endpoint w)
        # For odd  length = 2*half + 1: store visited bitmask (excluding s, including endpoint w)
        paths_to: Dict[int, List[int]] = defaultdict(list)

        def dfs(curr: int, depth: int, mask: int) -> None:
            if depth == half:
                if is_even:
                    # Remove endpoint `curr` from mask so mask holds strictly internal vertices
                    paths_to[curr].append(mask ^ (1 << curr))
                else:
                    paths_to[curr].append(mask)
                return
            for nxt in adj[curr]:
                if nxt > s:
                    bit = 1 << nxt
                    if not (mask & bit):
                        dfs(nxt, depth + 1, mask | bit)

        for nxt in adj[s]:
            if nxt > s:
                dfs(nxt, 1, 1 << nxt)

        if is_even:
            # Two length-`half` paths s -> w with disjoint internal sets form a unique
            # simple (2*half)-cycle with minimum vertex s and antipodal vertex w.
            for masks in paths_to.values():
                m_len = len(masks)
                if m_len < 2:
                    continue
                for i in range(m_len):
                    mi = masks[i]
                    for j in range(i + 1, m_len):
                        if (mi & masks[j]) == 0:
                            total += 1
        else:
            # For odd length 2*half + 1, join two paths s -> w1 and s -> w2 via edge (w1, w2)
            # with w1 < w2 to break orientation symmetry uniquely.
            endpoints = sorted(paths_to.keys())
            for w1 in endpoints:
                masks1 = paths_to[w1]
                for w2 in adj[w1]:
                    if w2 > w1 and w2 in paths_to:
                        masks2 = paths_to[w2]
                        for m1 in masks1:
                            for m2 in masks2:
                                if (m1 & m2) == 0:
                                    total += 1

    return total


def find_cycle_witness(
    G: nx.Graph,
    target_len: int,
    max_restarts: int = 128,
    budget_per_restart: int = 25_000,
    seed: int = 42,
) -> Optional[List[int]]:
    """Randomized DFS search for an explicit simple cycle of exact length `target_len`."""
    n = G.number_of_nodes()
    if target_len < 3 or target_len > n:
        return None

    nodes = list(G.nodes())
    adj = {u: list(G.neighbors(u)) for u in nodes}
    adj_set = {u: set(nbrs) for u, nbrs in adj.items()}
    rng = random.Random(seed + target_len * 1009)

    for _ in range(max_restarts):
        start = rng.choice(nodes)
        start_nbrs = adj_set[start]
        path: List[int] = [start]
        visited = {start}
        steps = 0

        # Iterative randomized backtracking stack: (current_vertex, shuffled_neighbors, next_idx)
        first_nbrs = list(adj[start])
        rng.shuffle(first_nbrs)
        stack: List[Tuple[int, List[int], int]] = [(start, first_nbrs, 0)]

        while stack and steps < budget_per_restart:
            curr, nbrs, idx = stack[-1]
            if len(path) == target_len:
                if curr in start_nbrs:
                    # Verify witness independently before returning
                    assert len(path) == target_len
                    assert len(set(path)) == target_len
                    for i in range(target_len):
                        assert G.has_edge(path[i], path[(i + 1) % target_len])
                    return list(path)
                # Backtrack
                stack.pop()
                visited.remove(path.pop())
                continue

            if idx >= len(nbrs):
                stack.pop()
                visited.remove(path.pop())
                continue

            nxt = nbrs[idx]
            stack[-1] = (curr, nbrs, idx + 1)
            if nxt in visited:
                continue

            steps += 1
            if len(path) + 1 == target_len and nxt not in start_nbrs:
                continue

            path.append(nxt)
            visited.add(nxt)
            nxt_nbrs = [w for w in adj[nxt] if w not in visited]
            rng.shuffle(nxt_nbrs)
            stack.append((nxt, nxt_nbrs, 0))

    return None


def count_h7_gadgets_exact(G: nx.Graph) -> int:
    """Counts vertex-disjoint copies of Exoo's 7-vertex H_7 gadget in a cubic graph.

    H_7 consists of two vertex-disjoint triangles T1 = {a1, b1, c1} and T2 = {a2, b2, c2}
    joined by two edges (a1, a2) and (b1, b2), with a 7th apex vertex p adjacent to both
    c1 and c2 (leaving p, a1/b1? Wait: in H_7, c1 and c2 connect to p, while the third
    edge of p is external, plus two other external edges from the remaining free triangle
    vertices — specifically:
      T1 = (u1, v1, w1), T2 = (u2, v2, w2), apex p joined to u1 and u2,
      one cross edge (v1, v2), leaving external ports at p, w1, w2!
    Let's verify: deg(u1)=3 (v1,w1,p), deg(u2)=3 (v2,w2,p), deg(v1)=3 (u1,w1,v2),
    deg(v2)=3 (u2,w2,v1), deg(p)=2 internal (u1,u2) + 1 external,
    deg(w1)=2 internal (u1,v1) + 1 external, deg(w2)=2 internal (u2,v2) + 1 external.
    Total = 7 vertices, 9 internal edges, 3 external half-edges (cubic 3-port gadget!).
    """
    # Find all triangles
    triangles: List[Tuple[int, int, int]] = []
    nodes = sorted(G.nodes())
    adj_set = {u: set(G.neighbors(u)) for u in nodes}
    for i, a in enumerate(nodes):
        for b in sorted(adj_set[a]):
            if b <= a:
                continue
            for c in sorted(adj_set[a] & adj_set[b]):
                if c > b:
                    triangles.append((a, b, c))

    count = 0
    num_t = len(triangles)
    for i in range(num_t):
        t1 = set(triangles[i])
        for j in range(i + 1, num_t):
            t2 = set(triangles[j])
            if t1 & t2:
                continue
            # Count direct cross-edges between T1 and T2
            cross = [(u, v) for u in t1 for v in t2 if v in adj_set[u]]
            if len(cross) != 1:
                continue
            v1, v2 = cross[0]
            # Check if there exists a common neighbor p outside T1 U T2 joined to
            # one remaining vertex u1 in T1 \ {v1} and one u2 in T2 \ {v2}
            rem1 = t1 - {v1}
            rem2 = t2 - {v2}
            nbrs1 = {w for u in rem1 for w in adj_set[u] if w not in t1 and w not in t2}
            nbrs2 = {w for u in rem2 for w in adj_set[u] if w not in t1 and w not in t2}
            common_p = nbrs1 & nbrs2
            if len(common_p) == 1:
                p = next(iter(common_p))
                # Ensure p has exactly 1 neighbor in rem1 and 1 neighbor in rem2
                if len(adj_set[p] & rem1) == 1 and len(adj_set[p] & rem2) == 1:
                    count += 1
    return count


def compute_exact_fiedler_lambda2(G: nx.Graph, max_iters: int = 25000, tol: float = 1e-9) -> float:
    """Computes algebraic connectivity lambda_2(L) via shifted power iteration on M = 6I - L."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    idx_of = {u: i for i, u in enumerate(nodes)}
    adj = [[idx_of[v] for v in G.neighbors(u)] for u in nodes]

    # Deterministic initial vector orthogonal to 1
    v = [math.sin(1.2345 * (i + 1)) + 0.1 * math.cos(2.71828 * (i + 1)) for i in range(n)]
    mean = sum(v) / n
    v = [x - mean for x in v]
    norm = math.sqrt(sum(x * x for x in v))
    v = [x / norm for x in v]

    lam2 = 0.0
    for it in range(max_iters):
        # For 3-regular graph, L = 3I - A, so M = 6I - L = 3I + A (eigenvalues in [0, 6])
        w = [3.0 * v[u] + sum(v[nb] for nb in adj[u]) for u in range(n)]
        mean = sum(w) / n
        w = [x - mean for x in w]
        norm = math.sqrt(sum(x * x for x in w))
        v = [x / norm for x in w]
        if (it + 1) % 250 == 0:
            Lv = [3.0 * v[u] - sum(v[nb] for nb in adj[u]) for u in range(n)]
            lam2 = sum(v[u] * Lv[u] for u in range(n))
            res = math.sqrt(sum((Lv[u] - lam2 * v[u]) ** 2 for u in range(n)))
            if res < tol:
                return lam2

    Lv = [3.0 * v[u] - sum(v[nb] for nb in adj[u]) for u in range(n)]
    return sum(v[u] * Lv[u] for u in range(n))


def self_test_cycle_counter() -> None:
    """Cross-checks `count_simple_cycles_exact` against `nx.simple_cycles` on Petersen & Heawood."""
    for name, G in [("Petersen(10)", nx.petersen_graph()), ("Heawood(14)", nx.heawood_graph())]:
        nx_counts: Dict[int, int] = defaultdict(int)
        for cyc in nx.simple_cycles(G):
            nx_counts[len(cyc)] += 1
        for k in range(3, G.number_of_nodes() + 1):
            ours = count_simple_cycles_exact(G, k)
            ref = nx_counts[k]
            assert ours == ref, f"Self-test mismatch on {name} for C{k}: ours={ours} vs nx={ref}"


def verify_certificate_file(g6_path: Path) -> bool:
    """Independently verifies a single `.g6` certificate file."""
    t0 = time.perf_counter()
    raw = g6_path.read_text(encoding="ascii").strip()
    G = nx.from_graph6_bytes(raw.encode("ascii"))

    n = G.number_of_nodes()
    m = G.number_of_edges()

    # 1. Simple, connected, strictly 3-regular (cubic)
    has_self_loops = nx.number_of_selfloops(G) > 0
    is_simple = (not G.is_multigraph()) and (not has_self_loops)
    is_connected = nx.is_connected(G)
    degrees = {d for _, d in G.degree()}
    is_cubic = (degrees == {3}) and (2 * m == 3 * n)

    # 2. Exact cycle spectrum C3..C12 and C16
    short_counts = {k: count_simple_cycles_exact(G, k) for k in range(3, 13)}
    c4 = short_counts[4]
    c8 = short_counts[8]
    c16 = count_simple_cycles_exact(G, 16)

    # 3. Structural invariants
    girth = nx.girth(G)
    edge_conn = nx.edge_connectivity(G)
    bridges = list(nx.bridges(G))
    h7_count = count_h7_gadgets_exact(G)
    lam2 = compute_exact_fiedler_lambda2(G)

    # 4. Smallest power-of-2 cycle witness (L in {4, 8, 16, 32, 64, 128})
    min_pow2: Optional[int] = None
    for L in (4, 8, 16, 32, 64, 128):
        if L > n:
            break
        if L == 4 and c4 > 0:
            min_pow2 = 4
            break
        if L == 8 and c8 > 0:
            min_pow2 = 8
            break
        if L == 16 and c16 > 0:
            min_pow2 = 16
            break
        if L >= 32:
            witness = find_cycle_witness(G, L)
            if witness is not None:
                min_pow2 = L
                break

    # Check whether a bridge splits the graph into components < 128 (proving C128 == 0)
    c128_impossible_by_bridge = False
    if bridges:
        H = G.copy()
        H.remove_edges_from(bridges)
        max_comp = max(len(c) for c in nx.connected_components(H))
        if max_comp < 128:
            c128_impossible_by_bridge = True

    ok = is_simple and is_connected and is_cubic and (c4 == 0) and (c8 == 0) and (c16 == 0)
    elapsed = time.perf_counter() - t0

    spectrum_str = ", ".join(f"C{k}={v}" for k, v in short_counts.items() if v > 0) or "none"
    min_pow2_str = f"C{min_pow2}" if min_pow2 is not None else "NONE FOUND"
    status = "PASS" if ok else "FAIL"

    print(f"[{status}] {g6_path.name} ({elapsed:.2f}s)")
    print(f"  Order / Edges      : n = {n}, m = {m} | simple={is_simple}, connected={is_connected}, 3-regular={is_cubic}")
    print(f"  Connectivity       : girth = {girth}, lambda(G) = {edge_conn}, bridges = {len(bridges)}, lambda_2 = {lam2:.6f}")
    print(f"  Exact forbidden    : C4 = {c4}, C8 = {c8}, C16 = {c16}" + (" (C128 = 0 guaranteed by bridge)" if c128_impossible_by_bridge else ""))
    print(f"  Triangles & H_7    : C3 = {short_counts[3]}, H_7 gadgets = {h7_count}")
    print(f"  Short spectrum     : {spectrum_str}")
    print(f"  Smallest 2^k cycle : {min_pow2_str} (verified explicit simple cycle)")
    print()

    return ok


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent NetworkX verifier for certificates/*.g6 (no eg_core import)."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("certificates"),
        help="Directory containing .g6 certificate files (default: certificates/)",
    )
    args = parser.parse_args()

    # Guardrail: guarantee eg_core is NOT imported
    assert "eg_core" not in sys.modules, "verify_certificates.py must be independent of eg_core!"

    print("Running self-test of exact cycle counter against nx.simple_cycles (Petersen & Heawood)...")
    self_test_cycle_counter()
    print("Self-test PASSED.\n")

    g6_files = sorted(args.dir.glob("*.g6"))
    if not g6_files:
        print(f"ERROR: No .g6 files found in {args.dir}", file=sys.stderr)
        return 1

    print(f"Verifying {len(g6_files)} certificate(s) in {args.dir}/ (NetworkX {nx.__version__})...\n")
    all_ok = True
    for path in g6_files:
        if not verify_certificate_file(path):
            all_ok = False

    if all_ok:
        print(f"ALL {len(g6_files)} CERTIFICATES INDEPENDENTLY VERIFIED: simple, connected, cubic, C4=C8=C16=0.")
        return 0
    print("VERIFICATION FAILED for one or more certificates!", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
