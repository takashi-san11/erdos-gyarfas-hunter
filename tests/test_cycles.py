"""Correctness test suite for eg_core (Level 1, Level 2, Level 3, and independent verifier)."""

import random
import pytest
import eg_core


def test_reference_graphs_c4_c8_c16():
    # K4 (n=4): C4=3, C8=0, C16=0
    k4 = eg_core.CubicGraph.k4()
    assert k4.n == 4
    assert k4.girth() == 3
    assert k4.count_c4_c8() == (3, 0)
    assert k4.count_c16() == 0
    rep = k4.verify()
    assert (rep["c4"], rep["c8"], rep["c16"]) == (3, 0, 0)

    # Triangular prism (n=6): C4=3, C8=0, C16=0
    prism = eg_core.CubicGraph.triangular_prism()
    assert prism.n == 6
    assert prism.girth() == 3
    assert prism.count_c4_c8() == (3, 0)
    assert prism.count_c16() == 0
    rep = prism.verify()
    assert (rep["c4"], rep["c8"], rep["c16"]) == (3, 0, 0)

    # Cube Q3 (n=8): C4=6, C8=6, C16=0
    q3 = eg_core.CubicGraph.cube_q3()
    assert q3.n == 8
    assert q3.girth() == 4
    assert q3.count_c4_c8() == (6, 6)
    assert q3.count_c16() == 0
    rep = q3.verify()
    assert (rep["c4"], rep["c8"], rep["c16"]) == (6, 6, 0)

    # Petersen graph (n=10): C4=0, C8=15, C16=0
    pet = eg_core.CubicGraph.petersen()
    assert pet.n == 10
    assert pet.girth() == 5
    assert pet.count_c4_c8() == (0, 15)
    assert pet.count_c16() == 0
    rep = pet.verify()
    assert (rep["c4"], rep["c8"], rep["c16"]) == (0, 15, 0)

    # Heawood graph (n=14): C4=0, C8=21, C16=0
    hea = eg_core.CubicGraph.heawood()
    assert hea.n == 14
    assert hea.girth() == 6
    assert hea.count_c4_c8() == (0, 21)
    assert hea.count_c16() == 0
    rep = hea.verify()
    assert (rep["c4"], rep["c8"], rep["c16"]) == (0, 21, 0)


def test_c16_exact_against_independent_verifier():
    graphs = [
        ("mobius_kantor", eg_core.CubicGraph.mobius_kantor()),
        ("dodecahedron", eg_core.CubicGraph.dodecahedron()),
        ("rand_16", eg_core.CubicGraph.random_connected(16, seed=101)),
        ("rand_20", eg_core.CubicGraph.random_connected(20, seed=202)),
        ("rand_24", eg_core.CubicGraph.random_connected(24, seed=303)),
    ]
    for name, g in graphs:
        c4, c8 = g.count_c4_c8()
        c16 = g.count_c16()
        rep = g.verify()
        assert c4 == rep["c4"], f"{name}: C4 mismatch"
        assert c8 == rep["c8"], f"{name}: C8 mismatch"
        assert c16 == rep["c16"], f"{name}: C16 mismatch"

        # Cross-check per-edge 7+8 MITM sums to 16 * total C16
        edge_sum = sum(g.count_c16_through_edge(u, v) for (u, v) in g.edges())
        assert edge_sum == 16 * c16, f"{name}: per-edge C16 sum mismatch"


@pytest.mark.parametrize("n,seed", [(16, 11), (32, 22), (64, 33)])
def test_incremental_1000_random_two_switches_c4_c8(n: int, seed: int):
    """After 1000 random 2-switches, incremental C4 & C8 must match full recomputation exactly."""
    g = eg_core.CubicGraph.random_connected(n, seed=seed)
    rng = random.Random(seed + 1000)
    cur_c4, cur_c8 = g.count_c4_c8()
    m = g.num_edges()

    applied = 0
    while applied < 1000:
        e1 = rng.randrange(m)
        e2 = rng.randrange(m)
        flip = bool(rng.getrandbits(1))
        res = g.apply_two_switch_delta_c4_c8(e1, e2, flip)
        if res is not None:
            d4, d8 = res
            cur_c4 += d4
            cur_c8 += d8
            applied += 1
            if applied % 250 == 0:
                g.validate()
                exact_c4, exact_c8 = g.count_c4_c8()
                assert (cur_c4, cur_c8) == (exact_c4, exact_c8)

    g.validate()
    exact_c4, exact_c8 = g.count_c4_c8()
    assert (cur_c4, cur_c8) == (exact_c4, exact_c8)


def test_incremental_c16_two_switches():
    g = eg_core.CubicGraph.random_connected(24, seed=555)
    rng = random.Random(556)
    cur_c16 = g.count_c16()
    m = g.num_edges()

    applied = 0
    while applied < 40:
        e1 = rng.randrange(m)
        e2 = rng.randrange(m)
        flip = bool(rng.getrandbits(1))
        d16 = g.apply_two_switch_delta_c16(e1, e2, flip)
        if d16 is not None:
            cur_c16 += d16
            applied += 1
            assert cur_c16 == g.count_c16()


def test_level3_witness_validity():
    for n in (50, 64, 100):
        g = eg_core.CubicGraph.random_connected(n, seed=700 + n)
        res = g.find_long_cycle_witness(node_budget=100_000, seed=42)
        assert res is not None, f"Expected witness on random cubic graph n={n}"
        length, edges = res
        assert length in (32, 64, 128)
        assert len(edges) == length
        # Verify edges form a simple cycle of length `length` in g
        deg = {}
        for u, v in edges:
            assert g.has_edge(u, v)
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        assert len(deg) == length
        assert all(d == 2 for d in deg.values())


def test_graph6_roundtrip():
    for n in (10, 50, 64, 128):
        g = eg_core.CubicGraph.random_connected(n, seed=900 + n)
        g6 = g.to_graph6()
        g2 = eg_core.CubicGraph.from_graph6(g6)
        g2.validate()
        assert g2.n == g.n
        assert set(g2.edges()) == set(g.edges())
        assert g2.count_c4_c8() == g.count_c4_c8()
