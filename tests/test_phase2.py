"""Phase 2 tests: voltage graphs, parallel SA+GLS local search, MAP-Elites archive, and autopsy."""

from pathlib import Path
import eg_core
from orchestrator.autopsy import analyze_graph
from orchestrator.map_elites import EliteEntry, MapElitesArchive


def test_voltage_lifts_are_simple_cubic_connected():
    bases = eg_core.list_base_graphs()
    assert len(bases) >= 10

    cases = [
        ("theta_2", "Z25", [0, 1, 7], 50),
        ("dumbbell_2", "Z25", [1, 7, 0], 50),
        ("k4_4", "Z16", [0, 0, 0, 1, 5, 11], 64),
        ("double_dipole_4", "D8", [0, 1, 0, 3, 0, 9], 64),
        ("loop_chain_4", "Z4xZ4", [1, 6, 0, 0, 5, 0], 64),
        ("petersen_10", "Z6", [0, 0, 0, 0, 1, 0, 0, 2, 0, 3, 0, 1, 2, 4, 5], 60),
        ("petersen_10", "D3", [0, 0, 0, 0, 1, 0, 0, 2, 0, 3, 0, 4, 5, 1, 2], 60),
    ]
    for base_name, group_spec, volts, expected_n in cases:
        g = eg_core.lift_voltage_graph(base_name, group_spec, volts, min_component_size=48)
        assert g is not None, f"Expected valid lift for {base_name} x {group_spec}"
        g.validate()
        assert g.n == expected_n
        assert g.is_connected()
        assert g.min_component_size() == expected_n
        if base_name == "petersen_10":
            c4, _ = g.count_c4_c8()
            assert c4 == 0

    # Verify invalid loop voltage (identity or order-2 involution) is rejected
    assert eg_core.lift_voltage_graph("dumbbell_2", "Z26", [0, 1, 0]) is None
    assert eg_core.lift_voltage_graph("dumbbell_2", "Z26", [13, 1, 0]) is None


def test_voltage_pairs_cover_all_even_sizes_50_to_200():
    for n in range(50, 201, 2):
        pairs = eg_core.enumerate_voltage_pairs(n)
        assert len(pairs) >= 2, f"Expected at least 2 (base, group) pairs for n={n}"


def test_local_search_5s_n50_and_n64():
    """Short 5s SA+GLS runs on n=50 and n=64 must drive C4=0 and C8=0 and evaluate Level 2."""
    for n in (50, 64):
        res = eg_core.run_local_search(
            n=n,
            threads=2,
            restarts=2,
            time_budget_secs=5.0,
            c8_threshold=2,
            l3_node_budget=30_000,
            candidate_dir=None,
            seed=2026 + n,
        )
        best = res["best"]
        g = eg_core.CubicGraph.from_graph6(best["graph6"])
        g.validate()
        assert g.n == n
        assert g.is_connected()
        assert best["c4"] == 0, f"n={n}: expected C4=0, got {best['c4']}"
        assert best["c8"] == 0, f"n={n}: expected C8=0, got {best['c8']}"
        assert best["c16"] is not None
        assert g.count_c4_c8() == (0, 0)
        assert g.count_c16() == best["c16"]
        assert res["total_l2_evals"] > 0
        print(
            f"\n  [SA+GLS 5s n={n}] moves/s={res['moves_per_sec']:,.0f} | "
            f"C4={best['c4']} C8={best['c8']} C16={best['c16']} "
            f"min2^k=C{best['min_forbidden_cycle_len']} girth={best['girth']} "
            f"L2={res['total_l2_evals']:,} L3={res['total_l3_evals']:,}"
        )


def test_map_elites_archive_and_autopsy(tmp_path: Path):
    archive_file = tmp_path / "archive.json"
    archive = MapElitesArchive(archive_file)

    pet = eg_core.CubicGraph.petersen()
    entry = EliteEntry(
        n=10,
        min_forbidden_cycle_len=8,
        girth=5,
        graph6=pet.to_graph6(),
        c4=0,
        c8=15,
        c16=0,
        witness_len=None,
        score=15_000.0,
        source="test",
    )
    assert archive.try_insert(entry) is True
    archive.save()

    reloaded = MapElitesArchive(archive_file)
    assert reloaded.best_for_n(10) is not None
    assert reloaded.best_for_n(10).graph6 == pet.to_graph6()

    info = analyze_graph(pet, label="petersen", max_short_cycle=8, verify_seeds=4, verify_budget=1000)
    assert info["girth"] == 5
    assert info["edge_connectivity_min_cut"] == 3
    assert info["c4"] == 0
    assert info["c8"] == 15
    assert info["min_power_of_2_cycle"] == 8
