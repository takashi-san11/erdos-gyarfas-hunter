"""Phase 4 unit tests: BridgeBlock doubling, cycle length cap, and C5-allowed base truncation."""

import eg_core


def test_bridge_block_search_and_doubled_invariants():
    res = eg_core.run_bridge_block_search(
        n_b=25,
        threads=2,
        restarts=2,
        time_budget_secs=1.5,
        candidate_dir=None,
        seed=101,
    )
    assert res["n_b"] == 25
    assert res["doubled_n"] == 50
    g = eg_core.CubicGraph.from_graph6(res["graph6"])
    g.validate()
    assert g.n == 50
    assert g.is_connected()
    assert g.edge_connectivity() == 1  # single bridge
    # Cycle counts on doubled cubic graph are 2x block counts
    c4, c8 = g.count_c4_c8()
    assert c4 == 2 * res["c4"]
    assert c8 == 2 * res["c8"]
    # No cycle > 25 can exist in doubled graph -> C32 is impossible!
    assert g.find_long_cycle_witness(node_budget=30_000, seed=42) is None


def test_c5_allowed_base_truncation_guarantees_c4_c8_c16_zero():
    res = eg_core.search_base_for_truncation(
        base_n=54,
        is_bridge_block=False,
        threads=2,
        restarts=4,
        time_budget_secs=6.0,
        candidate_dir=None,
        seed=202,
    )
    assert res["base_bad_short"] == 0
    assert res["base_c5"] > 0
    assert res["truncated_cubic_n"] == 162
    assert (res["truncated_c4"], res["truncated_c8"], res["truncated_c16"]) == (0, 0, 0)
    g = eg_core.CubicGraph.from_graph6(res["truncated_graph6"])
    g.validate()
    assert g.count_c4_c8() == (0, 0)
    assert g.count_c16() == 0
