"""Performance benchmark for eg_core Level-1 (2-switch C4/C8 delta) and Level-2 (C16 MITM)."""

import sys
import eg_core


def main() -> int:
    print("=" * 72)
    print("eg_core Phase 1 Single-Core Benchmark (release build)")
    print("=" * 72)

    # Primary requirement: n = 64, target > 100,000 Level-1 moves/sec on 1 core
    res64 = eg_core.bench_level1_moves(n=64, num_moves=1_000_000, seed=42, accept_prob=0.1)
    assert res64["final_c4"] == res64["exact_c4"], "Incremental C4 drift detected!"
    assert res64["final_c8"] == res64["exact_c8"], "Incremental C8 drift detected!"

    print("\n[Level 1 — Incremental C4+C8 2-Switch Evaluation (1 core)]")
    for n in (50, 64, 100, 150, 200):
        res = (
            res64
            if n == 64
            else eg_core.bench_level1_moves(n=n, num_moves=500_000, seed=42 + n, accept_prob=0.1)
        )
        assert res["final_c4"] == res["exact_c4"]
        assert res["final_c8"] == res["exact_c8"]
        print(
            f"  n={n:3d} | {res['moves_per_sec']:12,.0f} moves/sec | "
            f"{res['ns_per_move']:6.1f} ns/move | "
            f"evals={res['evaluated_moves']:,} (acc={res['accepted_moves']:,}) | "
            f"final(C4={res['final_c4']}, C8={res['final_c8']}) OK"
        )

    print("\n[Level 2 — Exact C16 Meet-in-the-Middle (1 core)]")
    for n in (50, 64, 100, 150, 200):
        l2 = eg_core.bench_level2_c16(n=n, iters=2000, seed=42 + n)
        print(
            f"  n={n:3d} | per-edge (7+8): {l2['us_per_edge_c16']:6.2f} us "
            f"({l2['edge_evals_per_sec']:9,.0f}/s) | "
            f"full-graph (7+7): {l2['us_per_full_c16']:7.1f} us "
            f"({l2['full_c16_per_sec']:7,.0f}/s) | sample C16={l2['sample_c16']}"
        )

    target = 100_000.0
    achieved = res64["moves_per_sec"]
    print("\n" + "=" * 72)
    status = "PASS" if achieved >= target else "FAIL"
    print(
        f"Target (n=64, 1 core): >= {target:,.0f} moves/sec | "
        f"Achieved: {achieved:,.0f} moves/sec ({achieved / target:.1f}x target) -> {status}"
    )
    print("=" * 72)
    return 0 if achieved >= target else 1


if __name__ == "__main__":
    sys.exit(main())
