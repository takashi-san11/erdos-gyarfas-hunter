"""Objective B: High-girth (girth >= 9) cubic graph construction + Y-Delta truncation (n = 58 -> 174)."""

from __future__ import annotations

import argparse
import sys
import eg_core
from orchestrator.autopsy import analyze_graph, format_report
from orchestrator.map_elites import EliteEntry, MapElitesArchive


def run_truncation_experiment(
    base_sizes: list[int],
    time_budget: float = 20.0,
    restarts: int = 4,
    threads: int = 0,
    archive_path: str = "results/archive/archive.json",
    candidate_dir: str = "results/candidates",
    seed: int = 42,
) -> None:
    archive = MapElitesArchive(archive_path)

    for n0 in base_sizes:
        print("=" * 88)
        print(f"[Truncation Experiment] Searching girth >= 9 cubic graph at n0={n0} (truncated n={3*n0})...")
        hg = eg_core.search_high_girth_cubic(
            n=n0,
            target_girth=9,
            threads=threads,
            restarts=restarts,
            time_budget_secs=time_budget,
            seed=seed + n0,
        )
        print(
            f"  Base n0={n0}: girth={hg['girth']} | C3..C8={hg['short_cycles']} | "
            f"moves={hg['total_moves']:,} in {hg['elapsed_secs']:.2f}s"
        )
        if hg["girth"] < 9:
            print(f"  [!] Did not reach girth 9 on n0={n0} within {time_budget:.1f}s (reached girth {hg['girth']}).")
            continue

        g_base = eg_core.CubicGraph.from_graph6(hg["graph6"])
        g_trunc = g_base.truncate_cubic()
        g_trunc.validate()

        c4, c8 = g_trunc.count_c4_c8()
        c16 = g_trunc.count_c16()
        print(
            f"  Truncated n={g_trunc.n}: connected={g_trunc.is_connected()} | "
            f"C4={c4}, C8={c8}, C16={c16} (guaranteed 0 by girth>=9 theorem!)"
        )
        assert (c4, c8, c16) == (0, 0, 0)

        saved = g_trunc.save_if_candidate(
            dir=candidate_dir,
            stem=f"truncated_g{hg['girth']}_n{g_trunc.n}",
            seeds=32,
            budget_per_seed=100_000,
        )
        print(f"  Saved verified candidate: {saved}")

        info = analyze_graph(
            g_trunc,
            label=f"Truncated girth-{hg['girth']} (n0={n0} -> n={g_trunc.n})",
            max_short_cycle=12,
            verify_seeds=32,
            verify_budget=100_000,
        )
        print(format_report(info))

        entry = EliteEntry(
            n=g_trunc.n,
            min_forbidden_cycle_len=info["min_power_of_2_cycle"] or 0,
            girth=info["girth"],
            graph6=info["graph6"],
            c4=info["c4"],
            c8=info["c8"],
            c16=info["c16"],
            witness_len=info["witness_len"],
            score=float(info["witness_len"] or 0),
            source=f"truncate:g{hg['girth']}_n{n0}",
            is_potential_counterexample=info["is_potential_counterexample"],
            metadata={
                "base_n": n0,
                "base_girth": hg["girth"],
                "distinct_long_witnesses": info["distinct_long_witnesses_100_trials"],
            },
        )
        archive.try_insert(entry)
        archive.save()


def main() -> int:
    p = argparse.ArgumentParser(description="High-girth truncation experiment (n0 -> 3*n0)")
    p.add_argument("--base-sizes", type=str, default="58,60,64")
    p.add_argument("--time-budget", type=float, default=20.0)
    p.add_argument("--restarts", type=int, default=4)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    sizes = [int(x.strip()) for x in args.base_sizes.split(",") if x.strip()]
    run_truncation_experiment(
        base_sizes=sizes,
        time_budget=args.time_budget,
        restarts=args.restarts,
        threads=args.threads,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
