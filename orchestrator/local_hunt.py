"""CLI for parallel Simulated Annealing + Guided Local Search + MAP-Elites."""

from __future__ import annotations

import argparse
import sys
from typing import List

import eg_core

from orchestrator.config import LocalSearchConfig
from orchestrator.map_elites import EliteEntry, MapElitesArchive


def run_local_hunt(cfg: LocalSearchConfig) -> None:
    archive = MapElitesArchive(cfg.archive_path)

    print("=" * 108)
    print(
        f"Local SA+GLS Hunt | sizes={cfg.sizes} | {cfg.time_budget_secs:.1f}s/size | "
        f"restarts={cfg.restarts}, threads={cfg.threads or 'auto'} | "
        f"seed_from_archive={cfg.seed_from_archive}, mixed_seeds={cfg.mixed_seeds}"
    )
    print("=" * 108)
    print(
        f"{'n':>4} | {'Seeds':>5} | {'Moves/s':>9} | {'C4':>2} | {'C8':>3} | "
        f"{'C16':>5} | {'Min2^k':>6} | {'Girth':>5} | {'L2/L3 Evals':>14} | "
        f"{'L2s/L3s':>11} | {'0-hits':>6} | {'L3stay/esc'}"
    )
    print("-" * 108)

    total_inserted = 0
    for idx, n in enumerate(cfg.sizes):
        seed_g6s: List[str] = []
        if cfg.seed_from_archive or cfg.mixed_seeds:
            k_arch = max(1, cfg.restarts // 2) if cfg.mixed_seeds else cfg.restarts
            arch_seeds = archive.top_seeds_for_n(n, k=k_arch)
            seed_g6s.extend(arch_seeds)
            if cfg.mixed_seeds and len(seed_g6s) < cfg.restarts:
                for r_i in range(cfg.restarts - len(seed_g6s)):
                    rg = eg_core.CubicGraph.random_connected(n, seed=cfg.seed + idx * 997 + r_i * 37)
                    seed_g6s.append(rg.to_graph6())

        res = eg_core.run_local_search(
            n=n,
            threads=cfg.threads,
            restarts=cfg.restarts,
            time_budget_secs=cfg.time_budget_secs,
            max_steps=cfg.max_steps,
            c8_threshold=cfg.c8_threshold,
            l3_node_budget=cfg.l3_node_budget,
            t_start=cfg.t_start,
            t_end=cfg.t_end,
            cool_cycle_steps=cfg.cool_cycle_steps,
            three_switch_prob=cfg.three_switch_prob,
            gls_weight_inc=cfg.gls_weight_inc,
            gls_evaporation=cfg.gls_evaporation,
            gls_bias_prob=cfg.gls_bias_prob,
            min_component_size=cfg.min_component_size,
            candidate_dir=cfg.candidate_dir,
            seed=cfg.seed + idx * 997,
            seed_graph6_list=seed_g6s if seed_g6s else None,
        )

        source_tag = (
            "local_mixed"
            if cfg.mixed_seeds
            else ("local_seeded" if seed_g6s else "local_random")
        )
        for cb in res["chain_bests"]:
            entry = EliteEntry.from_result_dict(
                cb,
                source=source_tag,
                metadata={
                    "chain_id": cb["chain_id"],
                    "seeded_from_archive": bool(seed_g6s),
                    "moves_per_sec": res["moves_per_sec"],
                },
            )
            if archive.try_insert(entry):
                total_inserted += 1

        archive.save()

        b = res["best"]
        tel = res["telemetry"]
        c16_s = str(b["c16"]) if b["c16"] is not None else "-"
        min_k_s = "NONE!" if b["min_forbidden_cycle_len"] == 0 else f"C{b['min_forbidden_cycle_len']}"
        l2_l3 = f"{res['total_l2_evals']:,}/{res['total_l3_evals']:,}"
        l2_l3_t = f"{tel['l2_time_secs']:.1f}/{tel['l3_time_secs']:.1f}"
        stay_esc = f"{tel['l3_neutral_c16_zero_moves']}/{tel['l3_escapes_to_c16_pos']}"
        print(
            f"{n:4d} | {len(seed_g6s):5d} | {res['moves_per_sec']:9,.0f} | "
            f"{b['c4']:2d} | {b['c8']:3d} | {c16_s:>5} | {min_k_s:>6} | "
            f"{b['girth']:5d} | {l2_l3:>14} | {l2_l3_t:>11} | "
            f"{res['c4_c8_c16_free_hits']:6d} | {stay_esc}",
            flush=True,
        )
        if b["is_potential_counterexample"]:
            print(
                f"\n[!!!] POTENTIAL COUNTEREXAMPLE FOUND at n={n}: g6={b['graph6']} "
                f"(saved: {res['saved_files']})\n",
                flush=True,
            )

    print("-" * 108)
    print(
        f"Archive updated: {total_inserted} cells improved "
        f"(total archive cells: {len(archive.cells)}, path: {cfg.archive_path})"
    )


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SA + GLS local search + MAP-Elites hunt")
    p.add_argument(
        "--sizes",
        type=str,
        default="50,56,60,64,72,80,96,100",
        help="Comma-separated even graph sizes",
    )
    p.add_argument("--time-per-size", type=float, default=10.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--restarts", type=int, default=4)
    p.add_argument("--c8-threshold", type=int, default=2)
    p.add_argument("--l3-budget", type=int, default=50_000)
    p.add_argument("--t-start", type=float, default=1_500.0)
    p.add_argument("--t-end", type=float, default=8.0)
    p.add_argument("--three-switch-prob", type=float, default=0.005)
    p.add_argument("--seed-from-archive", action="store_true")
    p.add_argument("--mixed-seeds", action="store_true", help="Mix half archive seeds + half random")
    p.add_argument("--archive", type=str, default="results/archive/archive.json")
    p.add_argument("--candidate-dir", type=str, default="results/candidates")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    cfg = LocalSearchConfig(
        sizes=sizes,
        threads=args.threads,
        restarts=args.restarts,
        time_budget_secs=args.time_per_size,
        max_steps=args.max_steps,
        c8_threshold=args.c8_threshold,
        l3_node_budget=args.l3_budget,
        t_start=args.t_start,
        t_end=args.t_end,
        three_switch_prob=args.three_switch_prob,
        seed_from_archive=args.seed_from_archive,
        mixed_seeds=args.mixed_seeds,
        candidate_dir=args.candidate_dir or None,
        archive_path=args.archive,
        seed=args.seed,
    )
    run_local_hunt(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
