"""CLI for algebraic Voltage Graph exploration over Z_m, D_k, and Z_a x Z_b (n = 50..200)."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List, Tuple

import eg_core

from orchestrator.config import VoltageHuntConfig
from orchestrator.map_elites import EliteEntry, MapElitesArchive, rank_tuple

# Priority order favoring girth>=5 bases (Petersen, Heawood), non-abelian D_k, and diverse multigraphs
BASE_PRIORITY = {
    "petersen_10": 0,
    "heawood_14": 1,
    "wagner_8": 2,
    "cube_q3_8": 3,
    "prism_6": 4,
    "k33_6": 5,
    "theta_ring_6": 6,
    "k4_4": 7,
    "double_dipole_4": 8,
    "loop_chain_4": 9,
    "dumbbell_2": 10,
    "theta_2": 11,
}


def _pair_priority(pair: Tuple[str, str]) -> Tuple[int, int, str]:
    base_name, group_spec = pair
    b_prio = BASE_PRIORITY.get(base_name, 99)
    # Slightly favor non-abelian dihedral D_k, then direct products, then cyclic Z_m
    if group_spec.startswith("D"):
        g_prio = 0
    elif "x" in group_spec:
        g_prio = 1
    else:
        g_prio = 2
    return (b_prio, g_prio, group_spec)


def run_voltage_hunt(cfg: VoltageHuntConfig, max_pairs_per_n: int = 8) -> Dict[int, EliteEntry]:
    archive = MapElitesArchive(cfg.archive_path)
    sizes = list(range(cfg.n_min, cfg.n_max + 1, cfg.step))

    # Build prioritized sweep plan covering every even n in [n_min, n_max]
    plan: List[Tuple[int, str, str]] = []
    for n in sizes:
        pairs = eg_core.enumerate_voltage_pairs(n)
        pairs.sort(key=_pair_priority)
        for base_name, group_spec in pairs[:max_pairs_per_n]:
            plan.append((n, base_name, group_spec))

    if not plan:
        print("No valid (base, group) pairs found for the requested size range.")
        return {}

    per_pair_secs = (
        cfg.per_pair_secs
        if cfg.per_pair_secs is not None
        else max(0.03, cfg.total_time_budget_secs / len(plan))
    )

    print("=" * 94)
    print(
        f"Voltage Graph Hunt | n={cfg.n_min}..{cfg.n_max} (step {cfg.step}) | "
        f"{len(plan)} (base, group) pairs | ~{per_pair_secs:.3f}s/pair | "
        f"restarts={cfg.restarts}, threads={cfg.threads or 'auto'}"
    )
    print("=" * 94)

    t0 = time.perf_counter()
    best_by_n: Dict[int, EliteEntry] = {}
    total_valid_lifts = 0
    inserted_cells = 0
    saved_candidates: List[str] = []

    for idx, (n, base_name, group_spec) in enumerate(plan):
        elapsed = time.perf_counter() - t0
        if cfg.per_pair_secs is None and elapsed >= cfg.total_time_budget_secs * 1.05:
            break

        res = eg_core.optimize_voltage(
            base_name=base_name,
            group_spec=group_spec,
            threads=cfg.threads,
            restarts=cfg.restarts,
            time_budget_secs=per_pair_secs,
            max_evals_per_chain=cfg.max_evals_per_chain,
            c8_threshold=cfg.c8_threshold,
            l3_node_budget=cfg.l3_node_budget,
            min_component_size=cfg.min_component_size,
            candidate_dir=cfg.candidate_dir,
            seed=cfg.seed + idx * 131,
        )
        total_valid_lifts += int(res["valid_lifts_evaluated"])
        saved_candidates.extend(res["saved_files"])

        if not res["found_valid"] or res["graph6"] is None:
            continue

        source = f"voltage:{base_name}x{group_spec}"
        entry = EliteEntry.from_result_dict(
            res,
            source=source,
            metadata={
                "base_name": base_name,
                "group_name": group_spec,
                "voltages": res["voltages"],
                "valid_lifts_evaluated": res["valid_lifts_evaluated"],
            },
        )
        if archive.try_insert(entry):
            inserted_cells += 1

        cur_best = best_by_n.get(n)
        if cur_best is None or rank_tuple(entry) < rank_tuple(cur_best):
            best_by_n[n] = entry

        if entry.is_potential_counterexample:
            print(
                f"\n[!!!] POTENTIAL COUNTEREXAMPLE FOUND: n={n} via {source} "
                f"(girth={entry.girth}, g6={entry.graph6})\n"
            )

    archive.save()
    total_elapsed = time.perf_counter() - t0

    print_summary_table(best_by_n)
    print(
        f"\nCompleted in {total_elapsed:.2f}s | valid lifts evaluated: {total_valid_lifts:,} | "
        f"archive cells updated: {inserted_cells} (total cells: {len(archive.cells)}) | "
        f"saved candidate files: {len(saved_candidates)}"
    )
    return best_by_n


def print_summary_table(best_by_n: Dict[int, EliteEntry]) -> None:
    print(
        f"\n{'n':>4} | {'Source (Base x Group)':<26} | {'C4':>4} | {'C8':>5} | "
        f"{'C16':>6} | {'Min 2^k':>7} | {'Girth':>5} | {'Status'}"
    )
    print("-" * 94)
    for n in sorted(best_by_n):
        e = best_by_n[n]
        c16_s = str(e.c16) if e.c16 is not None else "-"
        min_k_s = "NONE!" if e.min_forbidden_cycle_len == 0 else f"C{e.min_forbidden_cycle_len}"
        src = e.source.removeprefix("voltage:")
        status = ""
        if e.is_potential_counterexample:
            status = "POTENTIAL COUNTEREXAMPLE"
        elif e.c4 == 0 and e.c8 == 0 and e.c16 == 0:
            status = "C4/C8/C16-FREE"
        elif e.c4 == 0 and e.c8 == 0:
            status = "C4/C8-FREE"
        elif e.c4 == 0:
            status = "C4-FREE"
        print(
            f"{n:4d} | {src:<26} | {e.c4:4d} | {e.c8:5d} | "
            f"{c16_s:>6} | {min_k_s:>7} | {e.girth:5d} | {status}"
        )


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Algebraic Voltage Graph hunt (Erdős–Gyárfás)")
    p.add_argument("--n-min", type=int, default=50)
    p.add_argument("--n-max", type=int, default=200)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--time-budget", type=float, default=60.0, help="Total wall time budget (s)")
    p.add_argument("--per-pair-secs", type=float, default=None, help="Override time per (base,group)")
    p.add_argument("--max-pairs-per-n", type=int, default=8, help="Max (base,group) pairs per n")
    p.add_argument("--max-evals-per-chain", type=int, default=4_000)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--restarts", type=int, default=4)
    p.add_argument("--c8-threshold", type=int, default=2)
    p.add_argument("--l3-budget", type=int, default=40_000)
    p.add_argument("--archive", type=str, default="results/archive/archive.json")
    p.add_argument("--candidate-dir", type=str, default="results/candidates")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = VoltageHuntConfig(
        n_min=args.n_min,
        n_max=args.n_max,
        step=args.step,
        threads=args.threads,
        restarts=args.restarts,
        total_time_budget_secs=args.time_budget,
        per_pair_secs=args.per_pair_secs,
        max_evals_per_chain=args.max_evals_per_chain,
        c8_threshold=args.c8_threshold,
        l3_node_budget=args.l3_budget,
        candidate_dir=args.candidate_dir or None,
        archive_path=args.archive,
        seed=args.seed,
    )
    run_voltage_hunt(cfg, max_pairs_per_n=args.max_pairs_per_n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
