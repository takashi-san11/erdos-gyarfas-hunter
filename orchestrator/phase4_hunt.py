"""Phase 4 CLI: Strategy A (BridgeBlock Zone 1 & Zone 2) and Strategy B (C5-allowed Y-Delta base search)."""

from __future__ import annotations

import argparse
import sys
import eg_core
from orchestrator.map_elites import EliteEntry, MapElitesArchive


def run_strategy_a(
    zone1_sizes: list[int],
    zone2_sizes: list[int],
    zone1_secs: float,
    zone2_secs: float,
    threads: int,
    restarts: int,
    l3_max_c16: int,
    archive_path: str,
    candidate_dir: str,
    seed: int,
) -> None:
    archive = MapElitesArchive(archive_path)

    for zone_name, sizes, budget in [
        ("ZONE 1 (n_b <= 31: C32/C64/C128 IMPOSSIBLE!)", zone1_sizes, zone1_secs),
        ("ZONE 2 (33 <= n_b <= 63: C64/C128 IMPOSSIBLE, hard-capped L3 C32)", zone2_sizes, zone2_secs),
    ]:
        if not sizes:
            continue
        print("\n" + "=" * 108)
        print(f"Strategy A — {zone_name} | {budget:.0f}s/size | restarts={restarts}, threads={threads or 'auto'}")
        print("=" * 108)
        print(
            f"{'n_b':>4} | {'2*n_b':>5} | {'Moves/s':>9} | {'C4':>2} | {'C8':>2} | {'C16':>4} | "
            f"{'C32?':>4} | {'Min2^k':>6} | {'Girth':>5} | {'L2/L3 Evals':>14} | {'0hits':>5} | {'Status'}"
        )
        print("-" * 108)

        for idx, n_b in enumerate(sizes):
            res = eg_core.run_bridge_block_search(
                n_b=n_b,
                threads=threads,
                restarts=restarts,
                time_budget_secs=budget,
                c8_threshold=3,
                l3_node_budget=50_000,
                l3_max_c16=l3_max_c16,
                candidate_dir=candidate_dir,
                seed=seed + idx * 131 + n_b * 17,
            )
            c16_s = str(res["c16"]) if res["c16"] is not None else "-"
            c32_s = "N/A" if n_b <= 31 else ("YES" if res["has_c32_witness"] else ("NO!" if res["c16"] == 0 and res["c8"] == 0 and res["c4"] == 0 else "-"))
            min_k = "NONE!" if res["min_forbidden_cycle_len"] == 0 else f"C{res['min_forbidden_cycle_len']}"
            l2_l3 = f"{res['total_l2_evals']:,}/{res['total_l3_evals']:,}"
            status = (
                "COUNTEREXAMPLE!!"
                if res["is_potential_counterexample"]
                else ("C4/C8/C16-FREE" if res["c4"] == 0 and res["c8"] == 0 and res["c16"] == 0 else "")
            )
            print(
                f"{n_b:4d} | {res['doubled_n']:5d} | {res['moves_per_sec']:9,.0f} | "
                f"{res['c4']:2d} | {res['c8']:2d} | {c16_s:>4} | {c32_s:>4} | {min_k:>6} | "
                f"{res['girth']:5d} | {l2_l3:>14} | {res['c4_c8_c16_free_hits']:5d} | {status}",
                flush=True,
            )

            entry = EliteEntry(
                n=res["doubled_n"],
                min_forbidden_cycle_len=res["min_forbidden_cycle_len"],
                girth=res["girth"],
                graph6=res["graph6"],
                c4=res["c4"] * 2,
                c8=res["c8"] * 2,
                c16=(res["c16"] * 2) if res["c16"] is not None else None,
                witness_len=32 if res["has_c32_witness"] else None,
                score=float(10_000 * res["c4"] + 1_000 * res["c8"] + 100 * (res["c16"] or 0)),
                source=f"bridge:nb{n_b}",
                is_potential_counterexample=res["is_potential_counterexample"],
                metadata={"n_b": n_b, "block_c16": res["c16"], "l3_neutral": res["l3_neutral_c16_zero_moves"]},
            )
            archive.try_insert(entry)
            archive.save()


def run_strategy_b(
    cubic_bases: list[int],
    bridge_bases: list[int],
    secs_per_base: float,
    threads: int,
    restarts: int,
    archive_path: str,
    candidate_dir: str,
    seed: int,
) -> None:
    archive = MapElitesArchive(archive_path)

    for label, is_bridge, sizes in [
        ("Cubic bases (C5 allowed; truncated n = 3*n0)", False, cubic_bases),
        ("BridgeBlock bases (C5 allowed; truncated block = 3*n0-2 <= 61, doubled = 6*n0-4)", True, bridge_bases),
    ]:
        if not sizes:
            continue
        print("\n" + "=" * 112)
        print(f"Strategy B — {label} | {secs_per_base:.0f}s/size | restarts={restarts}, threads={threads or 'auto'}")
        print("=" * 112)
        print(
            f"{'n0':>4} | {'Trunc_n':>7} | {'Bad(3,4,6,7,8)':>14} | {'C5':>4} | "
            f"{'Sum(C11..16)':>12} | {'Trunc(4,8,16)':>13} | {'Min2^k':>6} | {'Moves':>10} | {'Status'}"
        )
        print("-" * 112)

        for idx, n0 in enumerate(sizes):
            res = eg_core.search_base_for_truncation(
                base_n=n0,
                is_bridge_block=is_bridge,
                threads=threads,
                restarts=restarts,
                time_budget_secs=secs_per_base,
                candidate_dir=candidate_dir,
                seed=seed + idx * 71 + n0 * 29,
            )
            mid_s = str(res["base_c11_to_c16_sum"]) if res["base_c11_to_c16_sum"] is not None else "-"
            if res["truncated_c4"] is not None:
                tr_s = f"({res['truncated_c4']},{res['truncated_c8']},{res['truncated_c16']})"
                mf = res["truncated_min_forbidden"]
                min_k = "NONE!" if mf == 0 else f"C{mf}"
            else:
                tr_s = "-"
                min_k = "-"
            status = (
                "COUNTEREXAMPLE!!"
                if res["is_potential_counterexample"]
                else ("C4/C8/C16-FREE" if res["base_bad_short"] == 0 else f"short={res['base_short_cycles']}")
            )
            print(
                f"{n0:4d} | {res['truncated_cubic_n']:7d} | {res['base_bad_short']:14d} | "
                f"{res['base_c5']:4d} | {mid_s:>12} | {tr_s:>13} | {min_k:>6} | "
                f"{res['total_moves']:10,} | {status}",
                flush=True,
            )

            if res["truncated_graph6"] is not None and res["base_bad_short"] == 0:
                mf = res["truncated_min_forbidden"] or 0
                entry = EliteEntry(
                    n=res["truncated_cubic_n"],
                    min_forbidden_cycle_len=mf,
                    girth=3,
                    graph6=res["truncated_graph6"],
                    c4=res["truncated_c4"],
                    c8=res["truncated_c8"],
                    c16=res["truncated_c16"],
                    witness_len=mf if mf >= 32 else None,
                    score=float(res["base_c11_to_c16_sum"] or 0),
                    source=f"trunc_c5ok:{'blk' if is_bridge else 'cub'}{n0}",
                    is_potential_counterexample=res["is_potential_counterexample"],
                    metadata={
                        "base_n": n0,
                        "base_c5": res["base_c5"],
                        "base_c11_to_c16": res["base_c11_to_c16"],
                    },
                )
                archive.try_insert(entry)
                archive.save()


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 4 structural campaigns (Strategies A & B)")
    p.add_argument("--mode", choices=["all", "A", "B"], default="all")
    p.add_argument("--zone1", type=str, default="25,27,29,31")
    p.add_argument("--zone2", type=str, default="33,37,45,59")
    p.add_argument("--zone1-secs", type=float, default=60.0)
    p.add_argument("--zone2-secs", type=float, default=45.0)
    p.add_argument("--l3-max-c16", type=int, default=1)
    p.add_argument("--cubic-bases", type=str, default="20,22,24,26,28,30,34,40,46,52")
    p.add_argument("--bridge-bases", type=str, default="15,17,19,21")
    p.add_argument("--base-secs", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--archive", type=str, default="results/archive/archive.json")
    p.add_argument("--candidate-dir", type=str, default="results/candidates")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    parse_list = lambda s: [int(x.strip()) for x in s.split(",") if x.strip()]

    if args.mode in ("all", "A"):
        run_strategy_a(
            zone1_sizes=parse_list(args.zone1),
            zone2_sizes=parse_list(args.zone2),
            zone1_secs=args.zone1_secs,
            zone2_secs=args.zone2_secs,
            threads=args.threads,
            restarts=args.restarts,
            l3_max_c16=args.l3_max_c16,
            archive_path=args.archive,
            candidate_dir=args.candidate_dir,
            seed=args.seed,
        )
    if args.mode in ("all", "B"):
        run_strategy_b(
            cubic_bases=parse_list(args.cubic_bases),
            bridge_bases=parse_list(args.bridge_bases),
            secs_per_base=args.base_secs,
            threads=args.threads,
            restarts=args.restarts,
            archive_path=args.archive,
            candidate_dir=args.candidate_dir,
            seed=args.seed + 5000,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
