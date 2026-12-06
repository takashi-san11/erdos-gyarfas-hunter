"""Phase 6 orchestrator:
- Mission 1a: Exact C16 = 0 phase boundary on free BridgeBlocks n_b = 67, 71, 75, 79, 83, 87, 91 (45s/size).
- Mission 1b: Free untruncated cubic graphs n = 84, 90, 96 (45s/size) vs current record n = 138.
- Mission 2: 5-minute (300s) joint C32 + C64 duel on strict C16 == 0 manifold with 30s checkpoints.
- Mission 3: Structural self-organization autopsy (t = 0s vs t = 300s, including internal 2-edge-cuts).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eg_core
from orchestrator.autopsy import analyze_graph, format_report
from orchestrator.map_elites import EliteEntry, MapElitesArchive

STATE_PATH = Path("results/archive/phase6_state.json")
FALLBACK_NB95_G6 = Path("results/candidates/bridge_nb95_n190_minC32_g3_1.g6")


def load_state() -> Dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: Dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def fmt_thermo(th: Dict[str, Any]) -> str:
    return (
        f"hits={th['hits']}/{th['num_trials']} "
        f"dist={th['distinct_witnesses']} "
        f"mean={th['mean_nodes_all']:.1f} "
        f"med={th['median_nodes']}"
    )


def save_bridge_to_archive(archive: MapElitesArchive, res: Dict[str, Any], source: str) -> None:
    wlen = 32 if res["has_c32_witness"] else (64 if res.get("has_c64_witness") else None)
    entry = EliteEntry(
        n=res["doubled_n"],
        min_forbidden_cycle_len=res["min_forbidden_cycle_len"],
        girth=res["girth"],
        graph6=res["graph6"],
        c4=res["c4"] * 2,
        c8=res["c8"] * 2,
        c16=(res["c16"] * 2) if res["c16"] is not None else None,
        witness_len=wlen,
        score=float(10_000 * res["c4"] + 1_000 * res["c8"] + 100 * (res["c16"] or 0)),
        source=source,
        is_potential_counterexample=res["is_potential_counterexample"],
        metadata={
            "n_b": res["n_b"],
            "block_c16": res["c16"],
            "has_c32": res["has_c32_witness"],
            "has_c64": res.get("has_c64_witness", False),
            "l3_neutral": res["l3_neutral_c16_zero_moves"],
            "l3_best_mean32": res["l3_best_mean_nodes"],
            "l3_best_mean64": res.get("l3_best_mean64_nodes", 0.0),
            "l3_best_penalty": res.get("l3_best_penalty", -1.0),
        },
    )
    archive.try_insert(entry)
    archive.save()


def save_cubic_to_archive(archive: MapElitesArchive, cand: Dict[str, Any], source: str) -> None:
    entry = EliteEntry(
        n=cand["n"],
        min_forbidden_cycle_len=cand["min_forbidden_cycle_len"],
        girth=cand["girth"],
        graph6=cand["graph6"],
        c4=cand["c4"],
        c8=cand["c8"],
        c16=cand["c16"],
        witness_len=cand["witness_len"],
        score=float(cand["energy"]),
        source=source,
        is_potential_counterexample=cand["is_potential_counterexample"],
    )
    archive.try_insert(entry)
    archive.save()


def mission_1a(
    sizes: List[int],
    secs_per_size: float = 45.0,
    threads: int = 2,
) -> None:
    """Probe free untruncated BridgeBlocks n_b = 67..91 to locate exact C16 = 0 threshold."""
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()
    m1a_results: Dict[str, Any] = state.get("mission_1a", {})

    print("=" * 100)
    print(f"Mission 1a — Boundary Probe: Free BridgeBlocks n_b={sizes} ({secs_per_size:.0f}s/size, threads={threads})")
    print("=" * 100, flush=True)

    for idx, n_b in enumerate(sizes):
        res = eg_core.run_bridge_block_search(
            n_b=n_b,
            threads=threads,
            restarts=2,
            time_budget_secs=secs_per_size,
            c8_threshold=3,
            l3_node_budget=50_000,
            l3_max_c16=0,
            t_start=1500.0,
            t_end=3.0,
            gls_weight_inc=5.0,
            gls_bias_prob=0.75,
            candidate_dir="results/candidates",
            seed=6100 + idx * 101 + n_b,
        )
        c16_free = res["c4"] == 0 and res["c8"] == 0 and res["c16"] == 0
        neut_rate = res["l3_neutral_c16_zero_moves"] / max(res["elapsed_secs"], 1e-6)
        status = "C16=0 REACHED!" if c16_free else f"floor C16={res['c16']}"
        print(
            f"  [n_b={n_b:2d} -> n={2*n_b:3d}] {status:15s} | "
            f"C4={res['c4']} C8={res['c8']} C16={res['c16']} "
            f"C32={res['has_c32_witness']} C64={res['has_c64_witness']} | "
            f"girth={res['girth']} | moves/s={res['moves_per_sec']:,.0f} | "
            f"L2={res['total_l2_evals']:,} L3={res['total_l3_evals']:,} "
            f"neut={res['l3_neutral_c16_zero_moves']:,} ({neut_rate:.1f}/s)",
            flush=True,
        )

        # Independently verify and ensure saved if C4=C8=C16=0
        verified = None
        if c16_free:
            g = eg_core.CubicGraph.from_graph6(res["graph6"])
            verified = g.verify(seeds=32, budget_per_seed=80_000)
            cuts = eg_core.analyze_bridge_block_cuts(n_b, [tuple(e) for e in res["block_edges"]])
            print(
                f"    -> VERIFIED: C4={verified['c4']} C8={verified['c8']} C16={verified['c16']} "
                f"min_wit={verified['witness_len']} CE={verified['is_potential_counterexample']} | "
                f"cuts: bridges={cuts['internal_bridges']} 2cuts={cuts['total_2cuts']} "
                f"nontriv={cuts['nontrivial_2cuts']} max_side={cuts['max_bottleneck_small_side']} | "
                f"saved={res['saved_files']}",
                flush=True,
            )

        save_bridge_to_archive(archive, res, f"phase6:m1a_nb{n_b}")
        # Persist compact summary + block_edges (skip final_chain_block_edges to keep JSON light)
        rec = {k: v for k, v in res.items() if k != "final_chain_block_edges"}
        if verified is not None:
            rec["verified"] = {
                "c4": verified["c4"],
                "c8": verified["c8"],
                "c16": verified["c16"],
                "witness_len": verified["witness_len"],
                "is_c4_c8_c16_free": verified["is_c4_c8_c16_free"],
                "is_potential_counterexample": verified["is_potential_counterexample"],
            }
        m1a_results[str(n_b)] = rec
        state["mission_1a"] = m1a_results
        save_state(state)

    # Summary of smallest C16=0 found
    free_nbs = sorted(
        int(k)
        for k, v in m1a_results.items()
        if v["c4"] == 0 and v["c8"] == 0 and v["c16"] == 0
    )
    print(f"\n[Mission 1a DONE] C4=C8=C16=0 reached for n_b = {free_nbs}", flush=True)


def mission_1b(
    sizes: List[int],
    secs_per_size: float = 45.0,
    threads: int = 2,
) -> None:
    """Probe free untruncated cubic graphs n = 84, 90, 96 to try beating the n = 138 record."""
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()
    m1b_results: Dict[str, Any] = state.get("mission_1b", {})

    print("=" * 100)
    print(f"Mission 1b — Free Cubic Graphs (no bridge) n={sizes} ({secs_per_size:.0f}s/size, threads={threads})")
    print("=" * 100, flush=True)

    for idx, n in enumerate(sizes):
        res = eg_core.run_local_search(
            n=n,
            threads=threads,
            restarts=2,
            time_budget_secs=secs_per_size,
            c8_threshold=3,
            l3_node_budget=50_000,
            t_start=1500.0,
            t_end=3.0,
            cool_cycle_steps=200_000,
            three_switch_prob=0.005,
            gls_weight_inc=5.0,
            gls_evaporation=0.90,
            gls_bias_prob=0.75,
            min_component_size=48,
            candidate_dir="results/candidates",
            seed=6200 + idx * 101 + n,
        )
        best = res["best"]
        c16_free = best["c4"] == 0 and best["c8"] == 0 and best["c16"] == 0
        status = "NEW RECORD C16=0!" if c16_free else f"floor C16={best['c16']}"
        print(
            f"  [cubic n={n:3d}] {status:18s} | "
            f"C4={best['c4']} C8={best['c8']} C16={best['c16']} "
            f"min_forb={best['min_forbidden_cycle_len']} girth={best['girth']} | "
            f"moves/s={res['moves_per_sec']:,.0f} | "
            f"L2={res['total_l2_evals']:,} L3={res['total_l3_evals']:,} "
            f"0hits={res['c4_c8_c16_free_hits']}",
            flush=True,
        )
        if c16_free:
            g = eg_core.CubicGraph.from_graph6(best["graph6"])
            rep = g.verify(seeds=32, budget_per_seed=80_000)
            saved = g.save_if_candidate(
                dir="results/candidates",
                stem=f"free_cubic_n{n}_minC{rep['witness_len'] or 0}_g{rep['girth']}",
                seeds=32,
                budget_per_seed=80_000,
            )
            print(
                f"    -> VERIFIED FREE CUBIC n={n}: C4={rep['c4']} C8={rep['c8']} C16={rep['c16']} "
                f"wit={rep['witness_len']} CE={rep['is_potential_counterexample']} | saved={saved}",
                flush=True,
            )
        save_cubic_to_archive(archive, best, f"phase6:m1b_cubic_n{n}")
        m1b_results[str(n)] = {
            "best": best,
            "moves_per_sec": res["moves_per_sec"],
            "total_moves_evaluated": res["total_moves_evaluated"],
            "total_l2_evals": res["total_l2_evals"],
            "total_l3_evals": res["total_l3_evals"],
            "c4_c8_c16_free_hits": res["c4_c8_c16_free_hits"],
            "elapsed_secs": res["elapsed_secs"],
            "saved_files": res["saved_files"],
        }
        state["mission_1b"] = m1b_results
        save_state(state)

    print("[Mission 1b DONE]", flush=True)


def select_seed_for_mission_23(state: Dict[str, Any], force_nb: Optional[int] = None) -> Tuple[int, str, List[Tuple[int, int]], str]:
    """Selects the smallest C4=C8=C16=0 free BridgeBlock from Mission 1a, or falls back to n_b = 95."""
    m1a = state.get("mission_1a", {})
    if force_nb is not None:
        if str(force_nb) in m1a:
            rec = m1a[str(force_nb)]
            if rec["c4"] == 0 and rec["c8"] == 0 and rec["c16"] == 0:
                return force_nb, rec["graph6"], [tuple(e) for e in rec["block_edges"]], f"mission_1a:nb{force_nb}"
        if force_nb == 95 and FALLBACK_NB95_G6.exists():
            g6 = FALLBACK_NB95_G6.read_text(encoding="utf-8").strip()
            nb, edges = eg_core.extract_bridge_block_edges(g6)
            return nb, g6, edges, "phase5:nb95"
        raise ValueError(f"Requested --nb {force_nb} not found as a C4=C8=C16=0 candidate")

    free_candidates = [
        (int(k), v)
        for k, v in m1a.items()
        if v["c4"] == 0 and v["c8"] == 0 and v["c16"] == 0
    ]
    if free_candidates:
        free_candidates.sort(key=lambda kv: kv[0])
        nb, rec = free_candidates[0]
        return nb, rec["graph6"], [tuple(e) for e in rec["block_edges"]], f"mission_1a:nb{nb}"

    if FALLBACK_NB95_G6.exists():
        g6 = FALLBACK_NB95_G6.read_text(encoding="utf-8").strip()
        nb, edges = eg_core.extract_bridge_block_edges(g6)
        return nb, g6, edges, "phase5:nb95_fallback"

    raise RuntimeError("No C4=C8=C16=0 BridgeBlock candidate available for Mission 2/3!")


def measure_joint_thermo(g: eg_core.CubicGraph) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    th32 = g.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
    th64 = g.cycle_thermometer(target_len=64, num_trials=200, budget_per_trial=60_000, seed=142)
    return th32, th64


def mission_23(
    total_secs: float = 300.0,
    slice_secs: float = 30.0,
    threads: int = 2,
    force_nb: Optional[int] = None,
) -> None:
    """Mission 2 (5-min strict C16==0 joint C32+C64 duel, 30s checkpoints) + Mission 3 (structural autopsy)."""
    state = load_state()
    archive = MapElitesArchive("results/archive/archive.json")

    n_b, init_g6, init_edges, seed_src = select_seed_for_mission_23(state, force_nb=force_nb)
    g0 = eg_core.CubicGraph.from_graph6(init_g6)

    print("=" * 108)
    print(
        f"Mission 2 + 3 — Joint C32+C64 Duel on Strict C16 == 0 Manifold | "
        f"n_b={n_b} (n={2*n_b}) | seed={seed_src} | {total_secs:.0f}s ({slice_secs:.0f}s checkpoints)"
    )
    print("=" * 108, flush=True)

    # t = 0s baseline autopsy + cuts + thermometers
    autopsy_t0 = analyze_graph(g0, label=f"Phase6 t=0s n_b={n_b} (n={2*n_b})", max_short_cycle=12)
    cuts_t0 = eg_core.analyze_bridge_block_cuts(n_b, init_edges)
    th32_0, th64_0 = measure_joint_thermo(g0)

    print(format_report(autopsy_t0), flush=True)
    print(
        f"  Internal cuts (t=0s): bridges={cuts_t0['internal_bridges']}, "
        f"total_2cuts={cuts_t0['total_2cuts']}, nontrivial_2cuts={cuts_t0['nontrivial_2cuts']}, "
        f"max_bottleneck_small_side={cuts_t0['max_bottleneck_small_side']}, "
        f"hist={cuts_t0['cut_side_histogram']}",
        flush=True,
    )
    print(
        f"  [t=  0s] C32: {fmt_thermo(th32_0)} | C64: {fmt_thermo(th64_0)} | neut/s=-",
        flush=True,
    )

    timeline: List[Dict[str, Any]] = [
        {
            "t_secs": 0,
            "c32": th32_0,
            "c64": th64_0,
            "slice_neutral_moves": 0,
            "slice_neutral_per_sec": 0.0,
            "cum_neutral_moves": 0,
            "cum_l3_evals": 0,
            "cuts": cuts_t0,
            "c3_block": int(autopsy_t0["short_cycle_distribution"].get("3", 0)) // 2,
            "graph6": init_g6,
        }
    ]

    num_slices = max(1, int(round(total_secs / slice_secs)))
    chain_edges = [init_edges, init_edges]
    cum_neutral = 0
    cum_l3 = 0
    cum_moves = 0

    best_overall_g6 = init_g6
    best_overall_edges = init_edges
    best_overall_score = (
        th32_0["hits"] + th64_0["hits"],
        -(th32_0["mean_nodes_all"] + th64_0["mean_nodes_all"]),
    )
    found_ce = False

    for s_idx in range(1, num_slices + 1):
        t_mark = int(round(s_idx * slice_secs))
        res = eg_core.run_bridge_block_search(
            n_b=n_b,
            threads=threads,
            restarts=2,
            time_budget_secs=slice_secs,
            c8_threshold=2,
            l3_node_budget=60_000,
            l3_max_c16=0,
            t_start=12.0,
            t_end=12.0,
            gls_weight_inc=6.0,
            gls_evaporation=0.90,
            gls_bias_prob=0.80,
            candidate_dir="results/candidates",
            seed=6300 + s_idx * 97 + n_b,
            seed_block_edges=chain_edges,
        )
        chain_edges = [[tuple(e) for e in ch] for ch in res["final_chain_block_edges"]]
        slice_neut = int(res["l3_neutral_c16_zero_moves"])
        slice_rate = slice_neut / max(res["elapsed_secs"], 1e-6)
        cum_neutral += slice_neut
        cum_l3 += int(res["total_l3_evals"])
        cum_moves += int(res["total_moves_evaluated"])

        g_slice = eg_core.CubicGraph.from_graph6(res["graph6"])
        slice_edges = [tuple(e) for e in res["block_edges"]]
        th32, th64 = measure_joint_thermo(g_slice)
        cuts_s = eg_core.analyze_bridge_block_cuts(n_b, slice_edges)
        c3_blk = int(g_slice.count_cycles_exact_dfs(3)) // 2

        score = (th32["hits"] + th64["hits"], -(th32["mean_nodes_all"] + th64["mean_nodes_all"]))
        if res["is_potential_counterexample"] or score < best_overall_score:
            best_overall_score = score
            best_overall_g6 = res["graph6"]
            best_overall_edges = slice_edges

        print(
            f"  [t={t_mark:3d}s] C32: {fmt_thermo(th32)} | C64: {fmt_thermo(th64)} | "
            f"neut={slice_neut:5d} ({slice_rate:5.1f}/s) | C3/blk={c3_blk:2d} "
            f"2cuts={cuts_s['total_2cuts']}({cuts_s['nontrivial_2cuts']}nt,max={cuts_s['max_bottleneck_small_side']})",
            flush=True,
        )

        timeline.append(
            {
                "t_secs": t_mark,
                "c32": th32,
                "c64": th64,
                "slice_neutral_moves": slice_neut,
                "slice_neutral_per_sec": slice_rate,
                "cum_neutral_moves": cum_neutral,
                "cum_l3_evals": cum_l3,
                "l3_best_penalty": res["l3_best_penalty"],
                "cuts": cuts_s,
                "c3_block": c3_blk,
                "graph6": res["graph6"],
                "is_potential_counterexample": res["is_potential_counterexample"],
            }
        )

        save_bridge_to_archive(archive, res, f"phase6:m2_nb{n_b}_t{t_mark}")

        if res["is_potential_counterexample"]:
            found_ce = True
            print(f"\n  !!! POTENTIAL COUNTEREXAMPLE FOUND AT t={t_mark}s !!!", flush=True)
            break

    # Final graph at t=300s (compare both exact live final state AND best-pressure state)
    # Build live final graph from chain_edges[0] as well as best_overall_g6
    g_final_best = eg_core.CubicGraph.from_graph6(best_overall_g6)
    g_final_last = eg_core.CubicGraph.from_graph6(timeline[-1]["graph6"])
    edges_final_last = [tuple(e) for e in eg_core.extract_bridge_block_edges(timeline[-1]["graph6"])[1]]

    # Save evolved final/best candidate explicitly
    saved_best = g_final_best.save_if_candidate(
        dir="results/candidates",
        stem=f"phase6_evolved_best_nb{n_b}_n{2*n_b}_300s",
        seeds=32,
        budget_per_seed=100_000,
    )
    saved_last = g_final_last.save_if_candidate(
        dir="results/candidates",
        stem=f"phase6_evolved_t300_nb{n_b}_n{2*n_b}",
        seeds=32,
        budget_per_seed=100_000,
    )

    # Mission 3: Full structural autopsy comparison (t = 0s vs t = 300s AND best overall)
    autopsy_t300 = analyze_graph(
        g_final_last, label=f"Phase6 t=300s (final slice) n_b={n_b} (n={2*n_b})", max_short_cycle=12
    )
    cuts_t300 = eg_core.analyze_bridge_block_cuts(n_b, edges_final_last)

    autopsy_best = analyze_graph(
        g_final_best, label=f"Phase6 best-pressure n_b={n_b} (n={2*n_b})", max_short_cycle=12
    )
    cuts_best = eg_core.analyze_bridge_block_cuts(n_b, best_overall_edges)

    print("\n" + "=" * 108)
    print(f"Mission 3 — Structural Self-Organization Autopsy: t=0s vs t=300s (n_b={n_b}, n={2*n_b})")
    print("=" * 108)
    print(format_report(autopsy_t300))
    print(
        f"  Internal cuts (t=300s): bridges={cuts_t300['internal_bridges']}, "
        f"total_2cuts={cuts_t300['total_2cuts']}, nontrivial_2cuts={cuts_t300['nontrivial_2cuts']}, "
        f"max_bottleneck_small_side={cuts_t300['max_bottleneck_small_side']}, "
        f"hist={cuts_t300['cut_side_histogram']}"
    )
    if best_overall_g6 != timeline[-1]["graph6"]:
        print("\n" + format_report(autopsy_best))
        print(
            f"  Internal cuts (best): bridges={cuts_best['internal_bridges']}, "
            f"total_2cuts={cuts_best['total_2cuts']}, nontrivial_2cuts={cuts_best['nontrivial_2cuts']}, "
            f"max_bottleneck_small_side={cuts_best['max_bottleneck_small_side']}, "
            f"hist={cuts_best['cut_side_histogram']}"
        )
    print(f"  Saved evolved candidates: best={saved_best}, t300={saved_last}", flush=True)

    run_key = f"mission_23_nb{n_b}"
    state[run_key] = {
        "n_b": n_b,
        "doubled_n": 2 * n_b,
        "seed_source": seed_src,
        "total_secs": total_secs,
        "slice_secs": slice_secs,
        "cum_neutral_moves": cum_neutral,
        "cum_l3_evals": cum_l3,
        "cum_moves": cum_moves,
        "found_ce": found_ce,
        "timeline": timeline,
        "autopsy_t0": autopsy_t0,
        "cuts_t0": cuts_t0,
        "autopsy_t300": autopsy_t300,
        "cuts_t300": cuts_t300,
        "autopsy_best": autopsy_best,
        "cuts_best": cuts_best,
        "saved_best": saved_best,
        "saved_last": saved_last,
    }
    save_state(state)
    print(f"[Mission 2+3 DONE] Saved telemetry & autopsies to {STATE_PATH} under '{run_key}'", flush=True)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 6 Erdős–Gyárfás Hunt Orchestrator")
    p.add_argument("--mission", choices=["1a", "1b", "23"], required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--secs", type=float, default=None, help="Override budget (per-size for 1a/1b, total for 23)")
    p.add_argument("--slice-secs", type=float, default=30.0)
    p.add_argument("--nb", type=int, default=None, help="Force specific n_b for Mission 2+3")
    p.add_argument(
        "--sizes",
        type=str,
        default=None,
        help="Comma-separated sizes override (default 67,71,75,79,83,87,91 for 1a; 84,90,96 for 1b)",
    )
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mission == "1a":
        sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else [67, 71, 75, 79, 83, 87, 91]
        secs = args.secs if args.secs is not None else 45.0
        mission_1a(sizes=sizes, secs_per_size=secs, threads=args.threads)
    elif args.mission == "1b":
        sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else [84, 90, 96]
        secs = args.secs if args.secs is not None else 45.0
        mission_1b(sizes=sizes, secs_per_size=secs, threads=args.threads)
    elif args.mission == "23":
        total = args.secs if args.secs is not None else 300.0
        mission_23(total_secs=total, slice_secs=args.slice_secs, threads=args.threads, force_nb=args.nb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
