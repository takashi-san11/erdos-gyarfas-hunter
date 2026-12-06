"""Phase 5 orchestrator:
- Mission 1: Break C16 = 0 on BridgeBlock n_b = 63 (4 min) and n_b = 61 (2 min).
- Mission 2: Pure C32 duel on C16 == 0 vs C16 <= 1 manifolds with 200-trial C32 thermometer.
- Mission 3: Internal 2-edge-cut BridgeBlock (n1 = 31, n2 = 32 -> n_b = 63) test (2 min).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import eg_core
from orchestrator.autopsy import analyze_graph, format_report
from orchestrator.map_elites import EliteEntry, MapElitesArchive

STATE_PATH = Path("results/archive/phase5_state.json")


def load_state() -> Dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: Dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def fmt_thermo(th: Dict[str, Any]) -> str:
    return (
        f"hits={th['hits']}/{th['num_trials']}, "
        f"distinct={th['distinct_witnesses']}, "
        f"mean_nodes={th['mean_nodes_all']:.1f} (hits_mean={th['mean_nodes_hits']:.1f}, "
        f"median={th['median_nodes']})"
    )


def save_to_archive(archive: MapElitesArchive, res: Dict[str, Any], source: str) -> None:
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
        source=source,
        is_potential_counterexample=res["is_potential_counterexample"],
        metadata={
            "n_b": res["n_b"],
            "block_c16": res["c16"],
            "l3_neutral": res["l3_neutral_c16_zero_moves"],
            "l3_tunnel": res["l3_c16_one_tunnel_moves"],
            "l3_best_mean_nodes": res["l3_best_mean_nodes"],
        },
    )
    archive.try_insert(entry)
    archive.save()


def mission_1(secs_63: float = 240.0, secs_61: float = 120.0, threads: int = 2) -> None:
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()

    # Check if we already have the Phase 4 n_b=63 (n=126) C16=10 block in the archive!
    seed_63_edges = None
    best126 = archive.best_for_n(126)
    if best126 is not None and best126.source.startswith("bridge:nb63"):
        try:
            nb, edges = eg_core.extract_bridge_block_edges(best126.graph6)
            if nb == 63:
                seed_63_edges = edges
                print(
                    f"[Mission 1] Loaded warm seed for n_b=63 from archive "
                    f"(block C16={best126.metadata.get('block_c16')}, edges={len(edges)})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Mission 1] Could not extract seed from archive: {exc}", flush=True)

    # Also build a fresh random block for Chain 1 so we combine warm polish + fresh exploration!
    seeds_63 = None
    if seed_63_edges is not None:
        # Generate a fresh random n_b=63 block via a 0.1s dummy call or run 2 warm seeds?
        # Even better: pass [seed_63_edges] for a 90s focused low-T polish FIRST, then 150s fresh multi-start if needed!
        print(f"\n=== Mission 1a: Low-T focused polish on warm n_b=63 seed ({secs_63 * 0.4:.0f}s) ===", flush=True)
        res_warm = eg_core.run_bridge_block_search(
            n_b=63,
            threads=threads,
            restarts=2,
            time_budget_secs=secs_63 * 0.4,
            c8_threshold=3,
            l3_node_budget=50_000,
            l3_max_c16=1,
            t_start=90.0,
            t_end=3.0,
            candidate_dir="results/candidates",
            seed=5101,
            seed_block_edges=[seed_63_edges, seed_63_edges],
        )
        print(
            f"  [warm n_b=63] moves/s={res_warm['moves_per_sec']:,.0f} | "
            f"C4={res_warm['c4']} C8={res_warm['c8']} C16={res_warm['c16']} "
            f"C32={res_warm['has_c32_witness']} | L2={res_warm['total_l2_evals']:,} "
            f"L3={res_warm['total_l3_evals']:,} 0hits={res_warm['c4_c8_c16_free_hits']} "
            f"neutral={res_warm['l3_neutral_c16_zero_moves']}",
            flush=True,
        )
        save_to_archive(archive, res_warm, "phase5:nb63_warm")
        best63 = res_warm
    else:
        best63 = None

    rem_63 = secs_63 * 0.6 if best63 is not None else secs_63
    if best63 is None or not (best63["c4"] == 0 and best63["c8"] == 0 and best63["c16"] == 0):
        print(f"\n=== Mission 1b: Fresh multi-start search on n_b=63 ({rem_63:.0f}s) ===", flush=True)
        res_fresh = eg_core.run_bridge_block_search(
            n_b=63,
            threads=threads,
            restarts=2,
            time_budget_secs=rem_63,
            c8_threshold=3,
            l3_node_budget=50_000,
            l3_max_c16=1,
            t_start=1500.0,
            t_end=3.0,
            candidate_dir="results/candidates",
            seed=5202,
        )
        print(
            f"  [fresh n_b=63] moves/s={res_fresh['moves_per_sec']:,.0f} | "
            f"C4={res_fresh['c4']} C8={res_fresh['c8']} C16={res_fresh['c16']} "
            f"C32={res_fresh['has_c32_witness']} | L2={res_fresh['total_l2_evals']:,} "
            f"L3={res_fresh['total_l3_evals']:,} 0hits={res_fresh['c4_c8_c16_free_hits']} "
            f"neutral={res_fresh['l3_neutral_c16_zero_moves']}",
            flush=True,
        )
        save_to_archive(archive, res_fresh, "phase5:nb63_fresh")
        if best63 is None or (res_fresh["c4"], res_fresh["c8"], res_fresh["c16"] or 10**9) < (
            best63["c4"],
            best63["c8"],
            best63["c16"] or 10**9,
        ):
            best63 = res_fresh

    state["nb63_free"] = best63
    save_state(state)

    if best63["c4"] == 0 and best63["c8"] == 0 and best63["c16"] == 0:
        g = eg_core.CubicGraph.from_graph6(best63["graph6"])
        info = analyze_graph(g, label="Phase5 n_b=63 (n=126) C4=C8=C16=0", max_short_cycle=12)
        print("\n" + format_report(info), flush=True)
        th = g.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
        print("  C32 Thermometer (200 trials):", fmt_thermo(th), flush=True)
        state["nb63_free_autopsy"] = info
        state["nb63_free_thermo_init"] = th
        save_state(state)

    # Now run n_b = 61 (2 minutes)
    print(f"\n=== Mission 1c: Search on n_b=61 (doubled n=122) ({secs_61:.0f}s) ===", flush=True)
    res61 = eg_core.run_bridge_block_search(
        n_b=61,
        threads=threads,
        restarts=2,
        time_budget_secs=secs_61,
        c8_threshold=3,
        l3_node_budget=50_000,
        l3_max_c16=1,
        t_start=1500.0,
        t_end=3.0,
        candidate_dir="results/candidates",
        seed=5303,
    )
    print(
        f"  [n_b=61] moves/s={res61['moves_per_sec']:,.0f} | "
        f"C4={res61['c4']} C8={res61['c8']} C16={res61['c16']} "
        f"C32={res61['has_c32_witness']} | L2={res61['total_l2_evals']:,} "
        f"L3={res61['total_l3_evals']:,} 0hits={res61['c4_c8_c16_free_hits']} "
        f"neutral={res61['l3_neutral_c16_zero_moves']}",
        flush=True,
    )
    save_to_archive(archive, res61, "phase5:nb61")
    state["nb61_free"] = res61
    if res61["c4"] == 0 and res61["c8"] == 0 and res61["c16"] == 0:
        g61 = eg_core.CubicGraph.from_graph6(res61["graph6"])
        info61 = analyze_graph(g61, label="Phase5 n_b=61 (n=122) C4=C8=C16=0", max_short_cycle=12)
        print("\n" + format_report(info61), flush=True)
        th61 = g61.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
        print("  C32 Thermometer (200 trials):", fmt_thermo(th61), flush=True)
        state["nb61_free_autopsy"] = info61
        state["nb61_free_thermo_init"] = th61
    save_state(state)


def mission_2(secs_strict: float = 180.0, secs_tunnel: float = 90.0, threads: int = 2) -> None:
    state = load_state()
    archive = MapElitesArchive("results/archive/archive.json")

    cand = None
    for key in ("nb63_free", "nb61_free", "nb63_2cut_free", "nb63_2cut_strict"):
        item = state.get(key)
        if item and item["c4"] == 0 and item["c8"] == 0 and item["c16"] == 0:
            cand = item
            cand_key = key
            break

    if cand is None:
        print("[Mission 2] No C4=C8=C16=0 BridgeBlock candidate found yet in state!", flush=True)
        return

    n_b = cand["n_b"]
    edges = [tuple(e) for e in cand["block_edges"]]
    g_before = eg_core.CubicGraph.from_graph6(cand["graph6"])
    th_before = g_before.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
    print("=" * 96)
    print(f"Mission 2 — Pure C32 Duel on {cand_key} (n_b={n_b}, n={2*n_b})")
    print(f"  BEFORE C32 Thermometer: {fmt_thermo(th_before)}")
    print("=" * 96, flush=True)

    # 1. Strict C16 == 0 manifold (3 minutes)
    print(f"\n[Mission 2a] Strict manifold C16 == 0 ({secs_strict:.0f}s)...", flush=True)
    res_strict = eg_core.run_bridge_block_search(
        n_b=n_b,
        threads=threads,
        restarts=2,
        time_budget_secs=secs_strict,
        c8_threshold=2,
        l3_node_budget=60_000,
        l3_max_c16=0,
        t_start=15.0,
        t_end=5.0,
        gls_weight_inc=6.0,
        gls_bias_prob=0.80,
        candidate_dir="results/candidates",
        seed=6101,
        seed_block_edges=[edges, edges],
    )
    g_s = eg_core.CubicGraph.from_graph6(res_strict["graph6"])
    th_s = g_s.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
    neut_rate_s = res_strict["l3_neutral_c16_zero_moves"] / max(res_strict["elapsed_secs"], 1e-6)
    print(
        f"  [C16==0 strict] moves/s={res_strict['moves_per_sec']:,.0f} | "
        f"L2={res_strict['total_l2_evals']:,} L3={res_strict['total_l3_evals']:,} | "
        f"neutral_C16=0={res_strict['l3_neutral_c16_zero_moves']:,} ({neut_rate_s:.2f}/s) | "
        f"CE={res_strict['is_potential_counterexample']}",
        flush=True,
    )
    print(f"  AFTER (C16==0) C32 Thermometer: {fmt_thermo(th_s)}", flush=True)
    save_to_archive(archive, res_strict, f"phase5:l3_strict_nb{n_b}")

    # 2. Tunneling manifold C16 <= 1 (90s comparison)
    print(f"\n[Mission 2b] Tunneling manifold C16 <= 1 ({secs_tunnel:.0f}s)...", flush=True)
    res_tun = eg_core.run_bridge_block_search(
        n_b=n_b,
        threads=threads,
        restarts=2,
        time_budget_secs=secs_tunnel,
        c8_threshold=2,
        l3_node_budget=60_000,
        l3_max_c16=1,
        t_start=45.0,
        t_end=10.0,
        gls_weight_inc=6.0,
        gls_bias_prob=0.80,
        candidate_dir="results/candidates",
        seed=6202,
        seed_block_edges=[edges, edges],
    )
    g_t = eg_core.CubicGraph.from_graph6(res_tun["graph6"])
    th_t = g_t.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
    neut_rate_t = res_tun["l3_neutral_c16_zero_moves"] / max(res_tun["elapsed_secs"], 1e-6)
    print(
        f"  [C16<=1 tunnel] moves/s={res_tun['moves_per_sec']:,.0f} | "
        f"L2={res_tun['total_l2_evals']:,} L3={res_tun['total_l3_evals']:,} | "
        f"neutral_C16=0={res_tun['l3_neutral_c16_zero_moves']:,} ({neut_rate_t:.2f}/s) | "
        f"tunnel_C16=1={res_tun['l3_c16_one_tunnel_moves']:,} | "
        f"CE={res_tun['is_potential_counterexample']}",
        flush=True,
    )
    print(f"  AFTER (C16<=1) C32 Thermometer: {fmt_thermo(th_t)}", flush=True)
    save_to_archive(archive, res_tun, f"phase5:l3_tunnel_nb{n_b}")

    state["mission2"] = {
        "source_key": cand_key,
        "before_thermo": th_before,
        "strict_c16_0": {
            "res": res_strict,
            "thermo": th_s,
            "neutral_per_sec": neut_rate_s,
        },
        "tunnel_c16_1": {
            "res": res_tun,
            "thermo": th_t,
            "neutral_per_sec": neut_rate_t,
        },
    }
    save_state(state)


def mission_3(secs_strict: float = 120.0, secs_free: float = 60.0, threads: int = 2) -> None:
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()

    s1 = eg_core.bridge_block_with_2cut(n1=31, n2=32, seed=7101)
    s2 = eg_core.bridge_block_with_2cut(n1=31, n2=32, seed=7102)
    seeds = [s1["block_edges"], s2["block_edges"]]

    print("\n" + "=" * 96)
    print(f"Mission 3a — BridgeBlock n_b=63 with PRESERVED internal 2-edge-cut (31 | 32) ({secs_strict:.0f}s)")
    print("=" * 96, flush=True)
    res_2cut = eg_core.run_bridge_block_search(
        n_b=63,
        threads=threads,
        restarts=2,
        time_budget_secs=secs_strict,
        c8_threshold=3,
        l3_node_budget=50_000,
        l3_max_c16=1,
        preserve_2cut_split=31,
        t_start=1500.0,
        t_end=3.0,
        candidate_dir="results/candidates",
        seed=7201,
        seed_block_edges=seeds,
    )
    print(
        f"  [2-cut preserved] moves/s={res_2cut['moves_per_sec']:,.0f} | "
        f"C4={res_2cut['c4']} C8={res_2cut['c8']} C16={res_2cut['c16']} "
        f"C32={res_2cut['has_c32_witness']} | L2={res_2cut['total_l2_evals']:,} "
        f"L3={res_2cut['total_l3_evals']:,} 0hits={res_2cut['c4_c8_c16_free_hits']}",
        flush=True,
    )
    save_to_archive(archive, res_2cut, "phase5:nb63_2cut_preserved")
    state["nb63_2cut_strict"] = res_2cut

    g_2c = eg_core.CubicGraph.from_graph6(res_2cut["graph6"])
    info_2c = analyze_graph(g_2c, label="Phase5 n_b=63 (2-cut 31|32 preserved)", max_short_cycle=12)
    print(format_report(info_2c), flush=True)
    th_2c = g_2c.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
    print(f"  C32 Thermometer (2-cut preserved): {fmt_thermo(th_2c)}", flush=True)
    state["nb63_2cut_strict_autopsy"] = info_2c
    state["nb63_2cut_strict_thermo"] = th_2c

    # Also test freeing the 2-cut starting from the 2-cut optimized block (60s)
    print(f"\n=== Mission 3b — Unfreezing 2-cut from best 2-cut seed ({secs_free:.0f}s) ===", flush=True)
    res_unfree = eg_core.run_bridge_block_search(
        n_b=63,
        threads=threads,
        restarts=2,
        time_budget_secs=secs_free,
        c8_threshold=3,
        l3_node_budget=50_000,
        l3_max_c16=1,
        preserve_2cut_split=None,
        t_start=120.0,
        t_end=3.0,
        candidate_dir="results/candidates",
        seed=7302,
        seed_block_edges=[res_2cut["block_edges"], res_2cut["block_edges"]],
    )
    print(
        f"  [2-cut -> free] moves/s={res_unfree['moves_per_sec']:,.0f} | "
        f"C4={res_unfree['c4']} C8={res_unfree['c8']} C16={res_unfree['c16']} "
        f"C32={res_unfree['has_c32_witness']} | L2={res_unfree['total_l2_evals']:,} "
        f"L3={res_unfree['total_l3_evals']:,} 0hits={res_unfree['c4_c8_c16_free_hits']}",
        flush=True,
    )
    save_to_archive(archive, res_unfree, "phase5:nb63_2cut_unfrozen")
    state["nb63_2cut_free"] = res_unfree
    if res_unfree["c4"] == 0 and res_unfree["c8"] == 0 and res_unfree["c16"] == 0:
        g_uf = eg_core.CubicGraph.from_graph6(res_unfree["graph6"])
        th_uf = g_uf.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
        print(f"  C32 Thermometer (2-cut -> free): {fmt_thermo(th_uf)}", flush=True)
        state["nb63_2cut_free_thermo"] = th_uf
    save_state(state)


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 5 BridgeBlock n_b=63/61 campaigns")
    p.add_argument("--mission", choices=["1", "2", "3"], required=True)
    p.add_argument("--secs-63", type=float, default=240.0)
    p.add_argument("--secs-61", type=float, default=120.0)
    p.add_argument("--secs-strict", type=float, default=180.0)
    p.add_argument("--secs-tunnel", type=float, default=90.0)
    p.add_argument("--secs-2cut", type=float, default=120.0)
    p.add_argument("--secs-2cut-free", type=float, default=60.0)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()

    if args.mission == "1":
        mission_1(secs_63=args.secs_63, secs_61=args.secs_61, threads=args.threads)
    elif args.mission == "2":
        mission_2(secs_strict=args.secs_strict, secs_tunnel=args.secs_tunnel, threads=args.threads)
    elif args.mission == "3":
        mission_3(secs_strict=args.secs_2cut, secs_free=args.secs_2cut_free, threads=args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
