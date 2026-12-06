"""Phase 8 orchestrator:
- Mission 2a: Free cubic C4=C8=C16=0 compression n = 80, 78, 76, 74, 72 (90 s/size)
              with O(1) anti-trivial-triangle-swap filter active.
- Mission 2b: BridgeBlock polish n_b = 67 (from C16=4) -> 65 -> 63 (90 s/size) with filter active.
- Mission 3: 3-minute Spectral Tunneling (C16 <= 4) + C64 hunt on the smallest cubic record (n <= 82),
             30 s checkpoints tracking lambda_2, nontrivial_2cuts, C32/C64 thermometers, and distinct
             C16 == 0 visits & spectra.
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

STATE_PATH = Path("results/archive/phase8_state.json")
PHASE7_STATE_PATH = Path("results/archive/phase7_state.json")
PHASE6_STATE_PATH = Path("results/archive/phase6_state.json")
RECORD_N82_G6 = Path("results/candidates/free_cubic_n82_minC32_g3.g6")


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


def measure_joint_thermo(g: eg_core.CubicGraph) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    th32 = g.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=42)
    th64 = g.cycle_thermometer(target_len=64, num_trials=200, budget_per_trial=60_000, seed=142)
    return th32, th64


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
        metadata={"n_b": res["n_b"], "block_c16": res["c16"]},
    )
    archive.try_insert(entry)
    archive.save()


def mission_2a(sizes: List[int], secs_per_size: float = 90.0, threads: int = 2) -> None:
    """Mission 2a: Free cubic compression n = 80, 78, 76, 74, 72 with anti-trivial-triangle filter."""
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()
    p7 = json.loads(PHASE7_STATE_PATH.read_text(encoding="utf-8")) if PHASE7_STATE_PATH.exists() else {}
    m2a_out: Dict[str, Any] = state.get("mission_2a", {})

    smallest_record = eg_core.CubicGraph.from_graph6(RECORD_N82_G6.read_text(encoding="utf-8").strip())
    smallest_g6_path = str(RECORD_N82_G6)

    # Check if we have the Phase 7 n=80 C16=1 candidate to pair with shrink_cubic(80) from n=82
    p7_n80_g6 = p7.get("mission_1b", {}).get("80", {}).get("best", {}).get("graph6")

    print("=" * 104)
    print(f"Mission 2a — Free Cubic Descent {sizes} ({secs_per_size:.0f}s/size, anti-trivial-triangle filter ON)")
    print("=" * 104, flush=True)

    for idx, n in enumerate(sizes):
        shrunk_g = smallest_record.shrink_cubic(n, trials=256, seed=8100 + idx * 101 + n)
        sc4, sc8 = shrunk_g.count_c4_c8()
        sc16 = shrunk_g.count_c16() if (sc4 == 0 and sc8 <= 6) else None
        seed_list = [shrunk_g.to_graph6(), shrunk_g.to_graph6()]
        extra_note = ""
        if n == 80 and p7_n80_g6:
            g80_p7 = eg_core.CubicGraph.from_graph6(p7_n80_g6)
            seed_list = [p7_n80_g6, shrunk_g.to_graph6()]
            extra_note = f" + Phase7 n=80 C16={g80_p7.count_c16()}"

        print(
            f"\n  [cubic n={n:2d}] Shrunk from n={smallest_record.n} -> init C4={sc4}, C8={sc8}, C16={sc16}{extra_note}",
            flush=True,
        )

        # Phase A (50s): warm low-T polish from shrunk (+ C16=1 seed for n=80)
        warm_s = secs_per_size * 0.55
        res_w = eg_core.run_local_search(
            n=n,
            threads=threads,
            restarts=2,
            time_budget_secs=warm_s,
            c8_threshold=3,
            l3_node_budget=50_000,
            t_start=90.0,
            t_end=2.0,
            cool_cycle_steps=160_000,
            three_switch_prob=0.015,
            gls_weight_inc=5.0,
            gls_evaporation=0.90,
            gls_bias_prob=0.75,
            min_component_size=48,
            candidate_dir="results/candidates",
            seed=8200 + idx * 101 + n,
            seed_graph6_list=seed_list,
        )
        best = res_w["best"]
        best_run = res_w
        print(
            f"    [warm  n={n:2d}] C4={best['c4']} C8={best['c8']} C16={best['c16']} "
            f"min_forb={best['min_forbidden_cycle_len']} | moves/s={res_w['moves_per_sec']:,.0f} "
            f"L2={res_w['total_l2_evals']:,} 0hits={res_w['c4_c8_c16_free_hits']}",
            flush=True,
        )
        save_cubic_to_archive(archive, best, f"phase8:m2a_cubic_n{n}_warm")

        if not (best["c4"] == 0 and best["c8"] == 0 and best["c16"] == 0):
            # Phase B (40s): 1 chain fresh random + 1 chain second shrunk seed (different RNG)
            rem_s = secs_per_size - warm_s
            shrunk_g2 = smallest_record.shrink_cubic(n, trials=256, seed=8500 + idx * 101 + n)
            res_b = eg_core.run_local_search(
                n=n,
                threads=threads,
                restarts=2,
                time_budget_secs=rem_s,
                c8_threshold=3,
                l3_node_budget=50_000,
                t_start=200.0,
                t_end=2.0,
                cool_cycle_steps=180_000,
                three_switch_prob=0.02,
                gls_weight_inc=5.0,
                gls_evaporation=0.90,
                gls_bias_prob=0.75,
                min_component_size=48,
                candidate_dir="results/candidates",
                seed=8300 + idx * 101 + n,
                seed_graph6_list=[best["graph6"], shrunk_g2.to_graph6()],
            )
            bb = res_b["best"]
            print(
                f"    [repol n={n:2d}] C4={bb['c4']} C8={bb['c8']} C16={bb['c16']} "
                f"min_forb={bb['min_forbidden_cycle_len']} | moves/s={res_b['moves_per_sec']:,.0f} "
                f"L2={res_b['total_l2_evals']:,} 0hits={res_b['c4_c8_c16_free_hits']}",
                flush=True,
            )
            save_cubic_to_archive(archive, bb, f"phase8:m2a_cubic_n{n}_repol")
            if (bb["c4"], bb["c8"], bb["c16"] if bb["c16"] is not None else 10**9) < (
                best["c4"],
                best["c8"],
                best["c16"] if best["c16"] is not None else 10**9,
            ):
                best = bb
                best_run = res_b

        c16_free = best["c4"] == 0 and best["c8"] == 0 and best["c16"] == 0
        rec: Dict[str, Any] = {
            "n": n,
            "shrunk_init": {"from_n": smallest_record.n, "c4": sc4, "c8": sc8, "c16": sc16},
            "best": best,
            "moves_per_sec": best_run["moves_per_sec"],
            "total_l2_evals": best_run["total_l2_evals"],
            "c4_c8_c16_free_hits": best_run["c4_c8_c16_free_hits"],
            "c16_free": c16_free,
        }
        if c16_free:
            g_new = eg_core.CubicGraph.from_graph6(best["graph6"])
            rep = g_new.verify(seeds=32, budget_per_seed=80_000)
            saved = g_new.save_if_candidate(
                dir="results/candidates",
                stem=f"free_cubic_n{n}_minC{rep['witness_len'] or 0}_g{rep['girth']}",
                seeds=32,
                budget_per_seed=80_000,
            )
            th32, th64 = measure_joint_thermo(g_new)
            rec["verified"] = {
                "c4": rep["c4"],
                "c8": rep["c8"],
                "c16": rep["c16"],
                "witness_len": rep["witness_len"],
                "is_c4_c8_c16_free": rep["is_c4_c8_c16_free"],
                "is_potential_counterexample": rep["is_potential_counterexample"],
            }
            rec["saved"] = saved
            rec["lambda2"] = g_new.fiedler_lambda2()
            rec["thermo_c32"] = th32
            rec["thermo_c64"] = th64
            print(
                f"    >>> NEW RECORD FREE CUBIC n={n}: C4=0 C8=0 C16=0 wit={rep['witness_len']} "
                f"lam2={rec['lambda2']:.5f} | C32: {fmt_thermo(th32)} | C64: {fmt_thermo(th64)} | saved={saved}",
                flush=True,
            )
            smallest_record = g_new
            if saved:
                smallest_g6_path = saved[1]

        m2a_out[str(n)] = rec
        state["mission_2a"] = m2a_out
        state["smallest_cubic_record_n"] = smallest_record.n
        state["smallest_cubic_record_g6_path"] = smallest_g6_path
        save_state(state)

        if not c16_free:
            print(f"\n  [Mission 2a] n={n} stopped at C16={best['c16']} — smallest record is n={smallest_record.n}.", flush=True)
            break

    print(f"[Mission 2a DONE] Smallest C4=C8=C16=0 free cubic record: n={smallest_record.n} ({smallest_g6_path})", flush=True)


def mission_2b(secs_per_size: float = 90.0, threads: int = 2) -> None:
    """Mission 2b: Retest BridgeBlock n_b = 67 (from C16=4) -> 65 -> 63 with anti-trivial-triangle filter."""
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()
    p6 = json.loads(PHASE6_STATE_PATH.read_text(encoding="utf-8")) if PHASE6_STATE_PATH.exists() else {}
    m2b_out: Dict[str, Any] = state.get("mission_2b", {})

    warm_edges: Optional[List[Tuple[int, int]]] = None
    nb67_p6 = p6.get("mission_1a", {}).get("67")
    if nb67_p6 and nb67_p6.get("block_edges"):
        warm_edges = [tuple(e) for e in nb67_p6["block_edges"]]

    print("=" * 104)
    print(f"Mission 2b — BridgeBlock Retest n_b = 67 -> 65 -> 63 ({secs_per_size:.0f}s/size, anti-trivial-triangle filter ON)")
    print("=" * 104, flush=True)

    for idx, n_b in enumerate([67, 65, 63]):
        warm_s = secs_per_size * 0.65
        res_w = eg_core.run_bridge_block_search(
            n_b=n_b,
            threads=threads,
            restarts=2,
            time_budget_secs=warm_s,
            c8_threshold=3,
            l3_node_budget=50_000,
            l3_max_c16=0,
            t_start=65.0,
            t_end=2.0,
            gls_weight_inc=5.0,
            gls_bias_prob=0.75,
            candidate_dir="results/candidates",
            seed=8600 + idx * 131 + n_b,
            seed_block_edges=[warm_edges, warm_edges] if warm_edges is not None else None,
        )
        best_res = res_w
        print(
            f"  [warm  n_b={n_b}] C4={res_w['c4']} C8={res_w['c8']} C16={res_w['c16']} "
            f"moves/s={res_w['moves_per_sec']:,.0f} L2={res_w['total_l2_evals']:,} neut={res_w['l3_neutral_c16_zero_moves']:,}",
            flush=True,
        )
        save_bridge_to_archive(archive, res_w, f"phase8:m2b_nb{n_b}_warm")

        if not (best_res["c4"] == 0 and best_res["c8"] == 0 and best_res["c16"] == 0):
            rem_s = secs_per_size - warm_s
            res_f = eg_core.run_bridge_block_search(
                n_b=n_b,
                threads=threads,
                restarts=2,
                time_budget_secs=rem_s,
                c8_threshold=3,
                l3_node_budget=50_000,
                l3_max_c16=0,
                t_start=1500.0,
                t_end=2.0,
                gls_weight_inc=5.0,
                gls_bias_prob=0.75,
                candidate_dir="results/candidates",
                seed=8700 + idx * 131 + n_b,
            )
            print(
                f"  [fresh n_b={n_b}] C4={res_f['c4']} C8={res_f['c8']} C16={res_f['c16']} "
                f"moves/s={res_f['moves_per_sec']:,.0f} L2={res_f['total_l2_evals']:,} neut={res_f['l3_neutral_c16_zero_moves']:,}",
                flush=True,
            )
            save_bridge_to_archive(archive, res_f, f"phase8:m2b_nb{n_b}_fresh")
            if (res_f["c4"], res_f["c8"], res_f["c16"] if res_f["c16"] is not None else 10**9) < (
                best_res["c4"],
                best_res["c8"],
                best_res["c16"] if best_res["c16"] is not None else 10**9,
            ):
                best_res = res_f

        c16_free = best_res["c4"] == 0 and best_res["c8"] == 0 and best_res["c16"] == 0
        rec = {k: v for k, v in best_res.items() if k != "final_chain_block_edges"}
        if c16_free:
            g = eg_core.CubicGraph.from_graph6(best_res["graph6"])
            rep = g.verify(seeds=32, budget_per_seed=80_000)
            saved = g.save_if_candidate(
                dir="results/candidates",
                stem=f"phase8_bridge_nb{n_b}_n{2*n_b}_minC{rep['witness_len'] or 0}_g{rep['girth']}",
                seeds=32,
                budget_per_seed=80_000,
            )
            rec["verified"] = rep
            rec["saved_explicit"] = saved
            print(f"    >>> NEW RECORD BridgeBlock n_b={n_b} C16=0! saved={saved}", flush=True)

        m2b_out[str(n_b)] = rec
        state["mission_2b"] = m2b_out
        save_state(state)

        if not c16_free:
            print(f"  [Mission 2b] n_b={n_b} held at floor C16={best_res['c16']} — stopping.", flush=True)
            break

        if n_b > 63:
            _, warm_edges = eg_core.shrink_bridge_block(
                n_b, [tuple(e) for e in best_res["block_edges"]], n_b - 2, trials=96, seed=8650 + n_b
            )

    print("[Mission 2b DONE]", flush=True)


def mission_3(
    total_secs: float = 180.0,
    slice_secs: float = 30.0,
    threads: int = 2,
    force_g6_path: Optional[str] = None,
) -> None:
    """Mission 3: 3-minute Spectral Tunneling (C16 <= 4) + C64 hunt on smallest cubic record."""
    state = load_state()
    if force_g6_path:
        g6_path = Path(force_g6_path)
    else:
        g6_path = Path(state.get("smallest_cubic_record_g6_path", str(RECORD_N82_G6)))

    init_g6 = g6_path.read_text(encoding="utf-8").strip()
    g0 = eg_core.CubicGraph.from_graph6(init_g6)
    n = g0.n

    print("=" * 118)
    print(
        f"Mission 3 — Spectral Tunneling (C16 <= 4) + C64 Hunt | cubic n={n} ({g6_path.name}) | "
        f"{total_secs:.0f}s ({slice_secs:.0f}s checkpoints) | anti-trivial-triangle filter ON"
    )
    print("=" * 118, flush=True)

    aut_t0 = analyze_graph(g0, label=f"Phase8 M3 t=0s cubic n={n}", max_short_cycle=12)
    lam2_0 = g0.fiedler_lambda2()
    cuts_0 = g0.analyze_internal_cuts()
    th32_0, th64_0 = measure_joint_thermo(g0)

    print(
        f"  [t=  0s] lam2={lam2_0:.5f} | bridges={cuts_0['internal_bridges']} "
        f"2cuts={cuts_0['nontrivial_2cuts']}(max={cuts_0['max_bottleneck_small_side']}) | "
        f"C32: {fmt_thermo(th32_0)} | C64: {fmt_thermo(th64_0)}",
        flush=True,
    )

    timeline: List[Dict[str, Any]] = [
        {
            "t_secs": 0,
            "best_lam2": lam2_0,
            "cuts": cuts_0,
            "c32": th32_0,
            "c64": th64_0,
            "c64_best_candidate": {
                "lambda2": lam2_0,
                "c32": th32_0,
                "c64": th64_0,
                "cuts": cuts_0,
            },
            "slice_c16_zero_moves": 0,
            "slice_tunnel_moves": 0,
            "slice_distinct_states": 1,
            "slice_distinct_spectra": 1,
            "slice_trivial_filtered": 0,
            "graph6": init_g6,
        }
    ]

    num_slices = max(1, int(round(total_secs / slice_secs)))
    chain_g6s = [init_g6, init_g6]

    best_lam2 = lam2_0
    best_lam2_g6 = init_g6
    best_c64_score = (th64_0["hits"], -th64_0["mean_nodes_all"])
    best_c64_g6 = init_g6
    best_c64_th64 = th64_0
    best_c64_th32 = th32_0

    cum_c16_zero = 0
    cum_tunnel = 0
    cum_triv = 0
    all_distinct_g6s = {init_g6}
    found_ce = False
    found_c64_zero = False

    # Gentle sawtooth temperatures per 30 s slice: high enough to tunnel C16=1..4, low enough to polish C16=0
    slice_temps = [
        (16.0, 2.0),
        (14.0, 1.5),
        (12.0, 1.2),
        (12.0, 1.0),
        (10.0, 0.8),
        (8.0, 0.5),
    ]

    for s_idx in range(1, num_slices + 1):
        t_mark = int(round(s_idx * slice_secs))
        ts, te = slice_temps[(s_idx - 1) % len(slice_temps)]

        res = eg_core.run_spectral_c16_zero_search(
            is_bridge_block=False,
            real_n=n,
            seed_graph6_list=chain_g6s,
            seed_block_edges=None,
            threads=threads,
            restarts=2,
            time_budget_secs=slice_secs,
            w_lambda2=1000.0,
            w_l3=0.0,
            w_c64=1.2,
            max_c16_tunnel=4,
            c16_tunnel_penalty=8.0,
            t_start=ts,
            t_end=te,
            fiedler_bias_prob=0.55,
            lanczos_steps=28,
            l3_node_budget=60_000,
            candidate_dir="results/candidates",
            seed=8800 + s_idx * 107 + n,
        )

        # Resume chains continuously (allowing tunnel states C16 <= 4!)
        chain_g6s = list(res["final_chain_graph6s"])
        cum_c16_zero += int(res["l3_neutral_c16_zero_moves"])
        cum_tunnel += int(res["c16_tunnel_moves"])
        cum_triv += int(res["trivial_tri_swaps_filtered"])

        # Evaluate best-lambda_2 C16==0 state of this slice
        g_lam = eg_core.CubicGraph.from_graph6(res["best_graph6"])
        c4l, c8l = g_lam.count_c4_c8()
        c16l = g_lam.count_c16()
        if c4l == 0 and c8l == 0 and c16l == 0:
            all_distinct_g6s.add(res["best_graph6"])
            lam_s = g_lam.fiedler_lambda2()
            cuts_s = g_lam.analyze_internal_cuts()
            th32_s, th64_s = measure_joint_thermo(g_lam)
            if lam_s < best_lam2:
                best_lam2 = lam_s
                best_lam2_g6 = res["best_graph6"]
            sc_l = (th64_s["hits"], -th64_s["mean_nodes_all"])
            if sc_l < best_c64_score:
                best_c64_score = sc_l
                best_c64_g6 = res["best_graph6"]
                best_c64_th64 = th64_s
                best_c64_th32 = th32_s
        else:
            # Slice never touched C16 == 0 (remained in tunnel); report global best C16 == 0
            g_lam = eg_core.CubicGraph.from_graph6(best_lam2_g6)
            lam_s = best_lam2
            cuts_s = g_lam.analyze_internal_cuts()
            th32_s, th64_s = measure_joint_thermo(g_lam)

        # Also evaluate best-C64 C16==0 state of this slice if distinct!
        g_c64 = eg_core.CubicGraph.from_graph6(res["best_c64_graph6"])
        c4c, c8c = g_c64.count_c4_c8()
        c16c = g_c64.count_c16()
        if c4c == 0 and c8c == 0 and c16c == 0 and res["best_c64_graph6"] != res["best_graph6"]:
            all_distinct_g6s.add(res["best_c64_graph6"])
            lam_c = g_c64.fiedler_lambda2()
            cuts_c = g_c64.analyze_internal_cuts()
            th32_c, th64_c = measure_joint_thermo(g_c64)
            sc_c = (th64_c["hits"], -th64_c["mean_nodes_all"])
            if sc_c < best_c64_score:
                best_c64_score = sc_c
                best_c64_g6 = res["best_c64_graph6"]
                best_c64_th64 = th64_c
                best_c64_th32 = th32_c
        else:
            lam_c, cuts_c, th32_c, th64_c = lam_s, cuts_s, th32_s, th64_s

        # Pick the more interesting (best C64) thermometer to highlight alongside min-lambda2
        print(
            f"  [t={t_mark:3d}s] lam2={lam_s:.5f}(min={best_lam2:.5f}) | "
            f"br={cuts_s['internal_bridges']} 2c={cuts_s['nontrivial_2cuts']}(max={cuts_s['max_bottleneck_small_side']}) | "
            f"C32: {fmt_thermo(th32_s)} | C64(lam): {fmt_thermo(th64_s)} | "
            f"C64(best): {fmt_thermo(th64_c)} | "
            f"C16=0:{res['l3_neutral_c16_zero_moves']}({res['distinct_c16_zero_states']}st/{res['distinct_c16_zero_spectra']}sp) "
            f"tun:{res['c16_tunnel_moves']} triv_rej:{res['trivial_tri_swaps_filtered']}",
            flush=True,
        )

        timeline.append(
            {
                "t_secs": t_mark,
                "best_lam2": lam_s,
                "global_min_lam2": best_lam2,
                "cuts": cuts_s,
                "c32": th32_s,
                "c64": th64_s,
                "c64_best_candidate": {
                    "lambda2": lam_c,
                    "cuts": cuts_c,
                    "c32": th32_c,
                    "c64": th64_c,
                    "graph6": res["best_c64_graph6"],
                },
                "slice_c16_zero_moves": res["l3_neutral_c16_zero_moves"],
                "slice_tunnel_moves": res["c16_tunnel_moves"],
                "slice_distinct_states": res["distinct_c16_zero_states"],
                "slice_distinct_spectra": res["distinct_c16_zero_spectra"],
                "slice_trivial_filtered": res["trivial_tri_swaps_filtered"],
                "graph6": res["best_graph6"],
            }
        )

        if res["found_c64_zero"]:
            found_c64_zero = True
            print(f"    !!! C64 = 0 CANDIDATE DETECTED AT t={t_mark}s !!!", flush=True)
        if res["is_potential_counterexample"]:
            found_ce = True
            print(f"    !!! POTENTIAL COUNTEREXAMPLE FOUND AT t={t_mark}s !!!", flush=True)
            break

    # Final autopsies & persistence for BOTH min-lambda_2 and best-C64 C16==0 states
    g_min_lam = eg_core.CubicGraph.from_graph6(best_lam2_g6)
    saved_lam = g_min_lam.save_if_candidate(
        dir="results/candidates",
        stem=f"phase8_tunnel_cubic_n{n}_minlam",
        seeds=32,
        budget_per_seed=100_000,
    )
    aut_min_lam = analyze_graph(
        g_min_lam, label=f"Phase8 Tunnel Min-lambda_2 ({best_lam2:.5f}) cubic n={n}", max_short_cycle=12
    )
    cuts_min_lam = g_min_lam.analyze_internal_cuts()
    th32_ml, th64_ml = measure_joint_thermo(g_min_lam)

    g_best_c64 = eg_core.CubicGraph.from_graph6(best_c64_g6)
    saved_c64 = g_best_c64.save_if_candidate(
        dir="results/candidates",
        stem=f"phase8_tunnel_cubic_n{n}_bestC64",
        seeds=32,
        budget_per_seed=100_000,
    )
    aut_best_c64 = analyze_graph(
        g_best_c64, label=f"Phase8 Tunnel Best-C64 cubic n={n}", max_short_cycle=12
    )
    cuts_best_c64 = g_best_c64.analyze_internal_cuts()
    lam2_bc64 = g_best_c64.fiedler_lambda2()

    # Hamming edge distance vs t=0
    e0 = set(g0.edges())
    elam = set(g_min_lam.edges())
    ec64 = set(g_best_c64.edges())
    pct_lam = 100.0 * len(e0 ^ elam) / max(2 * len(e0), 1)
    pct_c64 = 100.0 * len(e0 ^ ec64) / max(2 * len(e0), 1)

    print("\n" + "=" * 118)
    print(
        f"Mission 3 Summary (cubic n={n}): lam2 {lam2_0:.5f} -> {best_lam2:.5f} ({(best_lam2/lam2_0 - 1)*100:+.1f}%) | "
        f"cum C16=0 moves={cum_c16_zero:,}, tunnel moves={cum_tunnel:,}, triv_swaps_filtered={cum_triv:,}"
    )
    print("=" * 118)
    print(format_report(aut_min_lam))
    print(f"  Min-lam2 cuts={cuts_min_lam} | edges_replaced={pct_lam:.1f}%")
    print(f"  Min-lam2 C32: {fmt_thermo(th32_ml)} | C64: {fmt_thermo(th64_ml)}")
    if best_c64_g6 != best_lam2_g6:
        print("\n" + format_report(aut_best_c64))
        print(f"  Best-C64 lam2={lam2_bc64:.5f} | cuts={cuts_best_c64} | edges_replaced={pct_c64:.1f}%")
        print(f"  Best-C64 C32: {fmt_thermo(best_c64_th32)} | C64: {fmt_thermo(best_c64_th64)}")
    print(f"  Saved: min_lam={saved_lam}, best_c64={saved_c64}", flush=True)

    state["mission_3"] = {
        "n": n,
        "seed_path": str(g6_path),
        "init_lambda2": lam2_0,
        "best_lambda2": best_lam2,
        "best_c64_lambda2": lam2_bc64,
        "pct_edges_replaced_min_lam": pct_lam,
        "pct_edges_replaced_best_c64": pct_c64,
        "cum_c16_zero_moves": cum_c16_zero,
        "cum_tunnel_moves": cum_tunnel,
        "cum_trivial_filtered": cum_triv,
        "found_c64_zero": found_c64_zero,
        "found_ce": found_ce,
        "timeline": timeline,
        "autopsy_t0": aut_t0,
        "cuts_t0": cuts_0,
        "autopsy_min_lam2": aut_min_lam,
        "cuts_min_lam2": cuts_min_lam,
        "thermo_min_lam2": {"c32": th32_ml, "c64": th64_ml},
        "autopsy_best_c64": aut_best_c64,
        "cuts_best_c64": cuts_best_c64,
        "thermo_best_c64": {"c32": best_c64_th32, "c64": best_c64_th64},
        "saved_lam": saved_lam,
        "saved_c64": saved_c64,
    }
    save_state(state)
    print("[Mission 3 DONE]", flush=True)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 8 Erdős–Gyárfás Hunt Orchestrator")
    p.add_argument("--mission", choices=["2a", "2b", "3"], required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--secs", type=float, default=None)
    p.add_argument("--slice-secs", type=float, default=30.0)
    p.add_argument("--sizes", type=str, default=None)
    p.add_argument("--g6-path", type=str, default=None)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mission == "2a":
        sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else [80, 78, 76, 74, 72]
        mission_2a(sizes=sizes, secs_per_size=args.secs or 90.0, threads=args.threads)
    elif args.mission == "2b":
        mission_2b(secs_per_size=args.secs or 90.0, threads=args.threads)
    elif args.mission == "3":
        mission_3(
            total_secs=args.secs or 180.0,
            slice_secs=args.slice_secs,
            threads=args.threads,
            force_g6_path=args.g6_path,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
