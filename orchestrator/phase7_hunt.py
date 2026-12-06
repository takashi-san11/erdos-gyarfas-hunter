"""Phase 7 orchestrator:
- Mission 1a: BridgeBlock C16 = 0 compression on n_b = 67 (from C16=4) -> 65 -> 63 (2 min each).
- Mission 1b: Free cubic C16 = 0 compression descending from n = 96 -> 92, 88, 84, 80, 76, 72 (90 s/size)
              using Delta->Y / edge-deletion `shrink_cubic` + fresh multi-start.
- Mission 2 (cubic n = 96 & bridge n_b = 87): 3-minute Fiedler lambda_2 minimization strictly on
              the C16 == 0 manifold with 30 s checkpoints (lambda_2, bridges, 2-cuts, C32 & C64 thermometers).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eg_core
from orchestrator.autopsy import analyze_graph, format_report
from orchestrator.map_elites import EliteEntry, MapElitesArchive

STATE_PATH = Path("results/archive/phase7_state.json")
PHASE6_STATE_PATH = Path("results/archive/phase6_state.json")
RECORD_N96_G6 = Path("results/candidates/free_cubic_n96_minC32_g3.g6")
RECORD_NB87_G6 = Path("results/candidates/bridge_nb87_n174_minC32_g3_1.g6")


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


def mission_1a(secs_per_size: float = 120.0, threads: int = 2) -> None:
    """Mission 1a: BridgeBlock compression n_b = 67 (from C16=4) -> 65 -> 63."""
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()
    p6 = json.loads(PHASE6_STATE_PATH.read_text(encoding="utf-8")) if PHASE6_STATE_PATH.exists() else {}
    m1a_out: Dict[str, Any] = state.get("mission_1a", {})

    print("=" * 100)
    print(f"Mission 1a — BridgeBlock Compression n_b = 67 -> 65 -> 63 ({secs_per_size:.0f}s/size, threads={threads})")
    print("=" * 100, flush=True)

    # Seed for n_b = 67 from Phase 6 C16=4 best
    warm_edges: Optional[List[Tuple[int, int]]] = None
    nb67_p6 = p6.get("mission_1a", {}).get("67")
    if nb67_p6 and nb67_p6.get("block_edges"):
        warm_edges = [tuple(e) for e in nb67_p6["block_edges"]]
        print(
            f"  [n_b=67] Loaded Phase 6 warm seed: C4={nb67_p6['c4']}, C8={nb67_p6['c8']}, C16={nb67_p6['c16']}",
            flush=True,
        )

    for idx, n_b in enumerate([67, 65, 63]):
        best_res = None

        # Phase A: Warm low-T polish (half budget) if warm_edges available
        if warm_edges is not None:
            warm_secs = secs_per_size * 0.5
            print(f"\n  [n_b={n_b} -> n={2*n_b}] Warm low-T polish ({warm_secs:.0f}s)...", flush=True)
            res_w = eg_core.run_bridge_block_search(
                n_b=n_b,
                threads=threads,
                restarts=2,
                time_budget_secs=warm_secs,
                c8_threshold=3,
                l3_node_budget=50_000,
                l3_max_c16=0,
                t_start=60.0,
                t_end=2.5,
                gls_weight_inc=5.0,
                gls_bias_prob=0.75,
                candidate_dir="results/candidates",
                seed=7100 + idx * 131 + n_b,
                seed_block_edges=[warm_edges, warm_edges],
            )
            print(
                f"    [warm  n_b={n_b}] C4={res_w['c4']} C8={res_w['c8']} C16={res_w['c16']} "
                f"C32={res_w['has_c32_witness']} C64={res_w['has_c64_witness']} | "
                f"moves/s={res_w['moves_per_sec']:,.0f} L2={res_w['total_l2_evals']:,} "
                f"neut={res_w['l3_neutral_c16_zero_moves']:,}",
                flush=True,
            )
            save_bridge_to_archive(archive, res_w, f"phase7:m1a_nb{n_b}_warm")
            best_res = res_w

        # Phase B: Fresh multi-start (remaining budget) if not yet C16 == 0
        if best_res is None or not (best_res["c4"] == 0 and best_res["c8"] == 0 and best_res["c16"] == 0):
            rem_secs = secs_per_size * 0.5 if best_res is not None else secs_per_size
            print(f"  [n_b={n_b} -> n={2*n_b}] Fresh multi-start ({rem_secs:.0f}s)...", flush=True)
            res_f = eg_core.run_bridge_block_search(
                n_b=n_b,
                threads=threads,
                restarts=2,
                time_budget_secs=rem_secs,
                c8_threshold=3,
                l3_node_budget=50_000,
                l3_max_c16=0,
                t_start=1500.0,
                t_end=2.5,
                gls_weight_inc=5.0,
                gls_bias_prob=0.75,
                candidate_dir="results/candidates",
                seed=7200 + idx * 131 + n_b,
            )
            print(
                f"    [fresh n_b={n_b}] C4={res_f['c4']} C8={res_f['c8']} C16={res_f['c16']} "
                f"C32={res_f['has_c32_witness']} C64={res_f['has_c64_witness']} | "
                f"moves/s={res_f['moves_per_sec']:,.0f} L2={res_f['total_l2_evals']:,} "
                f"neut={res_f['l3_neutral_c16_zero_moves']:,}",
                flush=True,
            )
            save_bridge_to_archive(archive, res_f, f"phase7:m1a_nb{n_b}_fresh")
            if best_res is None or (res_f["c4"], res_f["c8"], res_f["c16"] if res_f["c16"] is not None else 10**9) < (
                best_res["c4"],
                best_res["c8"],
                best_res["c16"] if best_res["c16"] is not None else 10**9,
            ):
                best_res = res_f

        assert best_res is not None
        rec = {k: v for k, v in best_res.items() if k != "final_chain_block_edges"}
        c16_free = best_res["c4"] == 0 and best_res["c8"] == 0 and best_res["c16"] == 0
        if c16_free:
            g = eg_core.CubicGraph.from_graph6(best_res["graph6"])
            rep = g.verify(seeds=32, budget_per_seed=80_000)
            saved = g.save_if_candidate(
                dir="results/candidates",
                stem=f"phase7_bridge_nb{n_b}_n{2*n_b}_minC{rep['witness_len'] or 0}_g{rep['girth']}",
                seeds=32,
                budget_per_seed=80_000,
            )
            rec["verified"] = rep
            rec["saved_explicit"] = saved
            print(
                f"    >>> NEW RECORD BridgeBlock n_b={n_b} (n={2*n_b}) C4=C8=C16=0! "
                f"wit={rep['witness_len']} CE={rep['is_potential_counterexample']} saved={saved}",
                flush=True,
            )

        m1a_out[str(n_b)] = rec
        state["mission_1a"] = m1a_out
        save_state(state)

        if not c16_free:
            print(f"  [Mission 1a] n_b={n_b} stopped at floor C16={best_res['c16']} — stopping BridgeBlock descent.", flush=True)
            break

        # Prepare warm shrunk seed for next size (n_b - 2)
        if n_b > 63:
            try:
                _, warm_edges = eg_core.shrink_bridge_block(
                    n_b, [tuple(e) for e in best_res["block_edges"]], n_b - 2, trials=96, seed=7150 + n_b
                )
            except Exception as exc:
                print(f"    [shrink_bridge_block {n_b}->{n_b-2} failed: {exc}]", flush=True)
                warm_edges = None

    print("[Mission 1a DONE]", flush=True)


def mission_1b(
    sizes: List[int],
    secs_per_size: float = 90.0,
    threads: int = 2,
) -> None:
    """Mission 1b: Free cubic C16=0 descent from n = 96 -> 92, 88, 84, 80, 76, 72 via shrink_cubic."""
    archive = MapElitesArchive("results/archive/archive.json")
    state = load_state()
    m1b_out: Dict[str, Any] = state.get("mission_1b", {})

    if not RECORD_N96_G6.exists():
        raise FileNotFoundError(f"Missing n=96 record at {RECORD_N96_G6}")
    prev_record = eg_core.CubicGraph.from_graph6(RECORD_N96_G6.read_text(encoding="utf-8").strip())
    smallest_record = prev_record

    print("=" * 100)
    print(f"Mission 1b — Free Cubic Compression from n={prev_record.n} -> {sizes} ({secs_per_size:.0f}s/size)")
    print("=" * 100, flush=True)

    def probe_cubic_size(n: int, base_g: eg_core.CubicGraph, budget_s: float, seed_base: int) -> Tuple[bool, Dict[str, Any], Optional[eg_core.CubicGraph]]:
        # Shrink from base_g to n via Delta->Y / edge-pair reduction
        shrunk_g = base_g.shrink_cubic(n, trials=128, seed=seed_base)
        sc4, sc8 = shrunk_g.count_c4_c8()
        sc16 = shrunk_g.count_c16() if (sc4 == 0 and sc8 <= 6) else None
        print(
            f"\n  [cubic n={n:2d}] Shrunk from n={base_g.n} -> init C4={sc4}, C8={sc8}, C16={sc16} (girth={shrunk_g.girth()})",
            flush=True,
        )

        # Half budget: warm polish from shrunk seed; half budget: fresh multi-start if needed
        warm_s = budget_s * 0.5
        res_w = eg_core.run_local_search(
            n=n,
            threads=threads,
            restarts=2,
            time_budget_secs=warm_s,
            c8_threshold=3,
            l3_node_budget=50_000,
            t_start=150.0,
            t_end=2.5,
            cool_cycle_steps=160_000,
            three_switch_prob=0.01,
            gls_weight_inc=5.0,
            gls_evaporation=0.90,
            gls_bias_prob=0.75,
            min_component_size=48,
            candidate_dir="results/candidates",
            seed=seed_base + 11,
            seed_graph6_list=[shrunk_g.to_graph6(), shrunk_g.to_graph6()],
        )
        best = res_w["best"]
        best_run = res_w
        print(
            f"    [warm  n={n:2d}] C4={best['c4']} C8={best['c8']} C16={best['c16']} "
            f"min_forb={best['min_forbidden_cycle_len']} | moves/s={res_w['moves_per_sec']:,.0f} "
            f"L2={res_w['total_l2_evals']:,} 0hits={res_w['c4_c8_c16_free_hits']}",
            flush=True,
        )
        save_cubic_to_archive(archive, best, f"phase7:m1b_cubic_n{n}_warm")

        if not (best["c4"] == 0 and best["c8"] == 0 and best["c16"] == 0):
            fresh_s = budget_s * 0.5
            res_f = eg_core.run_local_search(
                n=n,
                threads=threads,
                restarts=2,
                time_budget_secs=fresh_s,
                c8_threshold=3,
                l3_node_budget=50_000,
                t_start=1500.0,
                t_end=2.5,
                cool_cycle_steps=200_000,
                three_switch_prob=0.005,
                gls_weight_inc=5.0,
                gls_evaporation=0.90,
                gls_bias_prob=0.75,
                min_component_size=48,
                candidate_dir="results/candidates",
                seed=seed_base + 29,
            )
            bf = res_f["best"]
            print(
                f"    [fresh n={n:2d}] C4={bf['c4']} C8={bf['c8']} C16={bf['c16']} "
                f"min_forb={bf['min_forbidden_cycle_len']} | moves/s={res_f['moves_per_sec']:,.0f} "
                f"L2={res_f['total_l2_evals']:,} 0hits={res_f['c4_c8_c16_free_hits']}",
                flush=True,
            )
            save_cubic_to_archive(archive, bf, f"phase7:m1b_cubic_n{n}_fresh")
            if (bf["c4"], bf["c8"], bf["c16"] if bf["c16"] is not None else 10**9) < (
                best["c4"],
                best["c8"],
                best["c16"] if best["c16"] is not None else 10**9,
            ):
                best = bf
                best_run = res_f

        c16_free = best["c4"] == 0 and best["c8"] == 0 and best["c16"] == 0
        out_rec: Dict[str, Any] = {
            "n": n,
            "shrunk_init": {"from_n": base_g.n, "c4": sc4, "c8": sc8, "c16": sc16},
            "best": best,
            "moves_per_sec": best_run["moves_per_sec"],
            "total_l2_evals": best_run["total_l2_evals"],
            "c4_c8_c16_free_hits": best_run["c4_c8_c16_free_hits"],
            "c16_free": c16_free,
        }
        new_g = None
        if c16_free:
            new_g = eg_core.CubicGraph.from_graph6(best["graph6"])
            rep = new_g.verify(seeds=32, budget_per_seed=80_000)
            saved = new_g.save_if_candidate(
                dir="results/candidates",
                stem=f"free_cubic_n{n}_minC{rep['witness_len'] or 0}_g{rep['girth']}",
                seeds=32,
                budget_per_seed=80_000,
            )
            out_rec["verified"] = {
                "c4": rep["c4"],
                "c8": rep["c8"],
                "c16": rep["c16"],
                "witness_len": rep["witness_len"],
                "is_c4_c8_c16_free": rep["is_c4_c8_c16_free"],
                "is_potential_counterexample": rep["is_potential_counterexample"],
            }
            out_rec["saved"] = saved
            print(
                f"    >>> NEW RECORD FREE CUBIC n={n}: C4={rep['c4']} C8={rep['c8']} C16={rep['c16']} "
                f"wit={rep['witness_len']} lam2={new_g.fiedler_lambda2():.4f} saved={saved}",
                flush=True,
            )
        return c16_free, out_rec, new_g

    last_ok_n = prev_record.n
    for idx, n in enumerate(sizes):
        ok, rec, new_g = probe_cubic_size(n, smallest_record, secs_per_size, 7300 + idx * 101 + n)
        m1b_out[str(n)] = rec
        state["mission_1b"] = m1b_out
        save_state(state)
        if ok and new_g is not None:
            smallest_record = new_g
            last_ok_n = n
        else:
            # Fine-grain midpoint probe at n + 2 if step was 4
            mid_n = n + 2
            if mid_n < last_ok_n and str(mid_n) not in m1b_out:
                print(f"\n  [Mission 1b] n={n} missed C16=0 -> bisecting midpoint n={mid_n} (60s)...", flush=True)
                ok_mid, rec_mid, g_mid = probe_cubic_size(mid_n, smallest_record, 60.0, 7490 + mid_n)
                m1b_out[str(mid_n)] = rec_mid
                state["mission_1b"] = m1b_out
                save_state(state)
                if ok_mid and g_mid is not None:
                    smallest_record = g_mid
            break

    # Full autopsy of the smallest C4=C8=C16=0 cubic record found
    aut = analyze_graph(
        smallest_record,
        label=f"Phase7 Smallest Free Cubic Record n={smallest_record.n}",
        max_short_cycle=12,
    )
    aut["fiedler_lambda2"] = smallest_record.fiedler_lambda2()
    aut["internal_cuts"] = smallest_record.analyze_internal_cuts()
    th32, th64 = measure_joint_thermo(smallest_record)
    aut["thermo_c32"] = th32
    aut["thermo_c64"] = th64
    state["smallest_cubic_record_autopsy"] = aut
    save_state(state)

    print("\n" + format_report(aut))
    print(f"  lambda_2={aut['fiedler_lambda2']:.5f} | cuts={aut['internal_cuts']}")
    print(f"  C32: {fmt_thermo(th32)} | C64: {fmt_thermo(th64)}", flush=True)
    print("[Mission 1b DONE]", flush=True)


def mission_2_spectral(
    target: str,
    total_secs: float = 180.0,
    slice_secs: float = 30.0,
    threads: int = 2,
) -> None:
    """Mission 2: 3-minute Fiedler lambda_2 minimization strictly on C16 == 0 (30 s checkpoints)."""
    state = load_state()

    if target == "cubic96":
        is_bridge = False
        g0 = eg_core.CubicGraph.from_graph6(RECORD_N96_G6.read_text(encoding="utf-8").strip())
        real_n = g0.n
        init_g6 = g0.to_graph6()
        init_edges = g0.edges()
        label = f"cubic_n{real_n}"
    elif target == "bridge87":
        is_bridge = True
        init_g6 = RECORD_NB87_G6.read_text(encoding="utf-8").strip()
        g0 = eg_core.CubicGraph.from_graph6(init_g6)
        real_n, init_edges = eg_core.extract_bridge_block_edges(init_g6)
        label = f"bridge_nb{real_n}_n{2*real_n}"
    else:
        raise ValueError(f"Unknown spectral target: {target}")

    print("=" * 112)
    print(
        f"Mission 2 — Spectral lambda_2 Minimization on Strict C16 == 0 Manifold | "
        f"{label} | {total_secs:.0f}s ({slice_secs:.0f}s checkpoints)"
    )
    print("=" * 112, flush=True)

    # t = 0s baseline
    aut_t0 = analyze_graph(g0, label=f"Phase7 Spectral t=0s {label}", max_short_cycle=12)
    if is_bridge:
        lam2_0 = eg_core.bridge_block_fiedler_lambda2(real_n, init_edges)
        cuts_0 = eg_core.analyze_bridge_block_cuts(real_n, init_edges)
    else:
        lam2_0 = g0.fiedler_lambda2()
        cuts_0 = g0.analyze_internal_cuts()
    th32_0, th64_0 = measure_joint_thermo(g0)

    print(
        f"  [t=  0s] lam2={lam2_0:.5f} | bridges={cuts_0['internal_bridges']} "
        f"2cuts={cuts_0['total_2cuts']}({cuts_0['nontrivial_2cuts']}nt,max={cuts_0['max_bottleneck_small_side']}) | "
        f"C32: {fmt_thermo(th32_0)} | C64: {fmt_thermo(th64_0)}",
        flush=True,
    )

    timeline: List[Dict[str, Any]] = [
        {
            "t_secs": 0,
            "lambda2": lam2_0,
            "cuts": cuts_0,
            "c32": th32_0,
            "c64": th64_0,
            "slice_neutral_moves": 0,
            "slice_neutral_per_sec": 0.0,
            "cum_neutral_moves": 0,
            "graph6": init_g6,
        }
    ]

    num_slices = max(1, int(round(total_secs / slice_secs)))
    t_global_start = 14.0
    t_global_end = 0.25
    log_r = math.log(t_global_end / t_global_start)

    chain_g6s = [init_g6, init_g6]
    chain_edges = [init_edges, init_edges]
    cum_neutral = 0

    best_lam2 = lam2_0
    best_g6 = init_g6
    best_edges = init_edges
    found_ce = False

    for s_idx in range(1, num_slices + 1):
        t_mark = int(round(s_idx * slice_secs))
        f0 = (s_idx - 1) / num_slices
        f1 = s_idx / num_slices
        ts = t_global_start * math.exp(log_r * f0)
        te = t_global_start * math.exp(log_r * f1)

        res = eg_core.run_spectral_c16_zero_search(
            is_bridge_block=is_bridge,
            real_n=real_n,
            seed_graph6_list=None if is_bridge else chain_g6s,
            seed_block_edges=chain_edges if is_bridge else None,
            threads=threads,
            restarts=2,
            time_budget_secs=slice_secs,
            w_lambda2=1000.0,
            w_l3=0.05,
            t_start=ts,
            t_end=te,
            fiedler_bias_prob=0.55,
            lanczos_steps=28,
            l3_node_budget=50_000,
            candidate_dir="results/candidates",
            seed=7600 + s_idx * 103 + real_n,
        )

        if is_bridge:
            chain_edges = [[tuple(e) for e in ch] for ch in res["final_chain_block_edges"]]
        else:
            chain_g6s = list(res["final_chain_graph6s"])

        slice_neut = int(res["l3_neutral_c16_zero_moves"])
        slice_rate = float(res["neutral_moves_per_sec"])
        cum_neutral += slice_neut

        g_slice = eg_core.CubicGraph.from_graph6(res["best_graph6"])
        lam2_s = float(res["best_lambda2"])
        cuts_s = dict(res["best_cuts"])
        th32_s, th64_s = measure_joint_thermo(g_slice)

        if res["is_potential_counterexample"] or lam2_s < best_lam2:
            best_lam2 = lam2_s
            best_g6 = res["best_graph6"]
            best_edges = [tuple(e) for e in res["best_block_edges"]]

        print(
            f"  [t={t_mark:3d}s] lam2={lam2_s:.5f} (min={best_lam2:.5f}) | "
            f"bridges={cuts_s['internal_bridges']} "
            f"2cuts={cuts_s['total_2cuts']}({cuts_s['nontrivial_2cuts']}nt,max={cuts_s['max_bottleneck_small_side']}) | "
            f"C32: {fmt_thermo(th32_s)} | C64: {fmt_thermo(th64_s)} | "
            f"neut={slice_neut:5d} ({slice_rate:5.1f}/s) T={ts:.1f}->{te:.1f}",
            flush=True,
        )

        timeline.append(
            {
                "t_secs": t_mark,
                "lambda2": lam2_s,
                "best_lambda2_so_far": best_lam2,
                "cuts": cuts_s,
                "c32": th32_s,
                "c64": th64_s,
                "slice_neutral_moves": slice_neut,
                "slice_neutral_per_sec": slice_rate,
                "cum_neutral_moves": cum_neutral,
                "graph6": res["best_graph6"],
                "is_potential_counterexample": res["is_potential_counterexample"],
            }
        )

        if res["is_potential_counterexample"]:
            found_ce = True
            print(f"\n  !!! POTENTIAL COUNTEREXAMPLE FOUND AT t={t_mark}s !!!", flush=True)
            break

    # Save and autopsy the minimal-lambda_2 graph
    g_best = eg_core.CubicGraph.from_graph6(best_g6)
    saved_min = g_best.save_if_candidate(
        dir="results/candidates",
        stem=f"phase7_spectral_{label}_minlam",
        seeds=32,
        budget_per_seed=100_000,
    )
    aut_best = analyze_graph(
        g_best, label=f"Phase7 Spectral Min-lambda_2 ({best_lam2:.5f}) {label}", max_short_cycle=12
    )
    cuts_best = (
        eg_core.analyze_bridge_block_cuts(real_n, best_edges)
        if is_bridge
        else g_best.analyze_internal_cuts()
    )
    th32_b, th64_b = measure_joint_thermo(g_best)

    # Hamming edge distance
    e0_set = set(tuple(e) for e in init_edges)
    eb_set = set(tuple(e) for e in best_edges)
    symdiff = len(e0_set ^ eb_set)
    pct_replaced = 100.0 * symdiff / max(2 * len(e0_set), 1)

    print("\n" + "=" * 112)
    print(f"Spectral Autopsy Summary ({label}): lam2 {lam2_0:.5f} -> {best_lam2:.5f} ({(best_lam2/lam2_0 - 1)*100:+.1f}%) | edges replaced={pct_replaced:.1f}%")
    print("=" * 112)
    print(format_report(aut_best))
    print(f"  Internal cuts (min-lam2): {cuts_best}")
    print(f"  C32: {fmt_thermo(th32_b)} | C64: {fmt_thermo(th64_b)}")
    print(f"  Saved min-lambda_2 candidate: {saved_min}", flush=True)

    state[f"mission_2_{target}"] = {
        "target": target,
        "label": label,
        "is_bridge_block": is_bridge,
        "real_n": real_n,
        "init_lambda2": lam2_0,
        "best_lambda2": best_lam2,
        "pct_edges_replaced": pct_replaced,
        "cum_neutral_moves": cum_neutral,
        "found_ce": found_ce,
        "timeline": timeline,
        "autopsy_t0": aut_t0,
        "cuts_t0": cuts_0,
        "autopsy_min_lam2": aut_best,
        "cuts_min_lam2": cuts_best,
        "thermo_c32_min_lam2": th32_b,
        "thermo_c64_min_lam2": th64_b,
        "saved_min": saved_min,
    }
    save_state(state)
    print(f"[Mission 2 ({target}) DONE]", flush=True)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 7 Erdős–Gyárfás Hunt Orchestrator")
    p.add_argument("--mission", choices=["1a", "1b", "2_cubic", "2_bridge"], required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--secs", type=float, default=None)
    p.add_argument("--slice-secs", type=float, default=30.0)
    p.add_argument("--sizes", type=str, default=None)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mission == "1a":
        mission_1a(secs_per_size=args.secs or 120.0, threads=args.threads)
    elif args.mission == "1b":
        sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else [92, 88, 84, 80, 76, 72]
        mission_1b(sizes=sizes, secs_per_size=args.secs or 90.0, threads=args.threads)
    elif args.mission == "2_cubic":
        mission_2_spectral("cubic96", total_secs=args.secs or 180.0, slice_secs=args.slice_secs, threads=args.threads)
    elif args.mission == "2_bridge":
        mission_2_spectral("bridge87", total_secs=args.secs or 180.0, slice_secs=args.slice_secs, threads=args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
