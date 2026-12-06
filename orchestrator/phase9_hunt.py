"""Phase 9 orchestrator — World Record Assault on f(4) <= 76 (beating Exoo's G_78):
- Mission 1: Exact reconstruction & autopsy of Exoo's G_78 (177,147 orientations -> 16 valid),
             reference save (`ref_exoo_g78.{g6,json}`), comparison vs our blind n = 82 record,
             and generation of a ~50-seed diverse n = 76 bank (shrink_cubic + H_5 surgery + n=82/80 hybrids).
- Mission 2: 5-minute high-intensity SA+GLS assault on n = 76 (anti-trivial-triangle filter +
             2-switch + hot-C16 double-2-switch + hot-C16 3-switch). On C4=C8=C16=0 hit, runs full
             independent exact DFS verification and saves WORLD_RECORD_n76.{g6,json}.
- Mission 2c: Cascade descent to n = 74 (3 min) and n = 72 (3 min) if n = 76 falls.
- Mission 3: 90-second free-manifold exploration around G_78 at n = 78 to find non-gadget
             C4=C8=C16=0 variants (`count_h7_gadgets < 11`), followed by shrink->76 re-polish.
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

STATE_PATH = Path("results/archive/phase9_state.json")
PHASE7_STATE_PATH = Path("results/archive/phase7_state.json")
RECORD_N82_G6 = Path("results/candidates/free_cubic_n82_minC32_g3.g6")
REF_G78_G6 = Path("results/candidates/ref_exoo_g78.g6")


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


def exact_double_verify(g: eg_core.CubicGraph) -> Dict[str, Any]:
    """Independent verify_graph + explicit textbook exact DFS counts on C4, C8, C16."""
    rep = g.verify(seeds=64, budget_per_seed=120_000)
    dfs_c4 = g.count_cycles_exact_dfs(4)
    dfs_c8 = g.count_cycles_exact_dfs(8)
    dfs_c16 = g.count_cycles_exact_dfs(16)
    assert rep["c4"] == dfs_c4 and rep["c8"] == dfs_c8 and rep["c16"] == dfs_c16, (
        f"Verifier vs exact DFS mismatch: {rep} vs ({dfs_c4}, {dfs_c8}, {dfs_c16})"
    )
    rep["dfs_exact_c4"] = dfs_c4
    rep["dfs_exact_c8"] = dfs_c8
    rep["dfs_exact_c16"] = dfs_c16
    return rep


def score_seed(g: eg_core.CubicGraph, source: str) -> Dict[str, Any]:
    c4, c8 = g.count_c4_c8()
    c16 = g.count_c16()
    return {
        "source": source,
        "n": g.n,
        "c4": int(c4),
        "c8": int(c8),
        "c16": int(c16),
        "score": int(10_000 * c4 + 1_000 * c8 + 100 * c16),
        "girth": int(g.girth()),
        "h7_count": int(g.count_h7_gadgets()),
        "graph6": g.to_graph6(),
    }


def mission_1() -> None:
    """Mission 1: Reconstruct & autopsy Exoo's G_78, compare vs n=82, and build n=76 seed bank."""
    state = load_state()

    print("=" * 108)
    print("Mission 1 — Exact Reconstruction & Autopsy of Exoo's G_78 (3^11 = 177,147 orientations)")
    print("=" * 108, flush=True)

    rec = eg_core.reconstruct_exoo_g78()
    n_valid = rec["num_valid_orientations"]
    orients = rec["orientations"]
    g6_list = rec["graph6_list"]
    print(
        f"  Exhaustive scan of 177,147 orientations completed in {rec['elapsed_secs']:.2f}s -> "
        f"{n_valid} valid C4=C8=C16=0 orientations found!",
        flush=True,
    )
    assert n_valid > 0, "Expected at least 1 valid G_78 orientation!"

    g78 = eg_core.CubicGraph.from_graph6(g6_list[0])
    rep78 = exact_double_verify(g78)
    assert rep78["is_c4_c8_c16_free"] and rep78["dfs_exact_c16"] == 0

    # Save reference G_78
    saved_ref = g78.save_if_candidate(
        dir="results/candidates",
        stem="ref_exoo_g78",
        seeds=64,
        budget_per_seed=120_000,
    )
    aut78 = analyze_graph(g78, label="Reference Exoo G_78 (n=78)", max_short_cycle=12)
    aut78["h7_gadgets"] = g78.count_h7_gadgets()
    aut78["fiedler_lambda2"] = g78.fiedler_lambda2()
    aut78["internal_cuts"] = g78.analyze_internal_cuts()
    th32_78, th64_78 = measure_joint_thermo(g78)
    aut78["thermo_c32"] = th32_78
    aut78["thermo_c64"] = th64_78

    print("\n" + format_report(aut78))
    print(
        f"  Exoo G_78: H_7_gadgets={aut78['h7_gadgets']} | lam2={aut78['fiedler_lambda2']:.5f} | "
        f"cuts={aut78['internal_cuts']}"
    )
    print(f"  Exoo G_78 C32: {fmt_thermo(th32_78)} | C64: {fmt_thermo(th64_78)}")
    print(f"  Exact DFS verified: C4={rep78['dfs_exact_c4']}, C8={rep78['dfs_exact_c8']}, C16={rep78['dfs_exact_c16']}")
    print(f"  Saved reference: {saved_ref}", flush=True)

    # Side-by-side comparison vs our blind n = 82 record
    g82 = eg_core.CubicGraph.from_graph6(RECORD_N82_G6.read_text(encoding="utf-8").strip())
    print(
        f"\n  [Compare vs blind record n=82] n=82 has H_7_gadgets={g82.count_h7_gadgets()}, "
        f"C3={g82.count_cycles_exact_dfs(3)}, lam2={g82.fiedler_lambda2():.5f} vs "
        f"G_78 H_7_gadgets={aut78['h7_gadgets']}, C3={aut78['short_cycle_distribution'].get('3')}, "
        f"lam2={aut78['fiedler_lambda2']:.5f}",
        flush=True,
    )

    # Build diverse ~50-seed bank at n = 76
    print("\n" + "=" * 108)
    print("Building Diverse n = 76 Seed Bank (shrink(G_78) + H_5 surgery + n=82/80 hybrids)")
    print("=" * 108, flush=True)

    seen_g6 = set()
    all_seeds: List[Dict[str, Any]] = []

    def add_seed(g: eg_core.CubicGraph, src: str) -> None:
        g6 = g.to_graph6()
        if g6 not in seen_g6:
            seen_g6.add(g6)
            all_seeds.append(score_seed(g, src))

    # 1. All shrink_by_2 candidates from G_78 (check first 4 distinct G_78 orientations for extra diversity!)
    for oi in range(min(4, len(g6_list))):
        gi = eg_core.CubicGraph.from_graph6(g6_list[oi])
        cands = gi.shrink_by_2_candidates()
        for c in cands:
            add_seed(c, f"shrink_g78_o{oi}")

    # 2. All 33 H_5 gadget-surgery seeds from G_78
    for s in eg_core.build_g78_h5_surgery_seeds(orients[0]):
        add_seed(s, "h5_surgery_g78")

    # 3. Hybrids from our n = 82 record & n = 80 (C16 = 1) candidate
    for k in range(6):
        add_seed(g82.shrink_cubic(76, trials=128, seed=9100 + k), f"hybrid_n82_s{k}")

    p7 = json.loads(PHASE7_STATE_PATH.read_text(encoding="utf-8")) if PHASE7_STATE_PATH.exists() else {}
    p7_n80_g6 = p7.get("mission_1b", {}).get("80", {}).get("best", {}).get("graph6")
    if p7_n80_g6:
        g80 = eg_core.CubicGraph.from_graph6(p7_n80_g6)
        for k in range(6):
            add_seed(g80.shrink_cubic(76, trials=128, seed=9200 + k), f"hybrid_n80_s{k}")

    # Sort by (c4, c8, c16) and also keep best per source category so we have ~50 rich diverse seeds!
    all_seeds.sort(key=lambda s: (s["c4"], s["c8"], s["c16"], -s["girth"]))
    by_cat: Dict[str, List[Dict[str, Any]]] = {"shrink": [], "h5": [], "hybrid": []}
    for s in all_seeds:
        if s["source"].startswith("shrink_g78"):
            by_cat["shrink"].append(s)
        elif s["source"].startswith("h5_surgery"):
            by_cat["h5"].append(s)
        else:
            by_cat["hybrid"].append(s)

    bank = by_cat["shrink"][:28] + by_cat["h5"][:12] + by_cat["hybrid"][:10]
    bank.sort(key=lambda s: (s["c4"], s["c8"], s["c16"], -s["girth"]))
    print(
        f"  Total unique n=76 seeds generated: {len(all_seeds)} "
        f"(shrink_g78={len(by_cat['shrink'])}, h5_surgery={len(by_cat['h5'])}, hybrid={len(by_cat['hybrid'])})",
        flush=True,
    )
    print("  Top 10 overall n=76 seeds:")
    for s in bank[:10]:
        print(f"    [{s['source']:14s}] C4={s['c4']} C8={s['c8']} C16={s['c16']} girth={s['girth']} H7={s['h7_count']}")
    print("  Top 5 h5_surgery_g78 seeds:")
    for s in by_cat["h5"][:5]:
        print(f"    [{s['source']:14s}] C4={s['c4']} C8={s['c8']} C16={s['c16']} girth={s['girth']} H7={s['h7_count']}", flush=True)

    state["mission_1"] = {
        "num_valid_orientations": n_valid,
        "orientations": [list(o) for o in orients],
        "g78_graph6": g6_list[0],
        "saved_ref": saved_ref,
        "autopsy_g78": aut78,
        "seed_bank_counts": {k: len(v) for k, v in by_cat.items()},
        "n76_seed_bank": bank,
    }
    save_state(state)
    print(f"\n[Mission 1 DONE] Saved G_78 autopsy & {len(bank)}-seed n=76 bank to {STATE_PATH}", flush=True)


def run_world_record_assault(
    target_n: int,
    seed_g6s: List[Tuple[str, str]],
    total_secs: float = 300.0,
    threads: int = 2,
    wave_secs: float = 60.0,
    seed_base: int = 9300,
) -> Dict[str, Any]:
    """High-intensity multi-wave SA+GLS assault on `target_n` (anti-trivial-triangle + double-2-switch + 3-switch)."""
    archive = MapElitesArchive("results/archive/archive.json")
    num_waves = max(1, int(round(total_secs / wave_secs)))

    print("=" * 112)
    print(
        f"WORLD RECORD ASSAULT — Cubic n={target_n} | {total_secs:.0f}s ({num_waves} waves x {wave_secs:.0f}s) | "
        f"seeds={len(seed_g6s)} | filter+2sw+dbl2sw+3sw ON"
    )
    print("=" * 112, flush=True)

    global_best: Optional[Dict[str, Any]] = None
    best_wave_src = ""
    total_l2 = 0
    total_moves = 0
    wave_logs: List[Dict[str, Any]] = []
    hit_zero = False

    def rank_cand(c: Dict[str, Any]) -> Tuple[int, int, int, int]:
        return (c["c4"], c["c8"], c["c16"] if c["c16"] is not None else 10**9, -c["girth"])

    for w in range(num_waves):
        # Select 2 diverse seeds for the 2 parallel chains of this wave
        if w == 0:
            pair = [seed_g6s[0], seed_g6s[min(1, len(seed_g6s) - 1)]]
            t_start = 110.0
        elif w == 1:
            # Pair best H_5 surgery / next diverse shrink seed
            idx_a = min(2, len(seed_g6s) - 1)
            idx_b = next((i for i, (src, _) in enumerate(seed_g6s) if "h5_surgery" in src), min(3, len(seed_g6s) - 1))
            pair = [seed_g6s[idx_a], seed_g6s[idx_b]]
            t_start = 160.0
        elif w == 2:
            # Pair best hybrid seed + global best so far
            idx_h = next((i for i, (src, _) in enumerate(seed_g6s) if "hybrid" in src), min(4, len(seed_g6s) - 1))
            pair = [
                ("global_best", global_best["graph6"]) if global_best else seed_g6s[0],
                seed_g6s[idx_h],
            ]
            t_start = 95.0
        elif w == 3:
            # Focused low-T polish from global best + fresh top-5 shrink seed
            idx_s = min(5, len(seed_g6s) - 1)
            pair = [
                ("global_best", global_best["graph6"]) if global_best else seed_g6s[0],
                seed_g6s[idx_s],
            ]
            t_start = 75.0
        else:
            # Final intensive polish: Chain 0 = global best low-T, Chain 1 = global best higher sawtooth
            pair = [
                ("global_best", global_best["graph6"]) if global_best else seed_g6s[0],
                seed_g6s[min(w + 2, len(seed_g6s) - 1)],
            ]
            t_start = 60.0

        res = eg_core.run_local_search(
            n=target_n,
            threads=threads,
            restarts=2,
            time_budget_secs=wave_secs,
            c8_threshold=3,
            l3_node_budget=60_000,
            t_start=t_start,
            t_end=2.0,
            cool_cycle_steps=150_000,
            three_switch_prob=0.02,
            gls_weight_inc=5.0,
            gls_evaporation=0.90,
            gls_bias_prob=0.75,
            min_component_size=48,
            candidate_dir="results/candidates",
            seed=seed_base + w * 137 + target_n,
            seed_graph6_list=[pair[0][1], pair[1][1]],
        )
        b = res["best"]
        total_l2 += int(res["total_l2_evals"])
        total_moves += int(res["total_moves_evaluated"])
        save_cubic_to_archive(archive, b, f"phase9:n{target_n}_w{w+1}")

        if global_best is None or rank_cand(b) < rank_cand(global_best):
            global_best = b
            best_wave_src = f"wave{w+1}({pair[0][0]}+{pair[1][0]})"

        print(
            f"  [Wave {w+1}/{num_waves} ({pair[0][0]} + {pair[1][0]})] "
            f"C4={b['c4']} C8={b['c8']} C16={b['c16']} min_forb={b['min_forbidden_cycle_len']} | "
            f"global_best C16={global_best['c16']} | moves/s={res['moves_per_sec']:,.0f} "
            f"L2={res['total_l2_evals']:,} 0hits={res['c4_c8_c16_free_hits']}",
            flush=True,
        )
        wave_logs.append(
            {
                "wave": w + 1,
                "seeds": [pair[0][0], pair[1][0]],
                "best": b,
                "moves_per_sec": res["moves_per_sec"],
                "l2_evals": res["total_l2_evals"],
                "c4_c8_c16_free_hits": res["c4_c8_c16_free_hits"],
            }
        )

        if b["c4"] == 0 and b["c8"] == 0 and b["c16"] == 0:
            hit_zero = True
            print(f"\n  *** WORLD RECORD ACHIEVED AT n = {target_n} IN WAVE {w+1}!! ***", flush=True)
            break

    assert global_best is not None
    result: Dict[str, Any] = {
        "n": target_n,
        "hit_c16_zero": hit_zero,
        "global_best": global_best,
        "best_wave_source": best_wave_src,
        "total_l2_evals": total_l2,
        "total_moves_evaluated": total_moves,
        "waves": wave_logs,
    }

    if hit_zero:
        g_win = eg_core.CubicGraph.from_graph6(global_best["graph6"])
        rep = exact_double_verify(g_win)
        saved = g_win.save_if_candidate(
            dir="results/candidates",
            stem=f"WORLD_RECORD_n{target_n}",
            seeds=64,
            budget_per_seed=120_000,
        )
        aut = analyze_graph(g_win, label=f"WORLD RECORD n={target_n} (C4=C8=C16=0)", max_short_cycle=12)
        aut["h7_gadgets"] = g_win.count_h7_gadgets()
        aut["fiedler_lambda2"] = g_win.fiedler_lambda2()
        aut["internal_cuts"] = g_win.analyze_internal_cuts()
        th32, th64 = measure_joint_thermo(g_win)
        aut["thermo_c32"] = th32
        aut["thermo_c64"] = th64

        result["verified"] = rep
        result["saved_world_record"] = saved
        result["autopsy"] = aut

        print("\n" + format_report(aut))
        print(
            f"  DOUBLE-VERIFIED EXACT DFS: C4={rep['dfs_exact_c4']}, C8={rep['dfs_exact_c8']}, "
            f"C16={rep['dfs_exact_c16']} | H7={aut['h7_gadgets']} | lam2={aut['fiedler_lambda2']:.5f}"
        )
        print(f"  C32: {fmt_thermo(th32)} | C64: {fmt_thermo(th64)}")
        print(f"  CERTIFICATE SAVED: {saved}", flush=True)

    return result


def mission_2(total_secs: float = 300.0, threads: int = 2) -> None:
    """Mission 2: 5-minute World Record Assault on n = 76."""
    state = load_state()
    bank = state.get("mission_1", {}).get("n76_seed_bank")
    if not bank:
        raise RuntimeError("Run --mission 1 first to build G_78 and the n=76 seed bank!")

    seed_g6s = [(s["source"], s["graph6"]) for s in bank]
    res76 = run_world_record_assault(
        target_n=76,
        seed_g6s=seed_g6s,
        total_secs=total_secs,
        threads=threads,
        wave_secs=60.0,
        seed_base=9300,
    )
    state["mission_2_n76"] = res76
    save_state(state)
    print(f"[Mission 2 DONE] n=76 hit_zero={res76['hit_c16_zero']} best C16={res76['global_best']['c16']}", flush=True)


def mission_2_cascade(secs_per_size: float = 180.0, threads: int = 2) -> None:
    """Cascade descent to n = 74 (3 min) then n = 72 (3 min) if n = 76 achieved C4=C8=C16=0."""
    state = load_state()
    r76 = state.get("mission_2_n76")
    if not r76 or not r76.get("hit_c16_zero"):
        print("[Mission 2c] n=76 has not reached C16=0 yet — skipping cascade.", flush=True)
        return

    cur_g = eg_core.CubicGraph.from_graph6(r76["global_best"]["graph6"])
    for target_n in [74, 72]:
        cands = cur_g.shrink_by_2_candidates()
        scored = [score_seed(c, f"shrink_n{cur_g.n}") for c in cands]
        scored.sort(key=lambda s: (s["c4"], s["c8"], s["c16"], -s["girth"]))
        seed_g6s = [(s["source"], s["graph6"]) for s in scored[:20]]
        print(
            f"\n[Cascade n={cur_g.n}->{target_n}] Generated {len(scored)} seeds; "
            f"top init: C4={scored[0]['c4']}, C8={scored[0]['c8']}, C16={scored[0]['c16']}",
            flush=True,
        )
        res = run_world_record_assault(
            target_n=target_n,
            seed_g6s=seed_g6s,
            total_secs=secs_per_size,
            threads=threads,
            wave_secs=60.0,
            seed_base=9500 + target_n,
        )
        state[f"mission_2_n{target_n}"] = res
        save_state(state)
        if not res["hit_c16_zero"]:
            break
        cur_g = eg_core.CubicGraph.from_graph6(res["global_best"]["graph6"])


def mission_3(probe_secs: float = 90.0, repolish_secs: float = 60.0, threads: int = 2) -> None:
    """Mission 3: 90s free-manifold probe around G_78 at n=78 for non-gadget C16=0 variants + shrink->76."""
    state = load_state()
    if not REF_G78_G6.exists():
        raise FileNotFoundError(f"Missing {REF_G78_G6}; run --mission 1 first!")
    g78_g6 = REF_G78_G6.read_text(encoding="utf-8").strip()
    g78 = eg_core.CubicGraph.from_graph6(g78_g6)
    base_h7 = g78.count_h7_gadgets()
    base_short = g78.short_cycle_distribution(12)

    print("=" * 112)
    print(f"Mission 3 — Free Manifold Desymmetrization around G_78 at n=78 ({probe_secs:.0f}s) + shrink->76 ({repolish_secs:.0f}s)")
    print(f"  Baseline G_78: H_7={base_h7}, lam2={g78.fiedler_lambda2():.5f}, C3..C12={base_short}")
    print("=" * 112, flush=True)

    # Use spectral tunneling (C16 <= 2, w_lambda2 = 250.0, high T=18->2) in 3 x 30s slices to melt H_7 gadgets!
    chain_g6s = [g78_g6, g78_g6]
    variants: List[Dict[str, Any]] = []
    seen = {g78_g6}
    slice_s = probe_secs / 3.0

    for s_idx in range(3):
        res = eg_core.run_spectral_c16_zero_search(
            is_bridge_block=False,
            real_n=78,
            seed_graph6_list=chain_g6s,
            threads=threads,
            restarts=2,
            time_budget_secs=slice_s,
            w_lambda2=250.0 if s_idx < 2 else 0.0,
            w_l3=0.0,
            w_c64=0.0,
            max_c16_tunnel=2,
            c16_tunnel_penalty=6.0,
            t_start=18.0,
            t_end=2.0,
            fiedler_bias_prob=0.20,
            lanczos_steps=28,
            candidate_dir=None,
            seed=9700 + s_idx * 101,
        )
        chain_g6s = list(res["final_chain_graph6s"])
        candidates_to_check = [res["best_graph6"]] + list(res["final_chain_graph6s"])
        for g6 in candidates_to_check:
            if g6 in seen:
                continue
            g = eg_core.CubicGraph.from_graph6(g6)
            c4, c8 = g.count_c4_c8()
            if c4 == 0 and c8 == 0 and g.count_c16() == 0:
                seen.add(g6)
                h7 = g.count_h7_gadgets()
                sh = g.short_cycle_distribution(12)
                variants.append(
                    {
                        "graph6": g6,
                        "h7_gadgets": h7,
                        "lambda2": g.fiedler_lambda2(),
                        "short_cycles": {str(k): int(v) for k, v in sorted(sh.items())},
                        "is_non_gadget": h7 < base_h7,
                    }
                )
        print(
            f"  [n=78 slice {s_idx+1}/3] C16=0 moves={res['l3_neutral_c16_zero_moves']} "
            f"({res['distinct_c16_zero_states']}st/{res['distinct_c16_zero_spectra']}sp) "
            f"tunnel={res['c16_tunnel_moves']} triv_rej={res['trivial_tri_swaps_filtered']} | "
            f"distinct_collected={len(variants)} (non_gadget={sum(v['is_non_gadget'] for v in variants)})",
            flush=True,
        )

    # Also run a quick 30s run_local_search starting from G_78 with higher T to see if SA finds low-H7 n=78 variants
    res_sa = eg_core.run_local_search(
        n=78,
        threads=threads,
        restarts=2,
        time_budget_secs=30.0,
        c8_threshold=3,
        t_start=140.0,
        t_end=3.0,
        cool_cycle_steps=120_000,
        three_switch_prob=0.03,
        min_component_size=48,
        candidate_dir=None,
        seed=9788,
        seed_graph6_list=[g78_g6, g78_g6],
    )
    for cb in [res_sa["best"]] + list(res_sa["chain_bests"]):
        if cb["c4"] == 0 and cb["c8"] == 0 and cb["c16"] == 0 and cb["graph6"] not in seen:
            g = eg_core.CubicGraph.from_graph6(cb["graph6"])
            seen.add(cb["graph6"])
            h7 = g.count_h7_gadgets()
            sh = g.short_cycle_distribution(12)
            variants.append(
                {
                    "graph6": cb["graph6"],
                    "h7_gadgets": h7,
                    "lambda2": g.fiedler_lambda2(),
                    "short_cycles": {str(k): int(v) for k, v in sorted(sh.items())},
                    "is_non_gadget": h7 < base_h7,
                }
            )

    variants.sort(key=lambda v: (v["h7_gadgets"], v["lambda2"]))
    print(f"\n  Discovered {len(variants)} distinct C4=C8=C16=0 variants at n=78 (non-gadget H_7 < 11: {sum(v['is_non_gadget'] for v in variants)}):")
    for idx, v in enumerate(variants[:5]):
        print(
            f"    #{idx+1}: H_7={v['h7_gadgets']} lam2={v['lambda2']:.5f} "
            f"C3={v['short_cycles'].get('3')} C5={v['short_cycles'].get('5')} C6={v['short_cycles'].get('6')} C7={v['short_cycles'].get('7')}",
            flush=True,
        )

    saved_desym = None
    desym_aut = None
    if variants and variants[0]["is_non_gadget"]:
        g_desym = eg_core.CubicGraph.from_graph6(variants[0]["graph6"])
        rep_d = exact_double_verify(g_desym)
        saved_desym = g_desym.save_if_candidate(
            dir="results/candidates",
            stem=f"free_n78_desym_h7_{variants[0]['h7_gadgets']}",
            seeds=64,
            budget_per_seed=120_000,
        )
        desym_aut = analyze_graph(
            g_desym, label=f"Phase9 Desymmetrized n=78 (H_7={variants[0]['h7_gadgets']})", max_short_cycle=12
        )
        desym_aut["h7_gadgets"] = variants[0]["h7_gadgets"]
        desym_aut["fiedler_lambda2"] = variants[0]["lambda2"]
        print("\n" + format_report(desym_aut))
        print(f"  Verified exact DFS: C4={rep_d['dfs_exact_c4']}, C8={rep_d['dfs_exact_c8']}, C16={rep_d['dfs_exact_c16']} | saved={saved_desym}", flush=True)

    # Re-attempt shrink_cubic -> n = 76 from the best desymmetrized n = 78 variants!
    reattack_res = None
    if variants and repolish_secs > 0:
        n76_desym_seeds = []
        seen76 = set()
        for v in variants[:4]:
            gv = eg_core.CubicGraph.from_graph6(v["graph6"])
            for c in gv.shrink_by_2_candidates():
                g6 = c.to_graph6()
                if g6 not in seen76:
                    seen76.add(g6)
                    n76_desym_seeds.append(score_seed(c, f"desym78_h7_{v['h7_gadgets']}"))
        n76_desym_seeds.sort(key=lambda s: (s["c4"], s["c8"], s["c16"], -s["girth"]))
        if n76_desym_seeds:
            print(
                f"\n  [Mission 3 -> n=76] Generated {len(n76_desym_seeds)} seeds from desymmetrized n=78 variants; "
                f"best init: C4={n76_desym_seeds[0]['c4']} C8={n76_desym_seeds[0]['c8']} C16={n76_desym_seeds[0]['c16']}",
                flush=True,
            )
            reattack_res = run_world_record_assault(
                target_n=76,
                seed_g6s=[(s["source"], s["graph6"]) for s in n76_desym_seeds[:10]],
                total_secs=repolish_secs,
                threads=threads,
                wave_secs=repolish_secs,
                seed_base=9850,
            )

    state["mission_3"] = {
        "n78_variants_count": len(variants),
        "n78_non_gadget_count": sum(v["is_non_gadget"] for v in variants),
        "top_variants": variants[:10],
        "saved_desym": saved_desym,
        "desym_autopsy": desym_aut,
        "reattack_n76": reattack_res,
    }
    save_state(state)
    print("[Mission 3 DONE]", flush=True)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 9 World Record Hunt Orchestrator (f(4) <= 76)")
    p.add_argument("--mission", choices=["1", "2", "2c", "3"], required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--secs", type=float, default=None)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mission == "1":
        mission_1()
    elif args.mission == "2":
        mission_2(total_secs=args.secs or 300.0, threads=args.threads)
    elif args.mission == "2c":
        mission_2_cascade(secs_per_size=args.secs or 180.0, threads=args.threads)
    elif args.mission == "3":
        mission_3(probe_secs=args.secs or 90.0, repolish_secs=60.0, threads=args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
