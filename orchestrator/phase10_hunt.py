"""Phase 10 targeted campaign: strictly triangle-free (C3 == 0, girth >= 5) regime.

Mission 2: Sweep n in [64, 68, 70, 72, 74, 76] (60 s/size) with forbid_c3=True
           to hunt for a world record f(4) <= 76 outside the H_7 triangle basin.
Mission 3: Probe n in [80, 90, 100, 110, 120] (45 s/size) to locate the smallest
           triangle-free cubic graph with C3 = C4 = C8 = C16 = 0, run autopsy.py,
           and compare 200-trial C32 / C64 thermometers directly against our
           triangle-based graphs (G_78, n=82, n=96).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eg_core

from orchestrator.autopsy import analyze_graph, format_report, load_graph_from_path
from orchestrator.map_elites import EliteEntry, MapElitesArchive

CANDIDATE_DIR = Path("results/candidates")
ARCHIVE_PATH = Path("results/archive/archive.json")
STATE_PATH = Path("results/archive/phase10_state.json")


def load_state(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"mission2": [], "mission3": [], "autopsy_comparison": None}


def save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def build_mixed_seeds(
    n: int,
    threads: int,
    hg_budget: float,
    seed: int,
) -> Tuple[List[str], int, List[int]]:
    """Builds 1 high-girth seed (girth 7..9) + 1 random connected cubic seed."""
    hg = eg_core.search_high_girth_cubic(
        n=n,
        target_girth=9,
        threads=threads,
        restarts=2,
        time_budget_secs=hg_budget,
        seed=seed,
    )
    rnd = eg_core.CubicGraph.random_connected(n, seed=seed + 777)
    return [hg["graph6"], rnd.to_graph6()], int(hg["girth"]), [int(x) for x in hg["short_cycles"]]


def run_tf_size(
    n: int,
    budget_secs: float,
    threads: int,
    restarts: int,
    hg_budget: float,
    seed: int,
    archive: MapElitesArchive,
    world_record_threshold: int = 76,
) -> Dict[str, Any]:
    """Runs one forbid_c3=True search for order n with mixed [high-girth, random] seeding."""
    t0 = time.perf_counter()
    seeds, hg_girth, hg_short = build_mixed_seeds(n, threads, hg_budget, seed)
    min_comp = min(48, max(4, n - 2))

    res = eg_core.run_local_search(
        n=n,
        threads=threads,
        restarts=restarts,
        time_budget_secs=budget_secs,
        max_steps=0,
        c8_threshold=3,
        l3_node_budget=50_000,
        t_start=1500.0,
        t_end=2.5,
        cool_cycle_steps=120_000,
        three_switch_prob=0.02,
        gls_weight_inc=4.0,
        gls_evaporation=0.90,
        gls_bias_prob=0.70,
        min_component_size=min_comp,
        forbid_c3=True,
        candidate_dir=str(CANDIDATE_DIR),
        seed=seed,
        seed_graph6_list=seeds,
    )

    best = res["best"]
    g = eg_core.CubicGraph.from_graph6(best["graph6"])
    exact_c3 = int(g.count_cycles_exact_dfs(3))
    exact_c4 = int(g.count_cycles_exact_dfs(4))
    exact_c8 = int(g.count_cycles_exact_dfs(8))
    c16_val = best["c16"]
    verified_exact_c16: Optional[int] = None
    verify_rep: Optional[Dict[str, Any]] = None
    saved_record_paths: Optional[List[str]] = None

    if exact_c3 == 0 and exact_c4 == 0 and exact_c8 == 0 and c16_val == 0:
        # Independent exact DFS verification for C16 + deep verifier
        verified_exact_c16 = int(g.count_cycles_exact_dfs(16))
        verify_rep = g.verify(seeds=64, budget_per_seed=120_000)
        assert verified_exact_c16 == 0 and verify_rep["is_c4_c8_c16_free"], (
            f"Verification mismatch at n={n}: exact_c16={verified_exact_c16}, rep={verify_rep}"
        )
        wlen = verify_rep["witness_len"] or 0
        if n <= world_record_threshold:
            stem = f"WORLD_RECORD_TRIANGLE_FREE_n{n}"
        else:
            stem = f"triangle_free_n{n}_minC{wlen}_g{verify_rep['girth']}"
        saved = g.save_if_candidate(
            dir=str(CANDIDATE_DIR),
            stem=stem,
            seeds=64,
            budget_per_seed=120_000,
        )
        if saved is not None:
            saved_record_paths = list(saved)
    elif c16_val is not None:
        verified_exact_c16 = int(c16_val)

    # Update MAP-Elites archive
    archive.try_insert(
        EliteEntry.from_result_dict(
            {
                "n": n,
                "graph6": best["graph6"],
                "girth": best["girth"],
                "c4": exact_c4,
                "c8": exact_c8,
                "c16": verified_exact_c16,
                "witness_len": verify_rep["witness_len"] if verify_rep else best["witness_len"],
                "min_forbidden_cycle_len": best["min_forbidden_cycle_len"],
                "energy": best["energy"],
                "is_potential_counterexample": (
                    verify_rep["is_potential_counterexample"]
                    if verify_rep
                    else best["is_potential_counterexample"]
                ),
            },
            source="phase10_forbid_c3",
            metadata={"c3": exact_c3, "forbid_c3": True},
        )
    )

    chain_summaries = [
        {
            "chain_id": cb["chain_id"],
            "seed_type": "high_girth" if cb["chain_id"] % 2 == 0 else "random",
            "c3": cb["c3"],
            "c4": cb["c4"],
            "c8": cb["c8"],
            "c16": cb["c16"],
            "girth": cb["girth"],
            "witness_len": cb["witness_len"],
        }
        for cb in res["chain_bests"]
    ]

    entry = {
        "n": n,
        "hg_seed_girth": hg_girth,
        "hg_seed_short_cycles": hg_short,
        "c3": exact_c3,
        "c4": exact_c4,
        "c8": exact_c8,
        "c16": verified_exact_c16,
        "girth": int(best["girth"]),
        "witness_len": verify_rep["witness_len"] if verify_rep else best["witness_len"],
        "is_c3_c4_c8_c16_free": (
            exact_c3 == 0 and exact_c4 == 0 and exact_c8 == 0 and verified_exact_c16 == 0
        ),
        "is_potential_counterexample": (
            verify_rep["is_potential_counterexample"]
            if verify_rep
            else best["is_potential_counterexample"]
        ),
        "graph6": best["graph6"],
        "moves_evaluated": int(res["total_moves_evaluated"]),
        "moves_per_sec": float(res["moves_per_sec"]),
        "l2_evals": int(res["total_l2_evals"]),
        "l3_evals": int(res["total_l3_evals"]),
        "c4_c8_c16_free_hits": int(res["c4_c8_c16_free_hits"]),
        "elapsed_secs": float(res["elapsed_secs"]),
        "wall_secs": time.perf_counter() - t0,
        "saved_record_paths": saved_record_paths,
        "chain_summaries": chain_summaries,
    }
    return entry


def print_sweep_table(title: str, rows: List[Dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'n':>4} | {'HG_g':>4} | {'C3':>3} | {'C4':>3} | {'C8':>3} | {'C16':>6} | "
        f"{'girth':>5} | {'moves/s':>10} | {'L2_evals':>10} | {'L3_hits':>7} | {'chains (hg / rnd)':<28}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        c16_str = "None" if r["c16"] is None else str(r["c16"])
        ch = r.get("chain_summaries", [])
        ch_str = " / ".join(
            f"C3={c['c3']},C8={c['c8']},C16={c['c16']}" for c in ch
        )
        print(
            f"{r['n']:>4} | {r['hg_seed_girth']:>4} | {r['c3']:>3} | {r['c4']:>3} | {r['c8']:>3} | "
            f"{c16_str:>6} | {r['girth']:>5} | {r['moves_per_sec']:>10,.0f} | "
            f"{r['l2_evals']:>10,} | {r['c4_c8_c16_free_hits']:>7,} | {ch_str}"
        )


def run_thermometer_profile(
    g: eg_core.CubicGraph,
    label: str,
    seed: int = 1042,
) -> Dict[str, Any]:
    """Runs autopsy + cuts + Fiedler + 200-trial C32 & C64 thermometers."""
    aut = analyze_graph(
        g,
        label=label,
        max_short_cycle=12,
        verify_seeds=64,
        verify_budget=120_000,
    )
    cuts = g.analyze_internal_cuts()
    lam2 = float(g.fiedler_lambda2())
    c3 = int(g.count_cycles_exact_dfs(3))
    h7 = int(g.count_h7_gadgets())
    th32 = g.cycle_thermometer(target_len=32, num_trials=200, budget_per_trial=40_000, seed=seed)
    th64 = g.cycle_thermometer(target_len=64, num_trials=200, budget_per_trial=60_000, seed=seed)
    return {
        "label": label,
        "n": g.n,
        "girth": aut["girth"],
        "c3": c3,
        "c4": aut["c4"],
        "c8": aut["c8"],
        "c16": aut["c16"],
        "h7_gadgets": h7,
        "edge_connectivity": aut["edge_connectivity_min_cut"],
        "nontrivial_2cuts": cuts["nontrivial_2cuts"],
        "max_bottleneck_small_side": cuts["max_bottleneck_small_side"],
        "fiedler_lambda2": lam2,
        "short_cycle_distribution": aut["short_cycle_distribution"],
        "c32_thermometer": th32,
        "c64_thermometer": th64,
        "autopsy": aut,
    }


def run_mission_2(args: argparse.Namespace) -> None:
    archive = MapElitesArchive(ARCHIVE_PATH)
    state = load_state(STATE_PATH)
    sizes = [64, 68, 70, 72, 74, 76]
    rows: List[Dict[str, Any]] = []

    print(
        f"[Phase 10 — Mission 2] Triangle-free hunt (forbid_c3=True) on n={sizes}, "
        f"{args.budget_m2:.0f}s/size, threads={args.threads}, restarts={args.restarts}"
    )

    for idx, n in enumerate(sizes):
        seed = args.seed + idx * 101 + n
        print(f"\n>>> Starting n={n} (hg_seed={args.hg_budget:.1f}s + search={args.budget_m2:.0f}s)...", flush=True)
        entry = run_tf_size(
            n=n,
            budget_secs=args.budget_m2,
            threads=args.threads,
            restarts=args.restarts,
            hg_budget=args.hg_budget,
            seed=seed,
            archive=archive,
            world_record_threshold=76,
        )
        rows.append(entry)
        state["mission2"] = rows
        save_state(STATE_PATH, state)
        archive.save()
        flag = " *** WORLD RECORD TRIANGLE-FREE! ***" if entry["is_c3_c4_c8_c16_free"] else ""
        print(
            f"  [n={n}] C3={entry['c3']} C4={entry['c4']} C8={entry['c8']} C16={entry['c16']} "
            f"girth={entry['girth']} | {entry['moves_per_sec']:,.0f} moves/s | "
            f"L2={entry['l2_evals']:,} | hits0={entry['c4_c8_c16_free_hits']:,}{flag}",
            flush=True,
        )

    print_sweep_table("Mission 2 Summary (n = 64..76, forbid_c3 = True)", rows)


def run_mission_3(args: argparse.Namespace) -> None:
    archive = MapElitesArchive(ARCHIVE_PATH)
    state = load_state(STATE_PATH)
    sizes = [80, 90, 100, 110, 120]
    rows: List[Dict[str, Any]] = []

    print(
        f"[Phase 10 — Mission 3] Triangle-free threshold probe (forbid_c3=True) on n={sizes}, "
        f"{args.budget_m3:.0f}s/size, threads={args.threads}, restarts={args.restarts}"
    )

    for idx, n in enumerate(sizes):
        seed = args.seed + 5000 + idx * 137 + n
        print(f"\n>>> Starting n={n} (hg_seed={args.hg_budget:.1f}s + search={args.budget_m3:.0f}s)...", flush=True)
        entry = run_tf_size(
            n=n,
            budget_secs=args.budget_m3,
            threads=args.threads,
            restarts=args.restarts,
            hg_budget=args.hg_budget,
            seed=seed,
            archive=archive,
            world_record_threshold=76,
        )
        rows.append(entry)
        state["mission3"] = rows
        save_state(STATE_PATH, state)
        archive.save()
        flag = " *** C3=C4=C8=C16=0 VERIFIED! ***" if entry["is_c3_c4_c8_c16_free"] else ""
        print(
            f"  [n={n}] C3={entry['c3']} C4={entry['c4']} C8={entry['c8']} C16={entry['c16']} "
            f"girth={entry['girth']} | {entry['moves_per_sec']:,.0f} moves/s | "
            f"L2={entry['l2_evals']:,} | hits0={entry['c4_c8_c16_free_hits']:,}{flag}",
            flush=True,
        )

    # Check if any size in M2 or M3 hit C3=C4=C8=C16=0; if none, do a brief probe at 140, 160
    all_rows = list(state.get("mission2", [])) + rows
    tf_zero = [r for r in all_rows if r.get("is_c3_c4_c8_c16_free")]
    if not tf_zero:
        print(
            "\n>>> No C3=C4=C8=C16=0 found up to n=120; probing n=140, 160 (30s each) to locate threshold...",
            flush=True,
        )
        for idx, n in enumerate([140, 160]):
            seed = args.seed + 9000 + idx * 173 + n
            entry = run_tf_size(
                n=n,
                budget_secs=30.0,
                threads=args.threads,
                restarts=args.restarts,
                hg_budget=args.hg_budget,
                seed=seed,
                archive=archive,
                world_record_threshold=76,
            )
            rows.append(entry)
            state["mission3"] = rows
            save_state(STATE_PATH, state)
            archive.save()
            flag = " *** C3=C4=C8=C16=0 VERIFIED! ***" if entry["is_c3_c4_c8_c16_free"] else ""
            print(
                f"  [n={n}] C3={entry['c3']} C4={entry['c4']} C8={entry['c8']} C16={entry['c16']} "
                f"girth={entry['girth']} | {entry['moves_per_sec']:,.0f} moves/s | "
                f"L2={entry['l2_evals']:,} | hits0={entry['c4_c8_c16_free_hits']:,}{flag}",
                flush=True,
            )
        all_rows = list(state.get("mission2", [])) + rows
        tf_zero = [r for r in all_rows if r.get("is_c3_c4_c8_c16_free")]

    print_sweep_table("Mission 3 Summary (n >= 80, forbid_c3 = True)", rows)

    # Autopsy + Thermometer comparison against triangle-based references
    profiles: List[Dict[str, Any]] = []

    if tf_zero:
        tf_zero.sort(key=lambda r: r["n"])
        smallest = tf_zero[0]
        g_tf = eg_core.CubicGraph.from_graph6(smallest["graph6"])
        lbl = f"Triangle-Free n={smallest['n']} (girth={smallest['girth']})"
        print(f"\n>>> Running autopsy + 200-trial C32/C64 thermometers on {lbl}...", flush=True)
        prof_tf = run_thermometer_profile(g_tf, lbl, seed=1042)
        print(format_report(prof_tf["autopsy"]), flush=True)
        profiles.append(prof_tf)

        # If we also have a second triangle-free size (e.g., larger like n=120), profile it too if distinct
        if len(tf_zero) > 1 and tf_zero[-1]["n"] != smallest["n"]:
            largest = tf_zero[-1]
            g_tf2 = eg_core.CubicGraph.from_graph6(largest["graph6"])
            lbl2 = f"Triangle-Free n={largest['n']} (girth={largest['girth']})"
            print(f"\n>>> Also profiling {lbl2} for size scaling...", flush=True)
            prof_tf2 = run_thermometer_profile(g_tf2, lbl2, seed=1042)
            profiles.append(prof_tf2)
    else:
        # Fallback: profile the lowest-C16 triangle-free graph obtained
        valid_tf = [r for r in all_rows if r["c3"] == 0 and r["c4"] == 0 and r["c8"] == 0 and r["c16"] is not None]
        if valid_tf:
            valid_tf.sort(key=lambda r: (r["c16"], r["n"]))
            best_tf = valid_tf[0]
            g_tf = eg_core.CubicGraph.from_graph6(best_tf["graph6"])
            lbl = f"Best Triangle-Free n={best_tf['n']} (C16={best_tf['c16']}, g={best_tf['girth']})"
            print(f"\n>>> No C16=0 triangle-free found; profiling {lbl} for C32/C64 accordion test...", flush=True)
            prof_tf = run_thermometer_profile(g_tf, lbl, seed=1042)
            print(format_report(prof_tf["autopsy"]), flush=True)
            profiles.append(prof_tf)

    # Reference triangle-based graphs
    refs = [
        ("Exoo G_78 (triangles)", CANDIDATE_DIR / "ref_exoo_g78.g6"),
        ("Free Cubic n=82 (triangles)", CANDIDATE_DIR / "free_cubic_n82_minC32_g3.g6"),
        ("Free Cubic n=96 (triangles)", CANDIDATE_DIR / "free_cubic_n96_minC32_g3.g6"),
    ]
    for rlabel, rpath in refs:
        if rpath.exists():
            gr = load_graph_from_path(rpath)
            print(f">>> Measuring baseline thermometers on {rlabel}...", flush=True)
            profiles.append(run_thermometer_profile(gr, rlabel, seed=1042))

    # Print side-by-side thermometer comparison table
    print("\n=== C32 & C64 Thermometer Comparison (200 trials, C32 budget=40k, C64 budget=60k) ===")
    hdr = (
        f"{'Graph':<34} | {'n':>3} | {'g':>2} | {'C3':>3} | {'C16':>3} | {'lam2':>6} | "
        f"{'C32 hits':>8} {'C32 mean':>9} {'C32 med':>7} | "
        f"{'C64 hits':>8} {'C64 mean':>9} {'C64 med':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for p in profiles:
        t32 = p["c32_thermometer"]
        t64 = p["c64_thermometer"]
        print(
            f"{p['label']:<34} | {p['n']:>3} | {p['girth']:>2} | {p['c3']:>3} | {p['c16']:>3} | "
            f"{p['fiedler_lambda2']:>6.4f} | "
            f"{t32['hits']:>4}/200 {t32['mean_nodes_all']:>9.1f} {t32['median_nodes']:>7} | "
            f"{t64['hits']:>4}/200 {t64['mean_nodes_all']:>9.1f} {t64['median_nodes']:>7}"
        )

    state["autopsy_comparison"] = [
        {k: v for k, v in p.items() if k != "autopsy"} for p in profiles
    ]
    save_state(STATE_PATH, state)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 10 triangle-free (C3==0) campaign")
    p.add_argument("--mission", type=int, choices=[2, 3], required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--budget-m2", type=float, default=60.0)
    p.add_argument("--budget-m3", type=float, default=45.0)
    p.add_argument("--hg-budget", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=1042)
    args = p.parse_args()

    if args.mission == 2:
        run_mission_2(args)
    else:
        run_mission_3(args)


if __name__ == "__main__":
    main()
