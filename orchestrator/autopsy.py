"""Structural autopsy tool for candidate graphs and MAP-Elites archives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import eg_core

from orchestrator.map_elites import MapElitesArchive, rank_tuple


def analyze_graph(
    g: eg_core.CubicGraph,
    label: str = "graph",
    max_short_cycle: int = 12,
    verify_seeds: int = 32,
    verify_budget: int = 100_000,
) -> Dict[str, Any]:
    """Computes exact structural invariants, min-cut size, short cycle distribution, and power-of-2 verification."""
    rep = g.verify(seeds=verify_seeds, budget_per_seed=verify_budget)
    short_dist = g.short_cycle_distribution(max_len=max_short_cycle)
    edge_conn = g.edge_connectivity()
    min_comp = g.min_component_size()

    if rep["c4"] > 0:
        min_pow2 = 4
    elif rep["c8"] > 0:
        min_pow2 = 8
    elif rep["c16"] > 0:
        min_pow2 = 16
    else:
        min_pow2 = rep["witness_len"]  # None if no witness found up to 128

    distinct_witnesses: Dict[str, int] = {}
    if rep["is_c4_c8_c16_free"]:
        for length in (32, 64, 128):
            if length <= g.n:
                ws = g.find_distinct_witnesses(
                    length, num_trials=100, budget_per_trial=40_000, seed=42 + length
                )
                distinct_witnesses[f"C{length}"] = len(ws)

    return {
        "label": label,
        "n": g.n,
        "num_edges": g.num_edges(),
        "graph6": g.to_graph6(),
        "connected": rep["connected"],
        "min_component_size": min_comp,
        "edge_connectivity_min_cut": edge_conn,
        "girth": rep["girth"],
        "c4": rep["c4"],
        "c8": rep["c8"],
        "c16": rep["c16"],
        "witness_len": rep["witness_len"],
        "min_power_of_2_cycle": min_pow2,
        "is_c4_c8_c16_free": rep["is_c4_c8_c16_free"],
        "is_potential_counterexample": rep["is_potential_counterexample"],
        "distinct_long_witnesses_100_trials": distinct_witnesses,
        "short_cycle_distribution": {str(k): int(v) for k, v in sorted(short_dist.items())},
        "witness_edges": rep["witness_edges"],
    }


def format_report(info: Dict[str, Any]) -> str:
    min_p2 = (
        "NONE FOUND (<= C128)"
        if info["min_power_of_2_cycle"] is None
        else f"C{info['min_power_of_2_cycle']}"
    )
    dist_str = ", ".join(
        f"C{k}={v}" for k, v in info["short_cycle_distribution"].items() if v > 0
    ) or "none"
    lines = [
        f"=== Autopsy: {info['label']} ===",
        f"  Order n              : {info['n']} (edges={info['num_edges']})",
        f"  graph6               : {info['graph6']}",
        f"  Connected / min comp : {info['connected']} (min component = {info['min_component_size']})",
        f"  Min edge cut lambda  : {info['edge_connectivity_min_cut']}",
        f"  Girth                : {info['girth']}",
        f"  Power-of-2 counts    : C4={info['c4']}, C8={info['c8']}, C16={info['c16']}",
        f"  Smallest 2^k cycle   : {min_p2}",
        f"  Potential CE         : {info['is_potential_counterexample']}",
        f"  Short cycles (3..12) : {dist_str}",
    ]
    dw = info.get("distinct_long_witnesses_100_trials")
    if dw:
        dw_str = ", ".join(f"{k}>={v}" for k, v in dw.items())
        lines.append(f"  Distinct L3 witnesses: {dw_str} (100 randomized trials)")
    return "\n".join(lines)


def load_graph_from_path(path: Path) -> eg_core.CubicGraph:
    if path.suffix == ".g6":
        return eg_core.CubicGraph.from_graph6(path.read_text(encoding="utf-8").strip())
    data = json.loads(path.read_text(encoding="utf-8"))
    if "graph6" in data:
        return eg_core.CubicGraph.from_graph6(data["graph6"])
    if "edges" in data and "n" in data:
        edges = [(int(u), int(v)) for u, v in data["edges"]]
        return eg_core.CubicGraph.from_edges(int(data["n"]), edges)
    raise ValueError(f"Unsupported candidate JSON format in {path}")


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Structural autopsy of candidate cubic graphs or archive")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--candidate", type=str, help="Path to a candidate .json or .g6 file")
    src.add_argument("--graph6", type=str, help="Direct graph6 string")
    src.add_argument("--archive", type=str, help="Path to MAP-Elites archive.json")
    p.add_argument("--n", type=int, default=None, help="Filter archive by order n")
    p.add_argument("--top", type=int, default=5, help="Number of top archive entries to analyze")
    p.add_argument("--max-short-cycle", type=int, default=12)
    p.add_argument("--verify-seeds", type=int, default=32)
    p.add_argument("--verify-budget", type=int, default=100_000)
    p.add_argument("--out", type=str, default=None, help="Optional JSON report export path")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    reports: List[Dict[str, Any]] = []

    if args.candidate:
        p = Path(args.candidate)
        g = load_graph_from_path(p)
        reports.append(
            analyze_graph(
                g,
                label=p.name,
                max_short_cycle=args.max_short_cycle,
                verify_seeds=args.verify_seeds,
                verify_budget=args.verify_budget,
            )
        )
    elif args.graph6:
        g = eg_core.CubicGraph.from_graph6(args.graph6)
        reports.append(
            analyze_graph(
                g,
                label="cli_graph6",
                max_short_cycle=args.max_short_cycle,
                verify_seeds=args.verify_seeds,
                verify_budget=args.verify_budget,
            )
        )
    else:
        archive = MapElitesArchive(args.archive)
        entries = archive.entries_for_n(args.n) if args.n is not None else sorted(
            archive.cells.values(), key=rank_tuple
        )
        for entry in entries[: args.top]:
            g = eg_core.CubicGraph.from_graph6(entry.graph6)
            reports.append(
                analyze_graph(
                    g,
                    label=f"n={entry.n} ({entry.source}, cell={entry.cell_key})",
                    max_short_cycle=args.max_short_cycle,
                    verify_seeds=args.verify_seeds,
                    verify_budget=args.verify_budget,
                )
            )

    for rep in reports:
        print(format_report(rep))
        print()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"Exported JSON autopsy report to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
