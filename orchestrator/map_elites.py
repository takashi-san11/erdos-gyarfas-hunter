"""MAP-Elites diversity archive indexed by (n, min_forbidden_cycle_len, girth)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def compute_score(
    c4: int,
    c8: int,
    c16: Optional[int],
    witness_len: Optional[int],
) -> float:
    """Hierarchical score (lower is better)."""
    l3_pen = {32: 50.0, 64: 25.0, 128: 10.0}.get(witness_len, 0.0) if witness_len else 0.0
    c16_val = float(c16) if c16 is not None else 10_000.0
    return 10_000.0 * c4 + 1_000.0 * c8 + 100.0 * c16_val + l3_pen


def rank_tuple(entry: "EliteEntry") -> Tuple[int, int, int, int, int]:
    """Lexicographic ranking tuple (smaller is strictly better)."""
    c16_val = entry.c16 if entry.c16 is not None else 10**9
    # min_forbidden_cycle_len == 0 means NO forbidden cycle found up to C128 -> best!
    min_forb_eff = 10_000 if entry.min_forbidden_cycle_len == 0 else entry.min_forbidden_cycle_len
    return (entry.c4, entry.c8, c16_val, -min_forb_eff, -entry.girth)


@dataclass
class EliteEntry:
    n: int
    min_forbidden_cycle_len: int
    girth: int
    graph6: str
    c4: int
    c8: int
    c16: Optional[int]
    witness_len: Optional[int]
    score: float
    source: str
    is_potential_counterexample: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    @property
    def cell_key(self) -> str:
        return f"{self.n}:{self.min_forbidden_cycle_len}:{self.girth}"

    @classmethod
    def from_result_dict(
        cls,
        res: Dict[str, Any],
        source: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "EliteEntry":
        c4 = int(res["c4"])
        c8 = int(res["c8"])
        c16 = int(res["c16"]) if res.get("c16") is not None else None
        witness_len = int(res["witness_len"]) if res.get("witness_len") is not None else None
        min_forb = int(res["min_forbidden_cycle_len"])
        girth = int(res["girth"])
        score = float(res.get("energy", compute_score(c4, c8, c16, witness_len)))
        return cls(
            n=int(res["n"]),
            min_forbidden_cycle_len=min_forb,
            girth=girth,
            graph6=str(res["graph6"]),
            c4=c4,
            c8=c8,
            c16=c16,
            witness_len=witness_len,
            score=score,
            source=source,
            is_potential_counterexample=bool(res.get("is_potential_counterexample", False)),
            metadata=metadata or {},
        )


class MapElitesArchive:
    """Persistent MAP-Elites archive stored as JSON at `results/archive/archive.json`."""

    def __init__(self, path: str | Path = "results/archive/archive.json") -> None:
        self.path = Path(path)
        self.cells: Dict[str, EliteEntry] = {}
        if self.path.exists():
            self.load()

    def load(self) -> None:
        with self.path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.cells = {}
        for key, item in raw.get("cells", {}).items():
            self.cells[key] = EliteEntry(**item)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "index": "(n, min_forbidden_cycle_len, girth)",
            "num_cells": len(self.cells),
            "saved_at": time.time(),
            "cells": {k: asdict(v) for k, v in sorted(self.cells.items())},
        }
        tmp_path = self.path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, self.path)

    def try_insert(self, entry: EliteEntry) -> bool:
        """Inserts `entry` into its `(n, min_forbidden_cycle_len, girth)` cell if empty or better."""
        key = entry.cell_key
        existing = self.cells.get(key)
        if existing is None or rank_tuple(entry) < rank_tuple(existing):
            self.cells[key] = entry
            return True
        return False

    def all_entries(self) -> List[EliteEntry]:
        return sorted(self.cells.values(), key=lambda e: (e.n, rank_tuple(e)))

    def entries_for_n(self, n: int) -> List[EliteEntry]:
        return sorted(
            (e for e in self.cells.values() if e.n == n),
            key=rank_tuple,
        )

    def best_for_n(self, n: int) -> Optional[EliteEntry]:
        entries = self.entries_for_n(n)
        return entries[0] if entries else None

    def top_seeds_for_n(self, n: int, k: int = 4) -> List[str]:
        """Returns up to `k` distinct `graph6` strings of the strongest archive elites for size `n`."""
        seen = set()
        seeds: List[str] = []
        for e in self.entries_for_n(n):
            if e.graph6 not in seen:
                seen.add(e.graph6)
                seeds.append(e.graph6)
                if len(seeds) >= k:
                    break
        return seeds

    def summary_by_n(self) -> Dict[int, EliteEntry]:
        best_map: Dict[int, EliteEntry] = {}
        for e in self.cells.values():
            cur = best_map.get(e.n)
            if cur is None or rank_tuple(e) < rank_tuple(cur):
                best_map[e.n] = e
        return dict(sorted(best_map.items()))
