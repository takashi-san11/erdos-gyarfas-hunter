"""Configuration dataclasses for Erdős–Gyárfás search campaigns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LocalSearchConfig:
    """Parameters for multi-threaded SA + GLS local search (`eg_core.run_local_search`)."""

    sizes: List[int] = field(default_factory=lambda: [50, 56, 60, 64, 72, 80, 96, 100])
    threads: int = 0
    restarts: int = 4
    time_budget_secs: float = 10.0
    max_steps: int = 0
    c8_threshold: int = 2
    l3_node_budget: int = 50_000
    t_start: float = 1_500.0
    t_end: float = 8.0
    cool_cycle_steps: int = 120_000
    three_switch_prob: float = 0.005
    gls_weight_inc: float = 4.0
    gls_evaporation: float = 0.90
    gls_bias_prob: float = 0.70
    min_component_size: int = 48
    seed_from_archive: bool = False
    mixed_seeds: bool = False
    candidate_dir: Optional[str] = "results/candidates"
    archive_path: str = "results/archive/archive.json"
    seed: int = 42


@dataclass
class VoltageHuntConfig:
    """Parameters for algebraic Voltage Graph sweeps (`orchestrator/voltage_hunt.py`)."""

    n_min: int = 50
    n_max: int = 200
    step: int = 2
    threads: int = 0
    restarts: int = 4
    total_time_budget_secs: float = 60.0
    per_pair_secs: Optional[float] = None
    max_evals_per_chain: int = 4_000
    c8_threshold: int = 2
    l3_node_budget: int = 40_000
    min_component_size: int = 48
    candidate_dir: Optional[str] = "results/candidates"
    archive_path: str = "results/archive/archive.json"
    seed: int = 42


@dataclass
class ArchiveConfig:
    """Persistence configuration for the MAP-Elites diversity archive."""

    archive_path: str = "results/archive/archive.json"
    candidate_dir: str = "results/candidates"
