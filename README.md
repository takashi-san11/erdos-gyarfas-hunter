# Erdős–Gyárfás Cubic Graph Search Engine (`eg_core`)

[![Verify Certificates & Tests](https://github.com/takashi-san11/erdos-gyarfas-hunter/actions/workflows/verify.yml/badge.svg)](https://github.com/takashi-san11/erdos-gyarfas-hunter/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A high-performance hybrid **Rust (`PyO3` + `maturin`) + Python** combinatorial search engine built to hunt for counterexamples to the **Erdős–Gyárfás conjecture** and probe the extremal structure of $\{C_4, C_8, C_{16}\}$-free cubic graphs across orders $n \in [50, 200]$.

> **Key Results at a Glance**
> - **Blind Rediscovery of Exoo's $H_7$ Gadget at $n = 82$**: Unbiased SA+GLS descent from random cubic graphs spontaneously assembled **11 exact vertex-disjoint copies of $H_7$** ($11 \times 7 + 5 = 82$), landing within 4 vertices of the smallest known construction $G_{78}$ ($f(4) \le 78$; Exoo, 2014) and reaching $C_{16} = 1$ at $n = 80$.
> - **Pentagonal Truncation Empirical Feasibility Threshold ($n_0 = 46 \to n = 138$)**: Relaxing Y–$\Delta$ truncation to allow 8 vertex-disjoint pentagons yields a verified $\{C_4, C_8, C_{16}\}$-free cubic graph at $n = 138$—**36 vertices smaller** than the truncated $(3, 9)$-cage benchmark ($n = 174$).
> - **Empirical Observation — Triangles vs. Expansion ($n \in [50, 200]$)**: Within our tested regimes and search budgets, strictly triangle-free ($C_3 = 0, g \ge 5$) cubic graphs retain higher algebraic connectivity ($\lambda_2 \approx 0.124$–$0.135$), plateauing at $C_{16} \ge 539$ through $n = 160$ while exhibiting **16×–50× easier** $C_{64}$ witness discovery; conversely, triangle-rich constructions contract $\lambda_2$ enough to achieve $C_{16} = 0$ while remaining saturated in $C_{32}$.
> - **Independently Verified Certificates**: All 5 certified $\{C_4, C_8, C_{16}\}$-free cubic graphs (`.g6` + `.json`), exact invariants, and short-cycle spectra are indexed in **[`certificates/MANIFEST.md`](certificates/MANIFEST.md)** and verified on every push by GitHub Actions using the standalone NetworkX verifier [`scripts/verify_certificates.py`](scripts/verify_certificates.py) (zero `eg_core` dependency).

---

## 1. Overview & Mathematical Context

The **Erdős–Gyárfás conjecture** (formulated by Erdős and Gyárfás; published in Erdős, *Discrete Mathematics* 165/166, 1997; *Erdős Problem #64*) asserts that every finite graph of minimum degree at least 3 contains a simple cycle of length $2^k$ for some integer $k \ge 2$ (i.e., $C_4, C_8, C_{16}, C_{32}, C_{64}, C_{128}, \dots$).

Because every regular minimal counterexample must be 3-regular—and Liu & Montgomery (2023) proved that sufficiently large average degree forces a power-of-two cycle—**3-regular (cubic) graphs** form the central sparse testbed. A standard extremal benchmark is the function $f(k)$: the smallest order $n$ of a finite simple connected cubic graph avoiding all power-of-2 cycles up to $C_{2^k}$:

- $f(2) = 10$ (three cubic graphs of order 10 avoiding $C_4$, including the Petersen graph),
- $f(3) = 24$ (Markström, 2004: four minimal $\{C_4, C_8\}$-free cubic graphs on 24 vertices, one of which is planar),
- **$f(4)$** (smallest $\{C_4, C_8, C_{16}\}$-free cubic graph): the smallest known explicit construction is **Exoo's graph $G_{78}$** ($f(4) \le 78$; Exoo, 2014), constructed by replacing 11 of the 12 vertices of a Petersen-based cubic core (one vertex expanded into a triangle) with the 7-vertex gadget $H_7$. Another explicit structural benchmark is the Y–$\Delta$ truncation of a $(3, 9)$-cage ($n_0 = 58 \to n = 174$), which avoids all cycles of lengths $4 \dots 17$.

This repository documents a **10-phase experimental campaign** combining incremental Simulated Annealing + Guided Local Search (SA+GLS), Voltage Graph lifts, Y–$\Delta$ vertex truncations, bridge-doubled quasi-cubic blocks (`BridgeBlock`), spectral Fiedler ($\lambda_2$) tunneling, and triangle-free ($g \ge 5$) sweeps.

---

## 2. Key Experimental Findings (Phases 1–10)

All certified $\{C_4, C_8, C_{16}\}$-free graphs discovered or reconstructed during the campaign are stored in [`certificates/`](certificates/) and documented in [`certificates/MANIFEST.md`](certificates/MANIFEST.md).

### 2.1 Emergent Rediscovery of Exoo's $H_7$ Gadget ($n = 82$)
Starting purely from random connected cubic graphs (with zero gadget priors), our blind SA+GLS + `shrink_cubic` descent drove the minimum $\{C_4, C_8, C_{16}\}$-free cubic order found by heuristic search down to **$n = 82$** ([`free_cubic_n82_C4_C8_C16_free.g6`](certificates/free_cubic_n82_C4_C8_C16_free.g6))—just **4 vertices above the known benchmark $G_{78}$ ($f(4) \le 78$)**—and reached $C_{16} = 1$ at $n = 80$.

Structural autopsy revealed a striking convergent evolution:
- Our blind $n = 82$ graph spontaneously assembled **11 exact vertex-disjoint copies of Exoo's 7-vertex $H_7$ gadget** ($11 \times 7 + 5 = 82$, compared to $G_{78}$'s $11 \times 7 + 1 = 78$).
- Even on bridge-doubled free blocks (`BridgeBlock`, $n_b = 87 \to n = 174$), blind SA independently evolved **16 exact copies of $H_7$** (8 per half-block).
- **Arithmetic obstruction for 11 copies of $H_7$ at $n = 76$**: inside the $H_7$ triangle basin, $11 \times 7 = 77 > 76$ precludes packing 11 vertex-disjoint copies of $H_7$. Heuristic runs constrained to fewer copies (including $H_5$-surgery seeds derived from $G_{78}$) plateaued at **$C_{16} = 5$** across **14.14 million** Level-2 evaluations.
- Using parallel exact enumeration ([`gadgets.rs`](crates/eg_core/src/gadgets.rs)), we also enumerated all **16** valid $\{C_4, C_8, C_{16}\}$-free orientations of $G_{78}$ out of $3^{11}$ assignments in `1.94 s` (consistent with Remark 4.3 of Garcia, 2026) and archived the minimal-$\lambda_2$ orientation ([`reference_exoo_g78.g6`](certificates/reference_exoo_g78.g6)).

### 2.2 Pentagonal Truncation Empirical Feasibility Threshold ($n_0 = 46 \to n = 138$)
Replacing every vertex of a base cubic graph $G_0$ (order $n_0$) by a triangle (Y–$\Delta$ truncation, order $n = 3n_0$) lifts every base cycle of length $L$ into an interval of cycle lengths:

$$L \longmapsto [2L, 3L]$$

- Using a $(3, 9)$-cage ($n_0 = 58$) yields the $n = 174$ benchmark ([`truncated_cage_n174_C4_C8_C16_free.g6`](certificates/truncated_cage_n174_C4_C8_C16_free.g6)), eliminating all cycles of lengths $4 \dots 17$.
- **Relaxing the girth constraint to permit vertex-disjoint pentagons** ($C_5$ maps to $[10, 15] < 16$, provided no two pentagons share an edge or path forming a $C_8$, while keeping $C_3 = C_4 = C_6 = C_7 = C_8 = 0$) exhibits a **sharp empirical feasibility threshold at $n_0 = 46$** (8 vertex-disjoint pentagons), producing a verified $\{C_4, C_8, C_{16}\}$-free cubic graph at **$n = 138$** ([`truncated_pentagonal_n138_C4_C8_C16_free.g6`](certificates/truncated_pentagonal_n138_C4_C8_C16_free.g6))—**36 vertices smaller** than the truncated $(3, 9)$-cage benchmark.

### 2.3 Empirical Observation: Triangles vs. Expansion ($n \in [50, 200]$)
In Phase 10, we probed the orthogonal **strictly triangle-free regime** ($C_3 = 0$, girth $g \ge 5$) across 13 orders ($n = 64 \dots 160$, $> 14.6 \times 10^6$ Level-2 evaluations, seeded with both girth-9 graphs and random graphs).

On raw girth-9 seeds, $C_{16} \approx 2008$–$2112$ closely matches the random 3-regular expectation $\mathbb{E}[C_{16}] = 2^{16}/32 = 2048$. Across our SA+GLS optimization budgets, the triangle-free search reached an empirical floor of **$C_{16} \ge 539$**, and—notably—**made $C_{32}$ and $C_{64}$ witnesses substantially more abundant**, as measured by identical 200-trial randomized DFS thermometers (`seed = 1042`, budget `40k` nodes for $C_{32}$ and `60k` nodes for $C_{64}$):

| Graph                                   |   $n$ | Girth $g$ | $C_3$ | $C_{16}$ | $\lambda_2(L)$ | $C_{32}$ hits | $C_{32}$ mean | $C_{32}$ med | $C_{64}$ hits |  $C_{64}$ mean | $C_{64}$ med |
| :-------------------------------------- | ----: | --------: | ----: | -------: | -------------: | ------------: | ------------: | -----------: | ------------: | -------------: | -----------: |
| **Triangle-Free ($n = 76$)**            |    76 |         5 |     0 |      615 |         0.1313 |       200/200 |         214.9 |           45 |       200/200 |          476.2 |      **150** |
| **Exoo $G_{78}$ (triangles, 11 $H_7$)** |    78 |         3 |    22 |    **0** |     **0.0787** |       200/200 |     **716.2** |      **101** |   **198/200** |   **10,435.4** |    **7,573** |
| **Triangle-Free ($n = 80$)**            |    80 |         5 |     0 |      957 |         0.1348 |       200/200 |         182.7 |           41 |       200/200 |          327.8 |      **110** |
| **Free Cubic ($n = 82$, 11 $H_7$)**     |    82 |         3 |    23 |    **0** |     **0.0762** |       200/200 |     **470.4** |       **76** |       200/200 |    **4,491.9** |    **2,395** |
| **Triangle-Free ($n = 90$)**            |    90 |         5 |     0 |      834 |         0.1241 |       200/200 |         115.6 |           45 |       200/200 |          192.9 |      **106** |
| **Free Cubic ($n = 96$, triangles)**    |    96 |         3 |    21 |    **0** |         0.0969 |       200/200 |     **262.5** |       **52** |       200/200 |      **955.0** |      **174** |
| **Triangle-Free ($n = 110$)**           |   110 |         5 |     0 |      543 |         0.1143 |       200/200 |         136.4 |           42 |       200/200 |          128.9 |           83 |
| **Triangle-Free ($n = 140$)**           |   140 |         5 |     0 |      539 |         0.1055 |       200/200 |         133.5 |           41 |       200/200 |          108.7 |           81 |

**Empirical takeaway (observed trade-off over $n \in [50, 200]$)**:
- **Without triangles ($C_3 = 0$)**: every vertex maintains full local binary branching ($1 \to 3 \to 6 \to 12$), preserving stronger expansion ($\lambda_2 \approx 0.124$–$0.135$, zero 2-cuts), yielding $C_{16} \ge 539$ across our search budgets through $n = 160$, and replacing triangle accordions with a denser spectrum of $C_5, C_6, C_7, C_9, C_{10}, C_{11}, C_{12}$—making $C_{64}$ witnesses **16× to 50× easier** to find than on $G_{78}$ or $n = 82$.
- **With triangles ($H_7$ / truncation)**: triangles act as compact degree sinks that contract expansion ($\lambda_2 \approx 0.076$–$0.079$) enough to achieve $C_{16} = 0$, but every triangle provides a $+1/+2$ path-length toggle associated with saturated $C_{32}$ hit rates (`200/200` on every certified graph, including bridge-doubled `BridgeBlock` $n_b = 87, 95$ where $C_{128} = 0$ is guaranteed by bridge separation).

### 2.4 Methodological Insights
- **The Trivial Triangle-Swap Illusion**: On triangle-rich graphs inside the $C_{16} = 0$ manifold, **45% to 71%** of accepted "neutral" 2-switches are graph automorphisms that merely swap two corners of the same triangle. Filtering them in $O(1)$ via `is_trivial_triangle_swap` doubled genuine structural exploration.
- **Expander Rigidity on the $C_{16} = 0$ Manifold**: Neither unbiased random walks on $C_{16} = 0$ nor Fiedler $\lambda_2$-guided tunneling ($C_{16} \le 4$) spontaneously nucleated nontrivial 2-edge-cuts inside 3-edge-connected $\{C_4, C_8, C_{16}\}$-free graphs within our search budgets; long-cycle pressure remained flat at `200/200` hits for $C_{32}$.

---

## 3. What This Repository Does Not Prove (Limitations)

To keep the scope of our computational evidence unambiguous:

1. **Heuristic search, not exhaustive proof**: The search engine relies on stochastic optimization heuristics (Simulated Annealing, Guided Local Search, MAP-Elites archives, and randomized DFS cycle thermometers) rather than exhaustive graph enumeration or proof-producing SAT/DRAT solvers.
2. **No optimality claims**: Failing to find a smaller $\{C_4, C_8, C_{16}\}$-free graph in a given regime does not rule out its existence. In particular, this repository **does not prove the optimality** of $n = 82$ (blind free-cubic search), $n_0 = 46$ (pentagonal base search), or $n = 138$ (pentagonal truncation), nor does it rule out $\{C_4, C_8, C_{16}\}$-free cubic graphs below $n = 78$ or in the triangle-free regime.
3. **Conjecture status unchanged**: This repository **does not resolve the Erdős–Gyárfás conjecture** and **does not exhibit any counterexample**. Every certified graph archived in [`certificates/`](certificates/) avoids $C_4, C_8, C_{16}$, yet contains explicitly verified simple $C_{32}$ cycles.
4. **Empirical trade-off, not a theorem**: The **Triangles vs. Expansion** trade-off reported in Section 2.3 is an **empirical observation** over the tested orders ($n \in [50, 200]$) and finite computational budgets—not a formal theorem ruling out triangle-free $\{C_4, C_8, C_{16}\}$-free cubic graphs or counterexamples at larger orders.
5. **What *is* deterministically certified**: Each individual `.g6` graph in [`certificates/`](certificates/) is deterministically verified (independently of `eg_core`, via [`scripts/verify_certificates.py`](scripts/verify_certificates.py) and CI) to be simple, connected, 3-regular, and free of $C_4, C_8, C_{16}$ (with $C_{128} = 0$ guaranteed structurally by bridge separation on `bridge_block_nb87_n174_C4_C8_C16_free.g6`), and the enumeration of all 16 valid $\{C_4, C_8, C_{16}\}$-free orientations of Exoo's $G_{78}$ over all $3^{11}$ assignments is exact.

---

## 4. Architecture & Performance

```text
.
├── .github/workflows/verify.yml   # Public CI: independent NetworkX certificate verification & Rust release tests
├── CITATION.cff                   # Academic citation metadata (GitHub CFF v1.2.0)
├── LICENSE                        # MIT License
├── Cargo.toml
├── pyproject.toml
├── certificates/                  # 5 independently verified C4/C8/C16-free cubic graphs (.g6 + .json)
│   └── MANIFEST.md                # Exact invariants table & short cycle spectra
├── scripts/
│   └── verify_certificates.py     # Standalone NetworkX verifier (zero dependency on eg_core)
├── crates/eg_core/src/            # High-performance Rust core (PyO3 + rayon)
│   ├── bitset.rs                  # Zero-allocation BitSet256 ([u64; 4]) for n <= 256
│   ├── graph.rs                   # CubicGraph, 2/3-switch, O(1) trivial-triangle filter, shrink_cubic, Tarjan 2-cuts
│   ├── cycles.rs                  # Zero-alloc Scratchpad, incremental C3/C4/C8, exact MITM C16, L3 DFS & thermometers
│   ├── search.rs                  # Parallel SA + GLS cascade engine (forbid_c3, hot-C16 targeting, high-girth builder)
│   ├── bridge.rs                  # Quasi-cubic BridgeBlock engine (bridge-doubled graphs with C128=0 / C64=0)
│   ├── spectral.rs                # Zero-alloc Lanczos + Sturm-bisection Fiedler lambda_2 & C16<=4 tunneling
│   ├── gadgets.rs                 # Exoo H_7 gadget detector, exact G_78 16-orientation enumerator, H_5 surgery
│   ├── voltage.rs                 # Finite-group voltage graph lifts & parallel SA voltage optimizer
│   ├── verifier.rs                # Independent textbook DFS cycle verifier inside Rust
│   └── lib.rs                     # PyO3 Python bindings
├── orchestrator/                  # Python campaign orchestrators, MAP-Elites archive & autopsy tools
│   ├── autopsy.py                 # Structural invariant & short-cycle autopsy CLI
│   ├── map_elites.py              # Persistent MAP-Elites archive indexed by (n, min_2^k, girth)
│   ├── local_hunt.py              # Multi-start SA+GLS campaign driver
│   ├── voltage_hunt.py            # Voltage graph search driver
│   └── phase{4..10}_hunt.py       # Reproducible Phase 4–10 experiment runners
├── results/archive/               # Lightweight JSON state summaries across Phases 5–10
└── tests/                         # Pytest regression & throughput benchmark suite
```

### Engine Performance Highlights
- **Zero-allocation hot loops**: fixed-size stack `BitSet256([u64; 4])` and reusable `Scratchpad` structs across all cycle evaluators.
- **Hierarchical 3-level energy cascade**:
  - **Level 1 (`> 400k moves/s` on 2 cores)**: exact $O(1)$ incremental $\Delta C_3, \Delta C_4, \Delta C_8$ per 2-switch (zero drift verified across 1,000,000 consecutive moves).
  - **Level 2 (`~16 µs/edge`)**: exact bidirectional Meet-in-the-Middle (MITM) incremental $\Delta C_{16}$, activated only when $C_4 = 0, C_8 \le \text{threshold}$ (and $C_3 = 0$ when `forbid_c3 = True`).
  - **Level 3 (`~30 µs/witness`)**: randomized DFS witness detection for $C_{32}, C_{64}, C_{128}$ with Guided Local Search (GLS) edge penalization.

---

## 5. Quickstart & Reproducibility

### Prerequisites
- **Rust toolchain** (`cargo`, `rustc` $\ge 1.80$)
- **Python 3.10+** with `maturin`, `pytest`, and `networkx`

### 1. Build the Rust Core & Python Extension
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install maturin pytest networkx

# Compile and install `eg_core` in release mode
maturin develop --release
```

### 2. Run All Automated Tests (Rust + Python)
```bash
# 25 Rust unit tests (bitsets, exact MITM vs DFS, H_7 / G_78, BridgeBlock, Lanczos, forbid_c3)
cargo test --release

# 14 Python integration tests
PYTHONPATH=. pytest tests/ -v
```

### 3. Independently Verify All Certified Graphs (Zero `eg_core` Dependency)
```bash
python scripts/verify_certificates.py
```

This standalone script uses only the Python standard library and `networkx` to cross-check its exact cycle counter against `nx.simple_cycles` on the Petersen and Heawood graphs, and then independently verifies that every `.g6` file in [`certificates/`](certificates/) is simple, connected, strictly 3-regular, and satisfies $C_4 = C_8 = C_{16} = 0$.

### 4. Re-run Campaign Experiments
```bash
# Inspect any certificate with the structural autopsy CLI
PYTHONPATH=. python orchestrator/autopsy.py --candidate certificates/free_cubic_n82_C4_C8_C16_free.g6

# Run a targeted triangle-free (girth >= 5) sweep (Phase 10)
PYTHONPATH=. python orchestrator/phase10_hunt.py --mission 2 --threads 2 --restarts 2 --budget-m2 60.0
```

---

## 6. References & Related Work

- **P. Erdős**, *"Some old and new problems in various branches of combinatorics"*, *Discrete Mathematics* **165/166** (1997), 227–231. — Formulates the Erdős–Gyárfás conjecture on power-of-two cycle lengths in graphs of minimum degree at least 3.
- **K. Markström**, *"Extremal graphs for some problems on cycles in graphs"*, *Congressus Numerantium* **171** (2004), 179–192. — Exhaustive computer searches on cubic graphs establishing $f(3) = 24$ (four minimal $\{C_4, C_8\}$-free cubic graphs, including the planar Markström graph) and verifying the conjecture for small cubic graphs.
- **G. Exoo**, *"Three Graphs and the Erdős–Gyárfás Conjecture"*, [arXiv:1403.5636](https://arxiv.org/abs/1403.5636) (2014). — Introduces the 7-vertex gadget $H_7$ and constructs explicit $\{C_4, C_8, C_{16}\}$-free cubic graphs, including the 78-vertex benchmark $G_{78}$ ($f(4) \le 78$) and a 420-vertex 3-connected cubic planar example.
- **G. Exoo and R. Jajcay**, *"Dynamic Cage Survey"*, *Electronic Journal of Combinatorics*, Dynamic Survey **DS16** (2013). — Reference catalog for small cubic cages, including the $(3, 9)$-cages of order $n_0 = 58$ underlying the $n = 174$ Y–$\Delta$ truncation benchmark.
- **H. Liu and R. Montgomery**, *"A solution to Erdős and Hajnal's odd cycle problem"*, *Journal of the American Mathematical Society* **36**(4) (2023), 1191–1234. — Proves that sufficiently large average degree forces a power-of-two cycle, confining the open regime of the conjecture to sparse graphs.
- **D. Garcia**, *"Small graphs without power-of-two cycles: a lower bound of 24, a correction to a construction of Exoo, and explicit bounds for $f(k)$"*, [arXiv:2609.04686](https://arxiv.org/abs/2609.04686) (2026). — Certifies via SAT/DRAT proofs that every graph of minimum degree $\ge 3$ on at most 23 vertices contains a $C_4$ or $C_8$, confirms the 16 valid $\{C_4, C_8, C_{16}\}$-free orientations of Exoo's $G_{78}$, and establishes optimality of $G_{78}$ within gadget expansions over small $C_4$-free cubic bases.

---

## 7. Citation & License

- **Citation**: If you use this engine, experimental findings, or certified `.g6` graphs in academic work, please use GitHub's **"Cite this repository"** button or [`CITATION.cff`](CITATION.cff).
- **License**: Released under the [MIT License](LICENSE) © 2026 `takashi-san11`.


