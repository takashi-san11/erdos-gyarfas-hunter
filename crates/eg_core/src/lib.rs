//! `eg_core`: High-performance Rust core + PyO3 bindings for the Erdős–Gyárfás counterexample hunt.

pub mod bitset;
pub mod bridge;
pub mod cycles;
pub mod gadgets;
pub mod graph;
pub mod search;
pub mod spectral;
pub mod verifier;
pub mod voltage;

#[cfg(feature = "extension-module")]
mod py_bindings {
    use std::path::Path;
    use std::time::Instant;

    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use rand::rngs::SmallRng;
    use rand::{RngCore, SeedableRng};

    use crate::bridge::{
        run_bridge_block_search as run_bridge_block_search_rs,
        search_base_for_truncation as search_base_for_truncation_rs, BridgeBlock,
        BridgeSearchConfig,
    };
    use crate::cycles::{
        apply_and_delta_c16_two_switch, apply_and_delta_c4_c8_two_switch, count_c16_all,
        count_c16_through_edge, count_c4_c8_all, evaluate_cascade, find_distinct_witnesses,
        find_long_cycle_witness, measure_cycle_thermometer, CascadeConfig, Scratchpad,
    };
    use crate::gadgets::{
        build_g78_h5_surgery_seeds as build_g78_h5_surgery_seeds_rs,
        count_h7_gadgets as count_h7_gadgets_rs,
        find_all_exoo_g78_orientations as find_all_exoo_g78_orientations_rs,
    };
    use crate::graph::CubicGraph;
    use crate::search::{
        run_parallel_search, search_high_girth_cubic as search_high_girth_cubic_rs,
        SearchCandidate, SearchConfig,
    };
    use crate::spectral::{
        fiedler_lambda2 as fiedler_lambda2_rs,
        run_spectral_c16_zero_search as run_spectral_c16_zero_search_rs, SpectralSearchConfig,
    };
    use crate::verifier::{count_cycles_exact_dfs, save_candidate_to_dir, verify_graph};
    use crate::voltage::{
        enumerate_voltage_pairs_for_n, lift_voltage_graph as lift_voltage_graph_rs,
        optimize_voltage as optimize_voltage_rs, BaseGraph, FiniteGroup, VoltageSearchConfig,
    };

    /// Python-exposed cubic graph with cached scratchpad for fast evaluation.
    #[pyclass(name = "CubicGraph")]
    pub struct PyCubicGraph {
        inner: CubicGraph,
    }

    #[pymethods]
    impl PyCubicGraph {
        #[staticmethod]
        pub fn from_edges(n: usize, edges: Vec<(u16, u16)>) -> PyResult<Self> {
            let inner = CubicGraph::from_edges(n, &edges).map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        #[pyo3(signature = (n, seed=None))]
        pub fn random_connected(n: usize, seed: Option<u64>) -> PyResult<Self> {
            let mut rng = match seed {
                Some(s) => SmallRng::seed_from_u64(s),
                None => SmallRng::from_entropy(),
            };
            let inner =
                CubicGraph::random_connected(n, &mut rng).map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        pub fn from_graph6(s: &str) -> PyResult<Self> {
            let inner = CubicGraph::from_graph6(s).map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[staticmethod]
        pub fn k4() -> Self {
            Self {
                inner: CubicGraph::k4(),
            }
        }

        #[staticmethod]
        pub fn triangular_prism() -> Self {
            Self {
                inner: CubicGraph::triangular_prism(),
            }
        }

        #[staticmethod]
        pub fn cube_q3() -> Self {
            Self {
                inner: CubicGraph::cube_q3(),
            }
        }

        #[staticmethod]
        pub fn petersen() -> Self {
            Self {
                inner: CubicGraph::petersen(),
            }
        }

        #[staticmethod]
        pub fn heawood() -> Self {
            Self {
                inner: CubicGraph::heawood(),
            }
        }

        #[staticmethod]
        pub fn mobius_kantor() -> Self {
            Self {
                inner: CubicGraph::mobius_kantor(),
            }
        }

        #[staticmethod]
        pub fn dodecahedron() -> Self {
            Self {
                inner: CubicGraph::dodecahedron(),
            }
        }

        #[getter]
        pub fn n(&self) -> usize {
            self.inner.n
        }

        pub fn num_edges(&self) -> usize {
            self.inner.num_edges()
        }

        pub fn edges(&self) -> Vec<(u16, u16)> {
            self.inner.edges.clone()
        }

        pub fn adj(&self) -> Vec<[u16; 3]> {
            self.inner.adj.clone()
        }

        pub fn has_edge(&self, u: u16, v: u16) -> bool {
            self.inner.has_edge(u, v)
        }

        pub fn is_connected(&self) -> bool {
            self.inner.is_connected()
        }

        pub fn girth(&self) -> usize {
            self.inner.girth()
        }

        pub fn to_graph6(&self) -> String {
            self.inner.to_graph6()
        }

        pub fn validate(&self) -> PyResult<()> {
            self.inner.validate().map_err(PyValueError::new_err)
        }

        pub fn clone_graph(&self) -> Self {
            Self {
                inner: self.inner.clone(),
            }
        }

        /// Exact total `(C4, C8)` counts via fast Level-1 evaluator.
        pub fn count_c4_c8(&self) -> (u64, u64) {
            count_c4_c8_all(&self.inner)
        }

        /// Exact total `C16` count via Level-2 Meet-in-the-Middle.
        pub fn count_c16(&self) -> u64 {
            let mut scratch = Scratchpad::new();
            count_c16_all(&self.inner, &mut scratch)
        }

        /// Exact `C16` passing through edge `(u, v)` via 7+8 Meet-in-the-Middle.
        pub fn count_c16_through_edge(&self, u: u16, v: u16) -> u64 {
            let mut scratch = Scratchpad::new();
            count_c16_through_edge(&self.inner, u, v, None, &mut scratch)
        }

        /// Applies a 2-switch `(e1_idx, e2_idx, flip)` if valid and returns `(delta_c4, delta_c8)`.
        /// Returns `None` if the move is invalid (graph unchanged).
        pub fn apply_two_switch_delta_c4_c8(
            &mut self,
            e1_idx: usize,
            e2_idx: usize,
            flip: bool,
        ) -> Option<(i64, i64)> {
            apply_and_delta_c4_c8_two_switch(&mut self.inner, e1_idx, e2_idx, flip)
                .map(|(_undo, d4, d8)| (d4, d8))
        }

        /// Applies a 2-switch `(e1_idx, e2_idx, flip)` if valid and returns `delta_c16`.
        pub fn apply_two_switch_delta_c16(
            &mut self,
            e1_idx: usize,
            e2_idx: usize,
            flip: bool,
        ) -> Option<i64> {
            let mut scratch = Scratchpad::new();
            apply_and_delta_c16_two_switch(&mut self.inner, e1_idx, e2_idx, flip, &mut scratch)
                .map(|(_undo, d16)| d16)
        }

        /// Level-3 lazy witness search for C32, C64, C128.
        /// Returns `(len, witness_edges)` for the first witness found, or `None`.
        #[pyo3(signature = (node_budget=50_000, seed=42))]
        pub fn find_long_cycle_witness(
            &self,
            node_budget: u64,
            seed: u64,
        ) -> Option<(usize, Vec<(u16, u16)>)> {
            let mut scratch = Scratchpad::new();
            let len = find_long_cycle_witness(&self.inner, &mut scratch, node_budget, seed)?;
            Some((len, scratch.witness_edges()))
        }

        /// Runs the full 3-level cascade evaluator and returns a Python dict.
        #[pyo3(signature = (c8_threshold=2, l3_node_budget=50_000, seed=42))]
        pub fn evaluate_cascade<'py>(
            &self,
            py: Python<'py>,
            c8_threshold: u64,
            l3_node_budget: u64,
            seed: u64,
        ) -> PyResult<Bound<'py, PyDict>> {
            let (c4, c8) = count_c4_c8_all(&self.inner);
            let cfg = CascadeConfig {
                c8_threshold,
                l3_node_budget,
            };
            let mut scratch = Scratchpad::new();
            let ev = evaluate_cascade(&self.inner, c4, c8, &cfg, &mut scratch, seed);

            let d = PyDict::new(py);
            d.set_item("c4", ev.c4)?;
            d.set_item("c8", ev.c8)?;
            d.set_item("c16", ev.c16)?;
            d.set_item("l3_checked", ev.l3_checked)?;
            d.set_item("witness_len", ev.witness_len)?;
            if ev.witness_len.is_some() {
                d.set_item("witness_edges", scratch.witness_edges())?;
            } else {
                d.set_item("witness_edges", py.None())?;
            }
            Ok(d)
        }

        /// Runs the independent textbook DFS verifier (`verifier.rs`) for exact C4, C8, C16
        /// and deep multi-seed C32/C64/C128 search.
        #[pyo3(signature = (seeds=16, budget_per_seed=50_000))]
        pub fn verify<'py>(
            &self,
            py: Python<'py>,
            seeds: usize,
            budget_per_seed: u64,
        ) -> PyResult<Bound<'py, PyDict>> {
            let rep = verify_graph(&self.inner, seeds, budget_per_seed);
            let d = PyDict::new(py);
            d.set_item("n", rep.n)?;
            d.set_item("girth", rep.girth)?;
            d.set_item("connected", rep.connected)?;
            d.set_item("c4", rep.c4)?;
            d.set_item("c8", rep.c8)?;
            d.set_item("c16", rep.c16)?;
            d.set_item("witness_len", rep.witness_len)?;
            d.set_item("witness_edges", rep.witness_edges)?;
            d.set_item("is_c4_c8_c16_free", rep.is_c4_c8_c16_free)?;
            d.set_item("is_potential_counterexample", rep.is_potential_counterexample)?;
            Ok(d)
        }

        /// Exact independent DFS cycle count for any cycle length `k`.
        pub fn count_cycles_exact_dfs(&self, k: usize) -> u64 {
            count_cycles_exact_dfs(&self.inner, k)
        }

        /// Size of the smallest connected component (`== n` iff connected).
        pub fn min_component_size(&self) -> usize {
            self.inner.min_component_size()
        }

        /// Exact edge connectivity lambda(G) in {0, 1, 2, 3}.
        pub fn edge_connectivity(&self) -> usize {
            self.inner.edge_connectivity()
        }

        /// Exact count of simple cycles of each length `3..=max_len` (for autopsy analysis).
        #[pyo3(signature = (max_len=12))]
        pub fn short_cycle_distribution<'py>(
            &self,
            py: Python<'py>,
            max_len: usize,
        ) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            let cap = max_len.min(self.inner.n);
            for k in 3..=cap {
                let cnt = count_cycles_exact_dfs(&self.inner, k);
                d.set_item(k, cnt)?;
            }
            Ok(d)
        }

        /// Y-Delta vertex truncation replacing each vertex by a triangle (order 3 * n).
        pub fn truncate_cubic(&self) -> PyResult<Self> {
            let inner = self.inner.truncate_cubic().map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        /// Shrinks a cubic graph down to even `target_n < n` via Delta->Y / edge-pair reductions.
        #[pyo3(signature = (target_n, trials=64, seed=42))]
        pub fn shrink_cubic(&self, target_n: usize, trials: usize, seed: u64) -> PyResult<Self> {
            let inner = self
                .inner
                .shrink_cubic(target_n, trials, seed)
                .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        /// Returns all valid connected `(n - 2)` cubic graphs via Delta->Y and edge-pair deletions.
        pub fn shrink_by_2_candidates(&self) -> Vec<Self> {
            self.inner
                .shrink_by_2_candidates()
                .into_iter()
                .map(|inner| Self { inner })
                .collect()
        }

        /// Counts exact Exoo `H_7` gadget copies present in this cubic graph.
        pub fn count_h7_gadgets(&self) -> usize {
            count_h7_gadgets_rs(&self.inner)
        }

        /// Algebraic connectivity `lambda_2` (Fiedler eigenvalue of the combinatorial Laplacian).
        pub fn fiedler_lambda2(&self) -> f64 {
            fiedler_lambda2_rs(&self.inner, self.inner.n)
        }

        /// O(1) check whether 2-switch `(a, b), (c, d) -> (a, c), (b, d)` is a trivial triangle swap.
        pub fn is_trivial_triangle_swap(&self, a: u16, b: u16, c: u16, d: u16) -> bool {
            self.inner.is_trivial_triangle_swap(a, b, c, d)
        }

        /// Exact Tarjan analysis of bridges and minimal 2-edge-cuts on this cubic graph.
        pub fn analyze_internal_cuts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let stats = self.inner.analyze_internal_cuts();
            let d = PyDict::new(py);
            d.set_item("n", self.inner.n)?;
            d.set_item("internal_bridges", stats.internal_bridges)?;
            d.set_item("total_2cuts", stats.total_2cuts)?;
            d.set_item("nontrivial_2cuts", stats.nontrivial_2cuts)?;
            d.set_item("max_bottleneck_small_side", stats.max_bottleneck_small_side)?;
            d.set_item("cut_side_histogram", stats.cut_side_histogram)?;
            Ok(d)
        }

        /// Finds distinct witness cycles of length `target_len` via multi-seed Level-3 search.
        #[pyo3(signature = (target_len, num_trials=64, budget_per_trial=50_000, seed=42))]
        pub fn find_distinct_witnesses(
            &self,
            py: Python<'_>,
            target_len: usize,
            num_trials: usize,
            budget_per_trial: u64,
            seed: u64,
        ) -> Vec<Vec<u16>> {
            py.allow_threads(|| {
                find_distinct_witnesses(&self.inner, target_len, num_trials, budget_per_trial, seed)
            })
        }

        /// Measures C_k (default C32) pressure thermometer across `num_trials` random DFS seeds.
        #[pyo3(signature = (target_len=32, num_trials=200, budget_per_trial=40_000, seed=42))]
        pub fn cycle_thermometer<'py>(
            &self,
            py: Python<'py>,
            target_len: usize,
            num_trials: usize,
            budget_per_trial: u64,
            seed: u64,
        ) -> PyResult<Bound<'py, PyDict>> {
            let t0 = Instant::now();
            let th = py.allow_threads(|| {
                measure_cycle_thermometer(&self.inner, target_len, num_trials, budget_per_trial, seed)
            });
            let elapsed = t0.elapsed().as_secs_f64();
            let d = PyDict::new(py);
            d.set_item("target_len", th.target_len)?;
            d.set_item("num_trials", th.num_trials)?;
            d.set_item("budget_per_trial", th.budget_per_trial)?;
            d.set_item("hits", th.hits)?;
            d.set_item("distinct_witnesses", th.distinct_witnesses)?;
            d.set_item("mean_nodes_all", th.mean_nodes_all)?;
            d.set_item("mean_nodes_hits", th.mean_nodes_hits)?;
            d.set_item("median_nodes", th.median_nodes)?;
            d.set_item("elapsed_secs", elapsed)?;
            Ok(d)
        }

        /// Saves a verified `C4 == 0, C8 == 0, C16 == 0` candidate to `dir` in JSON + graph6 formats.
        #[pyo3(signature = (dir="results/candidates", stem="candidate", seeds=16, budget_per_seed=50_000))]
        pub fn save_if_candidate(
            &self,
            dir: &str,
            stem: &str,
            seeds: usize,
            budget_per_seed: u64,
        ) -> PyResult<Option<(String, String)>> {
            let rep = verify_graph(&self.inner, seeds, budget_per_seed);
            if !rep.is_c4_c8_c16_free {
                return Ok(None);
            }
            let (json_path, g6_path) =
                save_candidate_to_dir(&self.inner, &rep, Path::new(dir), stem)
                    .map_err(PyValueError::new_err)?;
            Ok(Some((
                json_path.to_string_lossy().into_owned(),
                g6_path.to_string_lossy().into_owned(),
            )))
        }
    }

    fn candidate_to_pydict<'py>(
        py: Python<'py>,
        c: &SearchCandidate,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("n", c.n)?;
        d.set_item("graph6", &c.graph6)?;
        d.set_item("girth", c.girth)?;
        d.set_item("c3", c.c3)?;
        d.set_item("c4", c.c4)?;
        d.set_item("c8", c.c8)?;
        d.set_item("c16", c.c16)?;
        d.set_item("witness_len", c.witness_len)?;
        d.set_item("min_forbidden_cycle_len", c.min_forbidden_cycle_len)?;
        d.set_item("energy", c.energy)?;
        d.set_item("is_potential_counterexample", c.is_potential_counterexample)?;
        d.set_item("chain_id", c.chain_id)?;
        Ok(d)
    }

    /// Launches multi-threaded SA + GLS local search (`rayon`) with GIL released.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        n,
        threads=0,
        restarts=4,
        time_budget_secs=5.0,
        max_steps=0,
        c8_threshold=2,
        l3_node_budget=50_000,
        t_start=1500.0,
        t_end=8.0,
        cool_cycle_steps=120_000,
        three_switch_prob=0.005,
        gls_weight_inc=4.0,
        gls_evaporation=0.90,
        gls_bias_prob=0.70,
        min_component_size=48,
        forbid_c3=false,
        candidate_dir=Some("results/candidates".to_string()),
        seed=42,
        seed_graph6_list=None
    ))]
    fn run_local_search<'py>(
        py: Python<'py>,
        n: usize,
        threads: usize,
        restarts: usize,
        time_budget_secs: f64,
        max_steps: u64,
        c8_threshold: u64,
        l3_node_budget: u64,
        t_start: f64,
        t_end: f64,
        cool_cycle_steps: u64,
        three_switch_prob: f64,
        gls_weight_inc: f64,
        gls_evaporation: f64,
        gls_bias_prob: f64,
        min_component_size: usize,
        forbid_c3: bool,
        candidate_dir: Option<String>,
        seed: u64,
        seed_graph6_list: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut seeds = Vec::new();
        if let Some(g6s) = seed_graph6_list {
            for s in g6s {
                let g = CubicGraph::from_graph6(&s).map_err(PyValueError::new_err)?;
                seeds.push(g);
            }
        }
        let cfg = SearchConfig {
            n,
            threads,
            restarts,
            time_budget_secs,
            max_steps,
            c8_threshold,
            l3_node_budget,
            t_start,
            t_end,
            cool_cycle_steps,
            three_switch_prob,
            gls_weight_inc,
            gls_evaporation,
            gls_bias_prob,
            min_component_size,
            forbid_c3,
            candidate_dir,
            seed,
        };

        let res = py
            .allow_threads(|| run_parallel_search(&cfg, &seeds))
            .map_err(PyValueError::new_err)?;

        let out = PyDict::new(py);
        out.set_item("best", candidate_to_pydict(py, &res.best)?)?;
        let chains: Vec<Bound<'py, PyDict>> = res
            .chain_bests
            .iter()
            .map(|c| candidate_to_pydict(py, c))
            .collect::<PyResult<_>>()?;
        out.set_item("chain_bests", chains)?;
        out.set_item("total_moves_evaluated", res.total_moves_evaluated)?;
        out.set_item("total_moves_accepted", res.total_moves_accepted)?;
        out.set_item("total_l2_evals", res.total_l2_evals)?;
        out.set_item("total_l3_evals", res.total_l3_evals)?;
        out.set_item("c4_c8_c16_free_hits", res.c4_c8_c16_free_hits)?;
        out.set_item("elapsed_secs", res.elapsed_secs)?;
        out.set_item("moves_per_sec", res.moves_per_sec)?;
        out.set_item("saved_files", res.saved_files)?;

        let tel = PyDict::new(py);
        tel.set_item("l2_time_secs", res.telemetry.l2_time_secs)?;
        tel.set_item("l3_time_secs", res.telemetry.l3_time_secs)?;
        tel.set_item("l3_witness_c32", res.telemetry.l3_witness_c32)?;
        tel.set_item("l3_witness_c64", res.telemetry.l3_witness_c64)?;
        tel.set_item("l3_witness_c128", res.telemetry.l3_witness_c128)?;
        tel.set_item("l3_zero_witness", res.telemetry.l3_zero_witness)?;
        tel.set_item(
            "l3_neutral_c16_zero_moves",
            res.telemetry.l3_neutral_c16_zero_moves,
        )?;
        tel.set_item("l3_escapes_to_c16_pos", res.telemetry.l3_escapes_to_c16_pos)?;
        out.set_item("telemetry", tel)?;
        Ok(out)
    }

    /// Parallel SA search minimizing exact C3..C8 to construct a high-girth cubic graph (girth <= 9).
    #[pyfunction]
    #[pyo3(signature = (n=58, target_girth=9, threads=0, restarts=4, time_budget_secs=15.0, seed=42))]
    fn search_high_girth_cubic<'py>(
        py: Python<'py>,
        n: usize,
        target_girth: usize,
        threads: usize,
        restarts: usize,
        time_budget_secs: f64,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let res = py
            .allow_threads(|| {
                search_high_girth_cubic_rs(n, target_girth, threads, restarts, time_budget_secs, seed)
            })
            .map_err(PyValueError::new_err)?;

        let d = PyDict::new(py);
        d.set_item("n", res.n)?;
        d.set_item("girth", res.girth)?;
        d.set_item("graph6", res.graph6)?;
        d.set_item("short_cycles", res.short_cycles.to_vec())?;
        d.set_item("total_moves", res.total_moves)?;
        d.set_item("elapsed_secs", res.elapsed_secs)?;
        Ok(d)
    }

    /// Lists all built-in cubic base multigraphs for voltage lifting.
    #[pyfunction]
    fn list_base_graphs<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for b in BaseGraph::library() {
            let d = PyDict::new(py);
            d.set_item("name", b.name)?;
            d.set_item("n_base", b.n_base)?;
            d.set_item("num_edges", b.edges.len())?;
            d.set_item("cycle_rank", b.free_edge_indices.len())?;
            d.set_item("edges", b.edges)?;
            out.push(d);
        }
        Ok(out)
    }

    /// Enumerates all `(base_name, group_spec)` voltage pairs lifting to order `n`.
    #[pyfunction]
    fn enumerate_voltage_pairs(n: usize) -> Vec<(String, String)> {
        enumerate_voltage_pairs_for_n(n)
    }

    /// Lifts a specific `(base_name, group_spec, voltages)` into a `CubicGraph`, or `None` if invalid.
    #[pyfunction]
    #[pyo3(signature = (base_name, group_spec, voltages, min_component_size=48))]
    fn lift_voltage_graph(
        base_name: &str,
        group_spec: &str,
        voltages: Vec<u16>,
        min_component_size: usize,
    ) -> PyResult<Option<PyCubicGraph>> {
        let base = BaseGraph::by_name(base_name).map_err(PyValueError::new_err)?;
        let group = FiniteGroup::parse(group_spec).map_err(PyValueError::new_err)?;
        Ok(lift_voltage_graph_rs(&base, group, &voltages, min_component_size)
            .map(|inner| PyCubicGraph { inner }))
    }

    /// Runs the parallel SA voltage-vector optimizer on `(base_name, group_spec)` via `rayon`.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        base_name,
        group_spec,
        threads=0,
        restarts=4,
        time_budget_secs=0.5,
        max_evals_per_chain=5_000,
        c8_threshold=2,
        l3_node_budget=40_000,
        min_component_size=48,
        candidate_dir=Some("results/candidates".to_string()),
        seed=42
    ))]
    fn optimize_voltage<'py>(
        py: Python<'py>,
        base_name: String,
        group_spec: String,
        threads: usize,
        restarts: usize,
        time_budget_secs: f64,
        max_evals_per_chain: u64,
        c8_threshold: u64,
        l3_node_budget: u64,
        min_component_size: usize,
        candidate_dir: Option<String>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = VoltageSearchConfig {
            base_name,
            group_spec,
            threads,
            restarts,
            time_budget_secs,
            max_evals_per_chain,
            c8_threshold,
            l3_node_budget,
            min_component_size,
            candidate_dir,
            seed,
        };
        let res = py
            .allow_threads(|| optimize_voltage_rs(&cfg))
            .map_err(PyValueError::new_err)?;

        let d = PyDict::new(py);
        d.set_item("base_name", res.base_name)?;
        d.set_item("group_name", res.group_name)?;
        d.set_item("n", res.n)?;
        d.set_item("found_valid", res.found_valid)?;
        d.set_item("voltages", res.voltages)?;
        d.set_item("graph6", res.graph6)?;
        d.set_item("girth", res.girth)?;
        d.set_item("c4", res.c4)?;
        d.set_item("c8", res.c8)?;
        d.set_item("c16", res.c16)?;
        d.set_item("witness_len", res.witness_len)?;
        d.set_item("min_forbidden_cycle_len", res.min_forbidden_cycle_len)?;
        d.set_item("energy", res.energy)?;
        d.set_item("is_potential_counterexample", res.is_potential_counterexample)?;
        d.set_item("valid_lifts_evaluated", res.valid_lifts_evaluated)?;
        d.set_item("elapsed_secs", res.elapsed_secs)?;
        d.set_item("saved_files", res.saved_files)?;
        Ok(d)
    }

    /// Single-core Rust hot-loop benchmark for Level-1 2-switch evaluation on a random cubic graph
    /// of size `n`. Evaluates `num_moves` valid 2-switches (applying + undoing or accepting in-place)
    /// and returns timing and throughput statistics.
    #[pyfunction]
    #[pyo3(signature = (n=64, num_moves=500_000, seed=42, accept_prob=0.1))]
    fn bench_level1_moves<'py>(
        py: Python<'py>,
        n: usize,
        num_moves: u64,
        seed: u64,
        accept_prob: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut g = CubicGraph::random_connected(n, &mut rng).map_err(PyValueError::new_err)?;
        let (mut cur_c4, mut cur_c8) = count_c4_c8_all(&g);
        let m = g.num_edges();

        let accept_threshold = (accept_prob.clamp(0.0, 1.0) * (u32::MAX as f64)) as u32;

        // Release GIL while running pure Rust benchmark
        let (elapsed_secs, evaluated, accepted, checksum, final_c4, final_c8, exact_c4, exact_c8) =
            py.allow_threads(|| {
                let start = Instant::now();
                let mut evaluated: u64 = 0;
                let mut accepted: u64 = 0;
                let mut checksum: i64 = 0;

                while evaluated < num_moves {
                    let r = rng.next_u64();
                    let e1 = (((r & 0xffff_ffff) * (m as u64)) >> 32) as usize;
                    let e2 = (((r >> 32) * (m as u64)) >> 32) as usize;
                    let r2 = rng.next_u32();
                    let flip = (r2 & 1) != 0;
                    if let Some((undo, d4, d8)) =
                        apply_and_delta_c4_c8_two_switch(&mut g, e1, e2, flip)
                    {
                        evaluated += 1;
                        checksum = checksum.wrapping_add(d4).wrapping_add(d8);
                        if r2 <= accept_threshold {
                            cur_c4 = (cur_c4 as i64 + d4) as u64;
                            cur_c8 = (cur_c8 as i64 + d8) as u64;
                            accepted += 1;
                        } else {
                            g.undo_two_switch(&undo);
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                let (ec4, ec8) = count_c4_c8_all(&g);
                (elapsed, evaluated, accepted, checksum, cur_c4, cur_c8, ec4, ec8)
            });

        let d = PyDict::new(py);
        d.set_item("n", n)?;
        d.set_item("evaluated_moves", evaluated)?;
        d.set_item("accepted_moves", accepted)?;
        d.set_item("elapsed_secs", elapsed_secs)?;
        d.set_item("moves_per_sec", evaluated as f64 / elapsed_secs)?;
        d.set_item("ns_per_move", (elapsed_secs * 1e9) / evaluated as f64)?;
        d.set_item("checksum", checksum)?;
        d.set_item("final_c4", final_c4)?;
        d.set_item("final_c8", final_c8)?;
        d.set_item("exact_c4", exact_c4)?;
        d.set_item("exact_c8", exact_c8)?;
        Ok(d)
    }

    /// Single-core Rust benchmark for Level-2 C16 evaluation (`count_c16_through_edge` and `count_c16_all`).
    #[pyfunction]
    #[pyo3(signature = (n=64, iters=2000, seed=42))]
    fn bench_level2_c16<'py>(
        py: Python<'py>,
        n: usize,
        iters: u64,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let g = CubicGraph::random_connected(n, &mut rng).map_err(PyValueError::new_err)?;
        let m = g.num_edges();

        let (edge_secs, full_secs, full_iters, total_c16) = py.allow_threads(|| {
            let mut scratch = Scratchpad::new();
            let t0 = Instant::now();
            let mut acc: u64 = 0;
            for i in 0..iters {
                let (u, v) = g.edges[(i as usize) % m];
                acc = acc.wrapping_add(count_c16_through_edge(&g, u, v, None, &mut scratch));
            }
            let edge_secs = t0.elapsed().as_secs_f64();

            let full_iters = (iters / 20).max(10);
            let t1 = Instant::now();
            let mut last_c16 = 0u64;
            for _ in 0..full_iters {
                last_c16 = count_c16_all(&g, &mut scratch);
            }
            let full_secs = t1.elapsed().as_secs_f64();
            std::hint::black_box(acc);
            (edge_secs, full_secs, full_iters, last_c16)
        });

        let d = PyDict::new(py);
        d.set_item("n", n)?;
        d.set_item("edge_evals", iters)?;
        d.set_item("edge_evals_per_sec", iters as f64 / edge_secs)?;
        d.set_item("us_per_edge_c16", (edge_secs * 1e6) / iters as f64)?;
        d.set_item("full_evals", full_iters)?;
        d.set_item("full_c16_per_sec", full_iters as f64 / full_secs)?;
        d.set_item("us_per_full_c16", (full_secs * 1e6) / full_iters as f64)?;
        d.set_item("sample_c16", total_c16)?;
        Ok(d)
    }

    /// Strategy A: Parallel SA + GLS over odd-order BridgeBlocks (Zone 1 n_b<=31, Zone 2 n_b=33..63).
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        n_b,
        threads=0,
        restarts=2,
        time_budget_secs=60.0,
        c8_threshold=3,
        l3_node_budget=40_000,
        l3_max_c16=1,
        preserve_2cut_split=None,
        t_start=1500.0,
        t_end=6.0,
        gls_weight_inc=5.0,
        gls_evaporation=0.90,
        gls_bias_prob=0.75,
        candidate_dir=Some("results/candidates".to_string()),
        seed=42,
        seed_block_edges=None
    ))]
    fn run_bridge_block_search<'py>(
        py: Python<'py>,
        n_b: usize,
        threads: usize,
        restarts: usize,
        time_budget_secs: f64,
        c8_threshold: u64,
        l3_node_budget: u64,
        l3_max_c16: u64,
        preserve_2cut_split: Option<usize>,
        t_start: f64,
        t_end: f64,
        gls_weight_inc: f64,
        gls_evaporation: f64,
        gls_bias_prob: f64,
        candidate_dir: Option<String>,
        seed: u64,
        seed_block_edges: Option<Vec<Vec<(u16, u16)>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut seed_blocks = Vec::new();
        if let Some(elists) = seed_block_edges {
            for el in elists {
                let blk = BridgeBlock::from_edges(n_b, &el).map_err(PyValueError::new_err)?;
                seed_blocks.push(blk);
            }
        }
        let cfg = BridgeSearchConfig {
            n_b,
            threads,
            restarts,
            time_budget_secs,
            c8_threshold,
            l3_node_budget,
            l3_max_c16,
            preserve_2cut_split,
            t_start,
            t_end,
            gls_weight_inc,
            gls_evaporation,
            gls_bias_prob,
            candidate_dir,
            seed,
        };
        let res = py
            .allow_threads(|| run_bridge_block_search_rs(&cfg, &seed_blocks))
            .map_err(PyValueError::new_err)?;

        let d = PyDict::new(py);
        d.set_item("n_b", res.n_b)?;
        d.set_item("doubled_n", res.doubled_n)?;
        d.set_item("graph6", res.best_doubled_graph6)?;
        d.set_item("block_edges", res.block_edges)?;
        d.set_item("final_chain_block_edges", res.final_chain_block_edges)?;
        d.set_item("girth", res.girth)?;
        d.set_item("c4", res.c4)?;
        d.set_item("c8", res.c8)?;
        d.set_item("c16", res.c16)?;
        d.set_item("has_c32_witness", res.has_c32_witness)?;
        d.set_item("has_c64_witness", res.has_c64_witness)?;
        d.set_item("min_forbidden_cycle_len", res.min_forbidden_cycle_len)?;
        d.set_item("is_potential_counterexample", res.is_potential_counterexample)?;
        d.set_item("total_moves_evaluated", res.total_moves_evaluated)?;
        d.set_item("total_l2_evals", res.total_l2_evals)?;
        d.set_item("total_l3_evals", res.total_l3_evals)?;
        d.set_item("c4_c8_c16_free_hits", res.c4_c8_c16_free_hits)?;
        d.set_item("l3_neutral_c16_zero_moves", res.l3_neutral_c16_zero_moves)?;
        d.set_item("l3_c16_one_tunnel_moves", res.l3_c16_one_tunnel_moves)?;
        d.set_item("l3_best_mean_nodes", res.l3_best_mean_nodes)?;
        d.set_item("l3_best_mean64_nodes", res.l3_best_mean64_nodes)?;
        d.set_item("l3_best_penalty", res.l3_best_penalty)?;
        d.set_item("elapsed_secs", res.elapsed_secs)?;
        d.set_item("moves_per_sec", res.moves_per_sec)?;
        d.set_item("saved_files", res.saved_files)?;
        Ok(d)
    }

    /// Generates a random `BridgeBlock` of order `n1 + n2` with an exact internal 2-edge-cut.
    #[pyfunction]
    #[pyo3(signature = (n1=31, n2=32, seed=42))]
    fn bridge_block_with_2cut<'py>(
        py: Python<'py>,
        n1: usize,
        n2: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let blk =
            BridgeBlock::with_internal_2cut(n1, n2, &mut rng).map_err(PyValueError::new_err)?;
        let doubled = blk.double_with_bridge().map_err(PyValueError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("n_b", blk.n_b)?;
        d.set_item("n1", n1)?;
        d.set_item("n2", n2)?;
        d.set_item("block_edges", blk.inner.edges)?;
        d.set_item("doubled_graph6", doubled.to_graph6())?;
        Ok(d)
    }

    /// Extracts one `BridgeBlock` edge list from a bridge-doubled `graph6` string.
    #[pyfunction]
    fn extract_bridge_block_edges(graph6: &str) -> PyResult<(usize, Vec<(u16, u16)>)> {
        let g = CubicGraph::from_graph6(graph6).map_err(PyValueError::new_err)?;
        let blk = BridgeBlock::extract_from_doubled(&g).map_err(PyValueError::new_err)?;
        Ok((blk.n_b, blk.inner.edges))
    }

    /// Exact Tarjan analysis of internal bridges and minimal 2-edge-cuts inside a `BridgeBlock`.
    #[pyfunction]
    fn analyze_bridge_block_cuts<'py>(
        py: Python<'py>,
        n_b: usize,
        block_edges: Vec<(u16, u16)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let blk = BridgeBlock::from_edges(n_b, &block_edges).map_err(PyValueError::new_err)?;
        let stats = blk.analyze_internal_cuts();
        let d = PyDict::new(py);
        d.set_item("n_b", n_b)?;
        d.set_item("internal_bridges", stats.internal_bridges)?;
        d.set_item("total_2cuts", stats.total_2cuts)?;
        d.set_item("nontrivial_2cuts", stats.nontrivial_2cuts)?;
        d.set_item("max_bottleneck_small_side", stats.max_bottleneck_small_side)?;
        d.set_item("cut_side_histogram", stats.cut_side_histogram)?;
        Ok(d)
    }

    /// Strategy B: Base-space SA for Y-Delta truncation allowing C5 (minimizes C3+C4+C6+C7+C8 -> 0,
    /// then C11..C16 -> 0). Supports both cubic bases (`is_bridge_block=False`) and bridge-block bases.
    #[pyfunction]
    #[pyo3(signature = (
        base_n,
        is_bridge_block=false,
        threads=0,
        restarts=4,
        time_budget_secs=10.0,
        candidate_dir=Some("results/candidates".to_string()),
        seed=42
    ))]
    fn search_base_for_truncation<'py>(
        py: Python<'py>,
        base_n: usize,
        is_bridge_block: bool,
        threads: usize,
        restarts: usize,
        time_budget_secs: f64,
        candidate_dir: Option<String>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let res = py
            .allow_threads(|| {
                search_base_for_truncation_rs(
                    base_n,
                    is_bridge_block,
                    threads,
                    restarts,
                    time_budget_secs,
                    candidate_dir.as_deref(),
                    seed,
                )
            })
            .map_err(PyValueError::new_err)?;

        let d = PyDict::new(py);
        d.set_item("is_bridge_block", res.is_bridge_block)?;
        d.set_item("base_n", res.base_n)?;
        d.set_item("truncated_cubic_n", res.truncated_cubic_n)?;
        d.set_item("base_short_cycles", res.base_short_cycles.to_vec())?;
        d.set_item("base_bad_short", res.base_bad_short)?;
        d.set_item("base_c5", res.base_c5)?;
        d.set_item(
            "base_c11_to_c16",
            res.base_c11_to_c16.map(|a| a.to_vec()),
        )?;
        d.set_item("base_c11_to_c16_sum", res.base_c11_to_c16_sum)?;
        d.set_item("truncated_graph6", res.truncated_graph6)?;
        d.set_item("truncated_c4", res.truncated_c4)?;
        d.set_item("truncated_c8", res.truncated_c8)?;
        d.set_item("truncated_c16", res.truncated_c16)?;
        d.set_item("truncated_min_forbidden", res.truncated_min_forbidden)?;
        d.set_item("is_potential_counterexample", res.is_potential_counterexample)?;
        d.set_item("total_moves", res.total_moves)?;
        d.set_item("elapsed_secs", res.elapsed_secs)?;
        d.set_item("saved_files", res.saved_files)?;
        Ok(d)
    }

    /// Computes algebraic connectivity `lambda_2` on a `BridgeBlock` (vertices `0..n_b`).
    #[pyfunction]
    fn bridge_block_fiedler_lambda2(n_b: usize, block_edges: Vec<(u16, u16)>) -> PyResult<f64> {
        let blk = BridgeBlock::from_edges(n_b, &block_edges).map_err(PyValueError::new_err)?;
        Ok(fiedler_lambda2_rs(&blk.inner, blk.n_b))
    }

    /// Shrinks a `BridgeBlock` down to odd `target_nb < n_b` via non-root Delta->Y / edge deletions.
    #[pyfunction]
    #[pyo3(signature = (n_b, block_edges, target_nb, trials=64, seed=42))]
    fn shrink_bridge_block(
        n_b: usize,
        block_edges: Vec<(u16, u16)>,
        target_nb: usize,
        trials: usize,
        seed: u64,
    ) -> PyResult<(usize, Vec<(u16, u16)>)> {
        let blk = BridgeBlock::from_edges(n_b, &block_edges).map_err(PyValueError::new_err)?;
        let shrunk = blk
            .shrink_bridge_block(target_nb, trials, seed)
            .map_err(PyValueError::new_err)?;
        Ok((shrunk.n_b, shrunk.inner.edges))
    }

    /// Phase 7/8: Fiedler-guided SA minimizing `lambda_2` + C64 pressure on `C16 <= max_c16_tunnel`
    /// with O(1) anti-trivial-triangle-swap filter active.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        is_bridge_block,
        real_n,
        seed_graph6_list=None,
        seed_block_edges=None,
        threads=2,
        restarts=2,
        time_budget_secs=30.0,
        w_lambda2=1000.0,
        w_l3=0.05,
        w_c64=0.0,
        max_c16_tunnel=0,
        c16_tunnel_penalty=8.0,
        t_start=12.0,
        t_end=0.4,
        fiedler_bias_prob=0.55,
        lanczos_steps=28,
        l3_node_budget=50_000,
        candidate_dir=Some("results/candidates".to_string()),
        seed=7001
    ))]
    fn run_spectral_c16_zero_search<'py>(
        py: Python<'py>,
        is_bridge_block: bool,
        real_n: usize,
        seed_graph6_list: Option<Vec<String>>,
        seed_block_edges: Option<Vec<Vec<(u16, u16)>>>,
        threads: usize,
        restarts: usize,
        time_budget_secs: f64,
        w_lambda2: f64,
        w_l3: f64,
        w_c64: f64,
        max_c16_tunnel: u64,
        c16_tunnel_penalty: f64,
        t_start: f64,
        t_end: f64,
        fiedler_bias_prob: f64,
        lanczos_steps: usize,
        l3_node_budget: u64,
        candidate_dir: Option<String>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut seeds = Vec::new();
        if is_bridge_block {
            if let Some(elists) = seed_block_edges {
                for el in elists {
                    let blk = BridgeBlock::from_edges(real_n, &el).map_err(PyValueError::new_err)?;
                    seeds.push(blk.inner);
                }
            } else if let Some(g6s) = seed_graph6_list {
                for s in g6s {
                    let g = CubicGraph::from_graph6(&s).map_err(PyValueError::new_err)?;
                    let blk = BridgeBlock::extract_from_doubled(&g).map_err(PyValueError::new_err)?;
                    seeds.push(blk.inner);
                }
            }
        } else if let Some(g6s) = seed_graph6_list {
            for s in g6s {
                let g = CubicGraph::from_graph6(&s).map_err(PyValueError::new_err)?;
                seeds.push(g);
            }
        }
        let cfg = SpectralSearchConfig {
            is_bridge_block,
            real_n,
            threads,
            restarts,
            time_budget_secs,
            w_lambda2,
            w_l3,
            w_c64,
            max_c16_tunnel,
            c16_tunnel_penalty,
            t_start,
            t_end,
            fiedler_bias_prob,
            lanczos_steps,
            l3_node_budget,
            candidate_dir,
            seed,
        };
        let res = py
            .allow_threads(|| run_spectral_c16_zero_search_rs(&cfg, &seeds))
            .map_err(PyValueError::new_err)?;

        let d = PyDict::new(py);
        d.set_item("is_bridge_block", res.is_bridge_block)?;
        d.set_item("real_n", res.real_n)?;
        d.set_item("cubic_n", res.cubic_n)?;
        d.set_item("best_graph6", res.best_graph6)?;
        d.set_item("best_block_edges", res.best_block_edges)?;
        d.set_item("best_c64_graph6", res.best_c64_graph6)?;
        d.set_item("best_c64_lambda2", res.best_c64_lambda2)?;
        d.set_item("best_c64_mean64", res.best_c64_mean64)?;
        d.set_item("final_chain_graph6s", res.final_chain_graph6s)?;
        d.set_item("final_chain_block_edges", res.final_chain_block_edges)?;
        d.set_item("init_lambda2", res.init_lambda2)?;
        d.set_item("best_lambda2", res.best_lambda2)?;
        d.set_item("final_min_lambda2", res.final_min_lambda2)?;
        let cuts = PyDict::new(py);
        cuts.set_item("internal_bridges", res.best_cuts.internal_bridges)?;
        cuts.set_item("total_2cuts", res.best_cuts.total_2cuts)?;
        cuts.set_item("nontrivial_2cuts", res.best_cuts.nontrivial_2cuts)?;
        cuts.set_item(
            "max_bottleneck_small_side",
            res.best_cuts.max_bottleneck_small_side,
        )?;
        cuts.set_item("cut_side_histogram", res.best_cuts.cut_side_histogram)?;
        d.set_item("best_cuts", cuts)?;
        d.set_item("is_potential_counterexample", res.is_potential_counterexample)?;
        d.set_item("found_c64_zero", res.found_c64_zero)?;
        d.set_item("total_moves_evaluated", res.total_moves_evaluated)?;
        d.set_item("total_l2_evals", res.total_l2_evals)?;
        d.set_item("l3_neutral_c16_zero_moves", res.l3_neutral_c16_zero_moves)?;
        d.set_item("c16_tunnel_moves", res.c16_tunnel_moves)?;
        d.set_item("distinct_c16_zero_states", res.distinct_c16_zero_states)?;
        d.set_item("distinct_c16_zero_spectra", res.distinct_c16_zero_spectra)?;
        d.set_item("trivial_tri_swaps_filtered", res.trivial_tri_swaps_filtered)?;
        d.set_item("elapsed_secs", res.elapsed_secs)?;
        d.set_item("neutral_moves_per_sec", res.neutral_moves_per_sec)?;
        d.set_item("saved_files", res.saved_files)?;
        Ok(d)
    }

    /// Exhaustively reconstructs all valid `C4 = C8 = C16 = 0` orientations of Exoo's `G_78`.
    #[pyfunction]
    fn reconstruct_exoo_g78<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t0 = Instant::now();
        let (orients, graphs) = py.allow_threads(find_all_exoo_g78_orientations_rs);
        let elapsed = t0.elapsed().as_secs_f64();
        let d = PyDict::new(py);
        d.set_item("num_valid_orientations", orients.len())?;
        let o_vecs: Vec<Vec<u8>> = orients.into_iter().map(|o| o.to_vec()).collect();
        let g6s: Vec<String> = graphs.iter().map(|g| g.to_graph6()).collect();
        d.set_item("orientations", o_vecs)?;
        d.set_item("graph6_list", g6s)?;
        d.set_item("elapsed_secs", elapsed)?;
        Ok(d)
    }

    /// Generates 33 `n = 76` gadget-surgery seeds from `G_78` by replacing one `H_7` with `H_5`.
    #[pyfunction]
    fn build_g78_h5_surgery_seeds(orientation: Vec<u8>) -> PyResult<Vec<PyCubicGraph>> {
        if orientation.len() != 11 {
            return Err(PyValueError::new_err("orientation must have length 11"));
        }
        let mut arr = [0u8; 11];
        arr.copy_from_slice(&orientation);
        Ok(build_g78_h5_surgery_seeds_rs(&arr)
            .into_iter()
            .map(|inner| PyCubicGraph { inner })
            .collect())
    }

    #[pymodule]
    fn eg_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyCubicGraph>()?;
        m.add_function(wrap_pyfunction!(run_local_search, m)?)?;
        m.add_function(wrap_pyfunction!(search_high_girth_cubic, m)?)?;
        m.add_function(wrap_pyfunction!(run_bridge_block_search, m)?)?;
        m.add_function(wrap_pyfunction!(bridge_block_with_2cut, m)?)?;
        m.add_function(wrap_pyfunction!(extract_bridge_block_edges, m)?)?;
        m.add_function(wrap_pyfunction!(analyze_bridge_block_cuts, m)?)?;
        m.add_function(wrap_pyfunction!(bridge_block_fiedler_lambda2, m)?)?;
        m.add_function(wrap_pyfunction!(shrink_bridge_block, m)?)?;
        m.add_function(wrap_pyfunction!(run_spectral_c16_zero_search, m)?)?;
        m.add_function(wrap_pyfunction!(reconstruct_exoo_g78, m)?)?;
        m.add_function(wrap_pyfunction!(build_g78_h5_surgery_seeds, m)?)?;
        m.add_function(wrap_pyfunction!(search_base_for_truncation, m)?)?;
        m.add_function(wrap_pyfunction!(list_base_graphs, m)?)?;
        m.add_function(wrap_pyfunction!(enumerate_voltage_pairs, m)?)?;
        m.add_function(wrap_pyfunction!(lift_voltage_graph, m)?)?;
        m.add_function(wrap_pyfunction!(optimize_voltage, m)?)?;
        m.add_function(wrap_pyfunction!(bench_level1_moves, m)?)?;
        m.add_function(wrap_pyfunction!(bench_level2_c16, m)?)?;
        Ok(())
    }
}
