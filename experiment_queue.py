"""Multigraph sampling experiment queue (paper version).

Each ExperimentConfig defines one family of multigraphs (Fourier basis U, number
of layers R, generation regime). For every run, a multigraph is generated once,
the greedy order of every sampling method is computed once (a greedy set of
size m is the first m nodes of its order), and the same sets are evaluated for
every bandwidth and every SNR of the config. All (config, run) pairs run in
parallel.

Methods (CSV column `method`), matching the paper:
    SM1_aggregate       Algorithm 1: greedy on Q_k = sum_r (S_r^k)^T S_r^k
    SM2_layer_<r>       greedy of Anis et al. on a single layer, (S_r^k)^T S_r^k
    SM3_min_eigenvalue  per-layer worst-case greedy (Lambda^min)
    SM4_random          uniform random sets

Outputs per config, in results/<QUEUE_NAME>/<NN>_<tag>/:
    results_long.csv     one row per (run, bandwidth, SNR, sample size, method)
    averaged_results.csv mean/std over runs of rel_error, mse, sigma_min, reach_dim
    config.json          settings + per-run structure diagnostics (admissibility)
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import pygsp
from scipy.stats import ortho_group
from threadpoolctl import threadpool_limits

from utils.multigraph import (calculate_block_specs, generate_random_othro_mat, generate_aligned_layers,
                              generate_misaligned_layers, assemble_block_diagonal, structure_diagnostics)
from utils.sampling import (rand_bl_signal, awgn, gram_of_power, aggregate_operator, greedy_order,
                            min_eigenvalue_order, random_order, reconstruct, sigma_min_sampled_basis,
                            spectral_reach_dims)
from utils import results_io

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT = os.path.join(HERE, "results")
SAVED_MATS_DIR = os.path.join(HERE, "saved_mats")


def _quiet_pygsp():
    """PyGSP gives each module its own DEBUG logger; silence all of them."""
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("pygsp"):
            logging.getLogger(name).setLevel(logging.WARNING)


_quiet_pygsp()


@dataclass
class ExperimentConfig:
    name: str = ""                                   # folder label; defaults to the U source
    N: int = 1000
    num_shifts: int = 2                              # R, number of layers
    regime: str = "aligned"                          # "aligned" | "misaligned"
    aligned_spread: Union[float, str] = "tight"      # aligned only: "tight" (admissible layers) or an
                                                     #   absolute intra-block width (e.g. 0.05)
    beta0: float = 0.3                               # misaligned only: subdominant scale ~ U[beta0, 1)
    rho: float = 0.2                                 # misaligned only: intra-block spread
    k: int = 1                                       # order of the spectral proxies (all greedy methods)
    num_signals: int = 50                            # signals averaged per sample size
    SNRs: Tuple[float, ...] = (15.0, 20.0)           # dB
    bandwidth_percentages: Tuple[float, ...] = (4, 8, 12)  # target K as % of N, snapped to a block edge
    bw_window: Tuple[int, int, int] = (0, 401, 20)   # sample sizes K + arange(*bw_window)
    min_block_size: int = 2
    max_block_size: int = 10
    u_source: str = "sensor"                         # "sensor" | "swiss roll" | "ortho_group" | "qr" | "file"
    u_file: Optional[str] = None                     # .npy in saved_mats/ (u_source="file")
    methods: Tuple[str, ...] = ("SM1", "SM2", "SM3", "SM4")
    compute_reach: bool = True                       # spectral reach of every selected set
    num_runs: int = 5
    structure_seed: Optional[int] = None             # block structure, blocks, U, greedy orders
    signal_seed: Optional[int] = None                # signals, noise, random sets

    def __post_init__(self):
        if self.u_source == "file":
            if not self.u_file:
                raise ValueError("u_source='file' requires u_file")
            path = self.u_file if self.u_file.endswith(".npy") else self.u_file + ".npy"
            if not os.path.exists(path):
                path = os.path.join(SAVED_MATS_DIR, path)
            self.u_file = os.path.abspath(path)
            self.N = int(np.load(self.u_file, mmap_mode="r").shape[0])
        if self.regime not in ("aligned", "misaligned"):
            raise ValueError(f"Unknown regime {self.regime!r}")

    @property
    def tag(self):
        u = os.path.splitext(os.path.basename(self.u_file))[0] if self.u_source == "file" else self.u_source
        reg = self.regime if self.regime == "misaligned" else f"aligned-{self.aligned_spread}"
        return results_io._slug(f"{self.name or u}_N{self.N}_R{self.num_shifts}_{reg}_k{self.k}")


# -----------------------------------------------------------------------------
# Structure
# -----------------------------------------------------------------------------

def build_U(config, rng):
    _quiet_pygsp()
    if config.u_source == "sensor":
        G = pygsp.graphs.Sensor(config.N, seed=int(rng.integers(0, 1_000_000)))
    elif config.u_source == "swiss roll":
        G = pygsp.graphs.SwissRoll(N=config.N, seed=int(rng.integers(0, 1_000_000)))
    elif config.u_source == "file":
        return np.load(config.u_file)
    elif config.u_source == "ortho_group":
        return ortho_group.rvs(config.N, random_state=rng.spawn(1)[0])
    elif config.u_source == "qr":
        return generate_random_othro_mat(config.N, rng=rng.spawn(1)[0])
    else:
        raise ValueError(f"Unknown u_source: {config.u_source!r}")
    G.compute_fourier_basis()          # columns sorted by increasing Laplacian eigenvalue
    return G.U


def build_structure(config, rng):
    """Partition, layer blocks, U and the shift operators S_r = U diag(Xi^(r)) U^T."""
    block_sizes, _ = calculate_block_specs(config.N, config.min_block_size, config.max_block_size,
                                           rng=rng.spawn(1)[0])
    if config.regime == "aligned":
        layers = generate_aligned_layers(block_sizes, config.num_shifts, spread=config.aligned_spread,
                                         rng=rng.spawn(1)[0])
    else:
        layers = generate_misaligned_layers(block_sizes, config.num_shifts, beta0=config.beta0,
                                            rho=config.rho, rng=rng.spawn(1)[0])
    U = build_U(config, rng)
    shifts = [U @ assemble_block_diagonal(layer) @ U.T for layer in layers]
    shifts = [(S + S.T) / 2 for S in shifts]
    return block_sizes, layers, U, shifts


def snap_bandwidth(block_sizes, percentage, N):
    """Block boundary closest to percentage% of N, i.e. K = dim PW_omega."""
    boundaries = np.cumsum(block_sizes)
    return int(boundaries[np.argmin(np.abs(boundaries - percentage / 100.0 * N))])


# -----------------------------------------------------------------------------
# One run
# -----------------------------------------------------------------------------

def sampling_orders(config, shifts, max_size, rng):
    """Greedy order of every method, computed once up to max_size."""
    orders = {}
    grams = [gram_of_power(S, config.k) for S in shifts]
    if "SM1" in config.methods:
        orders["SM1_aggregate"] = greedy_order(aggregate_operator(shifts, config.k), max_size)
    if "SM2" in config.methods:
        for r, G in enumerate(grams):
            orders[f"SM2_layer_{r + 1}"] = greedy_order(G, max_size)
    if "SM3" in config.methods:
        orders["SM3_min_eigenvalue"] = min_eigenvalue_order(grams, max_size)
    if "SM4" in config.methods:
        orders["SM4_random"] = random_order(config.N, max_size, rng=rng.spawn(1)[0])
    return orders


def run_one_task(config, structure_rng, signal_rng, run_index):
    with threadpool_limits(limits=1):
        block_sizes, layers, U, shifts = build_structure(config, structure_rng)
        diagnostics = structure_diagnostics(layers, config.k)

        bws = {pct: snap_bandwidth(block_sizes, pct, config.N) for pct in config.bandwidth_percentages}
        offsets = np.arange(*config.bw_window)
        sizes_per_bw = {pct: np.clip(K + offsets, 1, config.N - 1).astype(int) for pct, K in bws.items()}
        max_size = int(max(s.max() for s in sizes_per_bw.values()))

        orders = sampling_orders(config, shifts, max_size, signal_rng)

        reach = {}
        if config.compute_reach:
            all_sizes = sorted({int(m) for s in sizes_per_bw.values() for m in s})
            for meth, order in orders.items():
                reach[meth] = dict(zip(all_sizes, spectral_reach_dims(U, block_sizes, order, all_sizes)))

        rows = []
        for pct, K in bws.items():
            clean = [rand_bl_signal(config.N, K, U, rng=signal_rng.spawn(1)[0]) for _ in range(config.num_signals)]
            for snr in config.SNRs:
                # one noise realization per signal, shared by every method and sample size (paired design)
                noisy = [x + awgn(x, snr, rng=signal_rng.spawn(1)[0]) for x in clean]
                for meth, order in orders.items():
                    for m in sizes_per_bw[pct]:
                        S = order[:m]
                        errs = [np.linalg.norm(x - reconstruct(y[S], U, K, S)) for x, y in zip(clean, noisy)]
                        errs = np.array(errs)
                        rows.append({
                            "run": run_index + 1, "bandwidth_percentage": pct, "K": K, "SNR": snr,
                            "sample_size": int(m), "relative_sample_size": int(m - K), "method": meth,
                            "rel_error": float(errs.mean()),           # E = ||x - x_rec||, ||x|| = 1
                            "mse": float(np.mean(errs ** 2) / config.N),
                            "sigma_min": sigma_min_sampled_basis(U, K, S),
                            "reach_dim": reach.get(meth, {}).get(int(m), np.nan),
                        })
    return {"rows": rows, "diagnostics": diagnostics, "bandwidths": bws,
            "block_sizes": [int(b) for b in block_sizes]}


# -----------------------------------------------------------------------------
# Saving and the queue
# -----------------------------------------------------------------------------

def save_results(config, exp_dir, runs):
    df = pd.DataFrame([row for run in runs for row in run["rows"]])
    results_io.save_dataframe(df, exp_dir, "results_long")

    keys = ["bandwidth_percentage", "SNR", "relative_sample_size", "method"]
    metrics = ["rel_error", "mse", "sigma_min", "reach_dim", "sample_size", "K"]
    agg = df.groupby(keys)[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    results_io.save_dataframe(agg.reset_index(), exp_dir, "averaged_results")

    cfg = asdict(config)
    cfg["runs"] = [{"run": r + 1, "bandwidths_K": {str(k): v for k, v in run["bandwidths"].items()},
                    "diagnostics": run["diagnostics"], "block_sizes": run["block_sizes"]}
                   for r, run in enumerate(runs)]
    results_io.save_config(cfg, exp_dir)


def run_queue(configs, queue_name=None, results_root=RESULTS_ROOT, max_workers=None, skip_existing=True,
              first_index=1):
    """Run all configs in parallel. Each config is saved as soon as all its runs finish.

    Folders are numbered first_index, first_index + 1, ....

    With skip_existing=True, configs whose folder already holds results_long.csv are
    skipped, so an interrupted queue can be resumed by running the same command again.
    Every config draws from its own seeds, so skipping does not change the others.
    """
    queue_dir = results_io.make_experiment_dir(results_root, "experiment_queue", exact_name=queue_name)
    exp_dirs = [os.path.join(queue_dir, f"{i + first_index:02d}_{c.tag}") for i, c in enumerate(configs)]
    print(f"Saving to {queue_dir}")

    # Spawn per-run RNGs here, in order, so results don't depend on worker scheduling.
    tasks = []
    for i, c in enumerate(configs):
        if skip_existing and os.path.exists(os.path.join(exp_dirs[i], "results_long.csv")):
            print(f"  [{c.tag}] already done, skipping")
            continue
        s_rng, g_rng = np.random.default_rng(c.structure_seed), np.random.default_rng(c.signal_seed)
        tasks += [(i, r, s_rng.spawn(1)[0], g_rng.spawn(1)[0]) for r in range(c.num_runs)]

    if not tasks:
        print(f"Nothing to run: all {len(configs)} configurations are already finished.")
        return queue_dir

    pending = sorted({i for i, *_ in tasks})
    results = {i: [None] * configs[i].num_runs for i in pending}
    workers = max_workers or min(os.cpu_count() or 1, len(tasks))
    print(f"{len(tasks)} task(s) on {workers} worker(s)")

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_one_task, configs[i], s, g, r): (i, r) for i, r, s, g in tasks}
        for fut in as_completed(futures):
            i, r = futures[fut]
            results[i][r] = fut.result()
            d = results[i][r]["diagnostics"]
            print(f"  [{configs[i].tag}] run {r + 1}/{configs[i].num_runs} done "
                  f"(min_r v_r = {d['violation_min_over_layers']:.2f}, v_Q = {d['violation_aggregate_Qk']:.2f}, "
                  f"labels ordered = {d['labels_nondecreasing']})")
            if all(x is not None for x in results[i]):
                os.makedirs(exp_dirs[i], exist_ok=True)
                save_results(configs[i], exp_dirs[i], results[i])
                print(f"  [{configs[i].tag}] saved")
    finished = sum(os.path.exists(os.path.join(d, "results_long.csv")) for d in exp_dirs)
    print(f"ALL DONE: {finished}/{len(configs)} configurations finished. Results in {queue_dir}")
    return queue_dir


# -----------------------------------------------------------------------------
# The paper queue
# -----------------------------------------------------------------------------

# Dragon basis: built by build_dragon_graph.py from the Stanford dragon (connected kNN graph,
# saved in saved_mats/).
DRAGON_U = "dragon_n1000_connected"

U_SOURCES = [  # (name, u_source, u_file)
    ("sensor",     "sensor",     None),
    ("swiss_roll", "swiss roll", None),
    ("dragon",     "file",       DRAGON_U),
]

REGIMES = [  # (regime, extra settings)
    ("aligned",    dict(aligned_spread="tight")),   # every layer admissible (v_r = 0)
    ("misaligned", dict(beta0=0.3, rho=0.2)),       # no layer admissible
]


def paper_queue(num_runs=5, k=1, sources=None):
    """The 18 paper configurations, in folder order 01-18 (sources: subset of U_SOURCES names)."""
    return [
        ExperimentConfig(name=name, u_source=u_source, u_file=u_file, N=1000, num_shifts=R,
                         regime=regime, k=k, num_runs=num_runs, structure_seed=2026 + 10 * R,
                         signal_seed=7, **extra)
        for name, u_source, u_file in U_SOURCES if sources is None or name in sources
        for R in (2, 3, 4)
        for regime, extra in REGIMES
    ]


if __name__ == "__main__":
    QUEUE_NAME = "paper_experiments"   # None -> "<timestamp>_experiment_queue"
    QUEUE = paper_queue(num_runs=5, k=1)
    print(f"Queued {len(QUEUE)} configurations")
    run_queue(QUEUE, queue_name=QUEUE_NAME)
