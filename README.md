# Sampling of Signals on Multigraphs

Code that generates the numerical results of

> A. Parada-Mayorga, "Sampling of Signals on Multigraphs: From Removable and Uniqueness Sets to Spectral Proxies," submitted to *IEEE Transactions on Signal Processing*, 2026.

The experiments compare sampling-set selection methods for bandlimited signals on multigraphs with $N = 1000$ nodes and $R \in \{2, 3, 4\}$ layers. Each multigraph is synthesized from its joint block diagonalization, which allows controlling whether the individual layers are admissible.

## Installation

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the experiments

```bash
python experiment_queue.py
```

This runs the 18 configurations of the paper, with 5 realizations each (90 tasks, run in parallel on all CPU cores), and writes the results to `results/paper_experiments/`. On a recent laptop the full queue takes roughly one to two hours; the cost grows with the number of layers.

An interrupted queue can be resumed by running the same command again: configurations whose results already exist are skipped.

### What is run

| Setting | Values |
|---|---|
| Fourier basis $\mathbf{U}$ | random sensor graph, Swiss-roll graph (both from PyGSP), Stanford dragon graph |
| Layers $R$ | 2, 3, 4 |
| Regime | aligned (every layer admissible), misaligned (no layer admissible) |
| Bandwidth $K_\omega$ | block boundary closest to 4%, 8% and 12% of $N$ |
| Noise | SNR of 15 dB and 20 dB |
| Sampling set size | $K_\omega, K_\omega + 20, \ldots, K_\omega + 400$ |
| Signals | 50 per realization; the same signals and noise for every method |
| Realizations | 5; a new partition and new blocks per realization |

Seeds are fixed (`structure_seed = 2026 + 10R`, `signal_seed = 7`), and for a given $R$ the aligned and misaligned multigraphs share the partition and the Fourier basis.

### Sampling methods

| Name in the results | Method in the paper |
|---|---|
| `SM1_aggregate` | SM1: Algorithm 1, greedy selection on the aggregate operator $\mathbf{Q}_k = \sum_r (\mathbf{S}_r^k)^\top \mathbf{S}_r^k$ |
| `SM2_layer_<r>` | SM2: greedy spectral-proxy selection of Anis, Gadde and Ortega on layer $r$ alone |
| `SM3_min_eigenvalue` | SM3: per-layer worst case; each step follows the layer with the smallest eigenvalue |
| `SM4_random` | SM4: uniformly random sets |

All greedy methods start from the empty set, and the sets of different sizes are nested (the set of size $m$ is the first $m$ selected nodes).

## Output

For each configuration, `results/paper_experiments/<NN>_<tag>/` contains:

- `results_long.csv`: one row per realization, bandwidth, SNR, sampling set size and method, with
  - `rel_error`: reconstruction error $\Vert \mathbf{x} - \mathbf{x}_{\mathrm{rec}} \Vert_2$ averaged over the signals ($\Vert \mathbf{x} \Vert_2 = 1$),
  - `mse`: mean squared error per entry,
  - `sigma_min`: smallest singular value of the sampled basis $\mathbf{U}_{\mathcal{S},\mathcal{R}(\omega)}$,
  - `reach_dim`: dimension of the largest bandlimited space for which the set is a uniqueness set (spectral reach);
- `averaged_results.csv`: mean and standard deviation over the realizations;
- `config.json`: the settings and, for each realization, the admissibility diagnostics (violation fraction $v_r$ of every layer, of the aggregate operator, and whether the frequency labels are ordered).

The paper reports, for each realization, the error averaged over the 50 signals, and then the median over the 5 realizations.

## Repository contents

```
experiment_queue.py        experiment definitions and parallel runner (entry point)
utils/multigraph.py        generation of the aligned and misaligned multigraphs, admissibility diagnostics
utils/sampling.py          sampling methods, reconstruction, conditioning, spectral reach
utils/results_io.py        result folders and files
build_dragon_graph.py      builds the dragon graph and its Fourier basis
saved_mats/                Fourier basis of the dragon graph (used by the experiments)
```

## The dragon graph

`saved_mats/dragon_n1000_connected.npy` is the Laplacian eigenbasis used in the experiments; the experiments do not need anything else. It was built with

```bash
python build_dragon_graph.py dragon.ply
```

from the Stanford dragon (`dragon_vrip.ply`, [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/); also distributed as `Data/dragon.ply` in [pyvista/vtk-data](https://github.com/pyvista/vtk-data)). The script selects 1000 points by farthest-point sampling and connects each one to its 11 nearest neighbors, with self-tuning Gaussian weights. The resulting graph is connected, with average degree 12.3. The selected points and the graph diagnostics are in `saved_mats/dragon_n1000_connected_points.npy` and `saved_mats/dragon_n1000_connected_info.json`. The mesh itself is not included in this repository.

## Note on reproducibility

The dragon basis is read from a file, so its results are reproduced exactly on any machine. The sensor and Swiss-roll bases are computed by PyGSP at run time; their eigenvectors depend on the linear algebra library of the platform (e.g., Accelerate on macOS, OpenBLAS on Linux), so the numbers obtained with these two bases can differ from those in the paper on another machine. The results of the paper were computed on macOS with the package versions in `requirements.txt`.

## Citation

```bibtex
@article{paradamayorga2026multigraphsampling,
  author  = {Parada-Mayorga, Alejandro},
  title   = {Sampling of Signals on Multigraphs: From Removable and Uniqueness Sets to Spectral Proxies},
  journal = {Submitted to IEEE Transactions on Signal Processing},
  year    = {2026}
}
```

## License

MIT; see `LICENSE`.
