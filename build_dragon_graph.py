"""Connected graph on the Stanford dragon and its Fourier basis.

    python build_dragon_graph.py <dragon.ply> [--n 1000] [--k 11]

Steps
  1. Read the vertices of the Stanford dragon (ASCII or binary PLY, e.g.
     dragon_vrip.ply from the Stanford 3D Scanning Repository, also distributed
     as Data/dragon.ply in github.com/pyvista/vtk-data).
  2. Pick N points by farthest-point sampling (deterministic, start at the
     vertex closest to the centroid), which covers the surface evenly.
  3. Symmetrized k-nearest-neighbour graph (k = 11, average degree ~12) with
     self-tuning Gaussian weights w_ij = exp(-||p_i - p_j||^2 / (s_i s_j)),
     s_i = distance to the k-th neighbour. The script stops if the graph is
     not connected.
     Why not a thresholded Gaussian kernel (weights below 0.5 discarded): on
     these points it is connected at average degree 12, but it leaves pendant
     nodes (degree 1) at the tips of the claws and horns, and those produce
     low-frequency eigenvectors concentrated on a handful of nodes.
  4. Combinatorial Laplacian L = D - W, eigenvectors sorted by eigenvalue
     (same convention as PyGSP's compute_fourier_basis).

Outputs (in saved_mats/)
  dragon_n1000_connected.npy          U, N x N
  dragon_n1000_connected_points.npy   the N points
  dragon_n1000_connected_info.json    k, degrees, eigenvalues, connectivity and localization checks
"""
import argparse
import json
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist


# -----------------------------------------------------------------------------
# PLY reader (vertices only)
# -----------------------------------------------------------------------------

def read_ply_vertices(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = next(l.split()[1] for l in header if l.startswith("format"))
        n_vert = int(next(l.split()[2] for l in header if l.startswith("element vertex")))
        # vertex properties (in order) until the next element
        props, in_vertex = [], False
        for l in header:
            if l.startswith("element"):
                in_vertex = l.startswith("element vertex")
            elif in_vertex and l.startswith("property"):
                props.append((l.split()[1], l.split()[2]))
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n_vert, usecols=range(len(props)))
        else:
            to_np = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
                     "uchar": "u1", "uint8": "u1", "int": "i4", "int32": "i4"}
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + to_np[t]) for t, name in props])
            rec = np.frombuffer(f.read(n_vert * dtype.itemsize), dtype=dtype, count=n_vert)
            data = np.column_stack([rec[name].astype(float) for _, name in props])
    names = [name for _, name in props]
    return data[:, [names.index("x"), names.index("y"), names.index("z")]]


def farthest_point_sampling(points, n):
    start = int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))
    chosen = np.empty(n, dtype=int)
    chosen[0] = start
    dist = np.linalg.norm(points - points[start], axis=1)
    for i in range(1, n):
        chosen[i] = int(np.argmax(dist))
        dist = np.minimum(dist, np.linalg.norm(points - points[chosen[i]], axis=1))
    return chosen


# -----------------------------------------------------------------------------
# Graph
# -----------------------------------------------------------------------------

def knn_graph(points, k):
    """Symmetrized k-nearest-neighbour graph with self-tuning Gaussian weights.

    (i, j) is an edge if j is among the k nearest neighbours of i or vice versa;
    w_ij = exp(-||p_i - p_j||^2 / (s_i s_j)), with s_i the distance from p_i to
    its k-th nearest neighbour (Zelnik-Manor and Perona, NIPS 2004). Every node
    has degree >= k, so there are no pendant or weakly attached nodes.
    """
    n = len(points)
    d = cdist(points, points)
    nbrs = np.argsort(d, axis=1)[:, 1:k + 1]
    A = np.zeros((n, n), dtype=bool)
    A[np.repeat(np.arange(n), k), nbrs.ravel()] = True
    A |= A.T
    s = d[np.arange(n), nbrs[:, -1]]
    W = np.where(A, np.exp(-d ** 2 / np.outer(s, s)), 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def n_components(W):
    return connected_components(csr_matrix(W > 0), directed=False)[0]


def coherence(U, K):
    """max_i ||U_{i,1:K}||^2 N / K  (1 = energy spread evenly over the nodes)."""
    return float(((U[:, :K] ** 2).sum(1) * U.shape[0] / K).max())


def localization_stats(U, K):
    """Inverse participation ratio and effective support of the first K columns."""
    U = U[:, :K]
    ipr = (U ** 4).sum(0)                      # 1/N (delocalized) ... 1 (one node)
    eff_support = 1.0 / ipr
    return eff_support


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k", type=int, default=11, help="nearest neighbours (k = 11 gives average degree ~12)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_mats"))
    ap.add_argument("--name", default="dragon_n1000_connected")
    args = ap.parse_args()

    verts = read_ply_vertices(args.ply)
    print(f"read {len(verts)} vertices")
    idx = farthest_point_sampling(verts, args.n)
    P = verts[idx]
    P = (P - P.mean(0)) / np.abs(P - P.mean(0)).max()       # centred, unit scale

    W = knn_graph(P, args.k)
    deg = (W > 0).sum(1)
    ncomp = n_components(W)
    print(f"k = {args.k}: average degree {deg.mean():.2f}, min {deg.min()}, max {deg.max()}, components {ncomp}")
    if ncomp != 1:
        raise SystemExit("graph is not connected: increase --k")

    L = np.diag(W.sum(1)) - W
    lam, U = np.linalg.eigh(L)
    order = np.argsort(lam)
    lam, U = lam[order], U[:, order]
    U = U * np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(U.shape[1])])   # fixed sign convention
    n_zero = int((lam < 1e-9 * lam.max()).sum())
    eff = 1.0 / (U[:, :160] ** 4).sum(0)
    coh = {K: coherence(U, K) for K in (40, 80, 121)}
    print(f"zero eigenvalues: {n_zero}; lambda_2 = {lam[1]:.4e}")
    print(f"first 160 eigenvectors: effective support min {eff.min():.0f}, median {np.median(eff):.0f} nodes")
    print("coherence max_i ||U_(i,1:K)||^2 N/K: " + ", ".join(f"K={K}: {c:.1f}" for K, c in coh.items()))

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, f"{args.name}.npy"), U)
    np.save(os.path.join(args.out, f"{args.name}_points.npy"), P)
    info = dict(n=args.n, graph="symmetrized kNN, self-tuning Gaussian weights", k=args.k,
                average_degree=float(deg.mean()), min_degree=int(deg.min()), max_degree=int(deg.max()),
                components=int(ncomp), zero_eigenvalues=n_zero, lambda_2=float(lam[1]),
                lambda_max=float(lam[-1]), min_effective_support_first160=float(eff.min()),
                coherence={str(K): c for K, c in coh.items()}, sampling="farthest point, start = vertex closest to centroid",
                source=os.path.basename(args.ply), source_vertices=int(len(verts)))
    with open(os.path.join(args.out, f"{args.name}_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("saved", os.path.join(args.out, f"{args.name}.npy"))


if __name__ == "__main__":
    main()
