import numpy as np
import scipy.linalg as spla
from scipy.sparse.linalg import eigsh

# 'default' (dense eigh on the complement) is the default method for every
# sampler: at this project's sizes it is both exact and faster than the
# iterative path -- 0.04 s vs 0.64 s at N=200, 2.84 s vs 8.20 s at N=1000 for
# m=40.
def _smallest_eigenpair(sub, method, warm=None):
    """Smallest eigenpair (eigenvalue, eigenvector) of a dense symmetric PSD block.

    The one place the three spectral samplers get their eigensolve, so they
    cannot drift apart. `warm` is the previous iteration's eigenvector: a 1-D
    v0 for 'warm-start', ignored otherwise.
    """
    if method == 'default':
        eigvals, eigvecs = spla.eigh(sub, subset_by_index=[0, 0])
        return eigvals[0], eigvecs[:, 0]

    if method == 'warm-start':
        eigvals, eigvecs = eigsh(sub, k=1, which='SA', v0=warm)
        return eigvals[0], eigvecs[:, 0]

    raise ValueError(f"Invalid method passed: '{method}'.")


def awgn(signal, snr_db, rng=None):
    """Generate additive white Gaussian noise for a given SNR (dB)."""
    rng = np.random.default_rng(rng)
    signal_power = np.mean(np.abs(signal)**2)
    snr_linear = 10**(snr_db / 10)
    noise_power = signal_power / snr_linear

    noise_std = np.sqrt(noise_power)
    return rng.normal(0, noise_std, signal.shape)

def rand_bl_signal(N, w, U, rng=None):
    """Generate a random bandlimited graph signal with bandwidth w."""
    rng = np.random.default_rng(rng)
    x_hat = rng.standard_normal((N, 1))
    x_hat[w:] = 0
    x = U @ x_hat
    return x / np.linalg.norm(x)


# =============================================================================
# Sampling routines used by the paper experiments (added).
#
# Differences with the routines above:
#   * The greedy procedures start from the EMPTY set, as in Algorithm 1 and in
#     Anis-Gadde-Ortega; the first node is the argmax of the smoothest signal on
#     the whole node set (the routines above start from a random node).
#   * Each procedure returns the full greedy ORDER up to a maximum size. Since
#     the greedy set of size m is the first m nodes of that order, one run
#     serves every sample size in the sweep (the experiment code previously
#     re-ran the greedy loop from scratch for every m).
#   * The order k of the spectral proxy is a parameter of every method.
# =============================================================================

def gram_of_power(S, k=1):
    """(S^k)^T S^k."""
    Sk = np.linalg.matrix_power(S, k)
    return Sk.T @ Sk


def aggregate_operator(shifts, k=1):
    """Q_k = sum_r (S_r^k)^T S_r^k (eq_def_Qk). The 1/R factor does not change the order."""
    return sum(gram_of_power(S, k) for S in shifts)


def _remove_index(lst, idx):
    return lst[:idx] + lst[idx + 1:]


def greedy_order(gram, max_size, method='default'):
    """Greedy order of Algorithm 1 for a symmetric PSD matrix `gram`.

    At each step, compute the smallest eigenvector of gram restricted to the
    complement of the current set and add the node where it has maximum energy.
    Returns the list of selected nodes, in selection order.
    """
    N = gram.shape[0]
    max_size = int(min(max_size, N - 1))
    comp = list(range(N))
    order, warm = [], None
    for _ in range(max_size):
        sub = gram[np.ix_(comp, comp)]
        _, u = _smallest_eigenpair(sub, method, warm)
        j = int(np.argmax(np.abs(u)))
        order.append(comp[j])
        comp = _remove_index(comp, j)
        if method == 'warm-start':
            warm = np.delete(u, j)
    return order


def min_eigenvalue_order(grams, max_size, method='default', return_log=False):
    """SM3: per-layer worst-case greedy (driven by Lambda^min).

    At each step, compute the smallest eigenpair of every layer's restricted
    Gram matrix, pick the layer with the smallest eigenvalue, and add the node
    where its eigenvector has maximum energy. Starts from the empty set.
    """
    N = grams[0].shape[0]
    max_size = int(min(max_size, N - 1))
    comp = list(range(N))
    order, log = [], []
    for _ in range(max_size):
        vals, vecs = [], []
        for G in grams:
            lam, u = _smallest_eigenpair(G[np.ix_(comp, comp)], method)
            vals.append(abs(lam))
            vecs.append(u)
        r = int(np.argmin(vals))
        j = int(np.argmax(np.abs(vecs[r])))
        order.append(comp[j])
        comp = _remove_index(comp, j)
        if return_log:
            log.append({"layer": r, "eigenvalues": vals})
    return (order, log) if return_log else order


def random_order(N, max_size, rng=None):
    """SM4: a uniformly random permutation; every prefix is a uniform random set."""
    rng = np.random.default_rng(rng)
    return [int(i) for i in rng.permutation(N)[: int(min(max_size, N - 1))]]


def reconstruct(samples, U, K, S):
    """Least-squares reconstruction on PW: U_{V R} (U_{S R})^+ x_S (eq_exp_reconstruction)."""
    UK = U[:, :K]
    return UK @ (np.linalg.pinv(UK[S, :]) @ samples)


def sigma_min_sampled_basis(U, K, S):
    """sigma_min(U_{S R(omega)}); zero means S is not a uniqueness set for PW_omega."""
    if len(S) < K:
        return 0.0
    return float(np.linalg.svd(U[np.ix_(S, range(K))], compute_uv=False)[-1])


def spectral_reach_dims(U, block_sizes, order, sizes, tol=1e-8):
    """Spectral reach (Definition def_spectral_reach) of the prefixes order[:m], m in sizes.

    Returns, for each m, the dimension sum_{j < l*(S)} p_j of the largest
    bandlimited space for which S = order[:m] is a uniqueness set
    (Theorem thm_reach_characterization). Uses the rank form eq_reach_rank with
    a numerical tolerance on sigma_min. Since sigma_min(U_{S, 1:c}) decreases
    when columns are added and increases when rows are added, l*(S) is
    nondecreasing along the prefixes, so the scan resumes from the previous l*.
    """
    cum = np.cumsum(block_sizes)
    L = len(cum)
    out, l_star = [], 0          # l_star is a 0-based block index
    for m in sorted(int(x) for x in sizes):
        S = order[:m]
        while l_star < L:
            c = int(cum[l_star])
            if c > m:
                break            # more columns than rows: rank deficient
            smin = np.linalg.svd(U[np.ix_(S, range(c))], compute_uv=False)[-1]
            if smin < tol:
                break
            l_star += 1
        out.append(int(cum[l_star - 1]) if l_star > 0 else 0)
    return out
