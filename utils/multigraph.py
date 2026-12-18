import numpy as np
from scipy.stats import ortho_group
from scipy.linalg import block_diag

def generate_random_othro_mat(n, rng=None):
    """Generate a random orthogonal matrix of size n."""
    rng = np.random.default_rng(rng)
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q @ np.diag(np.sign(np.diag(R)))


def calculate_block_specs(num_nodes, min_block_size=2, max_block_size=10, rng=None):
    """Generate random block sizes that sum to num_nodes. Returns (blocks, cumulative_indices)."""
    rng = np.random.default_rng(rng)
    if num_nodes < min_block_size:
        return [], []

    if min_block_size > max_block_size:
        raise ValueError("min_block_size cannot be greater than max_block_size")

    blocks = []
    indices = []
    total = 0

    while total < num_nodes:
        remaining = num_nodes - total

        if remaining < 2 * min_block_size:
            if remaining > max_block_size:
                raise ValueError(f"Cannot partition {num_nodes} nodes with given constraints.")
            nxt = remaining
        else:
            max_allowed = min(max_block_size, remaining - min_block_size)
            
            if remaining <= max_block_size:
                options_count = (max_allowed - min_block_size + 1) + 1
                choice_idx = int(rng.integers(0, options_count))
                if choice_idx == options_count - 1:
                    nxt = remaining
                else:
                    nxt = min_block_size + choice_idx
            else:
                nxt = int(rng.integers(min_block_size, max_allowed + 1))

        blocks.append(nxt)
        total += nxt
        indices.append(total - 1)

    return blocks, indices


# =============================================================================
# Layer generators used by the paper experiments (added).
#
# A layer is represented as a list of blocks [Xi_1^(r), ..., Xi_L^(r)].
# Keeping the blocks (instead of only the assembled matrix) makes the
# diagnostics below exact and cheap: frequency labels mu_l, the admissibility
# violation fraction v_r, and the same quantities for the aggregate Q_k.
# =============================================================================

def symmetric_block_from_magnitudes(magnitudes, rng):
    """Dense symmetric block Q diag(+-magnitudes) Q^T with a Haar-random Q."""
    magnitudes = np.asarray(magnitudes, dtype=float)
    p = magnitudes.size
    signs = rng.choice([-1.0, 1.0], size=p)
    if p == 1:
        return np.array([[signs[0] * magnitudes[0]]])
    Q = ortho_group.rvs(dim=p, random_state=rng.spawn(1)[0])
    block = Q @ np.diag(signs * magnitudes) @ Q.T
    return (block + block.T) / 2


def generate_aligned_layers(block_sizes, num_layers, spread=0.05, min_msv=0.1, max_msv=1.5,
                            bump=1e-3, rng=None):
    """Aligned regime: every layer orders its blocks by the same target sequence.

    Targets t_l are evenly spaced over [min_msv, max_msv]. The eigenvalue
    magnitudes of block l are t_l + U[0, w], with random signs, where

      * spread = <float>  -> w = spread (absolute). NOTE: the target gap
                             (max_msv-min_msv)/(L-1) is ~0.008 for N=1000, so
                             w=0.05 makes the spectral intervals of consecutive
                             blocks overlap and the layers are NOT admissible.
      * spread = "tight"  -> w = 0.25 * gap. Then max|spec(Xi_l)| < t_l + gap
                             = t_{l+1} <= min|spec(Xi_{l+1})|, so every layer is
                             admissible by construction (v_r = 0).

    A block whose sigma_max does not exceed the previous one is regenerated
    with a slightly larger target, and each layer is finally normalized by its
    spectral radius.
    """
    rng = np.random.default_rng(rng)
    L = len(block_sizes)
    targets = np.linspace(min_msv, max_msv, L)
    gap = (max_msv - min_msv) / max(L - 1, 1)
    width = 0.25 * gap if spread == "tight" else float(spread)

    layers = []
    for _ in range(num_layers):
        blocks, prev = [], -np.inf
        for l, p in enumerate(block_sizes):
            target = targets[l]
            while True:
                mags = target + rng.uniform(0.0, width, size=p)
                if mags.max() > prev:
                    break
                target += bump
            blocks.append(symmetric_block_from_magnitudes(mags, rng))
            prev = mags.max()
        rho_r = max(np.max(np.abs(np.linalg.eigvalsh(b))) for b in blocks)
        layers.append([b / rho_r for b in blocks])
    return layers


def generate_misaligned_layers(block_sizes, num_layers, beta0=0.3, rho=0.2, min_msv=0.1,
                               max_msv=1.0, rng=None):
    """Misaligned regime (Section 'Aligned and misaligned multigraphs').

    Targets 0 < m_1 < ... < m_L = max_msv are evenly spaced. For each block l:
      1. a dominant layer r_l is drawn uniformly; its largest magnitude is m_l;
      2. every other layer gets largest magnitude beta * m_l, beta ~ U[beta0, 1);
      3. the remaining magnitudes of every block are ~ U[rho*top, top].
    Hence mu_l = max_r sigma_max(Xi_l^(r)) = m_l exactly (the ordering by labels
    holds strictly), while the individual layers are not monotone in sigma_max
    and their spectral intervals overlap, so admissibility fails on every layer.

    No per-layer normalization is applied on purpose: rescaling layers by
    different factors would change the labels mu_l. max_msv = 1 already gives
    max_l mu_l = 1.
    """
    rng = np.random.default_rng(rng)
    L = len(block_sizes)
    targets = np.linspace(min_msv, max_msv, L)
    layers = [[] for _ in range(num_layers)]
    for l, p in enumerate(block_sizes):
        dominant = int(rng.integers(num_layers))
        for r in range(num_layers):
            top = targets[l] if r == dominant else rng.uniform(beta0, 1.0) * targets[l]
            rest = rng.uniform(rho * top, top, size=p - 1)
            layers[r].append(symmetric_block_from_magnitudes(np.r_[top, rest], rng))
    return layers


def assemble_block_diagonal(blocks):
    """diag(Xi_1, ..., Xi_L) as a dense array."""
    return block_diag(*blocks)


def block_magnitude_ranges(blocks):
    """(min |lambda|, max |lambda|) of each symmetric block."""
    out = []
    for b in blocks:
        mags = np.abs(np.linalg.eigvalsh((b + b.T) / 2))
        out.append((mags.min(), mags.max()))
    return np.array(out)


def violation_fraction(blocks):
    """Admissibility violation fraction v (eq_exp_violation) of one symmetric operator.

    v = #{l : max|spec(B_l)| >= min|spec(B_{l+1})|} / (L - 1); the operator is
    admissible (Definition def_admissible) iff v == 0.
    """
    rng_ = block_magnitude_ranges(blocks)
    if len(rng_) < 2:
        return 0.0
    return float(np.mean(rng_[:-1, 1] >= rng_[1:, 0]))


def frequency_labels(layers):
    """Layer-free labels mu_l = max_r sigma_max(Xi_l^(r)) (eq_freq_label)."""
    L = len(layers[0])
    return np.array([max(np.linalg.norm(layer[l], 2) for layer in layers) for l in range(L)])


def aggregate_blocks(layers, k=1):
    """Blocks of Q_k = sum_r (S_r^k)^T S_r^k (eq_Qk_blocks)."""
    L = len(layers[0])
    out = []
    for l in range(L):
        acc = 0.0
        for layer in layers:
            Bk = np.linalg.matrix_power(layer[l], k)
            acc = acc + Bk.T @ Bk
        out.append(acc)
    return out


def structure_diagnostics(layers, k=1):
    """Everything worth logging about a generated multigraph."""
    mu = frequency_labels(layers)
    return {
        "labels_strictly_ordered": bool(np.all(np.diff(mu) > 0)),
        "labels_nondecreasing": bool(np.all(np.diff(mu) >= 0)),
        "violation_per_layer": [violation_fraction(layer) for layer in layers],
        "violation_min_over_layers": min(violation_fraction(layer) for layer in layers),
        "violation_aggregate_Qk": violation_fraction(aggregate_blocks(layers, k)),
        "num_blocks": len(mu),
    }
