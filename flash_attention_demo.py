"""Tiled (FlashAttention-style) attention vs. the direct reference, in NumPy.

The streaming version never materialises the full score matrix: it walks K/V in
tiles and carries the running row max (m), normaliser (l) and unnormalised
output accumulator (u).
"""

import numpy as np


def reference_attention(Q, K, V, causal=False):
    d = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d)
    if causal:
        n = Q.shape[0]
        scores = np.where(np.triu(np.ones((n, n), dtype=bool), k=1), -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    return (p / p.sum(axis=-1, keepdims=True)) @ V


def streaming_attention(Q, K, V, tile_size, causal=False):
    assert Q.shape == K.shape == V.shape, (Q.shape, K.shape, V.shape)
    n, d = Q.shape
    scale = 1.0 / np.sqrt(d)
    q_idx = np.arange(n)[:, None]
    m = np.full(n, -np.inf)
    l = np.zeros(n)
    u = np.zeros((n, V.shape[-1]))

    for start in range(0, n, tile_size):
        stop = min(start + tile_size, n)
        scores = (Q @ K[start:stop].T) * scale
        if causal:
            k_idx = np.arange(start, stop)[None, :]
            scores = np.where(k_idx > q_idx, -np.inf, scores)

        block_max = scores.max(axis=-1)
        new_m = np.maximum(m, block_max)
        new_m_safe = np.where(np.isfinite(new_m), new_m, 0.0)

        alpha = np.exp(m - new_m_safe)
        p = np.exp(scores - new_m_safe[:, None])
        l = alpha * l + p.sum(axis=-1)
        u = alpha[:, None] * u + p @ V[start:stop]
        m = new_m

    return u / l[:, None]


def compare(n, d, tile_size, causal, seed=0):
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((n, d))
    K = rng.standard_normal((n, d))
    V = rng.standard_normal((n, d))

    ref = reference_attention(Q, K, V, causal)
    got = streaming_attention(Q, K, V, tile_size, causal)

    abs_err = np.abs(got - ref).max()
    rel_err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    return abs_err, rel_err


def main():
    cases = [
        (1, 1, 1),
        (8, 4, 3),
        (16, 8, 4),
        (32, 16, 7),
        (64, 32, 8),
        (100, 24, 13),
        (257, 64, 32),
        (8, 4, 16),
    ]
    print(f"{'n':>4} {'d':>3} {'tile':>4} {'causal':>6} {'max_abs':>12} {'rel_l2':>12}")
    worst_abs = worst_rel = 0.0
    for n, d, tile in cases:
        for causal in (False, True):
            abs_err, rel_err = compare(n, d, tile, causal)
            assert np.isfinite(abs_err) and np.isfinite(rel_err), (n, d, tile, causal)
            worst_abs = max(worst_abs, abs_err)
            worst_rel = max(worst_rel, rel_err)
            print(f"{n:>4} {d:>3} {tile:>4} {str(causal):>6} {abs_err:>12.3e} {rel_err:>12.3e}")
    print(f"\nworst max_abs={worst_abs:.3e} worst rel_l2={worst_rel:.3e}")
    assert worst_abs < 1e-10, worst_abs
    assert worst_rel < 1e-10, worst_rel

    Q = np.array([[1.0], [1.0]])
    K = np.array([[1.0], [1.0]])
    V = np.array([[0.0], [10.0]])
    np.testing.assert_allclose(reference_attention(Q, K, V, causal=True), [[0.0], [5.0]])
    np.testing.assert_allclose(reference_attention(Q, K, V, causal=False), [[5.0], [5.0]])
    for tile in (1, 2):
        np.testing.assert_allclose(streaming_attention(Q, K, V, tile, causal=True), [[0.0], [5.0]])
        np.testing.assert_allclose(streaming_attention(Q, K, V, tile, causal=False), [[5.0], [5.0]])


if __name__ == "__main__":
    main()
