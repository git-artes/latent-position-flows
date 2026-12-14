"""Evaluation metrics.

MMD (Gaussian-TV kernel on histograms, as in GRAN/DiGress-style evaluations):
  degree, clustering, spectrum (normalized Laplacian eigenvalues).
Ratios: MMD(gen, test) / MMD(train, test), the convention of recent papers.
SBM block statistics: within/between densities after spectral clustering.
Novelty: Bures-Wasserstein (Procrustes + Hungarian) distance to the nearest
training graph, compared with the same quantity for held-out test graphs.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2

from .data import ase


# ----------------------------------------------------------------------------
# Graph statistics
# ----------------------------------------------------------------------------

def degree_hist(A: np.ndarray, max_deg: int) -> np.ndarray:
    deg = A.sum(1).astype(int)
    h = np.bincount(np.minimum(deg, max_deg), minlength=max_deg + 1).astype(float)
    return h / h.sum()


def clustering_hist(A: np.ndarray, bins: int = 100) -> np.ndarray:
    Af = A.astype(np.float64)
    tri = np.einsum("ij,jk,ki->i", Af, Af, Af)
    deg = Af.sum(1)
    denom = deg * (deg - 1)
    c = np.where(denom > 0, tri / np.maximum(denom, 1), 0.0)
    h, _ = np.histogram(c, bins=bins, range=(0.0, 1.0))
    h = h.astype(float)
    return h / max(h.sum(), 1)


def spectrum_hist(A: np.ndarray, bins: int = 200) -> np.ndarray:
    Af = A.astype(np.float64)
    deg = Af.sum(1)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L = np.eye(A.shape[0]) - dinv[:, None] * Af * dinv[None, :]
    w = np.linalg.eigvalsh(L)
    h, _ = np.histogram(w, bins=bins, range=(-1e-5, 2.0 + 1e-5))
    h = h.astype(float)
    return h / h.sum()


def _gaussian_tv_mmd2(H1: np.ndarray, H2: np.ndarray, sigma: float = 1.0) -> float:
    def K(X, Y):
        tv = 0.5 * np.abs(X[:, None, :] - Y[None, :, :]).sum(-1)
        return np.exp(-(tv ** 2) / (2 * sigma ** 2))
    return float(K(H1, H1).mean() + K(H2, H2).mean() - 2 * K(H1, H2).mean())


def _gaussian_tv_mmd2_unbiased(H1: np.ndarray, H2: np.ndarray, sigma: float = 1.0) -> float:
    """Unbiased (U-statistic) MMD^2 (Gretton et al. 2012): drops the i = j terms of the within-sample means, so it
    has no O(1/N) bias and its expectation is 0 when both samples come from the same distribution (added 2026-11-30
    for the equivariance track; the biased version above is kept unchanged)."""
    def K(X, Y):
        tv = 0.5 * np.abs(X[:, None, :] - Y[None, :, :]).sum(-1)
        return np.exp(-(tv ** 2) / (2 * sigma ** 2))
    m, n = len(H1), len(H2)
    Kxx, Kyy = K(H1, H1), K(H2, H2)
    return float((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
                 - 2 * K(H1, H2).mean())


def mmd_suite(graphs_a: list[np.ndarray], graphs_b: list[np.ndarray], unbiased: bool = False) -> dict:
    max_deg = max(int(A.sum(1).max()) for A in graphs_a + graphs_b)
    out = {}
    for name, f in [("degree", lambda A: degree_hist(A, max_deg)),
                    ("clustering", clustering_hist),
                    ("spectrum", spectrum_hist)]:
        Ha = np.stack([f(A) for A in graphs_a])
        Hb = np.stack([f(A) for A in graphs_b])
        out[name] = _gaussian_tv_mmd2(Ha, Hb)
        if unbiased:
            out[name + "_u"] = _gaussian_tv_mmd2_unbiased(Ha, Hb)
    return out


def degree_moments(gen: list, test: list) -> dict:
    """Mean degree and within-graph degree variance, generated vs test.
    deg_var_ratio > 1 signals the double-noise effect (ASE noise + Bernoulli noise)."""
    def mom(gs):
        return (np.mean([A.sum(1).mean() for A in gs]), np.mean([A.sum(1).var() for A in gs]))
    mg, vg = mom(gen)
    mt, vt = mom(test)
    return {"deg_mean_gen": float(mg), "deg_mean_test": float(mt),
            "deg_var_gen": float(vg), "deg_var_test": float(vt),
            "deg_var_ratio": float(vg / max(vt, 1e-12))}


def degree_variance_decomposition(gen_P: list, test_P: list) -> dict:
    """Within-graph degree variance = Var_i(expected degree) ("signal") + mean_i sum_j P_ij (1 - P_ij) ("bernoulli"),
    computed from edge-probability matrices (diagonal excluded): generated P = clip(X X^T) of the generated latents,
    test P = the generator's true P. Ratios gen/test separate a wrong spread of expected degrees (e.g. double noise
    in the latents) from a wrong Bernoulli part (added 2026-11-30)."""
    def parts(Ps):
        sig, ber = [], []
        for P in Ps:
            P = np.clip(np.asarray(P, dtype=np.float64), 0, 1).copy(); np.fill_diagonal(P, 0.0)
            sig.append(P.sum(1).var()); ber.append((P * (1 - P)).sum(1).mean())
        return float(np.mean(sig)), float(np.mean(ber))
    sg, bg = parts(gen_P); st, bt = parts(test_P)
    # equal-block SBMs have st = 0 (all expected degrees equal), so a gen/test ratio of the signal part is undefined:
    # report the excess signal relative to the total true degree variance instead
    # signal_ratio (DENOISING_PLAN.md) is the headline on dcsbm2/mmsb3; on equal-block SBMs the true signal is 0, so
    # it is NaN there and the absolute signal (degvar_signal_gen) is the number to read
    return {"degvar_signal_gen": sg, "degvar_signal_test": st, "degvar_bern_gen": bg, "degvar_bern_test": bt,
            "signal_ratio": sg / st if st > 1e-6 * max(bt, 1e-12) else float("nan"),
            "degvar_signal_excess": (sg - st) / max(st + bt, 1e-12), "degvar_bern_ratio": bg / max(bt, 1e-12)}


def estimate_blocks(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Spectral clustering on latents: k-means on the rows of X (Gaussian-mixture-free, as in the ARI metric)."""
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(np.asarray(X, np.float64))


def within_block_cv(P: np.ndarray, labels: np.ndarray) -> float:
    """Coefficient of variation (std/mean) of expected degree within blocks, block-size-weighted mean
    (DENOISING_PLAN.md metric 2; 0 for a pure SBM, > 0 with degree correction)."""
    P = np.clip(np.asarray(P, np.float64), 0, 1).copy(); np.fill_diagonal(P, 0.0)
    deg = P.sum(1); out, w = 0.0, 0
    for b in np.unique(labels):
        m = labels == b
        if m.sum() > 1 and deg[m].mean() > 0:
            out += m.sum() * deg[m].std() / deg[m].mean(); w += m.sum()
    return float(out / max(w, 1))


def mmd_ratios(gen: list, test: list, train: list, unbiased: bool = False) -> dict:
    """MMD^2(gen, test) and its ratio to MMD^2(train subset, test). With unbiased=True also the U-statistic MMD^2
    (keys mmd_<stat>_u, mmd_<stat>_u_ref) and mmd_u_avg: the mean unbiased MMD^2 of gen vs test minus that of the
    train-vs-test reference (an additive excess, ~0 for a perfect generator; ratios of U-statistics are unstable
    because the reference can be <= 0)."""
    g = mmd_suite(gen, test, unbiased=unbiased)
    ref = mmd_suite(train[: len(test)], test, unbiased=unbiased)
    out = degree_moments(gen, test)
    if unbiased:
        for k in [k for k in g if k.endswith("_u")]:
            out[f"mmd_{k}"] = g[k]; out[f"mmd_{k}_ref"] = ref[k]
        us = [k for k in g if k.endswith("_u")]
        out["mmd_u_excess_avg"] = float(np.mean([g[k] - ref[k] for k in us]))
        g = {k: v for k, v in g.items() if not k.endswith("_u")}
    for k in g:
        out[f"mmd_{k}"] = g[k]
        out[f"mmd_{k}_ref"] = ref[k]
        out[f"mmd_{k}_ratio"] = g[k] / max(ref[k], 1e-12)
    out["mmd_ratio_avg"] = float(np.mean([out[f"mmd_{k}_ratio"] for k in g]))
    return out


# ----------------------------------------------------------------------------
# SBM block statistics
# ----------------------------------------------------------------------------

def block_stats(A: np.ndarray, k: int, seed: int = 0) -> tuple[float, float]:
    """Spectral clustering (k-means on ASE rows), then mean within / between density."""
    X, _ = ase(A, k)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-9)
    _, lab = kmeans2(Xn.astype(np.float64), k, seed=seed, minit="++")
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(A.shape[0], dtype=bool)
    within = A[same & off].mean() if (same & off).any() else 0.0
    between = A[~same].mean() if (~same).any() else 0.0
    return float(within), float(between)


def block_stats_summary(gen: list, test: list, k: int) -> dict:
    sg = np.array([block_stats(A, k) for A in gen])
    st = np.array([block_stats(A, k) for A in test])
    return {
        "p_in_gen_mean": float(sg[:, 0].mean()), "p_in_test_mean": float(st[:, 0].mean()),
        "p_out_gen_mean": float(sg[:, 1].mean()), "p_out_test_mean": float(st[:, 1].mean()),
        "p_in_gen_std": float(sg[:, 0].std()), "p_in_test_std": float(st[:, 0].std()),
        "p_out_gen_std": float(sg[:, 1].std()), "p_out_test_std": float(st[:, 1].std()),
        # 1-D Wasserstein distances between the empirical distributions
        "w1_p_in": _w1(sg[:, 0], st[:, 0]), "w1_p_out": _w1(sg[:, 1], st[:, 1]),
    }


def _w1(a, b):
    qs = np.linspace(0, 1, 101)
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


# ----------------------------------------------------------------------------
# Novelty / memorization
# ----------------------------------------------------------------------------

def bw_distance(X0: np.ndarray, X1: np.ndarray, alternations: int = 3) -> float:
    """min over row permutations and Q in O(d) of ||X0 - Pi X1 Q||_F (approximate:
    alternating Hungarian / Procrustes from a Procrustes start)."""
    from scipy.optimize import linear_sum_assignment
    def proc(Y):
        U, _, Vt = np.linalg.svd(Y.T @ X0)
        return Y @ (U @ Vt)
    Y = proc(X1)
    best = np.linalg.norm(X0 - Y)
    for _ in range(alternations):
        C = ((X0[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
        _, c = linear_sum_assignment(C)
        Y = proc(Y[c])
        best = min(best, np.linalg.norm(X0 - Y))
    return float(best)


def _spec_key(X):
    """Gauge-invariant summary: sorted eigenvalues of X^T X (= |lambda| for an ASE)."""
    return np.sort(np.linalg.eigvalsh(X.T @ X))


def nearest_train_distances(query: list[np.ndarray], train: list[np.ndarray],
                            max_query: int = 32, max_train: int | None = None,
                            prefilter: int = 16) -> np.ndarray:
    """For each query latent, BW distance to the nearest same-size training latent.

    Uses ALL training latents (max_train=None), pre-filtered to the `prefilter`
    closest by the invariant spectrum of X^T X, then exact-ish BW alignment.
    """
    Xt = [Y.astype(np.float64) for Y in (train if max_train is None else train[:max_train])]
    keys = [_spec_key(Y) for Y in Xt]
    out = []
    for X in query[:max_query]:
        X = X.astype(np.float64)
        kx = _spec_key(X)
        same = [i for i, Y in enumerate(Xt) if Y.shape[0] == X.shape[0]]
        if not same:
            out.append(np.nan)
            continue
        same.sort(key=lambda i: np.abs(keys[i] - kx).sum())
        out.append(min(bw_distance(X, Xt[i]) for i in same[:prefilter]))
    return np.array(out)


def novelty_summary(gen_X: list, test_X: list, train_X: list, **kw) -> dict:
    """Latent-level novelty. gen_X: generated latents X(1) (before Bernoulli);
    test_X: embeddings of fresh graphs, processed exactly like the training ones;
    train_X: training latents. A memorizer (e.g. the empirical baseline) gives
    ratio ~0; a model as novel as fresh data gives ~1.

    (Comparing ASEs of *sampled* graphs instead is dominated by ASE + Bernoulli
    noise and does not detect memorization.)"""
    dg = nearest_train_distances(gen_X, train_X, **kw)
    dt = nearest_train_distances(test_X, train_X, **kw)
    return {
        "nn_train_dist_gen": float(np.nanmean(dg)),
        "nn_train_dist_test": float(np.nanmean(dt)),
        "novelty_ratio": float(np.nanmean(dg) / max(np.nanmean(dt), 1e-12)),
    }
