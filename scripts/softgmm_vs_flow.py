"""Soft-GMM where the flow's denoiser fails (2026-12-11). Score-free denoisers, CLT noise (c = 1):
  soft-GMM        one mixture per GRAPH over its nodes (asefm.data.gmm_soft_denoise: full covariances, K <= 6 by BIC, as
                  many as the parameter count allows), noise per component
  node mixture    one mixture per NODE over the training graphs (aligned ASEs, K in {1, 2, 3} by BIC; K = 1 is the per-node
                  empirical Bayes), noise S_i(y) of the graph being denoised, clean spread T_k = [C_k - mean noise]_+
Part 1 (truth known): relative P error of the posterior mean on held-out graphs, semi-synthetic ABIDE and known population,
and density / modularity / clustering of graphs sampled from it. Part 2 (generation): the flow's samples at t = 1, which
are noisy ASEs WITHOUT blur, decoded by a posterior SAMPLE of each; 5-statistic fidelity against the held-out graphs,
3 seeds. Writes results/real/softgmm_vs_flow.md."""
import json, os, sys, warnings
import numpy as np, torch
from joblib import Parallel, delayed
from scipy.stats import wasserstein_distance
from sklearn.mixture import GaussianMixture
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
from anomaly import load
from asefm.data import alignment_reference, gmm_soft_denoise, make_dataset, procrustes_align, sample_from_P
from denoise_expA import flow_samples
from ppc_eval import stats
from real_gen_eval import REP
from tweedie import clt_cov
R = os.path.join(ROOT, "results", "real"); dev = torch.device("cuda:0"); Pof = lambda x: np.clip(x @ x.T, 0, 1)


def sdv(v):
    """Held-out spread; the mean where it is zero by construction (ABIDE density), as in gen_compare.py."""
    return abs(np.mean(v)) if np.std(v) < 1e-6 * abs(np.mean(v)) else np.std(v)


def psd(M):
    w, V = np.linalg.eigh((M + np.swapaxes(M, -1, -2)) / 2); return (V * np.maximum(w, 0)[..., None, :]) @ np.swapaxes(V, -1, -2)


def graph_gmm(X, rng=None):
    """Posterior mean (rng None; checked against gmm_soft_denoise) or a posterior sample of every row."""
    n, d = X.shape; best = (np.inf, None)
    for K in range(1, 7):
        if K * (d + d * (d + 1) // 2 + 1) >= n: break
        g = GaussianMixture(K, covariance_type="full", n_init=3, random_state=0, reg_covar=1e-6).fit(X); best = min(best, (g.bic(X), g), key=lambda t: t[0])
    g = best[1]; G = g.predict_proba(X); mu, C, pi = g.means_, g.covariances_, g.weights_; Di = np.linalg.inv(X.T @ X / n); M, V = [], []
    for k in range(len(pi)):
        p = np.clip(mu @ mu[k], 0, 1); T = psd(C[k] - Di @ np.einsum("l,li,lj->ij", pi * p * (1 - p), mu, mu) @ Di / n); W = T @ np.linalg.inv(C[k]); M.append(mu[k] + (X - mu[k]) @ W.T); V.append(psd(T - W @ T))
    M = np.stack(M, 1)
    if rng is None: return (G[..., None] * M).sum(1)
    k = (rng.random((n, 1)) > np.cumsum(G, 1)).sum(1).clip(max=len(pi) - 1); L = np.stack([np.linalg.cholesky(v + 1e-10 * np.eye(d)) for v in V]); return M[np.arange(n), k] + np.einsum("nij,nj->ni", L[k], rng.normal(size=(n, d)))


class NodeMix:
    def __init__(s, Y):
        Sb = np.mean([clt_cov(y) for y in Y], 0); d = Y.shape[2]
        def fit(i):
            g = min((GaussianMixture(K, covariance_type="full", n_init=2, random_state=0, reg_covar=1e-6).fit(Y[:, i]) for K in (1, 2, 3)), key=lambda g: g.bic(Y[:, i]))
            return np.log(g.weights_), g.means_, psd(g.covariances_ - Sb[i]) + 1e-9 * np.eye(d)
        s.p = Parallel(8)(delayed(fit)(i) for i in range(Y.shape[1])); s.K = np.mean([len(q[0]) for q in s.p])

    def __call__(s, y, rng=None):
        S = clt_cov(y); out = np.empty_like(y)
        for i, (lw, mu, T) in enumerate(s.p):
            C = T + S[i]; Ci = np.linalg.inv(C); e = y[i] - mu; l = lw - 0.5 * np.einsum("ki,kij,kj->k", e, Ci, e) - 0.5 * np.linalg.slogdet(C)[1]; w = np.exp(l - l.max()); w /= w.sum()
            m = mu + np.einsum("kij,kjl,kl->ki", T, Ci, e)
            if rng is None: out[i] = w @ m
            else: k = rng.choice(len(w), p=w); out[i] = rng.multivariate_normal(m[k], psd(T[k] - T[k] @ Ci[k] @ T[k]), check_valid="ignore")
        return out


def main():
    L = ["# Soft-GMM and per-node mixtures vs the flow's denoiser (c = 1)", "", "## Denoising held-out graphs, truth known", "", "| population | estimate | X error | P error | density | modularity | clustering |", "|---|---|---|---|---|---|---|"]
    for name, npz, cf in (("semi-synthetic ABIDE", "abide_semisyn_d8", "abidesyn_d8_naive_alignrec_tunif_ids_s0"), ("known population", "knownpop_n392", "knownpop_n392_base20k_s0")):
        c = json.load(open(os.path.join(ROOT, "configs", "real", cf + ".json"))); z = np.load(os.path.join(ROOT, "data_real", npz + ".npz")); X = z["Xclean"][z["split"] == "test"].astype(float)
        tr = make_dataset(c["dataset"], 8, 10_000, seed=0, split="train"); ref = alignment_reference(tr, c["align"]); al = lambda I: np.stack([procrustes_align(it["X"], ref) for it in I]).astype(float)
        Y = al(make_dataset(c["dataset"], 8, 10_000, seed=0, split="test")); nm = NodeMix(al(tr)); assert np.allclose(graph_gmm(Y[0]), gmm_soft_denoise(Y[0]), atol=1e-5)
        V = {"truth": X, "ASE": Y, "soft-GMM (per graph)": Parallel(8)(delayed(graph_gmm)(y) for y in Y), f"node mixture (mean K {nm.K:.1f})": [nm(y) for y in Y]}; off = ~np.eye(Y.shape[1], dtype=bool); Xa = [procrustes_align(x, y) for x, y in zip(X, Y)]; V["truth"] = Xa
        for k, v in V.items():
            rng = np.random.default_rng(5); e = np.mean([np.linalg.norm((Pof(a) - Pof(x))[off]) / np.linalg.norm(Pof(x)[off]) for a, x in zip(v, X)]); s = [stats(sample_from_P(Pof(a), rng), None, 8) for a in v]
            L.append(f"| {name} | {k} | {np.mean([((a - x) ** 2).sum(1).mean() for a, x in zip(v, Xa)]):.4f} | {e:.3f} | " + " | ".join(f"{np.mean([q[t] for q in s]):.3f}" for t in ("density", "modularity", "clustering")) + " |"); print(L[-1], flush=True)
    L += ["", "## Generation: the flow's samples at t = 1 (no blur), then a posterior sample", "", "| data, flow | decoder | fidelity | " + " | ".join(REP) + " | clustering | triangles |", "|---|---|---|" + "---|" * (len(REP) + 2)]
    for lab, run in (("semi-synthetic ABIDE", "abidesyn_d8_naive_alignrec_tunif_ids_s"), ("ABIDE, old", "abide_dens0.1_d8_naive_alignrec_tunif_ids_s"), ("ABIDE, validated", "abide_dens0.1_d8_naive_alignrec_valstop_tunif_ids_s"),
                     ("taxi100, validated", "taxi_green_boro_top100_k1_d3_naive_alignrec_valstop_tunif_ids_s"), ("taxi80, old", "taxi_green_boro_skip20_top80_k2_d3_naive_alignrec_tunif_ids_s")):
        acc = {}; nm = None
        for s in range(3):
            model, cfg, _ = load(os.path.join(R, run + str(s), "model.pt"), dev); sg = json.load(open(os.path.join(R, run + str(s), "metrics.json")))["sigma"]; d = cfg["d"]
            if nm is None:
                tr = make_dataset(cfg["dataset"], d, 10_000, seed=0, split="train"); ref = alignment_reference(tr, cfg["align"]); nm = NodeMix(np.stack([procrustes_align(it["X"], ref) for it in tr]).astype(float)); T = [stats(it["A"], None, d) for it in make_dataset(cfg["dataset"], d, 10_000, seed=0, split="test")]
            F = flow_samples(model, tr[0]["A"].shape[0], d, 256, sg, dev, seed=1).astype(float); r = np.random.default_rng(s)
            for k, v in (("raw", F), ("soft-GMM", Parallel(8)(delayed(graph_gmm)(x, np.random.default_rng(1000 * s + i)) for i, x in enumerate(F))), ("node mixture", [nm(x, r) for x in F])):
                q = [stats(sample_from_P(Pof(x), r), None, d) for x in v]; w = {t: wasserstein_distance([a[t] for a in q], [a[t] for a in T]) / sdv([a[t] for a in T]) for t in REP + ["clustering", "triangles"]}; acc.setdefault(k, []).append([np.mean([w[t] for t in REP])] + list(w.values()))
        for k, v in acc.items():
            L.append(f"| {lab} | {k} | " + " | ".join(f"{a:.2f} ± {b:.2f}" for a, b in zip(np.mean(v, 0), np.std(v, 0))) + " |"); print(L[-1], flush=True)
    open(os.path.join(R, "softgmm_vs_flow.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
