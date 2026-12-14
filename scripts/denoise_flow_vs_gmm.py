"""Does the flow prior beat a per-graph density estimate? Both combined with the CLT noise model and Tweedie.

    python scripts/denoise_flow_vs_gmm.py --dataset dcsbm2 [--device cuda:0] [--jobs 12]

Per-graph empirical Bayes ("GMM"): fit a Gaussian mixture (full covariances, K by BIC in 1..6) to the n rows of ONE
embedding; component k has fitted covariance C_k = T_k + S_k, with S_k the CLT noise covariance at the component mean
and T_k = PSD part of C_k - S_k the clean within-component spread (scripts/side_gmm_denoise.py). Then, for row i with
responsibilities gamma_ik:
  hard     sum_k gamma_ik mu_k
  soft     sum_k gamma_ik [mu_k + T_k C_k^{-1} (xh_i - mu_k)]                      (posterior mean)
  sample   draw k ~ gamma_i, then N(mu_k + T_k C_k^{-1}(xh_i - mu_k), T_k - T_k C_k^{-1} T_k)   (posterior sample)
  +divS    heteroscedastic Tweedie term div S(xh_i) added (scripts/posterior.clt_cov_divergence), as for the flow.
           NOTE: the GMM decoder uses one S per component (at the component mean), so its Tweedie step is already
           consistent and +divS over-corrects (first sbm2 run: +2.9% density); the fair GMM rows are without it.
Flow: Experiment A's decoders (posterior mean / sample, eps of Experiment A) with the same div S term.
Use 1: the 64 test graphs of Experiment A. Use 2: the same 512 flow-generated embeddings as Experiment A, decoded by
each method (the GMM is fitted to each generated embedding). Writes results/denoising/flow_vs_gmm_<ds>.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.mixture import GaussianMixture

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asefm.data import ase, make_dataset  # noqa: E402
from denoise_expA import FAST, OUT, TEST_SEED, flow_samples, graphs, setup, use1_metrics, use2_eval, write  # noqa: E402
from posterior import clt_cov_divergence, draw, posterior  # noqa: E402
from asefm.metrics import degree_variance_decomposition  # noqa: E402


def psd_part(M):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V * np.clip(w, 0, None)) @ V.T


def _component_noise(mu, pi, Dinv, n, S_scale):
    out = []
    for k in range(len(pi)):
        p = np.clip(mu @ mu[k], 0, 1)
        out.append(S_scale * Dinv @ np.einsum("l,li,lj->ij", pi * p * (1 - p), mu, mu) @ Dinv / n)
    return out


def mixture_delta(X, mu, pi, n, S_scale, iters=1):
    """Noise-corrected second moment for the GMM decoders (added 2026-12-02): Delta = X^T X / n - sum_k pi_k S_k,
    a fixed point, iterated from the noisy-row estimate X^T X / n. (The first version started from
    sum_k pi_k mu_k mu_k^T, singular when the mixture has fewer components than dimensions; changed 2026-12-02.)"""
    D0 = X.T @ X / n; D = D0
    for _ in range(iters):
        Sk = _component_noise(mu, pi, np.linalg.inv(D), n, S_scale)
        D = D0 - np.einsum("k,kij->ij", pi, np.array(Sk))
        w, V = np.linalg.eigh((D + D.T) / 2); D = (V * np.maximum(w, 1e-3 * w.max())) @ V.T
    return D


def gmm_posterior(X, seed=0, S_scale=1.0, delta="rows"):
    """Returns hard, soft (posterior mean), sample (one posterior draw) for one embedding X (n, d).
    delta: "rows" (X^T X / n, as in all results up to 2026-12-02) or "consistent" (mixture_delta)."""
    X = np.asarray(X, np.float64)
    n, d = X.shape
    best, best_bic = None, np.inf
    for K in range(1, 7):
        if K * (d + d * (d + 1) // 2 + 1) >= n:
            break
        gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-6).fit(X)
        b = gm.bic(X)
        if b < best_bic:
            best, best_bic = gm, b
    gamma = best.predict_proba(X); mu, C, pi = best.means_, best.covariances_, best.weights_
    Dinv = np.linalg.inv(X.T @ X / n if delta == "rows" else mixture_delta(X, mu, pi, n, S_scale))
    hard = gamma @ mu
    soft = np.zeros_like(X)
    means, covs = [], []
    for k in range(len(pi)):
        p = np.clip(mu @ mu[k], 0, 1)
        M = np.einsum("l,li,lj->ij", pi * p * (1 - p), mu, mu)
        S = S_scale * Dinv @ M @ Dinv / n                       # S_scale: calibrated noise level (default: CLT)
        T = psd_part(C[k] - S)
        G = T @ np.linalg.inv(C[k])
        mk = mu[k] + (X - mu[k]) @ G.T
        soft += gamma[:, [k]] * mk
        means.append(mk); covs.append(psd_part(T - G @ T))
    rng = np.random.default_rng(seed)
    comp = np.array([rng.choice(len(pi), p=g / g.sum()) for g in gamma])
    sample = np.empty_like(X)
    for k in range(len(pi)):
        m = comp == k
        if m.any():
            L = np.linalg.cholesky(covs[k] + 1e-12 * np.eye(d))
            sample[m] = means[k][m] + rng.normal(size=(m.sum(), d)) @ L.T
    return hard, soft, sample


def gmm_noise(X, seed=0, S_scale=1.0, delta="rows"):
    """Per-node noise covariance from the per-graph GMM (added 2026-12-02 for the hybrid decoder): the CLT covariance
    of each component evaluated at its fitted mean, S_k (as in gmm_posterior), averaged with the node's
    responsibilities: S_i = sum_k gamma_ik S_k. Returns (n, d, d)."""
    X = np.asarray(X, np.float64)
    n, d = X.shape
    best, best_bic = None, np.inf
    for K in range(1, 7):
        if K * (d + d * (d + 1) // 2 + 1) >= n:
            break
        gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-6).fit(X)
        b = gm.bic(X)
        if b < best_bic:
            best, best_bic = gm, b
    gamma = best.predict_proba(X); mu, pi = best.means_, best.weights_
    Dinv = np.linalg.inv(X.T @ X / n if delta == "rows" else mixture_delta(X, mu, pi, n, S_scale))
    Sk = []
    for k in range(len(pi)):
        p = np.clip(mu @ mu[k], 0, 1)
        Sk.append(S_scale * Dinv @ np.einsum("l,li,lj->ij", pi * p * (1 - p), mu, mu) @ Dinv / n)
    return np.einsum("ik,kab->iab", gamma, np.array(Sk))


def gmm_noise_div(X, seed=0, S_scale=1.0, delta="rows"):
    """As gmm_noise, plus the divergence of S(y) = sum_k gamma_k(y) S_k at each row (added 2026-12-02):
    (div S)(y) = sum_k S_k grad gamma_k(y), grad gamma_k = gamma_k (g_k - sum_l gamma_l g_l), g_k = -C_k^-1 (y - mu_k).
    Nonzero only near component boundaries. With it, y + S grad log p + div S = sum_k gamma_k S_k grad log p_k (first
    order), each component's own Tweedie correction. Returns (S (n, d, d), divS (n, d))."""
    X = np.asarray(X, np.float64)
    n, d = X.shape
    best, best_bic = None, np.inf
    for K in range(1, 7):
        if K * (d + d * (d + 1) // 2 + 1) >= n:
            break
        gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-6).fit(X)
        b = gm.bic(X)
        if b < best_bic:
            best, best_bic = gm, b
    return noise_div_from_fit(X, best, S_scale, delta)


def noise_div_from_fit(X, best, S_scale=1.0, delta="rows", Q=None):
    """S(y) and div S(y) at the query points Q (default: the rows X) for a fitted GaussianMixture `best`."""
    n = len(X); Q = X if Q is None else Q
    mu, C, pi = best.means_, best.covariances_, best.weights_
    gamma = best.predict_proba(Q)
    Dinv = np.linalg.inv(X.T @ X / n if delta == "rows" else mixture_delta(X, mu, pi, n, S_scale))
    Sk = np.array(_component_noise(mu, pi, Dinv, n, S_scale))
    X = Q
    g = np.stack([-(X - mu[k]) @ np.linalg.inv(C[k]).T for k in range(len(pi))], 1)       # (n, K, d)
    grad_gamma = gamma[:, :, None] * (g - np.einsum("nk,nkd->nd", gamma, g)[:, None, :])   # (n, K, d)
    return np.einsum("nk,kab->nab", gamma, Sk), np.einsum("kab,nkb->na", Sk, grad_gamma)


def gmm_noise_div_all(Xs, jobs, S_scale=1.0, delta="rows"):
    out = Parallel(n_jobs=jobs)(delayed(gmm_noise_div)(x, i, S_scale, delta) for i, x in enumerate(Xs))
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def gmm_noise_all(Xs, jobs, S_scale=1.0, delta="rows"):
    return np.stack(Parallel(n_jobs=jobs)(delayed(gmm_noise)(x, i, S_scale, delta) for i, x in enumerate(Xs)))


def gmm_all(Xs, jobs, S_scale=1.0, delta="rows"):
    out = Parallel(n_jobs=jobs)(delayed(gmm_posterior)(x, i, S_scale, delta) for i, x in enumerate(Xs))
    return [np.stack([o[j] for o in out]) for j in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    ds, dev = a.dataset, torch.device(a.device)
    model, cfg, sigma, run = setup(ds, dev)
    d, seed = cfg["d"], cfg["seed"]
    ch = json.load(open(os.path.join(OUT, f"expA_eps_{ds}.json")))
    e1, e2 = ch["eps_use1"], ch["eps_use2"]
    divS = lambda Xs: np.stack([clt_cov_divergence(x) for x in Xs])
    res = {"run": run, "eps_use1": e1, "eps_use2": e2, "use1": {}, "use2": {}}

    # ---- Use 1
    gs = graphs(cfg["dataset"], 64, TEST_SEED)
    Y = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    st = np.mean([degree_variance_decomposition([g["P"]], [g["P"]])["degvar_signal_test"] for g in gs])
    hard, soft, smp = gmm_all(list(Y), a.jobs)
    dv = divS(Y)
    p = posterior(model, Y, e1, sigma, dev)
    fsmp = draw(p, np.random.default_rng(2))[0]
    meths = {"ase": Y, "gmm_hard": hard, "gmm_soft": soft, "gmm_sample": smp, "gmm_soft+divS": soft + dv,
             "gmm_sample+divS": smp + dv,
             "flow_mean": p["mean"], "flow_mean+divS": p["mean"] + dv, "flow_sample+divS": fsmp + dv}
    lines = [f"# Flow prior vs per-graph GMM prior (both with CLT noise + Tweedie): {ds}", "",
             f"## Use 1: 64 test graphs (Experiment A's), flow eps {e1}", "",
             "| method | P error | ARI | mean-degree bias | signal ratio (pooled) | signal (abs) | within-block CV ratio |",
             "|---|---|---|---|---|---|---|"]
    for k, X in meths.items():
        m = use1_metrics(list(X), gs, d, np.random.default_rng(0))
        m["signal_ratio_pooled"] = float(m["signal_abs"][0] / st) if st > 1e-6 else float("nan")
        res["use1"][k] = m
        lines.append(f"| {k} | {m['p_err'][0]:.4f} ± {m['p_err'][1]:.4f} | {m['ari'][0]:.3f} | {m['deg_mean_bias'][0]:+.4f} | "
                     f"{m['signal_ratio_pooled']:.3f} | {m['signal_abs'][0]:.2f} | {m['cv_ratio'][0]:.3f} |")
    print("\n".join(lines), flush=True)

    # ---- Use 2
    train = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=seed, gauge=cfg.get("gauge", "raw"))
    test = make_dataset(cfg["dataset"], d, 512, seed=seed + 10_000, gauge="raw", keep_P=True)
    n = train[0]["A"].shape[0]; k = cfg["dataset"]["k"]
    train_g, test_P = [it["A"] for it in train], [it["P"] for it in test]
    X1 = flow_samples(model, n, d, 512, sigma, dev, seed=seed + 1)
    hard, soft, smp = gmm_all(list(X1), a.jobs)
    dv = divS(X1)
    p = posterior(model, X1, e2, sigma, dev, **FAST)
    dec = {"raw": X1, "gmm_hard": hard, "gmm_soft": soft, "gmm_sample": smp, "gmm_soft+divS": soft + dv,
           "gmm_sample+divS": smp + dv,
           "flow_mean+divS": p["mean"] + dv, "flow_sample+divS": draw(p, np.random.default_rng(3))[0] + dv}
    lines += ["", f"## Use 2: the 512 flow-generated embeddings of Experiment A, decoded by each method (flow eps {e2})", "",
              "| decoder | deg_var_ratio | signal_ratio | bern ratio | deg mean gen/test | CV ratio | MMD ratio avg [deg/clu/spec] | unbiased MMD excess |",
              "|---|---|---|---|---|---|---|---|"]
    for name, Xs in dec.items():
        m = use2_eval(Xs, test, train_g, test_P, k, np.random.default_rng(5)); res["use2"][name] = m
        lines.append(f"| {name} | {m['deg_var_ratio']:.3f} | {m['signal_ratio']:.3f} | {m['degvar_bern_ratio']:.3f} | "
                     f"{m['deg_mean_gen']:.1f}/{m['deg_mean_test']:.1f} | {m['cv_ratio']:.3f} | {m['mmd_ratio_avg']:.2f} "
                     f"[{m['mmd_degree_ratio']:.1f}/{m['mmd_clustering_ratio']:.1f}/{m['mmd_spectrum_ratio']:.1f}] | {m['mmd_u_excess_avg']:.4f} |")
        print(lines[-1], flush=True)
    write(f"flow_vs_gmm_{ds}", res, lines)


if __name__ == "__main__":
    main()
