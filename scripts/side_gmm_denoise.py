"""Side check (not part of the phases): GMM-based latent denoising vs kNN, as a function of n.

    python scripts/side_gmm_denoise.py [--graphs 6] [--resamples 3]

For each graph A: X_hat = ASE_d(A), then a denoised X_tilde, then A' ~ Bernoulli(X_tilde X_tilde^T).
Reported (mean over graphs):
  deg_var_ratio   = mean_r Var_i deg(A'_r) / Var_i deg(A)      (double noise: ~2 without denoising)
  deg_mean_ratio  = mean degree of A' / mean degree of A        (bias)
  rmse            = ||X_tilde Q - X||_F / ||X||_F after Procrustes, X = exact latents of the generator
Methods:
  none      X_tilde = X_hat
  knn40     mean of the 40 nearest rows (the Phase 1 denoiser)
  gmm_hard  x_tilde_i = sum_k gamma_ik mu_k            (posterior mean of the component means)
  gmm_soft  x_tilde_i = sum_k gamma_ik [mu_k + T_k C_k^{-1} (x_hat_i - mu_k)]   (empirical Bayes)
            C_k = fitted GMM covariance = T_k (true within-component spread) + S_k (ASE noise);
            S_k = Sigma(mu_k)/n from the ASE CLT (Athreya et al. 2016), plug-in:
              Delta = X_hat^T X_hat / n,  M_k = sum_l pi_l p_kl (1 - p_kl) mu_l mu_l^T,  p_kl = mu_k^T mu_l
              S_k = Delta^{-1} M_k Delta^{-1} / n;   T_k = PSD part of (C_k - S_k).
  GMM: sklearn GaussianMixture, full covariances, number of components by BIC in 1..6, n_init 3.
Datasets: sbm2, sbm3eq, sbm_mixed (specs from make_configs.py, n overridden), and dcsbm2 = sbm2 with
degree correction x_i = theta_i nu_{z_i}, theta ~ U(0.5, 1) (real within-block heterogeneity).
Writes results/side_checks/gmm_denoise.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.mixture import GaussianMixture

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from asefm.data import ase, knn_denoise, make_graph, sample_from_P  # noqa: E402
from make_configs import DATASETS  # noqa: E402


def gen_graph(name, n, rng):
    """Returns (A, P, d, true number of blocks)."""
    if name == "dcsbm2":
        spec = DATASETS["sbm2"]["dataset"]
        p_in, p_out = rng.uniform(*spec["p_in"]), rng.uniform(*spec["p_out"])
        p_out = min(p_out, 0.95 * p_in)
        lab = np.repeat([0, 1], [n // 2, n - n // 2])
        theta = rng.uniform(0.5, 1.0, n)
        B = np.array([[p_in, p_out], [p_out, p_in]])
        P = np.outer(theta, theta) * B[lab][:, lab]
        return sample_from_P(P, rng), P, 2, 2
    ds = DATASETS[name]
    spec = dict(ds["dataset"], n=n)
    g = make_graph(spec, rng)
    k = g["meta"]["k"]
    B = np.full((k, k), g["meta"]["p_out"]); np.fill_diagonal(B, g["meta"]["p_in"])
    P = B[g["labels"]][:, g["labels"]]
    return g["A"], P, ds["d"], k


def psd_part(M):
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.clip(w, 0, None)) @ V.T


def gmm_denoise(X, seed=0):
    n, d = X.shape
    best, best_bic = None, np.inf
    for K in range(1, 7):
        if K * (d + d * (d + 1) // 2 + 1) >= n:
            break
        gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-6).fit(X)
        b = gm.bic(X)
        if b < best_bic:
            best, best_bic = gm, b
    gm = best
    gamma = gm.predict_proba(X)                            # (n, K)
    mu, C, pi = gm.means_, gm.covariances_, gm.weights_
    hard = gamma @ mu
    Delta_inv = np.linalg.inv(X.T @ X / n)
    soft = np.zeros_like(X)
    noise_share = []
    for k in range(len(pi)):
        p = np.clip(mu @ mu[k], 0, 1)                      # p_kl
        M = np.einsum("l,li,lj->ij", pi * p * (1 - p), mu, mu)
        S = Delta_inv @ M @ Delta_inv / n                  # CLT noise covariance of a row in component k
        T = psd_part(C[k] - S)                             # true within-component spread
        noise_share.append(np.trace(S) / np.trace(C[k]))
        shrink = T @ np.linalg.inv(C[k])
        soft += gamma[:, [k]] * (mu[k] + (X - mu[k]) @ shrink.T)
    return hard, soft, len(pi), float(np.average(noise_share, weights=pi))


def rmse(Y, Xt):
    U, _, Vt = np.linalg.svd(Y.T @ Xt)
    return float(np.linalg.norm(Y @ (U @ Vt) - Xt) / np.linalg.norm(Xt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=int, default=6)
    ap.add_argument("--resamples", type=int, default=3)
    args = ap.parse_args()
    methods = ["none", "knn40", "gmm_hard", "gmm_soft"]
    out = {}
    t0 = time.time()
    for name in ["sbm2", "sbm3eq", "sbm_mixed", "dcsbm2"]:
        for n in [128, 512, 2048]:
            rng = np.random.default_rng(1000 + n)
            acc = {m: {"deg_var_ratio": [], "deg_mean_ratio": [], "rmse": []} for m in methods}
            kinfo = {"k_true": [], "k_bic": [], "noise_share": []}
            for _ in range(args.graphs):
                A, P, d, k = gen_graph(name, n, rng)
                X, _ = ase(A, d)
                X = X.astype(np.float64)
                Xt, _ = ase(P.astype(np.float64), d)
                hard, soft, kb, share = gmm_denoise(X)
                kinfo["k_true"].append(k); kinfo["k_bic"].append(kb); kinfo["noise_share"].append(share)
                vt, mt = A.sum(1).var(), A.sum(1).mean()
                for m, Y in [("none", X), ("knn40", knn_denoise(X, 40)), ("gmm_hard", hard), ("gmm_soft", soft)]:
                    Pm = Y @ Y.T
                    degs = [sample_from_P(Pm, rng).sum(1) for _ in range(args.resamples)]
                    acc[m]["deg_var_ratio"].append(np.mean([g.var() for g in degs]) / vt)
                    acc[m]["deg_mean_ratio"].append(np.mean([g.mean() for g in degs]) / mt)
                    acc[m]["rmse"].append(rmse(Y, Xt.astype(np.float64)))
            out[f"{name}_n{n}"] = {
                "methods": {m: {k: [float(np.mean(v)), float(np.std(v))] for k, v in a.items()} for m, a in acc.items()},
                "k_true": kinfo["k_true"], "k_bic": kinfo["k_bic"],
                "noise_share_mean": float(np.mean(kinfo["noise_share"]))}
            r = out[f"{name}_n{n}"]["methods"]
            print(f"{name:9s} n={n:4d}  k_true={kinfo['k_true']} k_bic={kinfo['k_bic']} "
                  f"noise share {np.mean(kinfo['noise_share']):.2f}  "
                  + "  ".join(f"{m}: {r[m]['deg_var_ratio'][0]:.2f}" for m in methods)
                  + f"   [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(os.path.join(ROOT, "results", "side_checks"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "side_checks", "gmm_denoise.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["| dataset | n | k (true → BIC) | noise share of GMM cov. | "
             + " | ".join(f"{m}: deg_var_ratio / mean_ratio / rmse" for m in methods) + " |",
             "|" + "---|" * (4 + len(methods))]
    for key, v in out.items():
        name, n = key.rsplit("_n", 1)
        ks = f"{sorted(set(v['k_true']))} → {v['k_bic']}"
        cells = [f"{v['methods'][m]['deg_var_ratio'][0]:.2f} ± {v['methods'][m]['deg_var_ratio'][1]:.2f} / "
                 f"{v['methods'][m]['deg_mean_ratio'][0]:.3f} / {v['methods'][m]['rmse'][0]:.3f}" for m in methods]
        lines.append(f"| {name} | {n} | {ks} | {v['noise_share_mean']:.2f} | " + " | ".join(cells) + " |")
    with open(os.path.join(ROOT, "results", "side_checks", "gmm_denoise.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
