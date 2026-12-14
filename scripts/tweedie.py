"""Side experiment: Tweedie denoising of ASE latents with the trained flow's own score.

    python scripts/tweedie.py results/phase3/sbm2_design_a_procrustes_s0/model.pt [--device cuda:0]

Model:  X_hat = X + E, rows of E ~ N(0, S_i), S_i = Sigma(x_i)/n from the ASE CLT (Athreya et al. 2016),
        plug-in computed from X_hat itself:  Delta = X_hat^T X_hat / n,
        M_i = (1/n) sum_j p_ij (1 - p_ij) x_j x_j^T,  p_ij = clip(x_i^T x_j, 0, 1),  S_i = Delta^-1 M_i Delta^-1 / n.
Tweedie: E[X | X_hat] = X_hat + S grad log p_{X_hat}(X_hat). The flow learned p_{X_hat}. With the Gaussian
source and straight paths, at t = 1 - eps the flow's denoiser is
        D(y) = E[X_1 | X_t / t = y] = t y + eps v(t y, t),
which removes Gaussian smoothing of std tau = eps sigma / t (Tweedie at level tau). Combining (Y = X + E + tau Z,
evaluated at y = X_hat, rows independent):
        x_tilde_i = x_hat_i + (D(X_hat) - X_hat)_i (I + S_i / tau^2).
Everything is S_n x O(d)-equivariant (v is equivariant, S_i rotates with X_hat).

(A) real ASEs with known truth: fresh graphs (seed 777) from the model's dataset; rmse to true latents
    (Procrustes), deg_var_ratio and deg_mean_ratio of A' ~ Bern(X_tilde X_tilde^T) vs the original A;
    compared with no correction and the per-graph soft/hard GMM (scripts/side_gmm_denoise.py).
(B) generation: 512 flow samples (Heun, NFE 128), corrected for each eps, decoded with Bernoulli and evaluated
    with the standard metrics against 512 test graphs (same train/test sets as scripts/run.py).
Writes results/side_checks/tweedie_<phase>_<run>.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asefm.data import ase, make_dataset, make_graph, sample_from_P  # noqa: E402
from asefm.flow import sample  # noqa: E402
from asefm.metrics import block_stats_summary, mmd_ratios, novelty_summary  # noqa: E402
from asefm.models import build_model  # noqa: E402

EPS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]


def clt_cov(X: np.ndarray, Delta: np.ndarray | None = None, signature=None) -> np.ndarray:
    """Per-row CLT noise covariance S_i (n, d, d), plug-in from X itself. Delta: second moment to use (default the
    noisy-row X^T X / n; see consistent_delta).
    signature = (p, q) (gRDPG, 2026-12-07; Rubin-Delanchy, Cape, Tang & Priebe 2022):
    S_i = I_pq Delta^-1 M_i Delta^-1 I_pq / n with P = clip(X I_pq X^T); equal to the RDPG formula for q = 0."""
    n, d = X.shape
    Dinv = np.linalg.inv(X.T @ X / n if Delta is None else Delta)
    s = np.ones(d) if signature is None else np.r_[np.ones(int(signature[0])), -np.ones(int(signature[1]))]
    P = np.clip((X * s) @ X.T, 0.0, 1.0)
    M = np.einsum("ij,jk,jl->ikl", P * (1 - P), X, X) / n
    I = np.diag(s)
    return I @ Dinv @ M @ Dinv @ I / n


def consistent_delta(X: np.ndarray, iters: int = 1, S_scale: float = 1.0) -> np.ndarray:
    """Noise-corrected second moment (added 2026-12-02): Delta = X^T X / n - mean_i S_i, a fixed point since
    S depends on Delta; `iters` iterations from the noisy-row estimate. X^T X / n alone overestimates the clean Delta by
    the mean noise covariance, which shrinks S ~ Delta^-1 M Delta^-1 by about twice that."""
    n = len(X); D0 = X.T @ X / n; D = D0
    for _ in range(iters):
        D = D0 - S_scale * clt_cov(X, D).mean(0)
        w, V = np.linalg.eigh((D + D.T) / 2); D = (V * np.maximum(w, 1e-3 * w.max())) @ V.T
    return D


@torch.no_grad()
def flow_denoiser(model, Y: np.ndarray, eps: float, dev, chunk=32) -> np.ndarray:
    """D(y) = t y + eps v(t y, t), t = 1 - eps. Y: (B, n, d)."""
    t = 1.0 - eps
    out = []
    for i in range(0, len(Y), chunk):
        y = torch.as_tensor(Y[i:i + chunk], dtype=torch.float32, device=dev)
        tt = torch.full((y.shape[0],), t, device=dev)
        v = model(t * y, tt)
        out.append((t * y + eps * v).double().cpu().numpy())
    return np.concatenate(out)


def tweedie(model, Xhat: np.ndarray, eps: float, sigma: float, dev) -> np.ndarray:
    tau2 = (eps * sigma / (1 - eps)) ** 2
    D = flow_denoiser(model, Xhat, eps, dev)
    out = np.empty_like(Xhat, dtype=np.float64)
    d = Xhat.shape[-1]
    for b in range(len(Xhat)):
        S = clt_cov(Xhat[b].astype(np.float64))
        G = np.eye(d)[None] + S / tau2                                  # (n, d, d)
        out[b] = Xhat[b] + np.einsum("nd,nde->ne", D[b] - Xhat[b], G)
    return out


def rmse(Y, Xt):
    U, _, Vt = np.linalg.svd(Y.T @ Xt)
    return float(np.linalg.norm(Y @ (U @ Vt) - Xt) / np.linalg.norm(Xt))


def true_latents(g, d):
    m, lab = g["meta"], g["labels"]
    B = np.full((m["k"], m["k"]), m["p_out"]); np.fill_diagonal(B, m["p_in"])
    X, _ = ase(B[lab][:, lab].astype(np.float64), d)
    return X.astype(np.float64)


def part_a(model, cfg, sigma, dev, graphs=64, resamples=3):
    from side_gmm_denoise import gmm_denoise
    d = cfg["d"]
    rng = np.random.default_rng(777)
    gs = [make_graph(cfg["dataset"], rng) for _ in range(graphs)]
    sizes = {g["A"].shape[0] for g in gs}
    assert len(sizes) == 1, "part A assumes a fixed n"
    Xhat = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    Xtrue = [true_latents(g, d) for g in gs]
    methods = {"none": Xhat}
    for e in EPS:
        methods[f"tweedie_eps{e}"] = tweedie(model, Xhat, e, sigma, dev)
    gm = [gmm_denoise(x) for x in Xhat]
    methods["gmm_hard"] = np.stack([h for h, _, _, _ in gm])
    methods["gmm_soft"] = np.stack([s for _, s, _, _ in gm])
    r = np.random.default_rng(1)
    res = {}
    for name, Xs in methods.items():
        dv, dm, er = [], [], []
        for g, X, Xt in zip(gs, Xs, Xtrue):
            deg = g["A"].sum(1)
            Pm = X @ X.T
            ds = [sample_from_P(Pm, r).sum(1) for _ in range(resamples)]
            dv.append(np.mean([x.var() for x in ds]) / deg.var())
            dm.append(np.mean([x.mean() for x in ds]) / deg.mean())
            er.append(rmse(X, Xt))
        res[name] = {"deg_var_ratio": [float(np.mean(dv)), float(np.std(dv))],
                     "deg_mean_ratio": float(np.mean(dm)), "rmse": float(np.mean(er))}
        print(f"  A {name:18s} deg_var_ratio {np.mean(dv):.3f} ± {np.std(dv):.3f}  mean {np.mean(dm):.3f}  "
              f"rmse {np.mean(er):.4f}", flush=True)
    return res


def part_b(model, cfg, sigma, dev, num=512, num_test=512, steps=64):
    d, seed = cfg["d"], cfg["seed"]
    train = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=seed, gauge=cfg.get("gauge", "raw"),
                         denoise=cfg.get("denoise"))
    test = make_dataset(cfg["dataset"], d, num_test, seed=seed + 10_000, gauge="raw", denoise=cfg.get("denoise"))
    n = train[0]["A"].shape[0]
    assert all(it["A"].shape[0] == n for it in train), "part B assumes a fixed n"
    g = np.random.default_rng(seed + 1)
    X1 = []
    for i in range(0, num, 32):
        X, _ = sample(model, n, d, min(32, num - i), sigma, steps=steps, solver="heun", device=dev,
                      seed=int(g.integers(1 << 30)))
        X1.append(X.double().cpu().numpy())
    X1 = np.concatenate(X1)
    train_g, test_g = [it["A"] for it in train], [it["A"] for it in test]
    train_X, test_X = [it["X"] for it in train], [it["X"] for it in test]
    res = {}
    for name, eps in [("none", None)] + [(f"tweedie_eps{e}", e) for e in EPS]:
        Xs = X1 if eps is None else tweedie(model, X1, eps, sigma, dev)
        r = np.random.default_rng(5)                       # same Bernoulli stream for every variant
        gen = [sample_from_P(x @ x.T, r) for x in Xs]
        m = mmd_ratios(gen, test_g, train_g)
        if cfg.get("eval", {}).get("block_k"):
            m.update(block_stats_summary(gen, test_g, cfg["eval"]["block_k"]))
        m.update(novelty_summary([x.astype(np.float32) for x in Xs], test_X, train_X, max_query=32, prefilter=16))
        res[name] = m
        print(f"  B {name:18s} deg_var_ratio {m['deg_var_ratio']:.3f}  mmd deg/clu/spec/avg "
              f"{m['mmd_degree_ratio']:.2f}/{m['mmd_clustering_ratio']:.2f}/{m['mmd_spectrum_ratio']:.2f}/"
              f"{m['mmd_ratio_avg']:.2f}  w1_p_in {m.get('w1_p_in', float('nan')):.4f}  "
              f"deg_mean {m['deg_mean_gen']:.1f}/{m['deg_mean_test']:.1f}  novelty {m['novelty_ratio']:.2f}",
              flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    dev = torch.device(args.device)
    model = build_model(cfg["model"], cfg["d"]).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    sigma = float(cfg["train"]["sigma"])
    run = os.path.relpath(os.path.dirname(os.path.abspath(args.checkpoint)), os.path.join(ROOT, "results"))
    print(f"{run}: sigma {sigma:.4f}", flush=True)
    t0 = time.time()
    out = {"run": run, "sigma": sigma, "eps": EPS}
    out["A_real_ase"] = part_a(model, cfg, sigma, dev)
    out["B_generation"] = part_b(model, cfg, sigma, dev)
    out["time_s"] = time.time() - t0
    od = os.path.join(ROOT, "results", "side_checks")
    os.makedirs(od, exist_ok=True)
    tag = run.replace("/", "_")
    with open(os.path.join(od, f"tweedie_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    keys = ["deg_var_ratio", "mmd_degree_ratio", "mmd_clustering_ratio", "mmd_spectrum_ratio", "mmd_ratio_avg",
            "w1_p_in", "w1_p_out", "deg_mean_gen", "novelty_ratio"]
    lines = [f"# Tweedie with the flow's score: {run}", "", "## A. Real ASEs (64 fresh graphs, known truth)", "",
             "| method | deg_var_ratio | deg_mean_ratio | rmse to truth |", "|---|---|---|---|"]
    for k, v in out["A_real_ase"].items():
        lines.append(f"| {k} | {v['deg_var_ratio'][0]:.3f} ± {v['deg_var_ratio'][1]:.3f} | {v['deg_mean_ratio']:.3f} | "
                     f"{v['rmse']:.4f} |")
    lines += ["", "## B. Generation (512 samples, NFE 128, vs 512 test graphs)", "",
              "| method | " + " | ".join(keys) + " |", "|" + "---|" * (1 + len(keys))]
    for k, v in out["B_generation"].items():
        lines.append(f"| {k} | " + " | ".join(f"{v.get(x, float('nan')):.4g}" for x in keys) + " |")
    with open(os.path.join(od, f"tweedie_{tag}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
