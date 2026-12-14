"""Real-data generation with denoised decoding (ABIDE functional connectomes).

    python scripts/real_eval.py results/real/<run>/model.pt [--device cuda:0] [--num 512]

1. eps selection WITHOUT test data: decode 64 TRAINING graphs' ASEs with the flow posterior sample + div S for eps in
   {0.05, 0.1, 0.2, 0.3}, resample one graph from each, and compare its degree variance with the observed one. On real
   data the observed degree variance is "structure + one Bernoulli part", which is exactly what a correctly decoded
   resampled graph must reproduce (raw ASE gives about one extra Bernoulli part). Pick the eps whose ratio is closest
   to 1 (sample decoder); the mean decoder uses the same eps.
2. Generation: `num` flow samples (Heun, NFE 128), decoded by: raw; flow mean / sample / matched (+ div S); per-graph
   GMM soft / sample (no div S; see scripts/denoise_flow_vs_gmm.py); each decoded P -> one Bernoulli graph.
3. Metrics against the held-out real graphs (test split): degree-variance ratio; MMD ratios (degree, clustering,
   spectrum; biased) and unbiased-MMD excess; modularity of a greedy partition and within/between density contrast;
   mean of the top-6 adjacency eigenvalues; mean clustering coefficient; latent novelty is not computed (no fixed n
   issue, but the reference set is small).
4. Figures: community-sorted adjacency matrices (one real test graph, and generated graphs under raw / flow sample /
   flow mean decoding); distributions of modularity and degree variance.
Writes results/real/<run>/denoise_eval.{json,md} and plots in results/real/<run>/plots/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anomaly import load  # noqa: E402
from asefm.data import make_dataset, sample_from_P  # noqa: E402
from asefm.metrics import mmd_ratios  # noqa: E402
from denoise_expA import FAST, flow_samples  # noqa: E402
from denoise_flow_vs_gmm import gmm_all  # noqa: E402
from posterior import clt_cov_divergence, draw, posterior  # noqa: E402

EPS = [0.05, 0.1, 0.2, 0.3]


def Pof(X):
    P = np.clip(X @ X.T, 0, 1); np.fill_diagonal(P, 0); return P


def structure(A):
    G = nx.from_numpy_array(A)
    comms = nx.algorithms.community.greedy_modularity_communities(G)
    Q = nx.algorithms.community.modularity(G, comms)
    lab = np.zeros(len(A), int)
    for k, c in enumerate(comms):
        lab[list(c)] = k
    same = lab[:, None] == lab[None, :]; off = ~np.eye(len(A), dtype=bool)
    win = A[same & off].mean() if (same & off).any() else np.nan
    btw = A[~same].mean() if (~same).any() else np.nan
    w = np.sort(np.linalg.eigvalsh(A.astype(float)))[::-1][:6]
    return {"modularity": Q, "n_comm": len(comms), "contrast": win / max(btw, 1e-9), "top_eigs": w,
            "clustering": nx.average_clustering(G), "deg_var": A.sum(1).var(), "labels": lab}


def summarize(graphs):
    S = [structure(A) for A in graphs]
    return S, {"modularity": float(np.mean([s["modularity"] for s in S])), "n_comm": float(np.mean([s["n_comm"] for s in S])),
               "contrast": float(np.nanmean([s["contrast"] for s in S])), "clustering": float(np.mean([s["clustering"] for s in S])),
               "deg_var": float(np.mean([s["deg_var"] for s in S])),
               "top_eigs": np.mean([s["top_eigs"] for s in S], 0).round(2).tolist()}


def sorted_adj(A, lab):
    o = np.lexsort((-A.sum(1), lab)); return A[o][:, o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--num", type=int, default=512)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--S_scale", type=float, default=1.0,
                    help="noise covariance c * S_CLT (c calibrated by scripts/real_noise_calibrate.py on training subjects)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, cfg, run = load(a.checkpoint, dev)
    sigma = float(json.load(open(os.path.join(os.path.dirname(a.checkpoint), "metrics.json")))["sigma"])
    d = cfg["d"]
    out_dir = os.path.dirname(a.checkpoint); os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    train = make_dataset(cfg["dataset"], d, 10_000, seed=0, split="train")
    test = make_dataset(cfg["dataset"], d, 10_000, seed=0, split="test")
    n = train[0]["A"].shape[0]
    rng = np.random.default_rng(0)
    divS = lambda Xs: a.S_scale * np.stack([clt_cov_divergence(x) for x in Xs])    # div(c S) = c div S

    # ---- 1. eps on training graphs
    idx = rng.choice(len(train), 64, replace=False)
    Ytr = np.stack([train[i]["X"] for i in idx]).astype(np.float64)
    vobs = np.mean([train[i]["A"].sum(1).var() for i in idx])
    sel = {"raw": float(np.mean([sample_from_P(Pof(x), rng).sum(1).var() for x in Ytr]) / vobs)}
    for eps in EPS:
        p = posterior(model, Ytr, eps, sigma, dev, **FAST, S_scale=a.S_scale)
        Xs = draw(p, rng)[0] + divS(Ytr); Xm = p["mean"] + divS(Ytr)
        sel[f"sample_eps{eps}"] = float(np.mean([sample_from_P(Pof(x), rng).sum(1).var() for x in Xs]) / vobs)
        sel[f"mean_eps{eps}"] = float(np.mean([sample_from_P(Pof(x), rng).sum(1).var() for x in Xm]) / vobs)
    eps_star = min(EPS, key=lambda e: abs(sel[f"sample_eps{e}"] - 1))
    print("eps selection (resampled / observed degree variance on training graphs):", {k: round(v, 3) for k, v in sel.items()},
          "->", eps_star, flush=True)

    # ---- 2. generation and decoding
    X1 = flow_samples(model, n, d, a.num, sigma, dev, seed=1)
    p = posterior(model, X1, eps_star, sigma, dev, **FAST, S_scale=a.S_scale)
    dv = divS(X1)
    t = 1 - eps_star
    Yt = flow_samples(model, n, d, a.num, sigma, dev, seed=1, t_stop=t, steps=max(8, round(64 * t))) / t
    pm = posterior(model, Yt, eps_star, sigma, dev, **FAST, S_scale=a.S_scale)
    _, gsoft, gsmp = gmm_all(list(X1), a.jobs, a.S_scale)
    dec = {"raw": X1, "flow_mean+divS": p["mean"] + dv, "flow_sample+divS": draw(p, rng)[0] + dv,
           "flow_matched+divS": draw(pm, rng)[0] + divS(Yt), "gmm_soft": gsoft, "gmm_sample": gsmp}
    test_g, train_g = [it["A"] for it in test], [it["A"] for it in train]
    S_test, ref = summarize(test_g)
    res = {"run": run, "eps_selection": sel, "eps": eps_star, "num_test": len(test_g), "test": ref, "decoders": {}}
    lines = [f"# Real-data generation with denoised decoding: {run} (noise covariance {a.S_scale:g} x S_CLT)", "",
             f"eps chosen on 64 TRAINING graphs (resampled/observed degree variance of the flow sample + div S): {eps_star}. "
             f"Raw ASE resampling of training graphs: {sel['raw']:.2f}.", "",
             f"Reference: {len(test_g)} held-out real graphs: modularity {ref['modularity']:.3f}, communities {ref['n_comm']:.1f}, "
             f"within/between density {ref['contrast']:.2f}, clustering {ref['clustering']:.3f}, degree variance {ref['deg_var']:.1f}, "
             f"top eigenvalues {ref['top_eigs']}", "",
             "| decoder | deg var ratio | modularity | within/between | clustering | top eigenvalues | MMD ratio avg [deg/clu/spec] | unbiased MMD excess |",
             "|---|---|---|---|---|---|---|---|"]
    # flow-free reference rows: each held-out real graph resampled from its OWN ASE (the RDPG-at-rank-d ceiling, with
    # double noise) and from its own per-graph GMM posterior sample (denoised without any population prior)
    Xtest = np.stack([it["X"] for it in test]).astype(np.float64)
    _, _, gsmp_test = gmm_all(list(Xtest), a.jobs, a.S_scale)
    dec = {"[ref] test ASE resampled": Xtest, "[ref] test GMM-sample resampled": gsmp_test, **dec}
    gen_graphs = {}
    for name, Xs in dec.items():
        r = np.random.default_rng(5)
        G = [sample_from_P(Pof(x), r) for x in Xs]
        gen_graphs[name] = (G, Xs)
        m = mmd_ratios(G, test_g, train_g, unbiased=True)
        _, s = summarize(G[:200])
        res["decoders"][name] = {**{k: m[k] for k in ["deg_var_ratio", "mmd_degree_ratio", "mmd_clustering_ratio",
                                                       "mmd_spectrum_ratio", "mmd_ratio_avg", "mmd_u_excess_avg"]}, **s}
        lines.append(f"| {name} | {m['deg_var_ratio']:.3f} | {s['modularity']:.3f} | {s['contrast']:.2f} | {s['clustering']:.3f} | "
                     f"{s['top_eigs']} | {m['mmd_ratio_avg']:.2f} [{m['mmd_degree_ratio']:.1f}/{m['mmd_clustering_ratio']:.1f}/"
                     f"{m['mmd_spectrum_ratio']:.1f}] | {m['mmd_u_excess_avg']:.4f} |")
        print(lines[-1], flush=True)
    tag = "" if a.S_scale == 1.0 else f"_S{a.S_scale:g}"
    res["S_scale"] = a.S_scale
    json.dump(res, open(os.path.join(out_dir, f"denoise_eval{tag}.json"), "w"), indent=2, default=float)
    open(os.path.join(out_dir, f"denoise_eval{tag}.md"), "w").write("\n".join(lines) + "\n")

    # ---- 4. figures
    show = ["[ref] test ASE resampled", "raw", "flow_sample+divS", "flow_mean+divS"]
    fig, axs = plt.subplots(2, 1 + len(show), figsize=(3.1 * (1 + len(show)), 6.4))
    for row in range(2):
        A = test_g[row]; s = structure(A)
        axs[row, 0].imshow(sorted_adj(A, s["labels"]), cmap="Greys", interpolation="nearest")
        axs[row, 0].set_title(f"real (held out)\nQ = {s['modularity']:.2f}", fontsize=9)
        for c, name in enumerate(show, 1):
            G = gen_graphs[name][0][row]; sg = structure(G)          # (the [ref] row uses the same test graph)
            axs[row, c].imshow(sorted_adj(G, sg["labels"]), cmap="Greys", interpolation="nearest")
            ttl = "same real graph, resampled\nfrom its ASE" if name.startswith("[ref]") else f"generated, {name}"
            axs[row, c].set_title(f"{ttl}\nQ = {sg['modularity']:.2f}", fontsize=9)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Adjacency matrices sorted by their own greedy-modularity communities", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plots", f"adjacency_decoders{tag}.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for name in ["raw", "flow_sample+divS", "flow_mean+divS", "gmm_sample"]:
        G = gen_graphs[name][0][:200]
        axs[0].hist([structure(A)["modularity"] for A in G], 25, histtype="step", lw=1.5, density=True, label=name)
        axs[1].hist([A.sum(1).var() for A in G], 25, histtype="step", lw=1.5, density=True, label=name)
    axs[0].hist([s["modularity"] for s in S_test], 25, color="#cccccc", density=True, label="real (held out)")
    axs[1].hist([s["deg_var"] for s in S_test], 25, color="#cccccc", density=True, label="real (held out)")
    axs[0].set_xlabel("modularity (greedy partition)"); axs[1].set_xlabel("within-graph degree variance")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plots", f"structure_distributions{tag}.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
