"""Posterior predictive check of single-graph denoisers (2026-12-03).

    python scripts/ppc_eval.py --data dcsbm2|sbm2_sparse|abide_d4|abide_d6|taxi100|taxi80 [--device cuda:0]

For each held-out graph A: estimate the latent positions with each method, resample R = 4 graphs
A' ~ Bernoulli(clip(X X^T)), and compare statistics of A' with those of A (ratio stat(A') / stat(A), averaged over
the R draws; medians over graphs). Statistics:
  representable by a rank-d RDPG: density, degree variance, lambda_1, mean of lambda_2..lambda_d, modularity of each
      graph's own Louvain partition (each graph fitted to its own noise; the first version used A's partition for A' as
      well, which penalises every resampled graph, even from the true P, on sparse graphs: kept as ppc_<data>_old1)
  not representable (low-rank models under-produce them): mean local clustering, triangle count
Summary: mean |log ratio| over the representable statistics (0 = indistinguishable from the observed graph).
Synthetic families (Experiment A flows and test graphs): the TRUE P row is the reference, i.e. how far graphs
resampled from the truth fall from the observed graph through Bernoulli variability alone. Real data: the anonymous
and identity flows of real_identity_eval.py, c S, div S as there. eps: synthetic, Experiment A's eps_use2; real, the
generation eps chosen in real_identity_eval.py on TRAINING graphs (resampled / observed degree variance close to 1),
so on held-out graphs the degree-variance ratio is a genuine check, not a target.
Writes results/denoising/ppc_<data>.{json,md} (synthetic) or results/real/ppc_<data>.{json,md} (real).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from networkx import from_numpy_array
from networkx.algorithms.community import louvain_communities

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anomaly import load  # noqa: E402
from asefm.data import ase, make_dataset, sample_from_P  # noqa: E402
from denoise_expA import FAST, TEST_SEED, graphs, setup  # noqa: E402
from denoise_flow_vs_gmm import gmm_all  # noqa: E402
from node_eb import denoise as eb_denoise, fit as eb_fit  # noqa: E402
from posterior import clt_cov_divergence, draw, posterior  # noqa: E402
from real_identity_eval import DATA  # noqa: E402

R = 4
REP = ["density", "degree variance", "lambda_1", "lambda_2..d", "modularity"]
NONREP = ["clustering", "triangles"]


def Pof(X):
    return np.clip(X @ X.T, 0, 1)


def partition(A):
    lab = np.zeros(len(A), int)
    for k, c in enumerate(louvain_communities(from_numpy_array(A), seed=0)):
        lab[list(c)] = k
    return lab


def stats(A, lab, d):
    lab = partition(A)                                   # own partition (argument kept for the call signature)
    A = A.astype(float); k = A.sum(1); m2 = k.sum()
    tri = np.einsum("ij,jk,ki->i", A, A, A) / 2
    pairs = k * (k - 1) / 2
    wall = np.sort(np.linalg.eigvalsh(A))[::-1]; w = wall[:d]
    wabs = wall[np.argsort(-np.abs(wall), kind="stable")]
    same = lab[:, None] == lab[None, :]
    Q = ((A - np.outer(k, k) / max(m2, 1e-12)) * same).sum() / max(m2, 1e-12)
    return {"density": m2 / (len(A) * (len(A) - 1)), "degree variance": k.var(), "lambda_1": w[0],
            "lambda_2..d": w[1:].mean() if d > 1 else np.nan, "modularity": Q,
            "clustering": np.mean(np.where(pairs > 0, tri / np.maximum(pairs, 1), 0)), "triangles": tri.sum() / 3,
            # fixed-k spectral statistics (2026-12-07): independent of the model's d, so rows with different d (and
            # external generators, which have no d) are compared on the same scale
            "lambda_2..4": wall[1:4].mean(), "lambda_2..8": wall[1:8].mean(), "lambda_2..12": wall[1:12].mean(),
            # negative spectrum (2026-12-07, gRDPG): mean of the 3 most negative eigenvalues; not in any summary
            "lambda_neg1..3": wall[-3:].mean(),
            # eigenvalues ranked by |lambda| (2026-12-07): signed value of the r-th largest-magnitude eigenvalue,
            # r = 2..12; the summary's spectral term averages the per-rank W1 over r = 2..8 (compile_baselines)
            **{f"lam_abs_{r}": wabs[r - 1] for r in range(2, 13)}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(); dev = torch.device(a.device); rng = np.random.default_rng(0)
    synthetic = a.data not in DATA
    if synthetic:
        model, cfg, sigma, run = setup(a.data, dev); d = cfg["d"]; c, use_div = 1.0, True
        e = json.load(open(os.path.join(ROOT, "results", "denoising", f"expA_eps_{a.data}.json")))["eps_use2"]
        gs = graphs(cfg["dataset"], 64, TEST_SEED); As = [g["A"] for g in gs]; Ptrue = [g["P"] for g in gs]
        flows = {"flow": (model, sigma, e)}
        eb = None
    else:
        base, c, use_div = DATA[a.data]
        ev = json.load(open(os.path.join(ROOT, "results", "real", f"identity_{a.data}.json")))
        flows = {}
        for tag, suf in [("anonymous flow", "_s0"), ("identity flow", "_ids_s0")]:
            r = os.path.join(ROOT, "results", "real", f"{base}_design_a_independent_tunif{suf}")
            model, cfg, _ = load(os.path.join(r, "model.pt"), dev)
            flows[tag] = (model, float(json.load(open(os.path.join(r, "metrics.json")))["sigma"]),
                          ev["eps"][f"{tag.split()[0]}_generation"])
        d = cfg["d"]; spec = cfg["dataset"]
        test = make_dataset(spec, d, 10_000, seed=0, split="test"); As = [it["A"] for it in test]
        if len(As) > 128:
            As = [As[i] for i in np.sort(rng.choice(len(As), 128, replace=False))]
        Ptrue = None
        train = make_dataset(spec, d, 10_000, seed=0, split="train")
        eb = eb_fit([it["X"].astype(np.float64) for it in train], c)
    X = np.stack([ase(A, d)[0] for A in As]).astype(np.float64)
    divS = (lambda Xs: c * np.stack([clt_cov_divergence(x) for x in Xs])) if use_div else (lambda Xs: 0.0)
    _, gsoft, gsamp = gmm_all(list(X), a.jobs, c)
    est = {"ASE": [Pof(x) for x in X], "GMM soft": [Pof(x) for x in gsoft], "GMM sample": [Pof(x) for x in gsamp]}
    for tag, (model, sigma, e) in flows.items():
        p = posterior(model, X, e, sigma, dev, **FAST, S_scale=c)
        est[f"{tag} mean (eps {e})"] = [Pof(x) for x in p["mean"] + divS(X)]
        est[f"{tag} sample (eps {e})"] = [Pof(x) for x in draw(p, rng)[0] + divS(X)]
    if eb is not None:
        est["per-node empirical Bayes"] = [Pof(eb_denoise(x, c, *eb)[0]) for x in X]
    if Ptrue is not None:
        est["TRUE P (reference)"] = Ptrue
    labs = [partition(A) for A in As]
    obs = [stats(A, l, d) for A, l in zip(As, labs)]
    res = {"data": a.data, "graphs": len(As), "ratios": {}, "summary": {}}
    lines = [f"# Posterior predictive check: {a.data} ({len(As)} held-out graphs, {R} resampled graphs each, d = {d})", "",
             "Median over graphs of stat(resampled) / stat(observed).", "",
             "| estimate | " + " | ".join(REP) + " | mean abs log ratio | " + " | ".join(NONREP) + " |",
             "|---|" + "---|" * (len(REP) + 1 + len(NONREP))]
    for name, Ps in est.items():
        r = {s: [] for s in REP + NONREP}
        for P, A, l, o in zip(Ps, As, labs, obs):
            sims = [stats(sample_from_P(P, rng), l, d) for _ in range(R)]
            for s in r:
                r[s].append(np.mean([x[s] for x in sims]) / o[s] if o[s] != 0 else np.nan)
        med = {s: float(np.nanmedian(v)) for s, v in r.items()}
        summ = float(np.nanmean([abs(np.log(med[s])) for s in REP]))
        res["ratios"][name] = med; res["summary"][name] = summ
        lines.append(f"| {name} | " + " | ".join(f"{med[s]:.3f}" for s in REP) + f" | {summ:.3f} | "
                     + " | ".join(f"{med[s]:.3f}" for s in NONREP) + " |")
        print(lines[-1], flush=True)
    out = os.path.join(ROOT, "results", "denoising" if synthetic else "real", f"ppc_{a.data}")
    json.dump(res, open(out + ".json", "w"), indent=2); open(out + ".md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
