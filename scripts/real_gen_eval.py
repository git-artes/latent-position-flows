"""Generators compared on fidelity to the validation graphs AND novelty (2026-12-03).

    python scripts/real_gen_eval.py --data abide_d4|abide_d6|taxi100|taxi80 [--device cuda:0] [--num 512]

Generators (512 graphs each; A ~ Bernoulli(clip(X X^T)) from the latent X each produces):
  flows (anonymous, identity): raw sample; posterior sample at t = 1; matched sample (ODE stopped at t* = 1 - eps);
      c S, div S and eps as in real_identity_eval.py (generation eps, chosen on training graphs)
  per-graph baselines, which re-emit training graphs (memorizers by construction): a training graph drawn at random,
      its latent given by the ASE (the empirical baseline: double noise), GMM soft (c S) or per-node empirical Bayes
Reference: the training graphs themselves (fidelity floor; novelty not defined).
Fidelity against the held-out graphs (ABIDE: 99 test controls; taxi: held-out weeks). A statistic with no spread in the
held-out graphs (ABIDE density, fixed by the threshold) is measured relative to its mean instead.
  per-graph statistics (density, degree variance, lambda_1, mean of lambda_2..d, modularity of each graph's own
  Louvain partition, mean clustering, triangles): W1(generated, held-out) / std(held-out); summary = mean over the
  first five (representable by a rank-d RDPG); node-aligned mean-adjacency error.
Novelty (ratio 1: as far from the training set as a fresh held-out graph; 0: a copy):
  latent  min over training graphs of min_Q ||X - X_g Q||_F (X_g = training ASE), median over generated graphs,
          divided by the same median for the held-out graphs' ASEs
  graph   min Hamming distance to a training adjacency (nodes aligned), same normalisation
Writes results/real/gen_<data>.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import wasserstein_distance

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anomaly import load  # noqa: E402
from asefm.data import make_dataset, sample_from_P  # noqa: E402
from denoise_expA import FAST, flow_samples  # noqa: E402
from denoise_flow_vs_gmm import gmm_all  # noqa: E402
from node_eb import denoise as eb_denoise, fit as eb_fit  # noqa: E402
from posterior import clt_cov_divergence, draw, posterior  # noqa: E402
from ppc_eval import partition, stats  # noqa: E402
from real_identity_eval import DATA  # noqa: E402

STATS = ["density", "degree variance", "lambda_1", "lambda_2..d", "modularity", "clustering", "triangles",
         "lambda_2..4", "lambda_2..8", "lambda_2..12", "lambda_neg1..3"] + [f"lam_abs_{r}" for r in range(2, 13)]


def save_graphs(tag, name, G):
    """Keep generated graphs (2026-12-07) so that new statistics never need regeneration: results/real/graphs/
    <tag>__<name>.npz with the bit-packed upper triangles (uint8) and n. Load with load_graphs."""
    import re as _re
    os.makedirs(os.path.join(ROOT, "results", "real", "graphs"), exist_ok=True)
    n = G[0].shape[0]; iu = np.triu_indices(n, 1)
    np.savez_compressed(os.path.join(ROOT, "results", "real", "graphs", f"{tag}__{_re.sub(r'[^A-Za-z0-9.=-]+', '_', name)}.npz"),
                        bits=np.packbits(np.stack([g[iu] for g in G]).astype(bool), axis=1), n=n)


def load_graphs(path):
    z = np.load(path); n = int(z["n"]); iu = np.triu_indices(n, 1); m = len(iu[0])
    U = np.unpackbits(z["bits"], axis=1)[:, :m]; G = np.zeros((len(U), n, n), np.uint8)
    G[:, iu[0], iu[1]] = U; return G + G.transpose(0, 2, 1)   # fixed-k spectra appended 2026-12-07 (REP = first 5 unchanged)
REP = STATS[:5]


def Pof(X):
    return np.clip(X @ X.T, 0, 1)


def nearest_latent(Xq, Xtr, dev, p=None):
    """min_g min_Q ||Xq - X_g Q||_F for each query, batched: ||Xq||^2 + ||X_g||^2 - 2 ||X_g^T Xq||_*.
    p (gRDPG, 2026-12-07): Q in O(p) x O(q), i.e. the nuclear norms of the positive and negative column blocks add."""
    T = torch.as_tensor(np.stack(Xtr), dtype=torch.float64, device=dev); nt = (T ** 2).sum((1, 2))
    out = []
    for x in Xq:
        q = torch.as_tensor(x, dtype=torch.float64, device=dev)
        if p is None:
            nuc = torch.linalg.svdvals(T.transpose(1, 2) @ q).sum(-1)
        else:
            nuc = (torch.linalg.svdvals(T[:, :, :p].transpose(1, 2) @ q[:, :p]).sum(-1)
                   + torch.linalg.svdvals(T[:, :, p:].transpose(1, 2) @ q[:, p:]).sum(-1))
        out.append(float(torch.sqrt(torch.clamp((q ** 2).sum() + nt - 2 * nuc, min=0)).min()))
    return np.array(out)


def nearest_hamming(Aq, Atr):
    iu = np.triu_indices(Atr[0].shape[0], 1)
    T = np.stack([A[iu] for A in Atr]).astype(np.float32); Q = np.stack([A[iu] for A in Aq]).astype(np.float32)
    return (Q.sum(1)[:, None] + T.sum(1)[None, :] - 2 * Q @ T.T).min(1)


def gen_eps(data, tag):
    """Generation eps: from real_identity_eval.py if run, else the decoder-fix selection (ABIDE d8/d12, 2026-12-03)."""
    f = os.path.join(ROOT, "results", "real", f"identity_{data}.json")
    if os.path.exists(f):
        return json.load(open(f))["eps"][f"{tag}_generation"]
    g = json.load(open(os.path.join(ROOT, "results", "real", f"decoderfix_{data}.json")))
    key = [k for k in g["chosen"] if k.startswith("best lambda-flow")][0]
    return float(g["chosen"][key][1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True, choices=list(DATA)); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num", type=int, default=512); ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(); dev = torch.device(a.device); rng = np.random.default_rng(0)
    base, c, use_div = DATA[a.data]
    train = None; flows = {}
    for tag, suf in [("anonymous", "_s0"), ("identity", "_ids_s0")]:
        r = os.path.join(ROOT, "results", "real", f"{base}_design_a_independent_tunif{suf}")
        if not os.path.exists(os.path.join(r, "model.pt")):           # ABIDE d8/d12: identity flow only
            continue
        model, cfg, _ = load(os.path.join(r, "model.pt"), dev)
        flows[tag] = (model, float(json.load(open(os.path.join(r, "metrics.json")))["sigma"]), gen_eps(a.data, tag))
    d = cfg["d"]; spec = cfg["dataset"]
    train = make_dataset(spec, d, 10_000, seed=0, split="train"); test = make_dataset(spec, d, 10_000, seed=0, split="test")
    RA = [it["A"] for it in train]; RX = [it["X"].astype(np.float64) for it in train]
    TA = [it["A"] for it in test]; TX = [it["X"].astype(np.float64) for it in test]; n = TA[0].shape[0]
    divS = (lambda Xs: c * np.stack([clt_cov_divergence(x) for x in Xs])) if use_div else (lambda Xs: 0.0)
    gens = {}
    for tag, (model, sigma, e) in flows.items():
        X1 = flow_samples(model, n, d, a.num, sigma, dev, seed=1)
        t = 1 - e; Yt = flow_samples(model, n, d, a.num, sigma, dev, seed=1, t_stop=t, steps=max(8, round(64 * t))) / t
        gens[f"{tag} flow, raw"] = X1
        gens[f"{tag} flow, sample (eps {e})"] = draw(posterior(model, X1, e, sigma, dev, **FAST, S_scale=c), rng)[0] + divS(X1)
        gens[f"{tag} flow, matched sample (eps {e})"] = draw(posterior(model, Yt, e, sigma, dev, **FAST, S_scale=c), rng)[0] + divS(Yt)
    pick = rng.choice(len(RX), a.num, replace=True)
    Xp = np.stack([RX[i] for i in pick])
    gens["baseline: training graph, ASE (empirical)"] = Xp
    gens["baseline: training graph, GMM soft"] = gmm_all(list(Xp), a.jobs, c)[1]
    eb = eb_fit(RX, c)
    gens["baseline: training graph, per-node EB"] = np.stack([eb_denoise(x, c, *eb)[0] for x in Xp])
    # held-out reference statistics and novelty normalisers
    st_test = [stats(A, None, d) for A in TA]
    nov_lat_test = np.median(nearest_latent(TX, RX, dev)); nov_ham_test = np.median(nearest_hamming(TA, RA))
    Ab_test = np.mean(TA, 0)
    # floor: a RANDOM subset of training graphs (stored order is chronological / by site; fixed 2026-12-03)
    rows = {"training graphs (fidelity floor)": (None, [RA[i] for i in rng.permutation(len(RA))])}
    for k, X in gens.items():
        r = np.random.default_rng(5); rows[k] = (X, [sample_from_P(Pof(x), r) for x in X])
    res = {"data": a.data, "rows": {}}
    lines = [f"# Generators: fidelity to the held-out graphs and novelty ({a.data}; {a.num} generated graphs, "
             f"{len(TA)} held-out, {len(RA)} training)", "",
             "Fidelity: W1(generated, held-out) / std(held-out) per statistic. Novelty: 1 = as new as a held-out graph, 0 = copy.", "",
             "| generator | " + " | ".join(STATS) + " | fidelity (mean of first 5) | mean-A error | novelty: latent | novelty: graph |",
             "|---|" + "---|" * (len(STATS) + 4)]
    for name, (X, G) in rows.items():
        save_graphs(f"gen_{a.data}", name, G)
        st = [stats(A, None, d) for A in G[:256]]
        w = {}
        for s_ in STATS:
            ref = np.array([x[s_] for x in st_test]); sd = ref.std()
            if sd < 1e-6 * abs(ref.mean()):       # e.g. ABIDE density, fixed by the threshold: relative gap instead
                sd = abs(ref.mean())
            w[s_] = float(wasserstein_distance([x[s_] for x in st], ref) / sd)
        fid = float(np.mean([w[s] for s in REP]))
        aerr = float(np.linalg.norm(np.mean(G, 0) - Ab_test) / np.linalg.norm(Ab_test))
        if X is None:
            nl = nh = np.nan
        else:
            nl = float(np.median(nearest_latent(X[:256], RX, dev)) / nov_lat_test)
            nh = float(np.median(nearest_hamming(G[:256], RA)) / nov_ham_test)
        res["rows"][name] = {**w, "fidelity": fid, "abar_err": aerr, "novelty_latent": nl, "novelty_graph": nh}
        lines.append(f"| {name} | " + " | ".join(f"{w[s]:.2f}" for s in STATS) + f" | {fid:.2f} | {aerr:.3f} | {nl:.2f} | {nh:.2f} |")
        print(lines[-1], flush=True)
    out = os.path.join(ROOT, "results", "real", f"gen_{a.data}")
    json.dump(res, open(out + ".json", "w"), indent=2); open(out + ".md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
