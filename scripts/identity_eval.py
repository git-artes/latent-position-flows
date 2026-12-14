"""Node-identity track: evaluate identity-aware vs anonymous flows on the aligned DC-SBM, against per-graph GMM and the
exact Bayes oracle.

    python scripts/identity_eval.py --n 64 [--device cuda:0]

Aligned DC-SBM (asefm/data.py, kind dcsbm_aligned): node i always in the same block with the same theta_i; only
(p_in, p_out) varies per graph, uniform on [0.3, 0.7] x [0.02, 0.2] with p_out <= 0.95 p_in. Hence the exact posterior
mean of P given A is a 2-D integral over (p_in, p_out) of P(p_in, p_out) times the exact Bernoulli likelihood, computed
on a 120 x 120 grid: the ORACLE (best possible estimate of P for one graph).
Use 1 (64 test graphs): P error of ASE, per-graph GMM soft/hard, flow posterior mean + div S for both flows (eps chosen
on 32 validation graphs by P error, grid 0.02-0.3), oracle.
Use 2 (512 generated graphs per flow, raw and sample + div S decoding at the Use-2 eps chosen on validation graphs by
degree-variance ratio): degree-variance ratio, signal ratio, MMD ratio vs 512 test graphs, latent novelty.
Writes results/identity/eval_n<n>.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anomaly import load  # noqa: E402
from asefm.data import aligned_templates, ase, make_dataset, make_graph, sample_from_P  # noqa: E402
from asefm.metrics import degree_variance_decomposition, mmd_ratios, novelty_summary  # noqa: E402
from denoise_expA import FAST, Pof, flow_samples  # noqa: E402
from denoise_flow_vs_gmm import gmm_all  # noqa: E402
from posterior import clt_cov_divergence, draw, posterior  # noqa: E402

EPS = [0.02, 0.05, 0.1, 0.2, 0.3]
OUT = os.path.join(ROOT, "results", "identity")


def family_oracle(A, spec):
    """Finite families (spec["families"], added 2026-12-03): exact posterior over the (family, template) pairs a graph
    can come from (uniform prior, as in make_graph), and the posterior mean of P. Returns (E[P | A], posterior over
    families). Requires no per-graph jitter."""
    n = len(A); iu = np.triu_indices(n, 1); a = A[iu].astype(float)
    temps = aligned_templates(spec, n); F = len(spec["families"]); k = int(spec["k"])
    pairs = [(f, f) for f in range(F)] if spec.get("family_templates", False) else [(f, m) for f in range(F) for m in range(len(temps))]
    lls, Ps = [], []
    for f, m in pairs:
        theta, labels = temps[m]; p_in, p_out = map(float, spec["families"][f])
        B = np.full((k, k), p_out); np.fill_diagonal(B, p_in)
        P = np.outer(theta, theta) * B[labels][:, labels]; np.fill_diagonal(P, 0)
        p = np.clip(P[iu], 1e-12, 1 - 1e-12); lls.append(np.sum(a * np.log(p) + (1 - a) * np.log(1 - p))); Ps.append(P)
    w = np.exp(np.array(lls) - max(lls)); w /= w.sum()
    post_f = np.zeros(F)
    for (f, _), wi in zip(pairs, w):
        post_f[f] += wi
    return sum(wi * P for wi, P in zip(w, Ps)), post_f


def oracle(A, spec, grid=120):
    """Exact posterior mean of P given A: sum over node templates (uniform prior) and a grid over (p_in, p_out).
    Only defined without per-graph jitter of theta (returns None then). (Templates added 2026-12-02.)"""
    if float(spec.get("jitter", 0.0)) > 0:
        return None
    if "families" in spec:      # finite families (2026-12-03): exact discrete posterior over (family, template)
        return family_oracle(A, spec)[0]
    n = len(A); iu = np.triu_indices(n, 1); a = A[iu].astype(float)
    pin = np.linspace(*spec["p_in"], grid); pout = np.linspace(*spec["p_out"], grid)
    lls, Ps = [], []
    for theta, labels in aligned_templates(spec, n):
        same = labels[:, None] == labels[None, :]; TT = np.outer(theta, theta); tt = TT[iu]; sm = same[iu]
        ll = np.full((grid, grid), -np.inf)
        for i, pi in enumerate(pin):
            for j, po in enumerate(pout):
                if po > 0.95 * pi:
                    continue
                p = np.clip(np.where(sm, pi, po) * tt, 1e-9, 1 - 1e-9)
                ll[i, j] = np.sum(a * np.log(p) + (1 - a) * np.log(1 - p))
        lls.append(ll); Ps.append((TT, same))
    L = np.stack(lls); w = np.exp(L - L.max()); w /= w.sum()                   # (M, grid, grid) joint posterior
    P = np.zeros((n, n))
    for m, (TT, same) in enumerate(Ps):
        wm = w[m]; mass = wm.sum()
        if mass > 0:
            P += TT * np.where(same, (wm.sum(1) * pin).sum(), (wm.sum(0) * pout).sum())   # E[P | A] linear in (p_in, p_out)
    np.fill_diagonal(P, 0)
    return P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eps", type=float, nargs="+", default=EPS); ap.add_argument("--tag", default="")
    ap.add_argument("--prefix", default=None, help="run-name prefix, default dcsbm_aligned_n<n>")
    ap.add_argument("--seed", type=int, default=0, help="training seed of the two runs (output suffix _s<seed> if > 0)")
    ap.add_argument("--tags", default="anon,ids", help="which flows to evaluate (2026-12-04: 'ids' for identity-only runs)")
    a = ap.parse_args(); dev = torch.device(a.device); n = a.n; EPS_ = a.eps
    prefix = a.prefix or f"dcsbm_aligned_n{n}"
    out_name = (f"n{n}" if a.prefix is None else prefix.replace("dcsbm_aligned_", "")) + (f"_s{a.seed}" if a.seed else "")
    runs = {tag: os.path.join(ROOT, "results", "identity", f"{prefix}_design_a_{tag}_s{a.seed}") for tag in a.tags.split(",")}
    flows = {}
    for tag, r in runs.items():
        model, cfg, _ = load(os.path.join(r, "model.pt"), dev)
        flows[tag] = (model, float(json.load(open(os.path.join(r, "metrics.json")))["sigma"]))
    spec, d = cfg["dataset"], cfg["d"]
    rng = np.random.default_rng(7101); val = [make_graph(spec, rng) for _ in range(32)]
    rng = np.random.default_rng(7202); test = [make_graph(spec, rng) for _ in range(64)]
    divS = lambda Xs: np.stack([clt_cov_divergence(x) for x in Xs])
    Yv = np.stack([ase(g["A"], d)[0] for g in val]).astype(np.float64)
    Yt = np.stack([ase(g["A"], d)[0] for g in test]).astype(np.float64)
    res = {"n": n, "use1": {}, "use2": {}, "eps": {}}
    perr = lambda Xs, gs: float(np.mean([np.linalg.norm((np.clip(x @ x.T, 0, 1) - g["P"])[~np.eye(n, dtype=bool)])
                                         / np.linalg.norm(g["P"][~np.eye(n, dtype=bool)]) for x, g in zip(Xs, gs)]))
    # ---- Use 1
    u1 = {"ase": perr(Yt, test)}
    hard, gsoft, _ = gmm_all(list(Yt), 12)
    u1["gmm_soft"] = perr(gsoft, test); u1["gmm_hard"] = perr(hard, test)
    for tag, (model, sigma) in flows.items():
        sel = {e: perr(posterior(model, Yv, e, sigma, dev, need_cov=False)["mean"] + divS(Yv), val) for e in EPS_}
        e1 = min(EPS_, key=sel.get); res["eps"][f"{tag}_use1"] = e1
        u1[f"flow_{tag}_mean+divS"] = perr(posterior(model, Yt, e1, sigma, dev, need_cov=False)["mean"] + divS(Yt), test)
    Po = [oracle(g["A"], spec) for g in test]
    off = ~np.eye(n, dtype=bool)
    if Po[0] is not None:
        u1["oracle"] = float(np.mean([np.linalg.norm((P - g["P"])[off]) / np.linalg.norm(g["P"][off]) for P, g in zip(Po, test)]))
    res["use1"] = u1
    lines = [f"# Node identity: aligned DC-SBM {prefix}, n = {n}", "", "## Use 1: relative P error (64 test graphs)", "",
             "| method | P error |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in u1.items()]
    # ---- Use 2
    train = make_dataset(spec, d, 1024, seed=cfg["seed"], gauge="raw")
    testg = make_dataset(spec, d, 512, seed=cfg["seed"] + 10_000, gauge="raw", keep_P=True)
    train_g, test_A, test_P = [it["A"] for it in train], [it["A"] for it in testg], [it["P"] for it in testg]
    train_X, test_X = [it["X"] for it in train], [it["X"] for it in testg]
    lines += ["", "## Use 2: generation (512 graphs vs 512 test graphs)", "",
              "| flow | decoder | deg var ratio | signal ratio | bern ratio | MMD ratio avg | latent novelty |", "|---|---|---|---|---|---|---|"]
    for tag, (model, sigma) in flows.items():
        vv = np.mean([g["A"].sum(1).var() for g in val])
        sel = {e: float(np.mean([sample_from_P(Pof(x), rng).sum(1).var() for x in draw(posterior(model, Yv, e, sigma, dev, **FAST), rng)[0] + divS(Yv)]) / vv) for e in EPS_}
        e2 = min(EPS_, key=lambda e: abs(sel[e] - 1)); res["eps"][f"{tag}_use2"] = e2
        X1 = flow_samples(model, n, d, 512, sigma, dev, seed=1)
        decs = {"raw": X1, "sample+divS": draw(posterior(model, X1, e2, sigma, dev, **FAST), rng)[0] + divS(X1)}
        for dname, Xs in decs.items():
            r = np.random.default_rng(5); G = [sample_from_P(Pof(x), r) for x in Xs]
            m = mmd_ratios(G, test_A, train_g); m.update(degree_variance_decomposition([Pof(x) for x in Xs], test_P))
            m.update(novelty_summary([x.astype(np.float32) for x in Xs], test_X, train_X, max_query=32, prefilter=16))
            res["use2"][f"{tag}_{dname}"] = {k: m[k] for k in ["deg_var_ratio", "signal_ratio", "degvar_bern_ratio", "mmd_ratio_avg", "novelty_ratio"]}
            lines.append(f"| {tag} | {dname} | {m['deg_var_ratio']:.3f} | {m['signal_ratio']:.3f} | {m['degvar_bern_ratio']:.3f} | "
                         f"{m['mmd_ratio_avg']:.2f} | {m['novelty_ratio']:.2f} |")
    lines += ["", f"eps chosen on validation graphs: {res['eps']}"]
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"eval_{out_name}{a.tag}.json"), "w"), indent=2)
    open(os.path.join(OUT, f"eval_{out_name}{a.tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
