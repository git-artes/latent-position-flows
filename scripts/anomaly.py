"""Applications (B): likelihood-based anomaly detection with a trained flow, and gauge invariance.

    python scripts/anomaly.py gauge  <model.pt> [<model.pt> ...] [--graphs 8] [--gauges 3] [--steps 16]
    python scripts/anomaly.py hutch  <model.pt> [--graphs 16]                  # Hutchinson vs exact
    python scripts/anomaly.py detect <model.pt> [--num 128] [--probes 8] [--steps 32]

Scores of a graph A with ASE X_hat (higher = more typical):
  latent   = log p_flow(X_hat) + orbit correction   (density per O(d)-orbit, note 8.5)
  residual = sum_{i<j} log Bernoulli(A_ij; x_i^T x_j)   (fit of A to its own RDPG; no model involved)
  total    = latent + residual
  features = - Mahalanobis distance of graph statistics (mean/std degree, top-3 and bottom
             adjacency eigenvalues / n, mean clustering) to the calibration graphs: a generic baseline.
log p via flow.log_likelihood (backward Euler, instantaneous change of variables); divergence by
Hutchinson (Gaussian probes) in "detect", exact in "gauge".
Anomaly sets (all n = 128, same p ranges as sbm2 unless stated):
  er            Erdos-Renyi, density matched to a normal graph
  pin_high      2-block SBM with p_in in [0.7, 0.85] (just outside the training range)
  unequal       2-block SBM with block sizes 32 / 96
  dcsbm         degree-corrected 2-block SBM, theta ~ U(0.5, 1)
  three_blocks  3-block SBM, equal sizes
  planted       normal sbm2 graph + a planted dense subgraph (12 nodes, p = 0.9)
Calibration (conformal p-values) and normal test graphs come from the model's dataset with fresh seeds.
Writes results/applications/anomaly_<run>.{json,md} or gauge_*.json / hutch_*.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from asefm.data import ase, dcsbm, haar_orthogonal, make_graph, sample_from_P, sbm  # noqa: E402
from asefm.flow import log_likelihood, orbit_correction, rdpg_residual_loglik  # noqa: E402
from asefm.metrics import clustering_hist  # noqa: E402,F401
from asefm.models import build_model  # noqa: E402

OUT = os.path.join(ROOT, "results", "applications")


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = build_model(cfg["model"], cfg["d"]).to(dev)
    m.load_state_dict(ck["ema"]); m.eval()
    run = os.path.relpath(os.path.dirname(os.path.abspath(path)), os.path.join(ROOT, "results"))
    return m, cfg, run


def loglik_batch(model, Xs, sigma, dev, steps, exact, probes, chunk=16, seed=0):
    """log p_flow for a list of (n, d) latents of equal n. Returns numpy (B,)."""
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(Xs), chunk):
        X = torch.as_tensor(np.stack(Xs[i:i + chunk]), dtype=torch.float32, device=dev)
        out.append(log_likelihood(model, X, sigma, steps=steps, exact=exact, probes=probes).double().cpu().numpy())
    return np.concatenate(out)


def features(A):
    Af = A.astype(np.float64)
    n = A.shape[0]
    deg = Af.sum(1)
    w = np.linalg.eigvalsh(Af)
    tri = np.einsum("ij,jk,ki->i", Af, Af, Af)
    cc = np.where(deg > 1, tri / np.maximum(deg * (deg - 1), 1), 0.0).mean()
    return np.array([deg.mean(), deg.std(), w[-1] / n, w[-2] / n, w[-3] / n, w[0] / n, cc])


# ----------------------------------------------------------------------------- anomaly sets
def anomaly_sets(spec, num, rng):
    n = spec["n"]
    lo_in, hi_in = spec["p_in"]; lo_out, hi_out = spec["p_out"]

    def p_pair(p_in_rng=(lo_in, hi_in)):
        p_in = rng.uniform(*p_in_rng); p_out = min(rng.uniform(lo_out, hi_out), 0.95 * p_in)
        return p_in, p_out

    sets = {"er": [], "pin_high": [], "unequal": [], "dcsbm": [], "three_blocks": [], "planted": []}
    for _ in range(num):
        g = make_graph(spec, rng)["A"]
        p = g.sum() / (n * (n - 1))
        sets["er"].append(sample_from_P(np.full((n, n), p), rng))
        sets["pin_high"].append(sbm(rng, n, 2, *p_pair((0.7, 0.85)))[0])
        p_in, p_out = p_pair()
        lab = np.repeat([0, 1], [32, n - 32]); B = np.array([[p_in, p_out], [p_out, p_in]])
        sets["unequal"].append(sample_from_P(B[lab][:, lab], rng))
        sets["dcsbm"].append(dcsbm(rng, n, 2, *p_pair(), "equal", (0.5, 1.0))[0])
        sets["three_blocks"].append(sbm(rng, n, 3, *p_pair())[0])
        A = make_graph(spec, rng)["A"].copy()
        S = rng.choice(n, 12, replace=False)
        sub = (rng.random((12, 12)) < 0.9).astype(np.uint8); sub = np.triu(sub, 1); sub = sub + sub.T
        A[np.ix_(S, S)] = np.maximum(A[np.ix_(S, S)], sub)
        sets["planted"].append(A)
    return sets


def auroc(normal, anomal):
    s_n, s_a = np.asarray(normal), np.asarray(anomal)
    return float((s_a[:, None] < s_n[None, :]).mean() + 0.5 * (s_a[:, None] == s_n[None, :]).mean())


def conformal_p(calib, test):
    calib = np.asarray(calib)
    return np.array([(1 + (calib <= s).sum()) / (len(calib) + 1) for s in test])


# ----------------------------------------------------------------------------- commands
def cmd_detect(args, dev):
    model, cfg, run = load(args.models[0], dev)
    spec, d, sigma = cfg["dataset"], cfg["d"], float(cfg["train"]["sigma"])
    assert cfg.get("denoise") is None
    rng = np.random.default_rng(2026)
    calib = [make_graph(spec, rng)["A"] for _ in range(args.num)]
    normal = [make_graph(spec, rng)["A"] for _ in range(args.num)]
    sets = {"normal": normal, **anomaly_sets(spec, args.num, rng)}
    t0 = time.time()

    def score(graphs, tag):
        Xs = [ase(A, d)[0] for A in graphs]
        ll = loglik_batch(model, Xs, sigma, dev, args.steps, exact=False, probes=args.probes, seed=zlib.crc32(tag.encode()) % 1000)
        X = torch.as_tensor(np.stack(Xs), dtype=torch.float64)
        oc = orbit_correction(X).numpy()
        res = rdpg_residual_loglik(torch.as_tensor(np.stack(graphs)).double(), X).numpy()
        print(f"  scored {tag:13s} ({len(graphs)} graphs, {time.time() - t0:.0f}s)", flush=True)
        return {"latent": ll + oc, "residual": res, "total": ll + oc + res}

    S = {"calib": score(calib, "calib")}
    for k, v in sets.items():
        S[k] = score(v, k)
    # Mahalanobis baseline: mean/cov fitted on a SEPARATE set of normal graphs (fixed 2026-11-27: fitting on the
    # calibration graphs made their distances in-sample, broke exchangeability and inflated the FPR to 0.09)
    fit_rng = np.random.default_rng(9090)
    fit = [make_graph(spec, fit_rng)["A"] for _ in range(args.num)]
    F = {k: np.array([features(A) for A in v]) for k, v in [("calib", calib)] + list(sets.items())}
    Ffit = np.array([features(A) for A in fit])
    mu, C = Ffit.mean(0), np.cov(Ffit.T) + 1e-9 * np.eye(Ffit.shape[1])
    Ci = np.linalg.inv(C)
    for k in F:
        D = F[k] - mu
        S[k]["features"] = -np.sqrt(np.einsum("ij,jk,ik->i", D, Ci, D))
    kinds = ["latent", "residual", "total", "features"]
    res = {"run": run, "num": args.num, "probes": args.probes, "steps": args.steps,
           "fpr_normal_at_0.05": {k: float((conformal_p(S["calib"][k], S["normal"][k]) < 0.05).mean()) for k in kinds}}
    for a in sets:
        if a == "normal":
            continue
        res[a] = {k: {"auroc": auroc(S["normal"][k], S[a][k]),
                      "detected_at_0.05": float((conformal_p(S["calib"][k], S[a][k]) < 0.05).mean())} for k in kinds}
    res["score_stats"] = {a: {k: [float(np.mean(S[a][k])), float(np.std(S[a][k]))] for k in kinds} for a in S}
    os.makedirs(OUT, exist_ok=True)
    tag = run.replace("/", "_")
    json.dump(res, open(os.path.join(OUT, f"anomaly_{tag}.json"), "w"), indent=2)
    lines = [f"# Anomaly detection: {run} (n_graphs = {args.num} per set, Hutchinson probes = {args.probes}, "
             f"Euler steps = {args.steps})", "",
             "AUROC (normal test graphs vs anomalies; 0.5 = chance) / detection rate at conformal p < 0.05", "",
             "| anomaly | " + " | ".join(kinds) + " |", "|" + "---|" * (1 + len(kinds))]
    for a in [x for x in sets if x != "normal"]:
        lines.append(f"| {a} | " + " | ".join(f"{res[a][k]['auroc']:.3f} / {res[a][k]['detected_at_0.05']:.2f}"
                                             for k in kinds) + " |")
    lines.append("| (normal: false-positive rate at 0.05) | " + " | ".join(f"{res['fpr_normal_at_0.05'][k]:.2f}"
                                                                          for k in kinds) + " |")
    open(os.path.join(OUT, f"anomaly_{tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_gauge(args, dev):
    """Exact log p for X and for random gauges Pi X Q (same graphs). Equivariant models should agree up to
    float error (the Euler steps are themselves equivariant); a non-equivariant model need not.
    Gauge families: "eig" (block-diagonal: O(size) on each group of equal eigenvalues, the ambiguity eigh
    actually produces), "sign" (Q = random diagonal +-1, the only ambiguity eigh produces when the top-d
    eigenvalues are distinct, e.g. sbm2) and "haar" (Q Haar on O(d): repeated eigenvalues, or Prop. 1 in
    general). Rows are always randomly permuted. Models trained in the canonical gauge get canonicalized
    inputs (their intended pipeline), so sign flips are removed for them before scoring."""
    from asefm.data import canonicalize_signs
    out = {}
    for path in args.models:
        model, cfg, run = load(path, dev)
        spec, d, sigma = cfg["dataset"], cfg["d"], float(cfg["train"]["sigma"])
        prep = canonicalize_signs if cfg.get("gauge") == "canonical" else (lambda x: x)
        rng = np.random.default_rng(31)
        Xs = [ase(make_graph(spec, rng)["A"], d)[0] for _ in range(args.graphs)]
        base = loglik_batch(model, [prep(x) for x in Xs], sigma, dev, args.steps, exact=True, probes=1)
        between = float(np.std(base))
        out[run] = {"std_logp_across_graphs": between, "logp_mean": float(base.mean()),
                    "input_canonicalized": cfg.get("gauge") == "canonical"}
        # eigensolver gauge: blocks of (numerically) equal eigenvalues. Equal-size planted-partition SBMs have
        # eigenvalues (lambda_1, lambda_2 = ... = lambda_k): a sign on column 0 and O(k-1) on the rest.
        k = spec.get("k") if isinstance(spec.get("k"), int) else None
        groups = [1, d - 1] if (spec.get("type") == "sbm" and spec.get("sizes", "equal") == "equal" and k == d and d > 2) \
            else [1] * d
        for fam in args.families.split(","):
            gaps = []
            for _ in range(args.gauges):
                gX = []
                for X in Xs:
                    if fam == "sign":
                        Q = np.diag(rng.choice([-1.0, 1.0], d))
                    elif fam == "eig":
                        Q = np.zeros((d, d)); o = 0
                        for gsz in groups:
                            Q[o:o + gsz, o:o + gsz] = haar_orthogonal(gsz, rng) if gsz > 1 else rng.choice([-1.0, 1.0])
                            o += gsz
                    else:
                        Q = haar_orthogonal(d, rng)
                    Q = Q.astype(np.float32)
                    gX.append(prep(X[rng.permutation(len(X))] @ Q))
                gaps.append(loglik_batch(model, gX, sigma, dev, args.steps, exact=True, probes=1) - base)
            gaps = np.array(gaps)
            out[run][fam] = {"mean_abs_gap": float(np.abs(gaps).mean()), "max_abs_gap": float(np.abs(gaps).max()),
                             "gap_std_over_between_graph_std": float(gaps.std() / between)}
            print(f"{run:40s} [{fam:4s}] |gap| mean {out[run][fam]['mean_abs_gap']:9.3f} max "
                  f"{out[run][fam]['max_abs_gap']:9.3f}  std(log p) across graphs {between:8.2f}  "
                  f"gap std / that {out[run][fam]['gap_std_over_between_graph_std']:.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    name = args.out or "gauge_invariance.json"
    json.dump(out, open(os.path.join(OUT, name), "w"), indent=2)


def cmd_typical(args, dev):
    """Model-based calibration and the two-sided typicality test (2026-11-28).
    The latent score T = log p_flow(X_hat) + orbit correction is computed for (i) M samples X* drawn from the
    flow itself (Heun, 64 steps) -- the model's own null distribution of T, no normal data needed -- and
    (ii) the same calibration / normal / anomaly graph sets as `detect` (same RNG stream). Model samples and
    real graphs are scored with the identical backward procedure (Euler steps, Hutchinson probes), so
    integration and estimator error are part of the statistic on both sides.
    Rules: {conformal (calibration graphs), model (flow samples)} x {one-sided (low T), two-sided (both tails)};
    p-values (1 + #{null <= T}) / (N + 1); two-sided = min(1, 2 min(p_low, p_high)). Flag if p < alpha.
    Writes results/applications/typical_<run>.{json,md,npz} and a QQ/histogram plot in results/plots/."""
    from asefm.flow import sample
    model, cfg, run = load(args.models[0], dev)
    spec, d, sigma = cfg["dataset"], cfg["d"], float(cfg["train"]["sigma"])
    n = spec["n"] if isinstance(spec["n"], int) else None
    assert n is not None, "fixed-n datasets only"
    t0 = time.time()

    def latent(Xs, tag):
        ll = loglik_batch(model, Xs, sigma, dev, args.steps, exact=False, probes=args.probes,
                          seed=zlib.crc32(tag.encode()) % 1000)
        oc = orbit_correction(torch.as_tensor(np.stack(Xs), dtype=torch.float64)).numpy()
        print(f"  scored {tag:13s} ({len(Xs)}, {time.time() - t0:.0f}s)", flush=True)
        return ll + oc

    g = np.random.default_rng(777)
    Xstar = []
    for i in range(0, args.samples, 32):
        X, _ = sample(model, n, d, min(32, args.samples - i), sigma, steps=64, device=dev,
                      seed=int(g.integers(1 << 30)))
        Xstar += list(X.float().cpu().numpy())
    S = {"model_null": latent(Xstar, "model_null")}
    rng = np.random.default_rng(2026)                       # same stream as cmd_detect
    calib = [make_graph(spec, rng)["A"] for _ in range(args.num)]
    normal = [make_graph(spec, rng)["A"] for _ in range(args.num)]
    sets = {"normal": normal, **anomaly_sets(spec, args.num, rng)}
    S["calib"] = latent([ase(A, d)[0] for A in calib], "calib")
    for k, v in sets.items():
        S[k] = latent([ase(A, d)[0] for A in v], k)

    def pvals(null, x, two):
        null = np.sort(null); N = len(null)
        lo = (1 + np.searchsorted(null, x, side="right")) / (N + 1)
        hi = (1 + N - np.searchsorted(null, x, side="left")) / (N + 1)
        return np.minimum(1, 2 * np.minimum(lo, hi)) if two else lo

    rules = {f"{src}_{side}": (S["calib"] if src == "conformal" else S["model_null"], side == "two")
             for src in ["conformal", "model"] for side in ["one", "two"]}
    res = {"run": run, "samples": args.samples, "num": args.num, "alpha": args.alpha, "probes": args.probes,
           "steps": args.steps, "time_s": None,
           "null_compare": {"model_mean": float(S["model_null"].mean()), "model_std": float(S["model_null"].std()),
                            "calib_mean": float(S["calib"].mean()), "calib_std": float(S["calib"].std())}}
    from scipy.stats import ks_2samp
    ks = ks_2samp(S["model_null"], S["calib"])
    res["null_compare"].update(ks_stat=float(ks.statistic), ks_p=float(ks.pvalue))
    for name, (null, two) in rules.items():
        r = {"fpr_normal": float((pvals(null, S["normal"], two) < args.alpha).mean())}
        for a in sets:
            if a != "normal":
                r[a] = float((pvals(null, S[a], two) < args.alpha).mean())
        res[name] = r
    res["time_s"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    tag = run.replace("/", "_")
    np.savez(os.path.join(OUT, f"typical_{tag}.npz"), **{k: np.asarray(v) for k, v in S.items()})
    json.dump(res, open(os.path.join(OUT, f"typical_{tag}.json"), "w"), indent=2)
    nc = res["null_compare"]
    lines = [f"# Model-based calibration / typicality: {run}", "",
             f"Latent score null: flow samples mean {nc['model_mean']:.1f} ± {nc['model_std']:.1f}; real calibration "
             f"graphs {nc['calib_mean']:.1f} ± {nc['calib_std']:.1f}; KS {nc['ks_stat']:.3f} (p = {nc['ks_p']:.2g}).", "",
             f"Rate of graphs flagged at alpha = {args.alpha} (normal row = false-positive rate):", "",
             "| set | " + " | ".join(rules) + " |", "|" + "---|" * (1 + len(rules))]
    lines.append("| normal (FPR) | " + " | ".join(f"{res[r]['fpr_normal']:.3f}" for r in rules) + " |")
    for a in [x for x in sets if x != "normal"]:
        lines.append(f"| {a} | " + " | ".join(f"{res[r][a]:.2f}" for r in rules) + " |")
    open(os.path.join(OUT, f"typical_{tag}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    shown = ["model_null", "calib", "er", "pin_high", "dcsbm", "planted"]   # range from the plotted sets only
    bins = np.linspace(min(S[k].min() for k in shown), max(S[k].max() for k in shown), 60)
    ax = axes[0]
    ax.hist(S["model_null"], bins=bins, density=True, histtype="step", lw=2, color="#257de0", label="flow samples (model null)")
    ax.hist(S["calib"], bins=bins, density=True, histtype="step", lw=2, color="#222222", label="real normal graphs (calibration)")
    for a, c in [("er", "#f47230"), ("pin_high", "#00b894"), ("dcsbm", "#6a4ce2"), ("planted", "#ec4647")]:
        ax.hist(S[a], bins=bins, density=True, histtype="step", lw=1.5, color=c, label=a)
    ax.set_xlabel("latent score log p + orbit correction"); ax.set_ylabel("density"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("score distributions", fontsize=10)
    ax = axes[1]
    q = np.linspace(0.01, 0.99, 99)
    ax.plot(np.quantile(S["model_null"], q), np.quantile(S["calib"], q), "o", ms=3, color="#257de0")
    lo_, hi_ = np.quantile(S["calib"], [0.01, 0.99])
    ax.plot([lo_, hi_], [lo_, hi_], color="#999999", lw=1, ls="--")
    ax.set_xlabel("model-null quantiles"); ax.set_ylabel("calibration-graph quantiles")
    ax.set_title(f"QQ: model null vs real normal graphs (KS {nc['ks_stat']:.2f})", fontsize=10)
    for a_ in axes:
        a_.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle(f"{run}: can the flow calibrate its own anomaly threshold?", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "plots", f"typical_{tag}.png"), dpi=130)


def cmd_hutch(args, dev):
    """Hutchinson (8 and 32 probes) vs exact divergence on the same normal graphs."""
    model, cfg, run = load(args.models[0], dev)
    rng = np.random.default_rng(5)
    Xs = [ase(make_graph(cfg["dataset"], rng)["A"], cfg["d"])[0] for _ in range(args.graphs)]
    sigma = float(cfg["train"]["sigma"])
    ex = loglik_batch(model, Xs, sigma, dev, args.steps, exact=True, probes=1)
    res = {"exact_std_across_graphs": float(ex.std())}
    for p in [8, 32]:
        h = loglik_batch(model, Xs, sigma, dev, args.steps, exact=False, probes=p, seed=p)
        res[f"probes{p}"] = {"rmse_vs_exact": float(np.sqrt(np.mean((h - ex) ** 2))),
                             "corr_with_exact": float(np.corrcoef(h, ex)[0, 1])}
        print(f"probes {p}: rmse vs exact {res[f'probes{p}']['rmse_vs_exact']:.2f}, corr "
              f"{res[f'probes{p}']['corr_with_exact']:.4f}; std of exact log p across graphs {ex.std():.2f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"hutch_{run.replace('/', '_')}.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detect", "gauge", "hutch", "typical"])
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num", type=int, default=128)
    ap.add_argument("--graphs", type=int, default=8)
    ap.add_argument("--gauges", type=int, default=3)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--families", default="sign,haar", help="gauge families: sign, eig, haar")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    dev = torch.device(args.device)
    {"detect": cmd_detect, "gauge": cmd_gauge, "hutch": cmd_hutch, "typical": cmd_typical}[args.cmd](args, dev)


if __name__ == "__main__":
    main()
