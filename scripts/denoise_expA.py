"""Denoising track, Experiment A (DENOISING_PLAN.md section 3): posterior mean vs posterior sample, no retraining.

    python scripts/denoise_expA.py <part> --dataset dcsbm2 [--device cuda:0]
parts:
  jac    probe vs exact J_ii on 16 graphs (R = 8, 32)
  eps    eps in {0.05, 0.1, 0.2, 0.3} on 32 VALIDATION graphs: Use-1 P error of the mean; Use-2 dispersion
         (signal_ratio, or degree-variance ratio of resampled graphs where the true signal is 0) of the sample and
         matched decoders; clipping statistics. Chooses eps_use1 (min P error) and eps_use2 (dispersion closest to 1)
  use1   64 TEST graphs at eps_use1: ase, one-step MLE (no prior), mean, sample, ablations (S from the mean; S x0.5,
         x2); p_err, ARI, mean-degree bias, signal_ratio of the estimated P vs the true P, within-block CV
  use2   512 flow samples (Heun, NFE 128) decoded {raw, mean, sample, avg4 (mean of 4 samples), matched (ODE stopped
         at t* = 1 - eps, Y = X_t*/t*)} + ablations at eps_use2 (S-only covariance; S x0.5, x2; S from the mean),
         and {mean, sample, matched} at every eps; Bernoulli decoding; vs 512 test graphs (same sets as run.py)
  clt    (b) bootstrap S (B = 200 resamples from the denoised P, ASE, Procrustes to the denoised latents) on 32 test
         graphs: tr(S_boot)/tr(S_CLT) and the mean decoder rerun with S_boot; (c) Q-Q of whitened ASE residuals
         from graphs resampled from the TRUE P (no flow involved)
Models: results/denoise/<ds>_design_a_independent_tunif_s0 (independent coupling, uniform t).
Writes results/denoising/expA_<part>_<ds>.{json,md} (+ plots for clt).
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
from anomaly import load  # noqa: E402
from asefm.data import ase, make_dataset, make_graph, sample_from_P  # noqa: E402
from asefm.metrics import (degree_variance_decomposition, estimate_blocks, mmd_ratios,  # noqa: E402
                           within_block_cv)
from posterior import clt_cov_divergence, denoiser_jacobian_blocks, draw, one_step_mle, posterior  # noqa: E402
from tweedie import clt_cov  # noqa: E402

OUT = os.path.join(ROOT, "results", "denoising")
EPS = [0.05, 0.1, 0.2, 0.3]
VAL_SEED, TEST_SEED = 7101, 7202
FAST = {"jac_mode": "probe", "probes": 32}   # Use 2 only (512 graphs); validated in part jac


FLOW_RUN = os.environ.get("FLOW_RUN", "tunif")   # which flow to load: tunif (default) or tlate (late-time training)


def setup(ds, dev):
    r = os.path.join(ROOT, "results", "denoise", f"{ds}_design_a_independent_{FLOW_RUN}_s0")
    model, cfg, run = load(os.path.join(r, "model.pt"), dev)
    sigma = json.load(open(os.path.join(r, "metrics.json")))["sigma"]
    return model, cfg, sigma, run


def graphs(spec, num, seed):
    rng = np.random.default_rng(seed)
    return [make_graph(spec, rng) for _ in range(num)]


def Pof(X):
    return np.clip(X @ X.T, 0, 1)


def use1_metrics(Xs, gs, d, rng):
    """Per-graph estimate quality against the true P (DENOISING_PLAN.md metric 4)."""
    from scipy.cluster.vq import kmeans2
    from sklearn.metrics import adjusted_rand_score
    out = {k: [] for k in ["p_err", "ari", "deg_mean_bias", "signal_ratio", "signal_abs", "cv_ratio"]}
    for X, g in zip(Xs, gs):
        P = g["P"].astype(np.float64); n = len(P); off = ~np.eye(n, dtype=bool); k = g["meta"]["k"]
        Pt = Pof(X)
        out["p_err"].append(np.linalg.norm((Pt - P)[off]) / np.linalg.norm(P[off]))
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        _, lab = kmeans2(Xn, k, seed=0, minit="++")
        out["ari"].append(adjusted_rand_score(g["labels"], lab))
        Pz, Ptz = P.copy(), Pt.copy(); np.fill_diagonal(Pz, 0); np.fill_diagonal(Ptz, 0)
        out["deg_mean_bias"].append(Ptz.sum(1).mean() / Pz.sum(1).mean() - 1)
        dec = degree_variance_decomposition([Pt], [P])
        out["signal_ratio"].append(dec["signal_ratio"]); out["signal_abs"].append(dec["degvar_signal_gen"])
        cv_t = within_block_cv(P, g["labels"])
        out["cv_ratio"].append(within_block_cv(Pt, g["labels"]) / cv_t if cv_t > 1e-9 else np.nan)
    return {m: [float(np.nanmean(v)), float(np.nanstd(v))] if not np.all(np.isnan(v)) else [float("nan")] * 2
            for m, v in out.items()}


def dispersion(Xs, gs, rng):
    """Use-2-style dispersion on real graphs: signal_ratio (NaN on SBMs) and the degree-variance ratio of a graph
    resampled from the decoded P to one sampled from the true P."""
    sig, dv, sg, st = [], [], [], []
    for X, g in zip(Xs, gs):
        Pt = Pof(X)
        dec = degree_variance_decomposition([Pt], [g["P"]])
        sig.append(dec["signal_ratio"]); sg.append(dec["degvar_signal_gen"]); st.append(dec["degvar_signal_test"])
        dv.append(np.mean([sample_from_P(Pt, rng).sum(1).var() for _ in range(3)])
                  / np.mean([sample_from_P(g["P"], rng).sum(1).var() for _ in range(3)]))
    s = float(np.nanmean(sig)) if not np.all(np.isnan(sig)) else float("nan")
    # signal_ratio = RATIO OF MEANS over graphs (fixed 2026-12-01: the mean of per-graph ratios, kept as
    # signal_ratio_pergraph, explodes on mmsb3 where some graphs have almost no true signal)
    pooled = float(np.mean(sg) / np.mean(st)) if np.mean(st) > 1e-6 else float("nan")
    return {"signal_ratio": pooled, "signal_ratio_pergraph": s, "deg_var_ratio": float(np.mean(dv))}


def write(name, res, lines):
    os.makedirs(OUT, exist_ok=True)
    if FLOW_RUN != "tunif":
        name = f"{name}_{FLOW_RUN}"                  # never overwrite the default flow's results
    json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=2, default=float)
    open(os.path.join(OUT, name + ".md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


# ----------------------------------------------------------------------------------------------------- parts
def part_jac(ds, dev):
    model, cfg, sigma, run = setup(ds, dev)
    d = cfg["d"]; gs = graphs(cfg["dataset"], 16, VAL_SEED)
    Y = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    res = {"run": run}
    lines = [f"# Experiment A, Jacobian blocks: {ds}", "", "| eps | R | rel. error of probed J_ii | time exact / probe (s) |",
             "|---|---|---|---|"]
    for eps in [0.1, 0.2]:
        t0 = time.time(); _, J = denoiser_jacobian_blocks(model, Y, eps, dev, "exact"); te = time.time() - t0
        for R in [8, 32]:
            t0 = time.time(); _, Jp = denoiser_jacobian_blocks(model, Y, eps, dev, "probe", probes=R)
            err = float(np.linalg.norm(Jp - J) / np.linalg.norm(J))
            res[f"eps{eps}_R{R}"] = {"rel_err": err, "t_exact": te, "t_probe": time.time() - t0}
            lines.append(f"| {eps} | {R} | {err:.4f} | {te:.1f} / {time.time() - t0:.1f} |")
    write(f"expA_jac_{ds}", res, lines)


def part_eps(ds, dev):
    model, cfg, sigma, run = setup(ds, dev)
    d = cfg["d"]; gs = graphs(cfg["dataset"], 32, VAL_SEED)
    Y = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    rng = np.random.default_rng(1)
    res = {"run": run, "eps": {}}
    lines = [f"# Experiment A, eps selection on 32 validation graphs: {ds}", "",
             "Use 1: P error of the mean. Use 2: dispersion of decoded real graphs (signal_ratio; deg_var_ratio of a "
             "graph resampled from the decoded P vs from the true P). Clipping: fraction of nodes with negative / "
             "over-cap eigenvalues, mean clipped magnitude (relative to the cap).", "",
             "| eps | tau^2/s^2 | P err: ase / mean | signal ratio: raw / mean / sample / matched | deg_var ratio: raw / mean / sample / matched | clip neg / over / mag (sample) |",
             "|---|---|---|---|---|---|"]
    base = use1_metrics(list(Y), gs, d, rng)
    disp_raw = dispersion(list(Y), gs, rng)
    s2 = float(np.mean([np.trace(clt_cov(y), axis1=1, axis2=2).mean() / d for y in Y]))
    for eps in EPS:
        p = posterior(model, Y, eps, sigma, dev)
        Xs = draw(p, rng)[0]
        tau2 = p["tau2"]
        Ym = Y + rng.normal(size=Y.shape) * np.sqrt(tau2)
        pm = posterior(model, Ym, eps, sigma, dev)
        Xm = draw(pm, rng)[0]
        u1 = use1_metrics(list(p["mean"]), gs, d, rng)
        dm, ds_, dmt = dispersion(list(p["mean"]), gs, rng), dispersion(list(Xs), gs, rng), dispersion(list(Xm), gs, rng)
        res["eps"][str(eps)] = {"tau2_over_s2": tau2 / s2, "p_err_mean": u1["p_err"], "ari_mean": u1["ari"],
                                "disp": {"raw": disp_raw, "mean": dm, "sample": ds_, "matched": dmt},
                                "clip_sample": {k: p[k] for k in p if k.startswith("clip")},
                                "clip_matched": {k: pm[k] for k in pm if k.startswith("clip")}}
        f = lambda key: " / ".join(f"{x[key]:.3f}" for x in [disp_raw, dm, ds_, dmt])
        lines.append(f"| {eps} | {tau2 / s2:.2f} | {base['p_err'][0]:.4f} / {u1['p_err'][0]:.4f} | {f('signal_ratio')} | "
                     f"{f('deg_var_ratio')} | {p['clip_neg_frac']:.2f} / {p['clip_over_frac']:.2f} / {p['clip_mag_mean']:.2f} |")
    e1 = min(EPS, key=lambda e: res["eps"][str(e)]["p_err_mean"][0])
    key = "signal_ratio" if not np.isnan(disp_raw["signal_ratio"]) else "deg_var_ratio"
    e2 = min(EPS, key=lambda e: abs(res["eps"][str(e)]["disp"]["sample"][key] - 1))
    e2m = min(EPS, key=lambda e: abs(res["eps"][str(e)]["disp"]["matched"][key] - 1))
    res.update(eps_use1=e1, eps_use2=e2, eps_use2_matched=e2m, use2_criterion=key, ase_p_err=base["p_err"])
    lines += ["", f"Chosen: eps_use1 = {e1} (min P error of the mean); eps_use2 = {e2} for 'sample', {e2m} for 'matched' "
              f"({key} closest to 1)."]
    write(f"expA_eps_{ds}{TAG}", res, lines)


TAG = os.environ.get("EXPA_TAG", "")      # output-name suffix for reruns (never overwrite results)


def chosen(ds):
    return json.load(open(os.path.join(OUT, f"expA_eps_{ds}.json")))


def part_use1(ds, dev):
    model, cfg, sigma, run = setup(ds, dev)
    d = cfg["d"]; gs = graphs(cfg["dataset"], 64, TEST_SEED)
    Y = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    eps = chosen(ds)["eps_use1"]
    rng = np.random.default_rng(2)
    p = posterior(model, Y, eps, sigma, dev)
    S_from_mean = np.stack([clt_cov(m) for m in p["mean"]])
    p_rm = posterior(model, Y, eps, sigma, dev, S=S_from_mean)
    meths = {"ase": Y, "one_step_mle": np.stack([one_step_mle(y, g["A"].astype(np.float64)) for y, g in zip(Y, gs)]),
             "mean": p["mean"], "sample": draw(p, rng)[0], "mean_S_from_mean": p_rm["mean"],
             "mean_S_x0.5": posterior(model, Y, eps, sigma, dev, S_scale=0.5, need_cov=False)["mean"],
             "mean_S_x2": posterior(model, Y, eps, sigma, dev, S_scale=2.0, need_cov=False)["mean"]}
    res = {"run": run, "eps": eps, "methods": {}}
    lines = [f"# Experiment A, Use 1 (one observed graph): {ds}, 64 test graphs, eps = {eps}", "",
             "| method | P error | ARI | mean-degree bias | signal_ratio (est. vs true P) | signal (abs) | within-block CV ratio |",
             "|---|---|---|---|---|---|---|"]
    for k, X in meths.items():
        m = use1_metrics(list(X), gs, d, rng)
        res["methods"][k] = m
        lines.append(f"| {k} | {m['p_err'][0]:.4f} ± {m['p_err'][1]:.4f} | {m['ari'][0]:.3f} | {m['deg_mean_bias'][0]:+.4f} | "
                     f"{m['signal_ratio'][0]:.3f} | {m['signal_abs'][0]:.2f} | {m['cv_ratio'][0]:.3f} |")
    write(f"expA_use1_{ds}", res, lines)


def flow_samples(model, n, d, num, sigma, dev, seed, t_stop=1.0, steps=64):
    """Heun from N(0, sigma^2) to t_stop with `steps` steps over [0, t_stop]; returns X_{t_stop}."""
    g = torch.Generator(device=dev); g.manual_seed(seed)
    out = []
    for i in range(0, num, 32):
        b = min(32, num - i)
        X = sigma * torch.randn(b, n, d, device=dev, generator=g)
        ts = torch.linspace(0, t_stop, steps + 1, device=dev)
        with torch.no_grad():
            for k in range(steps):
                t0, t1 = ts[k], ts[k + 1]; dt = t1 - t0
                v0 = model(X, t0.expand(b)); Xp = X + dt * v0
                X = X + 0.5 * dt * (v0 + model(Xp, t1.expand(b)))
        out.append(X.double().cpu().numpy())
    return np.concatenate(out)


def use2_eval(Xs, test, train_g, test_P, k, rng):
    gen = [sample_from_P(Pof(x), rng) for x in Xs]
    m = mmd_ratios(gen, [it["A"] for it in test], train_g, unbiased=True)
    m.update(degree_variance_decomposition([Pof(x) for x in Xs], test_P))
    # within-block CV with estimated blocks (k-means on latents), gen vs test (test: true P, blocks from its ASE)
    cv_g = np.mean([within_block_cv(Pof(x), estimate_blocks(x, k)) for x in Xs[:128]])
    cv_t = np.mean([within_block_cv(P, estimate_blocks(it["X"], k)) for P, it in zip(test_P[:128], test[:128])])
    m.update(cv_gen=float(cv_g), cv_test=float(cv_t), cv_ratio=float(cv_g / cv_t) if cv_t > 1e-9 else float("nan"))
    return m


def part_use2(ds, dev, num=512):
    model, cfg, sigma, run = setup(ds, dev)
    d, seed = cfg["d"], cfg["seed"]
    ch = chosen(ds); e2 = ch["eps_use2"]
    train = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=seed, gauge=cfg.get("gauge", "raw"))
    test = make_dataset(cfg["dataset"], d, num, seed=seed + 10_000, gauge="raw", keep_P=True)
    n = train[0]["A"].shape[0]; k = cfg["dataset"]["k"]
    train_g, test_P = [it["A"] for it in train], [it["P"] for it in test]
    X1 = flow_samples(model, n, d, num, sigma, dev, seed=seed + 1)
    dec = {"raw": X1}
    rng = np.random.default_rng(3)
    for eps in EPS:
        p = posterior(model, X1, eps, sigma, dev, **FAST)
        dec[f"mean_eps{eps}"] = p["mean"]
        dec[f"sample_eps{eps}"] = draw(p, rng)[0]
        t = 1 - eps
        Yt = flow_samples(model, n, d, num, sigma, dev, seed=seed + 1, t_stop=t, steps=max(8, round(64 * t))) / t
        dec[f"matched_eps{eps}"] = draw(posterior(model, Yt, eps, sigma, dev, **FAST), rng)[0]
        if eps == e2:
            dec["avg4"] = np.mean(draw(p, rng, 4), 0)
            dec["sample_Sonly"] = draw(posterior(model, X1, eps, sigma, dev, **FAST, cov_with="S"), rng)[0]
            dec["sample_S_x0.5"] = draw(posterior(model, X1, eps, sigma, dev, **FAST, S_scale=0.5), rng)[0]
            dec["sample_S_x2"] = draw(posterior(model, X1, eps, sigma, dev, **FAST, S_scale=2.0), rng)[0]
            Sm = np.stack([clt_cov(m) for m in p["mean"]])
            dec["sample_S_from_mean"] = draw(posterior(model, X1, eps, sigma, dev, **FAST, S=Sm), rng)[0]
    res = {"run": run, "eps_use2": e2, "decoders": {}}
    lines = [f"# Experiment A, Use 2 (generation): {ds}, 512 flow samples (NFE 128), eps_use2 = {e2} (ablations at this eps)",
             "", "| decoder | deg_var_ratio | signal_ratio | signal gen/test | bern ratio | within-block CV ratio | MMD ratio avg | unbiased MMD excess |",
             "|---|---|---|---|---|---|---|---|"]
    for name, Xs in dec.items():
        m = use2_eval(Xs, test, train_g, test_P, k, np.random.default_rng(5))
        res["decoders"][name] = m
        lines.append(f"| {name} | {m['deg_var_ratio']:.3f} | {m['signal_ratio']:.3f} | {m['degvar_signal_gen']:.2f}/{m['degvar_signal_test']:.2f} | "
                     f"{m['degvar_bern_ratio']:.3f} | {m['cv_ratio']:.3f} | {m['mmd_ratio_avg']:.2f} | {m['mmd_u_excess_avg']:.4f} |")
        print(lines[-1], flush=True)
    # reference: test graphs vs themselves is trivial; empirical-baseline reference = training latents replayed
    write(f"expA_use2_{ds}", res, lines)


def part_clt(ds, dev, B=200, num=32):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    model, cfg, sigma, run = setup(ds, dev)
    d = cfg["d"]; gs = graphs(cfg["dataset"], num, TEST_SEED)
    eps = chosen(ds)["eps_use1"]
    Y = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    p = posterior(model, Y, eps, sigma, dev, need_cov=False)
    rng = np.random.default_rng(4)
    ratios, S_boot = [], []
    for m in p["mean"]:
        Ph = Pof(m)
        R = []
        for _ in range(B):
            Xb = ase(sample_from_P(Ph, rng), d)[0].astype(np.float64)
            U, _, Vt = np.linalg.svd(Xb.T @ m)
            R.append(Xb @ (U @ Vt) - m)
        R = np.stack(R)                                               # (B, n, d)
        Sb = np.einsum("bni,bnj->nij", R - R.mean(0), R - R.mean(0)) / (B - 1)
        Sc = clt_cov(m)
        ratios.append(np.trace(Sb, axis1=1, axis2=2) / np.trace(Sc, axis1=1, axis2=2))
        S_boot.append(Sb)
    S_boot = np.stack(S_boot)
    p_boot = posterior(model, Y, eps, sigma, dev, S=S_boot, need_cov=False)
    rq = np.concatenate(ratios)
    u_clt = use1_metrics(list(p["mean"]), gs, d, rng); u_boot = use1_metrics(list(p_boot["mean"]), gs, d, rng)
    # (c) Gaussianity of whitened residuals, graphs resampled from the TRUE P, aligned to the true latents
    W = []
    for g in gs[:8]:
        Xt = ase(g["P"].astype(np.float64), d)[0].astype(np.float64)
        Sc = clt_cov(Xt); Li = np.linalg.inv(np.linalg.cholesky(Sc))
        for _ in range(25):
            Xb = ase(sample_from_P(g["P"], rng), d)[0].astype(np.float64)
            U, _, Vt = np.linalg.svd(Xb.T @ Xt)
            W.append(np.einsum("nij,nj->ni", Li, Xb @ (U @ Vt) - Xt).ravel())
    W = np.concatenate(W)
    fig, ax = plt.subplots(figsize=(4, 4))
    (osm, osr), _ = stats.probplot(W, dist="norm")
    ax.plot(osm[::50], osr[::50], ".", ms=2); ax.plot([-4, 4], [-4, 4], "k--", lw=0.8)
    ax.set_title(f"{ds}: whitened ASE residuals\n(sd {W.std():.2f}, kurtosis {stats.kurtosis(W):.2f})", fontsize=9)
    ax.set_xlabel("normal quantiles"); ax.set_ylabel("residual quantiles")
    os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)
    fig.savefig(os.path.join(OUT, "plots", f"qq_{ds}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    res = {"run": run, "eps": eps, "tr_ratio_boot_over_clt": [float(np.mean(rq)), float(np.median(rq)), float(np.percentile(rq, 10)),
                                                             float(np.percentile(rq, 90))],
           "use1_mean_S_clt": u_clt, "use1_mean_S_boot": u_boot,
           "whitened_resid": {"sd": float(W.std()), "skew": float(stats.skew(W)), "excess_kurtosis": float(stats.kurtosis(W))}}
    lines = [f"# Experiment A, CLT checks: {ds} (eps {eps}, {num} test graphs, B = {B})", "",
             f"tr(S_boot)/tr(S_CLT) per node: mean {res['tr_ratio_boot_over_clt'][0]:.3f}, median {res['tr_ratio_boot_over_clt'][1]:.3f}, "
             f"10-90% [{res['tr_ratio_boot_over_clt'][2]:.3f}, {res['tr_ratio_boot_over_clt'][3]:.3f}]", "",
             f"Use-1 mean decoder: P error {u_clt['p_err'][0]:.4f} (S_CLT) vs {u_boot['p_err'][0]:.4f} (S_boot); "
             f"ARI {u_clt['ari'][0]:.3f} vs {u_boot['ari'][0]:.3f}", "",
             f"Whitened residuals (true P, 8 graphs x 25 resamples): sd {W.std():.3f} (1 if S_CLT is right), skew "
             f"{res['whitened_resid']['skew']:.3f}, excess kurtosis {res['whitened_resid']['excess_kurtosis']:.3f}; "
             f"Q-Q plot results/denoising/plots/qq_{ds}.png"]
    write(f"expA_clt_{ds}", res, lines)


def part_hetero(ds, dev, num=512):
    """Heteroscedastic Tweedie (added 2026-12-01): the ASE noise covariance S(x) depends on the clean point, and the
    first-order posterior mean is then y + S grad log p(y) + div S(y); the decoders above omit div S. Use 1 (64 test
    graphs, eps_use1) and Use 2 (same 512 flow samples as part use2, eps_use2): mean / sample / matched with
    div S added (S and div S plug-in at the input; '_at_mean' variants re-evaluate both at the posterior mean)."""
    model, cfg, sigma, run = setup(ds, dev)
    d, seed = cfg["d"], cfg["seed"]
    ch = chosen(ds); e1, e2 = ch["eps_use1"], ch["eps_use2"]
    res = {"run": run, "eps_use1": e1, "eps_use2": e2, "use1": {}, "use2": {}}
    divS = lambda Xs: np.stack([clt_cov_divergence(x) for x in Xs])
    # ---- Use 1
    gs = graphs(cfg["dataset"], 64, TEST_SEED)
    Y = np.stack([ase(g["A"], d)[0] for g in gs]).astype(np.float64)
    rng = np.random.default_rng(2)
    p = posterior(model, Y, e1, sigma, dev)
    Sm = np.stack([clt_cov(m) for m in p["mean"]])
    pm = posterior(model, Y, e1, sigma, dev, S=Sm, need_cov=False)
    meths = {"mean": p["mean"], "mean+divS": p["mean"] + divS(Y),
             "mean+divS_at_mean": pm["mean"] + divS(p["mean"]),
             "sample+divS": draw(p, rng)[0] + divS(Y)}
    lines = [f"# Experiment A, heteroscedastic Tweedie term: {ds}", "",
             f"## Use 1 (64 test graphs, eps {e1})", "",
             "| method | P error | ARI | mean-degree bias | signal (abs) | within-block CV ratio |", "|---|---|---|---|---|---|"]
    for k, X in meths.items():
        m = use1_metrics(list(X), gs, d, rng); res["use1"][k] = m
        lines.append(f"| {k} | {m['p_err'][0]:.4f} | {m['ari'][0]:.3f} | {m['deg_mean_bias'][0]:+.4f} | "
                     f"{m['signal_abs'][0]:.2f} | {m['cv_ratio'][0]:.3f} |")
    # ---- Use 2
    train = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=seed, gauge=cfg.get("gauge", "raw"))
    test = make_dataset(cfg["dataset"], d, num, seed=seed + 10_000, gauge="raw", keep_P=True)
    n = train[0]["A"].shape[0]; k = cfg["dataset"]["k"]
    train_g, test_P = [it["A"] for it in train], [it["P"] for it in test]
    X1 = flow_samples(model, n, d, num, sigma, dev, seed=seed + 1)
    rng = np.random.default_rng(3)
    p = posterior(model, X1, e2, sigma, dev, **FAST)
    t = 1 - e2
    Yt = flow_samples(model, n, d, num, sigma, dev, seed=seed + 1, t_stop=t, steps=max(8, round(64 * t))) / t
    dec = {"mean+divS": p["mean"] + divS(X1), "sample+divS": draw(p, rng)[0] + divS(X1),
           "matched+divS": draw(posterior(model, Yt, e2, sigma, dev, **FAST), rng)[0] + divS(Yt)}
    lines += ["", f"## Use 2 (512 flow samples, eps {e2}; compare with expA_use2_{ds}.md)", "",
              "| decoder | deg_var_ratio | signal_ratio | signal gen/test | bern ratio | deg mean gen/test | MMD ratio avg | unbiased MMD excess |",
              "|---|---|---|---|---|---|---|---|"]
    for name, Xs in dec.items():
        m = use2_eval(Xs, test, train_g, test_P, k, np.random.default_rng(5)); res["use2"][name] = m
        lines.append(f"| {name} | {m['deg_var_ratio']:.3f} | {m['signal_ratio']:.3f} | {m['degvar_signal_gen']:.2f}/{m['degvar_signal_test']:.2f} | "
                     f"{m['degvar_bern_ratio']:.3f} | {m['deg_mean_gen']:.1f}/{m['deg_mean_test']:.1f} | {m['mmd_ratio_avg']:.2f} | {m['mmd_u_excess_avg']:.4f} |")
    write(f"expA_hetero_{ds}", res, lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["jac", "eps", "use1", "use2", "clt", "hetero"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    {"jac": part_jac, "eps": part_eps, "use1": part_use1, "use2": part_use2, "clt": part_clt,
     "hetero": part_hetero}[a.part](a.dataset, dev)


if __name__ == "__main__":
    main()
