"""Identity vs anonymous flows on real aligned populations (2026-12-02).

    python scripts/real_identity_eval.py --data abide_d4|abide_d6|taxi100|taxi80 [--device cuda:0]

Models: the anonymous real run (results/real/<run>_s0) and its identity twin (<run>_ids_s0), identical except for the
identity embedding. Noise covariance c * S_CLT (c = 2.44 / 1.92 for ABIDE d4 / d6, calibrated on training subjects,
results/real/noise_calibration.json; c = 1 for taxi). Divergence term: off for ABIDE (the decoder ablation showed it
over-corrects there), on for taxi.

G. Generation. 512 graphs per flow and decoder against the held-out graphs (ABIDE: test controls; taxi: held-out weeks):
   raw; posterior sample at t = 1; matched sample (ODE stopped at t* = 1 - eps); GMM soft (c S) on the raw samples.
   eps per flow chosen on 64 TRAINING graphs (resampled / observed degree variance closest to 1, as in
   real_eval_variants.py). Metrics: node-aligned (mean adjacency error, per-node mean-degree correlation and error),
   permutation-invariant MMD ratio, modularity and within/between contrast. References: training graphs (population
   noise floor: different subjects or days) and the empirical baseline (training ASEs resampled).
D. Denoising one graph, judged against a held-out realization of the same graph. ABIDE: each subject's scan split into
   interleaved halves (blocks of 10 time points, as in real_splithalf.py), one graph per half at the same density.
   Taxi: each day's trips split at random into two halves (binomial thinning of the counts), edges with >= k trips per
   half. Estimate P from half 1 and score how well it ranks the edges of half 2 (AUC, average precision), and vice
   versa. Estimators: half 1 itself; ASE; GMM soft; anonymous and identity flow posterior means (eps chosen on 32
   training subjects / days by AUC); and the training-population edge frequency, which uses no information about this
   subject or day. Caveat: the halves are noisier than (ABIDE) or sparser than (taxi) the graphs the flows were trained on.
Writes results/real/identity_<data>.{json,md}.
"""
import argparse
import datetime
import json
import os
import sys
import zipfile

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anomaly import load  # noqa: E402
from asefm.data import ase, make_dataset, sample_from_P  # noqa: E402
from asefm.metrics import mmd_ratios  # noqa: E402
from denoise_expA import FAST, Pof, flow_samples  # noqa: E402
from denoise_flow_vs_gmm import gmm_all  # noqa: E402
from posterior import clt_cov_divergence, draw, posterior  # noqa: E402
from real_eval import summarize  # noqa: E402

EPS = [0.02, 0.05, 0.1, 0.2, 0.3]
CAL = json.load(open(os.path.join(ROOT, "results", "real", "noise_calibration.json")))
DATA = {"abide_d4": ("abide_dens0.1_d4", CAL["d4"]["c"], False), "abide_d6": ("abide_dens0.1_d6", CAL["d6"]["c"], False),
        "taxi100": ("taxi_green_boro_top100_k1_d3", 1.0, True), "taxi80": ("taxi_green_boro_skip20_top80_k2_d3", 1.0, True)}
_cal2 = os.path.join(ROOT, "results", "real", "noise_calibration_d8_d12.json")   # larger d on ABIDE (2026-12-03)
if os.path.exists(_cal2):
    for _d, _v in json.load(open(_cal2)).items():
        DATA[f"abide_{_d}"] = (f"abide_dens0.1_{_d}", _v["c"], False)
DATA.setdefault("abidesyn_d8", ("abidesyn_d8", 1.0, False))   # 2026-12-10: semi-synthetic ABIDE (theory holds exactly)
DATA.setdefault("abide_d7", ("abide_dens0.1_d7", 1.0, False))   # 2026-12-10: d from the noise-ratio rule; no calibration (CLT, c = 1)


# ---------------------------------------------------------------- held-out realizations
def abide_pairs(npz, split, num, rng):
    from real_abide_build import corr_graph
    from real_splithalf import halves
    z = np.load(npz); idx = np.where(z["split"] == split)[0]
    idx = idx if num is None else rng.choice(idx, min(num, len(idx)), replace=False)
    out = []
    for i in idx:
        T = np.loadtxt(os.path.join(ROOT, "data_real", "raw", "abide", "rois_aal", f"{z['file_id'][i]}_rois_aal.1D"), comments="#")
        T1, T2 = halves(T, "interleaved")
        out.append((corr_graph(T1, float(z["density"])), corr_graph(T2, float(z["density"]))))
    return out


def taxi_pairs(npz, split, num, rng, k):
    z = np.load(npz); zones = z["zones"]; n = len(zones)
    idx = np.where(z["split"] == split)[0]
    idx = np.sort(idx if num is None else rng.choice(idx, min(num, len(idx)), replace=False))
    days, years = z["day"][idx], z["year"][idx]
    zi = -np.ones(100_000, np.int64); zi[zones] = np.arange(n)
    out = []
    for y in np.unique(years):
        zf = zipfile.ZipFile(os.path.join(ROOT, "data_real", "raw", "nyc_taxi", f"green_{y}.csv.zip"))
        E = np.loadtxt(zf.open("edges.csv"), delimiter=",", comments="#", usecols=(0, 1, 2, 3), dtype=np.int64)
        E = E[(E[:, 0] != E[:, 1]) & (zi[E[:, 0]] >= 0) & (zi[E[:, 1]] >= 0)]
        for dday in days[years == y]:
            e = E[E[:, 2] == dday]
            C = np.zeros((n, n), np.int64); np.add.at(C, (zi[e[:, 0]], zi[e[:, 1]]), e[:, 3]); C = C + C.T
            iu = np.triu_indices(n, 1); c1 = np.zeros((n, n), np.int64)
            c1[iu] = rng.binomial(C[iu], 0.5); c1 = c1 + c1.T; c2 = C - c1
            A1, A2 = (c1 >= k).astype(np.uint8), (c2 >= k).astype(np.uint8)
            np.fill_diagonal(A1, 0); np.fill_diagonal(A2, 0)
            out.append((A1, A2))
    return out


def score(P, A):
    iu = np.triu_indices(len(A), 1); y = A[iu]; p = P[iu]
    if y.min() == y.max():
        return np.nan, np.nan
    return roc_auc_score(y, p), average_precision_score(y, p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True, choices=list(DATA)); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num", type=int, default=512); ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--flow", default="tunif", help="tunif (default runs) or tlate (late-time training); output suffix _tlate")
    a = ap.parse_args(); dev = torch.device(a.device)
    base, c, use_div = DATA[a.data]
    flows = {}
    for tag, suf in [("anonymous", "_s0"), ("identity", "_ids_s0")]:
        r = os.path.join(ROOT, "results", "real", f"{base}_design_a_independent_{a.flow}{suf}")
        model, cfg, _ = load(os.path.join(r, "model.pt"), dev)
        flows[tag] = (model, float(json.load(open(os.path.join(r, "metrics.json")))["sigma"]))
    d = cfg["d"]; spec = cfg["dataset"]; npz = os.path.join(ROOT, spec["path"])
    train = make_dataset(spec, d, 10_000, seed=0, split="train"); test = make_dataset(spec, d, 10_000, seed=0, split="test")
    TA, RA = [it["A"] for it in test], [it["A"] for it in train]; n = TA[0].shape[0]
    Abar_test, Abar_train = np.mean(TA, 0), np.mean(RA, 0)
    divS = lambda Xs: c * np.stack([clt_cov_divergence(x) for x in Xs]) if use_div else 0.0
    rng = np.random.default_rng(0)

    def fmean(model, sigma, X, eps):
        return posterior(model, X, eps, sigma, dev, need_cov=False, S_scale=c)["mean"] + divS(X)

    def fsample(model, sigma, X, eps):
        return draw(posterior(model, X, eps, sigma, dev, **FAST, S_scale=c), rng)[0] + divS(X)

    res = {"data": a.data, "c": c, "div": use_div, "eps": {}, "generation": {}, "denoising": {}}
    # ------------------------------------------------ G. generation
    idx = rng.choice(len(train), 64, replace=False)
    Ytr = np.stack([train[i]["X"] for i in idx]).astype(np.float64); vobs = np.mean([train[i]["A"].sum(1).var() for i in idx])
    rows = {"training graphs (population floor)": RA,
            "empirical baseline (training ASE resampled)": [sample_from_P(Pof(it["X"]), rng) for it in train]}
    for tag, (model, sigma) in flows.items():
        sel = {e: float(np.mean([sample_from_P(Pof(x), rng).sum(1).var() for x in fsample(model, sigma, Ytr, e)]) / vobs) for e in EPS}
        e2 = min(EPS, key=lambda e: abs(sel[e] - 1)); res["eps"][f"{tag}_generation"] = e2
        X1 = flow_samples(model, n, d, a.num, sigma, dev, seed=1)
        t = 1 - e2; Yt = flow_samples(model, n, d, a.num, sigma, dev, seed=1, t_stop=t, steps=max(8, round(64 * t))) / t
        dec = {"raw": X1, f"sample (eps {e2})": fsample(model, sigma, X1, e2), f"matched sample (eps {e2})": fsample(model, sigma, Yt, e2),
               "GMM soft": gmm_all(list(X1), a.jobs, c)[1]}
        for name, Xs in dec.items():
            r = np.random.default_rng(5); rows[f"{tag} flow, {name}"] = [sample_from_P(Pof(x), r) for x in Xs]
    lines = [f"# Identity vs anonymous flows on real data: {a.data} (c = {c:.2f}, div S {'on' if use_div else 'off'})", "",
             f"## G. Generation ({a.num} generated graphs vs {len(TA)} held-out graphs; n = {n})", "",
             "| graphs | mean-A error | per-node degree corr | per-node degree error | MMD ratio avg | modularity | within/between |",
             "|---|---|---|---|---|---|---|"]
    _, ref = summarize(TA)
    for name, G in rows.items():
        Ab = np.mean(G, 0); dg, dr = Ab.sum(1), Abar_test.sum(1)
        mm = mmd_ratios(G[:512], TA, RA, unbiased=True); _, s = summarize(G[:200])
        m = {"abar_err": float(np.linalg.norm(Ab - Abar_test) / np.linalg.norm(Abar_test)), "deg_corr": float(np.corrcoef(dg, dr)[0, 1]),
             "deg_err": float(np.linalg.norm(dg - dr) / np.linalg.norm(dr)), "mmd": float(mm["mmd_ratio_avg"]),
             "modularity": s["modularity"], "contrast": s["contrast"]}
        res["generation"][name] = m
        lines.append(f"| {name} | {m['abar_err']:.3f} | {m['deg_corr']:.3f} | {m['deg_err']:.3f} | {m['mmd']:.2f} | "
                     f"{m['modularity']:.3f} | {m['contrast']:.2f} |")
        print(lines[-1], flush=True)
    lines.append(f"| held-out graphs | - | - | - | - | {ref['modularity']:.3f} | {ref['contrast']:.2f} |")
    # ------------------------------------------------ D. denoising vs a held-out realization
    if a.data.startswith("abide"):
        tr_pairs = abide_pairs(npz, "train", 32, np.random.default_rng(1)); te_pairs = abide_pairs(npz, "test", None, None)
        how = "interleaved split halves of each test subject's scan"
    else:
        k = 1 if a.data == "taxi100" else 2
        tr_pairs = taxi_pairs(npz, "train", 32, np.random.default_rng(1), k)
        te_pairs = taxi_pairs(npz, "test", 128, np.random.default_rng(2), k)
        how = f"binomial thinning of each held-out day's trips into two halves (edges: >= {k} trips per half)"

    def estimates(pairs, eps_sel=None):
        """P estimates from each half (both directions), as dict name -> list of (P, target)."""
        H = [h for p in pairs for h in (p[0], p[1])]; T = [h for p in pairs for h in (p[1], p[0])]
        X = np.stack([ase(h, d)[0] for h in H]).astype(np.float64)
        out = {"half 1 itself": list(map(lambda h: h.astype(float), H)), "ASE": [Pof(x) for x in X],
               "GMM soft": [Pof(x) for x in gmm_all(list(X), a.jobs, c)[1]],
               "training-population edge frequency": [Abar_train] * len(H)}
        for tag, (model, sigma) in flows.items():
            grid = EPS if eps_sel is None else [eps_sel[tag]]
            for e in grid:
                out[f"{tag} flow mean|{e}"] = [Pof(x) for x in fmean(model, sigma, X, e)]
        return out, T

    est, T = estimates(tr_pairs)
    for tag in flows:
        auc = {e: np.nanmean([score(P, t)[0] for P, t in zip(est[f"{tag} flow mean|{e}"], T)]) for e in EPS}
        res["eps"][f"{tag}_denoising"] = max(EPS, key=lambda e: auc[e])
    est, T = estimates(te_pairs, {tag: res["eps"][f"{tag}_denoising"] for tag in flows})
    lines += ["", f"## D. Denoising one graph, judged against a held-out realization ({how}; {len(te_pairs)} pairs, both "
              f"directions)", "", "| estimate of P from one half | AUC for the other half's edges | average precision |", "|---|---|---|"]
    for name, Ps in est.items():
        sc = np.array([score(P, t) for P, t in zip(Ps, T)])
        r = {"auc": float(np.nanmean(sc[:, 0])), "auc_se": float(np.nanstd(sc[:, 0]) / np.sqrt(np.sum(~np.isnan(sc[:, 0])))),
             "ap": float(np.nanmean(sc[:, 1]))}
        res["denoising"][name] = r
        lines.append(f"| {name} | {r['auc']:.4f} ± {r['auc_se']:.4f} | {r['ap']:.4f} |")
    # paired comparison identity vs anonymous
    ka, ki = [k for k in est if k.startswith("anonymous flow")][0], [k for k in est if k.startswith("identity flow")][0]
    diff = np.array([score(P1, t)[0] - score(P0, t)[0] for P0, P1, t in zip(est[ka], est[ki], T)])
    res["denoising"]["identity_minus_anonymous_auc"] = {"mean": float(np.nanmean(diff)), "se": float(np.nanstd(diff) / np.sqrt(len(diff))),
                                                         "share_positive": float(np.nanmean(diff > 0))}
    lines += ["", f"Identity minus anonymous AUC (paired): {np.nanmean(diff):+.4f} ± {np.nanstd(diff) / np.sqrt(len(diff)):.4f}; "
              f"identity better on {100 * np.nanmean(diff > 0):.0f}% of the graphs. eps: {res['eps']}"]
    out = os.path.join(ROOT, "results", "real", f"identity_{a.data}" + ("" if a.flow == "tunif" else f"_{a.flow}"))
    json.dump(res, open(out + ".json", "w"), indent=2)
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-30:]))


if __name__ == "__main__":
    main()
