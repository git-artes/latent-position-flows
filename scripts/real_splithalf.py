"""Split-half check of the ASE noise model on real connectomes (ABIDE controls, AAL).

    python scripts/real_splithalf.py [--density 0.1] [--dims 4 6]

For each control subject, split the ROI time series into two halves and build one graph per half (top `density`
correlations, as in scripts/real_abide_build.py). Two splits:
  contiguous   first half vs second half of the scan
  interleaved  alternating blocks of 10 time points (less sensitive to drift within the scan; blocks are short
               relative to the scan, so the two halves see the same brain state on average)
Checks (nodes are the same ROIs in both halves, so the node correspondence is known):
  latent noise  after orthogonal Procrustes of X_hat^(1) onto X_hat^(2): ratio
                ||x1_i - x2_i||^2 / tr(S1_i + S2_i), S = CLT plug-in covariance of each half's own ASE (tweedie.clt_cov);
                ~1 if the CLT noise model is right (and the subject's connectivity is the same in both halves)
  edge noise    ratio (d1_i - d2_i)^2 / (b1_i + b2_i), b = sum_j P_hat_ij (1 - P_hat_ij) from each half's own ASE;
                ~1 if edges are independent Bernoulli draws given a common P
Both reported as pooled ratios of means (sum over nodes and subjects) with the median per subject.
Writes results/real/splithalf.{json,md}.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asefm.data import ase  # noqa: E402
from real_abide_build import corr_graph  # noqa: E402
from tweedie import clt_cov  # noqa: E402

RAW = os.path.join(ROOT, "data_real", "raw", "abide")


def halves(T, mode, block=10):
    L = len(T)
    if mode == "contiguous":
        return T[: L // 2], T[L // 2:]
    idx = np.arange(L) // block % 2
    return T[idx == 0], T[idx == 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", type=float, default=0.1); ap.add_argument("--dims", type=int, nargs="+", default=[4, 6])
    a = ap.parse_args()
    z = np.load(os.path.join(ROOT, "data_real", f"abide_aal_dens{a.density}.npz"))
    ids = [f for f, s in zip(z["file_id"], z["split"]) if s in ("train", "test")]
    res, lines = {}, ["# Split-half check of the ASE noise model (ABIDE controls, AAL, density %.1f)" % a.density, "",
                      "Ratios observed / predicted, pooled over nodes and subjects (median over subjects in brackets). "
                      "~1 = model consistent; > 1 = more noise than the RDPG/CLT model predicts (or drift between halves).", "",
                      "| split | d | subjects | time points per half (median) | latent noise ratio | edge (degree) noise ratio |",
                      "|---|---|---|---|---|---|"]
    for mode in ["contiguous", "interleaved"]:
        for d in a.dims:
            lat_num = lat_den = deg_num = deg_den = 0.0
            per_lat, per_deg, lens = [], [], []
            for f in ids:
                T = np.loadtxt(os.path.join(RAW, "rois_aal", f"{f}_rois_aal.1D"), comments="#")
                T1, T2 = halves(T, mode)
                if min(len(T1), len(T2)) < 30 or (T1.std(0) == 0).any() or (T2.std(0) == 0).any():
                    continue
                lens.append(len(T1))
                A1, A2 = corr_graph(T1, a.density).astype(float), corr_graph(T2, a.density).astype(float)
                X1, X2 = ase(A1, d)[0].astype(float), ase(A2, d)[0].astype(float)
                U, _, Vt = np.linalg.svd(X1.T @ X2); X1a = X1 @ (U @ Vt)
                S1, S2 = clt_cov(X1), clt_cov(X2)
                ln = ((X1a - X2) ** 2).sum(1); ld = np.trace(S1 + S2, axis1=1, axis2=2)
                P1 = np.clip(X1 @ X1.T, 0, 1); np.fill_diagonal(P1, 0); P2 = np.clip(X2 @ X2.T, 0, 1); np.fill_diagonal(P2, 0)
                dn = (A1.sum(1) - A2.sum(1)) ** 2; dd = (P1 * (1 - P1)).sum(1) + (P2 * (1 - P2)).sum(1)
                lat_num += ln.sum(); lat_den += ld.sum(); deg_num += dn.sum(); deg_den += dd.sum()
                per_lat.append(ln.sum() / ld.sum()); per_deg.append(dn.sum() / dd.sum())
            r = {"subjects": len(per_lat), "half_len_median": float(np.median(lens)), "latent_ratio": lat_num / lat_den,
                 "latent_ratio_median": float(np.median(per_lat)), "degree_ratio": deg_num / deg_den,
                 "degree_ratio_median": float(np.median(per_deg))}
            res[f"{mode}_d{d}"] = r
            lines.append(f"| {mode} | {d} | {r['subjects']} | {r['half_len_median']:.0f} | {r['latent_ratio']:.2f} "
                         f"[{r['latent_ratio_median']:.2f}] | {r['degree_ratio']:.2f} [{r['degree_ratio_median']:.2f}] |")
            print(lines[-1], flush=True)
    os.makedirs(os.path.join(ROOT, "results", "real"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "real", "splithalf.json"), "w"), indent=2)
    open(os.path.join(ROOT, "results", "real", "splithalf.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
