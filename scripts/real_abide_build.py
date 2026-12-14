"""Build the ABIDE graph population used for real-data generation (2026-12-01).

    python scripts/real_abide_build.py [--density 0.1 0.2]

Source: ABIDE Preprocessed Connectomes Project, C-PAC pipeline, band-pass filtered with global signal regression
("filt_global"), AAL atlas (116 ROIs) mean time series (data_real/raw/abide/rois_aal/*.1D; phenotypes in
phenotypic.csv). Graph per subject: Pearson correlation between ROI time series; keep the top `density` fraction of
the 116*115/2 pairs as edges (binary, undirected).
Exclusions (recorded): fewer than 116 non-constant ROI series; fewer than 50 time points.
Split: controls only for training/testing (DX_GROUP == 2), 80/20 stratified by site with a fixed seed; all ASD
subjects (DX_GROUP == 1) are kept aside ("asd") for a later anomaly-detection experiment.
Writes data_real/abide_aal_dens<density>.npz with A (N, 116, 116) uint8, file_id, site, dx, split ('train'/'test'/'asd').
"""
import argparse
import csv
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data_real", "raw", "abide")


def corr_graph(T, density):
    C = np.corrcoef(T.T); n = len(C)
    iu = np.triu_indices(n, 1)
    k = int(round(density * len(iu[0])))
    order = np.argsort(-C[iu], kind="stable")[:k]                     # exactly k edges (ties broken by order)
    A = np.zeros((n, n), dtype=np.uint8)
    A[iu[0][order], iu[1][order]] = 1
    return A | A.T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--density", type=float, nargs="+", default=[0.1, 0.2]); a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(RAW, "phenotypic.csv"))) if r["FILE_ID"] != "no_filename"]
    series, meta, excluded = [], [], []
    for r in rows:
        f = os.path.join(RAW, "rois_aal", f"{r['FILE_ID']}_rois_aal.1D")
        if not os.path.exists(f):
            excluded.append((r["FILE_ID"], "missing file")); continue
        T = np.loadtxt(f, comments="#")
        if T.ndim != 2 or T.shape[1] != 116 or (T.std(0) == 0).any():
            excluded.append((r["FILE_ID"], f"ROIs {T.shape[1] if T.ndim == 2 else 0}, constant {(T.std(0) == 0).sum() if T.ndim == 2 else '-'}")); continue
        if T.shape[0] < 50:
            excluded.append((r["FILE_ID"], f"{T.shape[0]} time points")); continue
        series.append(T); meta.append((r["FILE_ID"], r["SITE_ID"], int(r["DX_GROUP"])))
    site = np.array([m[1] for m in meta]); dx = np.array([m[2] for m in meta])
    rng = np.random.default_rng(0)
    split = np.where(dx == 1, "asd", "train").astype("<U5")
    for s in np.unique(site):
        idx = np.flatnonzero((site == s) & (dx == 2))
        rng.shuffle(idx)
        split[idx[: int(round(0.2 * len(idx)))]] = "test"
    for dens in a.density:
        A = np.stack([corr_graph(T, dens) for T in series])
        path = os.path.join(ROOT, "data_real", f"abide_aal_dens{dens}.npz")
        np.savez_compressed(path, A=A, file_id=np.array([m[0] for m in meta]), site=site, dx=dx, split=split,
                            density=dens)
        print(f"wrote {path}: {len(A)} graphs (train {np.sum(split == 'train')}, test {np.sum(split == 'test')}, "
              f"asd {np.sum(split == 'asd')}), excluded {len(excluded)}")
    with open(os.path.join(ROOT, "data_real", "abide_exclusions.txt"), "w") as fh:
        fh.write("\n".join(f"{f}\t{why}" for f, why in excluded) + "\n")


if __name__ == "__main__":
    main()
