"""DiffeoCFM / DiffeoGauss baselines on ABIDE (2026-12-04; Collas et al., NeurIPS 2025, external/DiffeoCFM).

Run with the DiffeoCFM environment (torch >= 2.9):
    external/DiffeoCFM/.venv/bin/python scripts/real_diffeocfm.py [--epochs 200] [--num 512]

Same subjects and splits as our ABIDE graphs (data_real/abide_aal_dens0.1.npz: split "train" = training controls, "test"
= held-out controls). For each subject: Pearson correlation of its AAL time series, made positive definite by
C <- (C + eps I) / (1 + eps) (eps = 1e-2; this scales all off-diagonal entries by the same factor, so the ranking of
edges -- hence the graph -- is unchanged). DiffeoCFM (normalized-Cholesky diffeomorphism, the paper's fMRI setting:
MLP 1 x 512, 200 epochs, lr 1e-3, batch 64) and DiffeoGauss are fitted to the training matrices, unconditionally (one
dummy class). 512 matrices are sampled per model and turned into graphs exactly like ours: the top 10% of node pairs by
correlation (real_abide_build.corr_graph). Writes results/real/baselines/{diffeocfm,diffeogauss}_abide.npz (A: uint8
(num, n, n)) and a timing json; evaluate with scripts/eval_external_graphs.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT = os.path.join(ROOT, "external", "DiffeoCFM")


def corr_pd(T, eps=1e-2):
    C = np.corrcoef(T.T)
    return (C + eps * np.eye(len(C))) / (1 + eps)


def threshold(C, density):
    n = len(C); iu = np.triu_indices(n, 1); k = int(round(density * len(iu[0])))
    order = np.argsort(-C[iu], kind="stable")[:k]
    A = np.zeros((n, n), dtype=np.uint8); A[iu[0][order], iu[1][order]] = 1
    return A | A.T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--num", type=int, default=512)
    a = ap.parse_args()
    z = np.load(os.path.join(ROOT, "data_real", "abide_aal_dens0.1.npz")); density = float(z["density"])
    raw = os.path.join(ROOT, "data_real", "raw", "abide", "rois_aal")
    mats = {}
    for split in ("train", "test"):
        ids = z["file_id"][z["split"] == split]
        mats[split] = np.stack([corr_pd(np.loadtxt(os.path.join(raw, f"{f}_rois_aal.1D"), comments="#")) for f in ids])
        # consistency check: thresholding the PD-corrected matrix reproduces the stored graph exactly
        As = z["A"][z["split"] == split]
        mism = sum(int((threshold(C, density) != A).any()) for C, A in zip(mats[split][:20], As[:20]))
        print(f"{split}: {len(ids)} subjects; graph mismatches in the first 20 after the PD correction: {mism}", flush=True)
    sys.argv = [sys.argv[0], "--modality", "fmri"]                      # DiffeoCFM's constants.py parses argv on import
    sys.path.insert(0, EXT); cwd = os.getcwd(); os.chdir(EXT)
    from fm import DiffeoCFM
    from gaussian import DiffeoGauss
    os.chdir(cwd)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {"FM_TYPE": "classic", "WARMUP_EPOCHS": 10, "FACTOR_LR": 1, "LR": 1e-3, "BATCH_SIZE": 64, "EPOCHS": a.epochs,
           "HIDDEN_DIM": [512], "PRINT_EVERY": 50, "T_GRID": torch.linspace(0, 1, 6, device=dev, dtype=torch.float64),
           "DEVICE": dev, "RNG": np.random.RandomState(42), "DIFFEO": "corrcholesky"}
    torch.manual_seed(42); np.random.seed(42)
    Xtr = mats["train"]; ytr = np.zeros(len(Xtr), dtype=int); ygen = np.zeros(a.num, dtype=int)
    out_dir = os.path.join(ROOT, "results", "real", "baselines"); os.makedirs(out_dir, exist_ok=True)
    timing = {}
    for name, model in [("diffeogauss", DiffeoGauss({"RNG": np.random.RandomState(42), "DIFFEO": "corrcholesky"})),
                        ("diffeocfm", DiffeoCFM(cfg))]:
        t0 = time.time(); model.fit(Xtr, ytr); t1 = time.time(); S = np.asarray(model.sample(ygen)); t2 = time.time()
        n = Xtr.shape[1]; print(name, "raw sample array shape", S.shape, flush=True)
        # DiffeoCFM.sample returns the whole ODE trajectory on its T_GRID, shape (len(T_GRID), num, n, n): the generated
        # matrices are the LAST time point (fixed 2026-12-05; the first run used index 0 = prior samples). DiffeoGauss
        # returns (1, num, n, n).
        S = S[-1] if S.ndim == 4 else S
        A = np.stack([threshold(C, density) for C in S])
        np.savez_compressed(os.path.join(out_dir, f"{name}_abide.npz"), A=A)
        timing[name] = {"train_s": t1 - t0, "sample_s": t2 - t1, "num": int(len(A))}
        print(name, timing[name], flush=True)
    json.dump(timing, open(os.path.join(out_dir, "diffeocfm_abide_timing.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
