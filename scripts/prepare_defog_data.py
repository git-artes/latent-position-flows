"""Write our real graph populations in DeFoG's raw format (2026-12-05). Run with DeFoG's python (torch 2.4):
    external/DeFoG/.venv/bin/python scripts/prepare_defog_data.py
external/DeFoG/data/<name>/raw/{train,val,test}.pt = lists of float adjacency tensors (zero diagonal), the format its
SpectreGraphDataset writes after download(); with these files present it never downloads. train = our training split
(all graphs), test = our held-out graphs, val = 32 training graphs (copies; DeFoG uses val only for monitoring, so no
held-out graph is used for model selection). Names: abide (data_real/abide_aal_dens0.1.npz) and taxi100
(data_real/taxi_green_boro_top100_k1.npz)."""
import os
import numpy as np
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for name, f in [("abide", "abide_aal_dens0.1.npz"), ("taxi100", "taxi_green_boro_top100_k1.npz")]:
    z = np.load(os.path.join(ROOT, "data_real", f))
    A, split = z["A"].astype(np.float32), z["split"]
    tr = [torch.tensor(a).fill_diagonal_(0) for a in A[split == "train"]]
    te = [torch.tensor(a).fill_diagonal_(0) for a in A[split == "test"]]
    va = [tr[i] for i in np.random.default_rng(0).choice(len(tr), 32, replace=False)]
    raw = os.path.join(ROOT, "external", "DeFoG", "data", name, "raw"); os.makedirs(raw, exist_ok=True)
    for s, L in [("train", tr), ("val", va), ("test", te)]:
        torch.save(L, os.path.join(raw, f"{s}.pt"))
    print(name, {s: len(L) for s, L in [("train", tr), ("val", va), ("test", te)]}, "n =", tr[0].shape[0])
