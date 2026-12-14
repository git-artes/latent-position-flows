"""Write our real graph populations in GGSD's format (2026-12-06). Run with GGSD's python:
    external/GGSD/.venv/bin/python scripts/prepare_ggsd_data.py
external/GGSD/data/<name>.pkl = list of networkx graphs (what its LaplacianDatasetNX loads), and <name>.split.json =
fixed index lists {train_train, train_val, test} read by our patch of dataset/load_data_generated.py (otherwise GGSD
splits the list at random 64/16/20). Same splits as the DeFoG data (scripts/prepare_defog_data.py): train_train = our
whole training split, train_val = 32 training graphs (copies, used only for monitoring), test = our held-out graphs.
All n nodes are kept (isolated nodes included) so every graph has the full node count."""
import json
import os
import pickle

import networkx as nx
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for name, f in [("abide", "abide_aal_dens0.1.npz"), ("taxi100", "taxi_green_boro_top100_k1.npz")]:
    z = np.load(os.path.join(ROOT, "data_real", f))
    A, split = z["A"].astype(np.float64), z["split"]
    tr, te = A[split == "train"], A[split == "test"]
    va_idx = np.random.default_rng(0).choice(len(tr), 32, replace=False)   # same draw as prepare_defog_data.py
    graphs = []
    for a in list(tr) + [tr[i] for i in va_idx] + list(te):
        a = a.copy(); np.fill_diagonal(a, 0)
        G = nx.Graph(); G.add_nodes_from(range(a.shape[0])); G.add_edges_from(zip(*np.nonzero(np.triu(a, 1))))
        graphs.append(G)
    n_tr, n_va = len(tr), len(va_idx)
    sp = {"train_train": list(range(n_tr)), "train_val": list(range(n_tr, n_tr + n_va)),
          "test": list(range(n_tr + n_va, len(graphs)))}
    out = os.path.join(ROOT, "external", "GGSD", "data", name)
    pickle.dump(graphs, open(out + ".pkl", "wb")); json.dump(sp, open(out + ".split.json", "w"))
    print(name, {k: len(v) for k, v in sp.items()}, "n =", A.shape[1])
