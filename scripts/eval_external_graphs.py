"""Score graphs produced by external generators with our generation protocol (2026-12-04).

    python scripts/eval_external_graphs.py --data abide_d8 --graphs results/real/baselines/diffeocfm_abide.npz --name DiffeoCFM [--anonymous]

Metrics as in real_gen_eval.py (same held-out graphs, statistics, W1 / held-out-std fidelity, first 256 graphs).
Node-aligned metrics (mean-adjacency error, latent novelty via the rank-d ASE of each generated graph, graph-level
Hamming novelty) only for identity-aware generators; --anonymous (node order arbitrary, e.g. DeFoG, GGSD) reports the
per-graph statistics only. Writes results/real/genext_<data>_<name>.{json,md}.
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
from asefm.data import ase, make_dataset  # noqa: E402
from ppc_eval import stats  # noqa: E402
from real_gen_eval import REP, STATS, nearest_hamming, nearest_latent  # noqa: E402
from real_identity_eval import DATA  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True, choices=list(DATA))
    ap.add_argument("--graphs", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--anonymous", action="store_true"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args(); dev = torch.device(a.device)
    base, _, _ = DATA[a.data]
    cfgf = os.path.join(ROOT, "configs", "real", f"{base}_design_a_independent_tunif_s0.json")
    cfgf = cfgf if os.path.exists(cfgf) else cfgf.replace("_s0.json", "_ids_s0.json")
    cfg = json.load(open(cfgf)); spec, d = cfg["dataset"], cfg["d"]
    train = make_dataset(spec, d, 10_000, seed=0, split="train"); test = make_dataset(spec, d, 10_000, seed=0, split="test")
    RA = [it["A"] for it in train]; RX = [it["X"].astype(np.float64) for it in train]
    TA = [it["A"] for it in test]; TX = [it["X"].astype(np.float64) for it in test]
    G = list(np.load(a.graphs)["A"].astype(np.uint8))
    assert G[0].shape == TA[0].shape, (G[0].shape, TA[0].shape)
    st_test = [stats(A, None, d) for A in TA]; st = [stats(A, None, d) for A in G[:256]]; w = {}
    for s_ in STATS:
        ref = np.array([x[s_] for x in st_test]); sdv = ref.std()
        sdv = abs(ref.mean()) if sdv < 1e-6 * abs(ref.mean()) else sdv
        w[s_] = float(wasserstein_distance([x[s_] for x in st], ref) / sdv)
    row = {**w, "fidelity": float(np.mean([w[k] for k in REP])), "num": len(G)}
    if not a.anonymous:
        Abt = np.mean(TA, 0)
        row["abar_err"] = float(np.linalg.norm(np.mean(G, 0) - Abt) / np.linalg.norm(Abt))
        Xg = [ase(A, d)[0].astype(np.float64) for A in G[:256]]
        row["novelty_latent"] = float(np.median(nearest_latent(Xg, RX, dev)) / np.median(nearest_latent(TX, RX, dev)))
        row["novelty_graph"] = float(np.median(nearest_hamming(G[:256], RA)) / np.median(nearest_hamming(TA, RA)))
    out = os.path.join(ROOT, "results", "real", f"genext_{a.data}_{a.name}")
    json.dump(row, open(out + ".json", "w"), indent=2)
    f = lambda k: f"{row[k]:.3f}" if k in row else "n/a (anonymous)"
    lines = [f"# External generator {a.name} on {a.data} ({len(G)} graphs; same protocol as gen_<data>.md)", "",
             "| " + " | ".join(STATS) + " | fidelity | mean-A error | novelty: latent | novelty: graph |", "|" + "---|" * (len(STATS) + 4),
             "| " + " | ".join(f"{w[s]:.2f}" for s in STATS) + f" | {row['fidelity']:.2f} | {f('abar_err')} | {f('novelty_latent')} | {f('novelty_graph')} |"]
    open(out + ".md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
