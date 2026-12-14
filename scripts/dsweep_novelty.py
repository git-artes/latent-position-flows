"""Copy check for the choice of d (2026-12-13): distance from generated graphs to the nearest TRAINING graph, relative to
held-out training graphs (1 = as far as new real graphs; 0 = copies). Validation models, uniform times, last checkpoint, 3 splits,
eps .2. Two distances: latent (as novelty_ratio; depends on d) and graph (share of differing node pairs, nodes are aligned; the
same scale for every d). Reference: graphs re-emitted from training ASEs at that d. -> results/selection/dsweep_novelty.{json,md}"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from eps_sensitivity import both
from real_gen_eval import nearest_latent
from tlate_compare import RUN


def near(G, T):
    """Share of node pairs that differ between each graph of G and its nearest graph in T."""
    iu = np.triu_indices(G.shape[1], 1); a, b = (torch.as_tensor(np.asarray(x)[:, iu[0], iu[1]] > 0, dtype=torch.float32, device=sp.dev) for x in (G, T)); return ((a.sum(1)[:, None] + b.sum(1)[None] - 2 * a @ b.T) / a.shape[1]).min(1).values.cpu().numpy()


def one(k, v):
    net, steps = RUN[k]; rd = os.path.join(sp.ROOT, "results", "real", f"select_{k}_{net}_v{v}"); cfg = json.load(open(os.path.join(rd, "config.json"))); d = cfg["d"]; raw = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=cfg["seed"]); pm = np.random.default_rng(cfg["val"]["seed"]).permutation(len(raw)); m = int(round(cfg["val"]["frac"] * len(raw))); va, tr = [raw[i] for i in np.sort(pm[:m])], [raw[i] for i in pm[m:]]
    sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; net_ = sp.net_from(cfg, torch.load(os.path.join(rd, "ckpt", f"step{steps[-1]}.pt"), map_location="cpu", weights_only=False)["ema"]); n = len(raw[0]["A"]); y = sp.flow_samples(net_, n, d, 100, sg, sp.dev, seed=1).astype(float); X = both(net_, y, .2, sg, 1)["nodiv"]
    xt = [i["X"].astype(float) for i in tr]; A = np.stack([i["A"] for i in tr]); V = np.stack([i["A"] for i in va]); re = np.stack([xt[i] for i in np.random.default_rng(0).choice(len(xt), 100)]); g0 = np.median(near(V, A)); l0 = np.median(nearest_latent([i["X"].astype(float) for i in va[:100]], xt, sp.dev))
    return {"d": d, "graph": float(np.median(near(np.stack(sp.graphs(X, 5)), A)) / g0), "graph_reemit": float(np.median(near(np.stack(sp.graphs(re, 5)), A)) / g0), "latent": float(np.median(nearest_latent(list(X), xt, sp.dev)) / l0), "heldout_share": float(g0)}


if __name__ == "__main__":
    ks = sys.argv[1:] or [k for k in RUN if k in ("abide", "taxi100") or k.startswith(("abided", "taxid"))]; out = {}
    for k in ks: out[k] = [one(k, v) for v in range(3)]; print(k, out[k][0]["d"], {a: [round(r[a], 2) for r in out[k]] for a in ("graph", "graph_reemit", "latent")}, flush=True)
    if not sys.argv[1:]:
        L = ["# Copy check per d (validation models, Tweedie without divergence, eps .2; 1 = as new as held-out graphs, 0 = copy)", "", "| data | d | graph distance | re-emitted training ASEs | latent distance |", "|---|---|---|---|---|"]
        for k in sorted(out, key=lambda k: (k[:5], out[k][0]["d"])): L.append(f"| {'ABIDE' if k.startswith('abide') else 'taxi100'} | {out[k][0]['d']} | " + " | ".join(f"{np.mean([r[a] for r in out[k]]):.2f}" for a in ("graph", "graph_reemit", "latent")) + " |")
        json.dump(out, open(os.path.join(sp.OUT, "dsweep_novelty.json"), "w"), indent=1); open(os.path.join(sp.OUT, "dsweep_novelty.md"), "w").write("\n".join(L) + "\n")
