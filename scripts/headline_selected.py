"""Real-data headline (2026-12-12): the selected generators (scripts/select_pipeline.py, 3 seeds) and every baseline, scored
with the same code: 7 paper statistics, W1 / held-out std on the test graphs, 256 generated graphs. Novelty: latent (ours,
node-aligned baselines), permutation-invariant for anonymous ones. Writes results/selection/headline.md."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from select_pipeline import KEYS, OUT, ROOT, score, summary
from real_gen_eval import load_graphs
R = os.path.join(ROOT, "results", "real"); G = os.path.join(R, "graphs"); B = os.path.join(R, "baselines"); J = lambda p: json.load(open(p)) if os.path.exists(p) else {}
L = ["# Real data: selected generators vs baselines (test graphs)", "", "Mean of 7 statistics, W1 / held-out std; lower is better. Ours: 3 seeds.", ""]
for k, data, npz, d in (("abide", "abide_d8", "abide_aal_dens0.1", 8), ("taxi100", "taxi100", "taxi_green_boro_top100_k1", 3)):
    z = np.load(os.path.join(ROOT, "data_real", npz + ".npz")); A = (z["A"] > 0).astype(np.uint8); ref = summary(A[z["split"] == "test"], d); tr = A[z["split"] == "train"]; rows = []
    F = [J(os.path.join(OUT, f"final_{k}_s{s}.json")) for s in range(3)]; ch = F[0]["chosen"]; C = J(os.path.join(OUT, "choice.json"))[k]
    for n, lab in ((ch, f"**ours** ({C['net']}, {C['steps']} steps, {ch})"), ("none", "ours without denoising"), ("gmm", "ours + soft-GMM")): rows.append((lab, [f["rows"][n] for f in F], [f["rows"][n]["abar_err"] for f in F], [f["rows"][n]["novelty"] for f in F]))
    one = lambda g: [score(summary(list(g)[:256], d), ref)]; gj = J(os.path.join(R, f"gen_{data}.json"))["rows"]
    rows.append(("real training graphs (floor)", one(tr[np.random.default_rng(0).permutation(len(tr))]), [gj["training graphs (fidelity floor)"]["abar_err"]], []))
    q = gj["baseline: training graph, ASE (empirical)"]; rows.append(("re-emitted training ASEs (copies)", one(load_graphs(glob.glob(os.path.join(G, f"gen_{data}__baseline_training_graph_ASE*"))[0])), [q["abar_err"]], [q["novelty_latent"]]))
    sj = J(os.path.join(R, f"gen_statbase_{data}.json"))["rows"]; import re; S = {n: one(load_graphs(os.path.join(G, f"gen_statbase_{data}__{re.sub(r'[^A-Za-z0-9.=-]+', '_', n)}.npz"))) for n in sj}; b = min(S, key=lambda n: S[n][0]["score"])
    rows.append((f"best statistical: {b}", S[b], [sj[b]["abar_err"]], [sj[b]["novelty_latent"]]))
    for n, f in (("DeFoG", "defog"), ("DiffeoCFM", "diffeocfm"), ("GGSD", "ggsd")):
        p = os.path.join(B, f"{f}_{k}.npz")
        if os.path.exists(p):
            e = J(os.path.join(R, f"genext_{data}_{n}.json")); nv = e.get("novelty_latent") or J(os.path.join(R, f"anon_novelty_{k}_{n}.json")).get("novelty_matched_hamming"); rows.append((n, one(np.load(p)["A"]), [e["abar_err"]] if "abar_err" in e else [], [nv] if nv else []))
    f2 = lambda v: "n/a" if not len(v) else f"{np.mean(v):.2f}" + (f" ± {np.std(v):.2f}" if len(v) > 1 else ""); L += [f"## {k}", "", "| generator | score | " + " | ".join(KEYS) + " | mean-A error | novelty |", "|---|---|" + "---|" * (len(KEYS) + 2)]
    open(os.path.join(OUT, f"_rows_{k}.json"), "w").write(json.dumps([[lab, w, a, nv] for lab, w, a, nv in rows]))
    for lab, w, a, nv in rows: L.append(f"| {lab} | " + " | ".join(f2([x[t] for x in w]) for t in ["score"] + KEYS) + f" | {f2(a)} | {f2(nv)} |")
    L.append("")
open(os.path.join(OUT, "headline.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
