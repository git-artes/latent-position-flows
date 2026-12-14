"""Paper-style real-data table (2026-12-08).

    python scripts/paper_table_real.py      -> results/PAPER_table_real.md

Columns (W1 / held-out std, lower is better; same 512-graph protocol as compile_baselines.py):
  RDPG-representable: density, degree variance, lambda_1, modularity
  beyond edge-independent rank-d models: clustering, triangles, Laplacian low end (normalized Laplacian of the graph
  without isolated nodes, smallest eigenvalues ranks 2-8: mean of the per-rank W1 / std; computed here from the saved
  graphs)
  node-aligned: mean-adjacency error (identity-aware generators only); novelty (latent for ours; permutation-invariant
  matched-Hamming for anonymous generators, scripts/anon_novelty.py)
Ours: mean ± sd over 3 seeds."""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wasserstein_distance as W1

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from real_gen_eval import load_graphs  # noqa: E402

R = os.path.join(ROOT, "results", "real"); GR = os.path.join(R, "graphs"); BL = os.path.join(R, "baselines")
STATS = ["density", "degree variance", "lambda_1", "modularity", "clustering", "triangles"]


def lap_low(G, cap=256):
    out = []
    for a in np.asarray(G, float)[:cap]:
        np.fill_diagonal(a, 0); k = a.sum(1) > 0; b = a[k][:, k]; dg = b.sum(1)
        out.append(np.sort(np.linalg.eigvalsh(np.eye(len(b)) - b / np.sqrt(np.outer(dg, dg))))[:8])
    return np.array(out)


def lap_score(G, ref):
    L = lap_low(G)
    return float(np.mean([W1(L[:, r], ref[:, r]) / ref[:, r].std() for r in range(1, 8)]))


def gencmp_rows(data, run, dec):
    recs = []
    for s in (0, 1, 2):
        f = os.path.join(R, f"gencmp_{data}_{run}_s{s}.json")
        if not os.path.exists(f):
            continue
        for k, v in json.load(open(f))["rows"].items():
            if k.split(" (")[0] == dec:
                gf = glob.glob(os.path.join(GR, f"gencmp_{data}_{run}_s{s}__{dec.replace(' ', '_')}*"))
                recs.append((v, gf[0] if gf else None))
    return recs


def one(jsonfile, rowname, graphfile):
    return [(json.load(open(jsonfile))["rows"][rowname], graphfile)]


def ext(data, name, npz, anon_key):
    f = os.path.join(R, f"genext_{data}_{name}.json")
    if not os.path.exists(f) or not os.path.exists(npz):
        return []
    v = dict(json.load(open(f)))
    a = os.path.join(R, f"anon_novelty_{anon_key}_{name}.json")
    if os.path.exists(a):
        v["novelty_anon"] = json.load(open(a))["novelty_matched_hamming"]
    return [(v, npz)]


def fmt(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return "n/a"
    return f"{np.mean(xs):.2f}" if len(xs) == 1 else f"{np.mean(xs):.2f} ± {np.std(xs):.2f}"


def table(title, data, test_npz, spec_rows):
    z = np.load(os.path.join(ROOT, "data_real", test_npz))
    ref = lap_low(z["A"][z["split"] == "test"] > 0, cap=10_000)
    L = [f"## {title}", "", "| group | generator | seeds | density | degree var. | λ1 | modularity | clustering | triangles | "
         "Laplacian low end | mean-A error | novelty |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for group, label, recs in spec_rows:
        if not recs:
            L.append(f"| {group} | {label} | - | pending |" + " |" * 8); continue
        cols = [fmt([r[0].get(s) for r in recs]) for s in STATS]
        lap = fmt([lap_score(np.load(g)["A"] if g.endswith(".npz") and "baselines" in g else load_graphs(g), ref) for _, g in recs if g])
        nov = fmt([r[0].get("novelty_latent") if r[0].get("novelty_latent") is not None else r[0].get("novelty_anon") for r in recs])
        L.append(f"| {group} | {label} | {len(recs)} | " + " | ".join(cols) + f" | {lap} | {fmt([r[0].get('abar_err') for r in recs])} | {nov} |")
    return L + [""]


def main():
    ab = "abide_dens0.1_d8"
    gA = lambda row: glob.glob(os.path.join(GR, f"gen_abide_d8__{row}*"))
    abide = [
        ("reference", "real training graphs (fidelity floor)", one(os.path.join(R, "gen_abide_d8.json"), "training graphs (fidelity floor)", gA("training_graphs")[0])),
        ("ours", "aligned identity flow, d=8, sample decoder", gencmp_rows("abide_d8", f"{ab}_naive_alignrec_tunif_ids", "sample")),
        ("ours (ablation)", "same, raw decoder (no denoising)", gencmp_rows("abide_d8", f"{ab}_naive_alignrec_tunif_ids", "raw")),
        ("ours (ablation)", "equivariant identity flow, d=8, sample decoder", gencmp_rows("abide_d8", f"{ab}_design_a_independent_tunif_ids", "sample")),
        ("memorizing", "re-emitted training ASEs (model-class ceiling)", one(os.path.join(R, "gen_abide_d8.json"), "baseline: training graph, ASE (empirical)", gA("baseline_training_graph_ASE")[0])),
        ("deep", "DeFoG (anonymous)", ext("abide_d8", "DeFoG", os.path.join(BL, "defog_abide.npz"), "abide")),
        ("deep", "DiffeoCFM", ext("abide_d8", "DiffeoCFM", os.path.join(BL, "diffeocfm_abide.npz"), "abide")),
        ("deep", "GGSD (anonymous)", ext("abide_d8", "GGSD", os.path.join(BL, "ggsd_abide.npz"), "abide")),
    ]
    import re
    slug = lambda k: re.sub(r"[^A-Za-z0-9.=-]+", "_", k)          # same rule as real_gen_eval.save_graphs

    def statrows(data):
        f = os.path.join(R, f"gen_statbase_{data}.json")
        if not os.path.exists(f):
            return []
        return [("statistical", k, one(f, k, os.path.join(GR, f"gen_statbase_{data}__{slug(k)}.npz")))
                for k in json.load(open(f))["rows"]]
    abide[5:5] = statrows("abide_d8")
    tb = "taxi_green_boro_top100_k1"
    gT = lambda row: glob.glob(os.path.join(GR, f"gen_taxi100__{row}*"))
    taxi = [
        ("reference", "real training graphs (fidelity floor)", one(os.path.join(R, "gen_taxi100.json"), "training graphs (fidelity floor)", gT("training_graphs")[0])),
        ("ours", "aligned identity flow, d=3, raw decoder", gencmp_rows("taxi100", f"{tb}_d3_naive_alignrec_tunif_ids", "raw")),
        ("ours (ablation)", "same, sample decoder", gencmp_rows("taxi100", f"{tb}_d3_naive_alignrec_tunif_ids", "sample")),
        ("ours (ablation)", "gRDPG d=8 (5,3), raw decoder", gencmp_rows("taxi100", f"{tb}_d8_naive_alignrec_grdpg_tunif_ids", "raw")),
        ("memorizing", "re-emitted training ASEs (model-class ceiling)", one(os.path.join(R, "gen_taxi100.json"), "baseline: training graph, ASE (empirical)", gT("baseline_training_graph_ASE")[0])),
        ("deep", "DeFoG (anonymous)", ext("taxi100", "DeFoG", os.path.join(BL, "defog_taxi100.npz"), "taxi100")),
        ("deep", "GGSD (anonymous)", ext("taxi100", "GGSD", os.path.join(BL, "ggsd_taxi100.npz"), "taxi100")),
    ]
    taxi[5:5] = statrows("taxi100")
    out = ["# Real-data generation: per-statistic fidelity (paper table)", "",
           "W1(generated, held-out) / std(held-out) per statistic, 512 generated graphs; lower is better. The adjacency "
           "spectrum is shown as a figure (results/plots/spectrum_paper.png). Density, degree variance, λ1 and modularity "
           "are within reach of an edge-independent rank-d model; clustering, triangles and the Laplacian low end "
           "(normalized Laplacian without isolated nodes, smallest eigenvalues, ranks 2-8, mean per-rank W1/std) measure "
           "structure it does not target. Mean-A error: node-aligned, identity-aware generators only. Novelty: 1 = as new as a "
           "held-out graph, 0 = copy (latent for ours; permutation-invariant matched Hamming for anonymous generators). "
           "Ours: mean ± sd over 3 seeds.", "",
           "Generated by scripts/paper_table_real.py.", ""]
    out += table("ABIDE (AAL, density 0.1, n = 116)", "abide_d8", "abide_aal_dens0.1.npz", abide)
    out += table("taxi100 (n = 100)", "taxi100", "taxi_green_boro_top100_k1.npz", taxi)
    p = os.path.join(ROOT, "results", "PAPER_table_real.md"); open(p, "w").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
