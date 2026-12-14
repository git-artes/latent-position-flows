"""Paper figure (2026-12-08).
Adjacency spectra of held-out vs generated graphs, ABIDE (top row) and taxi100 (bottom row): top 15 eigenvalues, full
sorted spectrum, 10 most negative. Mean over graphs; held-out with a 10-90% band.
Models (saved graphs, results/real/graphs/ and results/real/baselines/):
  ours        the selected generators (scripts/select_pipeline.py, 2026-12-12), 3 seeds pooled; decoder from choice.json
  re-emission training ASEs re-sampled (memorizing; model-class ceiling)
  DeFoG, DiffeoCFM (ABIDE only), GGSD (when available)
Palette: default categorical slots 1-4 (validated: CVD / normal-vision pass; contrast < 3:1 for slots 2-4, relieved by
legend + line styles + the numbers in the table). Writes results/plots/spectrum_paper.png."""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from real_gen_eval import load_graphs  # noqa: E402

GR = os.path.join(ROOT, "results", "real", "graphs"); BL = os.path.join(ROOT, "results", "real", "baselines")
STY = {"ours": ("#257de0", "-", 2.4), "DeFoG": ("#f47230", "--", 2.0), "DiffeoCFM": ("#00b894", "-.", 2.0),
       "re-emission": ("#f2a600", ":", 2.2), "GGSD": ("#ee7fac", (0, (5, 1, 1, 1)), 2.0)}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def spec(G, cap=256):
    G = np.asarray(G, float)[:cap]
    out = []
    for a in G:
        np.fill_diagonal(a, 0); out.append(np.sort(np.linalg.eigvalsh(a))[::-1])
    return np.array(out)


def ours(k):      # 2026-12-14: final models at the chosen d (ABIDE 7, taxi100 4), flow run to the end, no divergence, eps .2
    m = {"abide": "abided7", "taxi100": "taxid4"}[k]
    return np.concatenate([spec(load_graphs(os.path.join(GR, f"eps_final_{m}_s{s}__end-nodiv.npz"))) for s in range(3)])


def reemit(T, d):      # training ASEs at OUR d, same draws as scripts/paper_tables.py (2026-12-14)
    from select_pipeline import graphs
    X = []
    for i in np.random.default_rng(1).choice(len(T), 256):
        w, V = np.linalg.eigh(T[i].astype(float)); X.append(V[:, ::-1][:, :d] * np.sqrt(np.maximum(w[::-1][:d], 0)))
    return spec(graphs(np.stack(X), 5))


def datasets():
    out = []
    z = np.load(os.path.join(ROOT, "data_real", "abide_aal_dens0.1.npz"))
    M = {"ours": ours("abide"),
         "re-emission": reemit(z["A"][z["split"] == "train"] > 0, 7),
         "DeFoG": spec(np.load(os.path.join(BL, "defog_abide.npz"))["A"]),
         "DiffeoCFM": spec(np.load(os.path.join(BL, "diffeocfm_abide.npz"))["A"])}
    if os.path.exists(os.path.join(BL, "ggsd_abide.npz")):
        M["GGSD"] = spec(np.load(os.path.join(BL, "ggsd_abide.npz"))["A"])
    out.append(("ABIDE (n = 116)", spec(z["A"][z["split"] == "test"] > 0), M, "ours: d = 7"))
    z = np.load(os.path.join(ROOT, "data_real", "taxi_green_boro_top100_k1.npz"))
    M = {"ours": ours("taxi100"),
         "re-emission": reemit(z["A"][z["split"] == "train"] > 0, 4),
         "DeFoG": spec(np.load(os.path.join(BL, "defog_taxi100.npz"))["A"])}
    if os.path.exists(os.path.join(BL, "ggsd_taxi100.npz")):
        M["GGSD"] = spec(np.load(os.path.join(BL, "ggsd_taxi100.npz"))["A"])
    out.append(("taxi100 (n = 100)", spec(z["A"][z["split"] == "test"] > 0, cap=361), M, "ours: d = 4"))
    return out


def main():
    rows = datasets()
    fig, ax = plt.subplots(len(rows), 3, figsize=(15, 4.6 * len(rows)), gridspec_kw={"width_ratios": [1.2, 1.3, 1]})
    for i, (title, R, M, note) in enumerate(rows):
        n = R.shape[1]
        views = [("Top 15 eigenvalues", lambda E: E[:, :15], "rank (largest first)"),
                 ("Full spectrum", lambda E: E, "rank (largest first)"),
                 ("10 most negative eigenvalues", lambda E: E[:, ::-1][:, :10], "rank (most negative first)")]
        for j, (vt, f, xl) in enumerate(views):
            a = ax[i, j]; H = f(R); x = np.arange(1, H.shape[1] + 1)
            a.fill_between(x, np.percentile(H, 10, 0), np.percentile(H, 90, 0), color="#d0d0d0", lw=0, zorder=1)
            a.plot(x, H.mean(0), color="#333333", lw=2.8, zorder=3, label="held-out (mean, 10-90%)")
            for k, E in M.items():
                c, ls, lw = STY[k]
                a.plot(x, f(E).mean(0), color=c, ls=ls, lw=lw, zorder=4, label=k + (f" ({note.split(': ')[1]})" if k == "ours" else ""))
            a.set_title(f"{title}: {vt}", color=INK, fontsize=11, loc="left")
            a.set_xlabel(xl, color=MUTED); a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(GRID)
            a.tick_params(colors=MUTED)
        ax[i, 0].set_ylabel("eigenvalue (mean over graphs)", color=MUTED)
        ax[i, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Adjacency spectra: held-out vs generated graphs", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "plots", "spectrum_paper.png"); fig.savefig(out, dpi=150); print(out)


if __name__ == "__main__":
    main()
