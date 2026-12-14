"""Appendix figure: score against eps for the two denoisers (scripts/eps_sensitivity.py; final models, test graphs, 3 seeds).
Line: mean, band: min-max over seeds. Writes results/plots/eps_sensitivity.png and .pdf."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); S = os.path.join(ROOT, "results", "selection"); ch = json.load(open(os.path.join(S, "choice_round2.json")))
EPS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]; INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
M = {"stop-div": ("Exact (stopped flow, averaged covariance + divergence)", "#257de0", "-", "o"), "end-nodiv": ("Stronger shrinkage (full flow, plug-in covariance)", "#f47230", "--", "s")}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.3))
for a, (k, t, top) in zip(ax, (("t3", "t3 (synthetic)", 1.2), ("famspmid", "famspmid (synthetic)", 1.2), ("abide", "ABIDE", 4.5), ("taxi100", "taxi100", 1.2))):
    R = [json.load(open(os.path.join(S, "eps", f"{ {'abide': 'final_abided7', 'taxi100': 'final_taxid4'}.get(k) or ch[k]['model']}_s{s}.json"))) for s in range(3)]; a.axvline(.2, color=GRID, lw=5, zorder=0); n = np.mean([r["none"]["score"] for r in R]); a.axhline(n, color=MUTED, lw=1.4, ls=":", label="No denoising", zorder=1)
    for q, (lab, c, ls, mk) in M.items():
        V = np.array([[r[f"{e}|{q}"]["score"] for e in EPS] for r in R]); a.fill_between(EPS, V.min(0), V.max(0), color=c, alpha=.18, lw=0); a.plot(EPS, V.mean(0), color=c, ls=ls, lw=2, marker=mk, ms=6, mec="white", mew=1, label=lab, zorder=3)
        if V.mean(0).max() > top: a.text(.985, .97, "exact, off the scale:\n" + "\n".join(f"{v:.1f} at ε = {e}" for e, v in zip(EPS, V.mean(0)) if v > top), transform=a.transAxes, ha="right", va="top", fontsize=8, color=MUTED, linespacing=1.35)
    a.set_ylim(0, top); a.set_xlim(.02, .53); a.set_xticks([.05, .1, .2, .3, .4, .5]); a.set_xticklabels(["", ".1", ".2", ".3", ".4", ".5"]); a.set_title(t, fontsize=11, loc="left"); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.set_xlabel("ε")
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.spines["bottom"].set_color(GRID); a.tick_params(length=0)
ax[0].set_ylabel("score (lower is better)"); h, l = ax[0].get_legend_handles_labels(); fig.legend([h[1], h[2], h[0]], [l[1], l[2], l[0]], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.03)); fig.tight_layout(rect=(0, 0, 1, .93))
for e in ("png", "pdf"): fig.savefig(os.path.join(ROOT, "results", "plots", f"eps_sensitivity.{e}"), dpi=170)
