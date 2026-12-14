"""Score against the embedding dimension d on held-out training graphs (results/selection/tlate/, 3 splits): flow + denoising (strong,
eps .2), flow alone, and graphs re-emitted from single training ASEs (results/real/dim_population.md). -> results/plots/dsweep.png/.pdf"""
import json, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); S = os.path.join(ROOT, "results", "selection", "tlate"); INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
txt = open(os.path.join(ROOT, "results", "real", "dim_population.md")).read().split("## ")[1:]; RE = {t.split(" ")[0]: {int(a): float(b) for a, b in re.findall(r"^\| (\d+) \| ([\d.]+)", t, re.M)} for t in txt}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}); fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for a, (k, t, d0, pre, ds, st, top, g, pick) in zip(ax, (("abide", "ABIDE", 8, "abided", (4, 5, 6, 7, 8, 10, 12, 16, 24, 32), 40000, 3.2, 6, 7), ("taxi100", "taxi100", 3, "taxid", (2, 3, 4, 5, 6, 7, 8, 12, 16), 80000, 1.2, 5, 4))):
    R = {d: [json.load(open(os.path.join(S, f"{k if d == d0 else pre + str(d)}_v{v}.json"))) for v in range(3)] for d in ds}; x = np.arange(len(ds))
    for q, lab, c, ls, mk in (("0.2|end-nodiv", "Flow + denoising", "#257de0", "-", "o"), ("none", "Flow, no denoising", "#f47230", "--", "s")):
        V = np.array([[r[f"uniform|{st}|{q}"]["score"] for r in R[d]] for d in ds]); a.fill_between(x, V.min(1), V.max(1), color=c, alpha=.18, lw=0); a.plot(x, V.mean(1), color=c, ls=ls, lw=2, marker=mk, ms=6, mec="white", mew=1, label=lab, zorder=3)
        off = [f"{v:.1f} at d = {d}" for d, v in zip(ds, V.mean(1)) if v > top]
        if off: a.text(.985, .04, "flow + denoising, off the scale:\n" + "\n".join(off), transform=a.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
    r = [RE[k].get(d, np.nan) for d in ds]; m = ~np.isnan(r); a.plot(x[m], np.array(r)[m], color=MUTED, ls=":", lw=1.8, label="Resampled single embeddings (no flow)", zorder=2)
    a.axvline(ds.index(g), color=GRID, lw=6, zorder=0); a.text(ds.index(g) + .1, top * .985, "graspologic", fontsize=8, color=MUTED, va="top"); a.annotate("chosen", (ds.index(pick), np.mean([q_[f"uniform|{st}|0.2|end-nodiv"]["score"] for q_ in R[pick]])), xytext=(0, -24), textcoords="offset points", ha="center", fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
    a.set_ylim(0, top); a.set_xticks(x); a.set_xticklabels(ds); a.set_xlabel("embedding dimension d"); a.set_title(t, fontsize=11, loc="left"); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.spines["bottom"].set_color(GRID)
ax[0].set_ylabel("score (lower is better)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.02)); fig.tight_layout(rect=(0, 0, 1, .94))
for e in ("png", "pdf"): fig.savefig(os.path.join(ROOT, "results", "plots", f"dsweep.{e}"), dpi=170)
