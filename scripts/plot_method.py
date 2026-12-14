"""README figure: the method from left to right with real outputs of a trained model (synthetic two-community data, d = 2): a training
graph, its ASE, the flow from noise to a new embedding, Tweedie denoising, the generated graph. -> results/plots/method.png"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import select_pipeline as sp
from clean_variants import parts
from sklearn.cluster import KMeans
from asefm.data import alignment_reference, procrustes_align
NAME = sys.argv[1] if len(sys.argv) > 1 else "t3"; PICK = int(sys.argv[2]) if len(sys.argv) > 2 else 0; TR = int(sys.argv[3]) if len(sys.argv) > 3 else 0
C = np.array(["#257de0", "#f47230"]); INK, MUTED, EDGE = "#1f1f1f", "#6b6b6b", "#9aa3ad"; dev = sp.dev
rd = os.path.join(sp.ROOT, "results", "identity", f"final_{NAME}_s0"); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; m = sp.net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]
raw = sp.make_dataset(cfg["dataset"], 2, cfg["num_train"], seed=cfg["seed"]); ref = alignment_reference(raw, cfg["align"]); A0 = np.asarray(raw[TR]["A"], float); X0 = procrustes_align(raw[TR]["X"], ref); n = len(A0)
X = sg * torch.randn(16, n, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(1)); path = [X.cpu().numpy()]; T = torch.linspace(0, 1, 65, device=dev)
with torch.no_grad():
    for a, b in zip(T[:-1], T[1:]):
        v = m(X, a.expand(16)); X = X + .5 * (b - a) * (v + m(X + (b - a) * v, b.expand(16))); path.append(X.cpu().numpy())
P = np.stack(path)[:, PICK]; y = np.stack([p for p in path])[-1].astype(float); s, dv, N = parts(m, y, sg); Z = (y + s["avg"] + dv + N)[PICK]; Y = y[PICK]; A1 = np.asarray(sp.graphs(Z[None], 5)[0], float)


def lab(X):
    u = X / np.linalg.norm(X, axis=1, keepdims=True); k = KMeans(2, n_init=10, random_state=0).fit(u); o = np.argsort([np.arctan2(*c[::-1]) for c in k.cluster_centers_]); return np.argsort(o)[k.labels_]


def net(a, A, l):
    g = nx.from_numpy_array(A); g.remove_nodes_from(list(nx.isolates(g))); g = g.subgraph(max(nx.connected_components(g), key=len)); p = nx.spring_layout(g, seed=3, k=.32, iterations=200); q = np.array([p[i] for i in g]); c = np.array([q[[l[i] == j for i in g]].mean(0) for j in (0, 1)]); th = np.arctan2(*(c[1] - c[0])[::-1]); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); q = (q - q.mean(0)) @ R; pos = dict(zip(g, q))
    a.add_collection(LineCollection([(pos[i], pos[j]) for i, j in g.edges], colors=EDGE, lw=.5, alpha=.55, zorder=1)); a.scatter(*q.T, s=34, c=C[[l[i] for i in g]], ec="white", lw=.8, zorder=2); r = np.abs(q).max() * 1.08; a.set_xlim(-r, r); a.set_ylim(-r, r)


l0, l1 = lab(X0), lab(Z); fig, ax = plt.subplots(1, 5, figsize=(15, 3.9)); fig.subplots_adjust(left=.012, right=.988, top=.80, bottom=.14, wspace=.17)
net(ax[0], A0, l0); net(ax[4], A1, l1); al = np.concatenate([X0, Y, Z, P[0]]); c0 = (al.max(0) + al.min(0)) / 2; r = (al.max(0) - al.min(0)).max() / 2 * 1.06
for a in ax[1:4]:
    a.set_xlim(c0[0] - r, c0[0] + r); a.set_ylim(c0[1] - r, c0[1] + r); a.axhline(0, color="#e6e6e6", lw=1, zorder=0); a.axvline(0, color="#e6e6e6", lw=1, zorder=0)
ax[1].scatter(*X0.T, s=34, c=C[l0], ec="white", lw=.8)
for i in range(n): ax[2].plot(P[:, i, 0], P[:, i, 1], color=C[l1[i]], lw=.9, alpha=.45, zorder=1)
ax[2].scatter(*P[0].T, s=16, c="#b5bcc4", ec="white", lw=.5, zorder=2); ax[2].scatter(*Y.T, s=34, c=C[l1], ec="white", lw=.8, zorder=3)
ax[3].add_collection(LineCollection(np.stack([Y, Z], 1), colors="#b5bcc4", lw=1.1, zorder=1)); ax[3].scatter(*Y.T, s=18, fc="white", ec="#9aa3ad", lw=1, zorder=2); ax[3].scatter(*Z.T, s=34, c=C[l1], ec="white", lw=.8, zorder=3)
for i, (a, t, u) in enumerate(zip(ax, ("Training graphs", "Spectral embeddings", "Flow matching", "Denoising", "New graph"), ("a population with the same nodes", "one noisy point per node", "from Gaussian noise to a new embedding", "learned score + CLT noise model", "independent random edges"))):
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); [x.set_visible(False) for x in a.spines.values()]; a.set_title(t, fontsize=15, color=INK, pad=22, fontweight="bold"); a.text(.5, 1.035, u, transform=a.transAxes, ha="center", fontsize=10.5, color=MUTED)
fig.canvas.draw()
for a, b in zip(ax[:-1], ax[1:]):
    p, q = a.get_position(), b.get_position(); x = (p.x1 + q.x0) / 2; yy = (p.y0 + p.y1) / 2; fig.add_artist(FancyArrowPatch((x - .011, yy), (x + .011, yy), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, lw=2, color=INK))
fig.text(.5, .035, "Synthetic two-community graphs and a trained model (not a drawing). Colors: communities estimated from the embeddings.", ha="center", fontsize=10, color=MUTED)
fig.savefig(os.path.join(sp.ROOT, "results", "plots", "method.png"), dpi=160, facecolor="white"); print("density: training", A0.mean().round(3), "new", A1.mean().round(3))
