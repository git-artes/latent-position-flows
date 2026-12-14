"""Does the whole training set support more dimensions than one graph? (2026-12-13, the authors.) Training graphs only.
1. Eigenvalues above the noise level: one graph (median) vs the mean of the M node-aligned graphs, whose noise is sqrt(M) times
   smaller (edge noise only, 2 sqrt(max_i sum_j p(1-p) / M)). Split-half check: number of leading eigenvectors of the mean
   of one half that the mean of the other half reproduces (singular values of U1^T U2 > .9, subspace of that size).
2. Re-emission (no flow, no denoising): held-out training graphs against graphs resampled from the ASEs of the rest, per d,
   same 3 splits and score as the selection. Compared with the flow at the same d when its validation run exists.
Writes results/real/dim_population.md."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
L = ["# Dimensions supported by one graph and by the training set", ""]
for k, ds in (("abide", (4, 6, 7, 8, 10, 12, 16, 24, 32)), ("taxi100", (2, 3, 4, 5, 6, 7, 8, 12, 16))):
    cfg = json.load(open(os.path.join(sp.ROOT, "configs", "real", f"select_{k}_base_v0.json"))); raw = sp.make_dataset(cfg["dataset"], cfg["d"], 10_000, seed=0); A = np.stack([np.asarray(i["A"], float) for i in raw]); M, n = len(A), A.shape[1]; P = A.mean(0); w = np.linalg.eigvalsh(P)[::-1]; th = 2 * np.sqrt((P * (1 - P)).sum(1).max() / M)
    r = np.random.default_rng(0).permutation(M); top = lambda X, q: np.linalg.eigh(X)[1][:, ::-1][:, :q]; h1, h2 = A[r[:M // 2]].mean(0), A[r[M // 2:]].mean(0); rep = [q for q in range(1, 41) if np.linalg.svd(top(h1, q).T @ top(h2, q), compute_uv=False).min() > .9]; W = [np.linalg.eigh(a) for a in A]; pos = [(x[0] > 0).sum() for x in W]
    L += [f"## {k} (n = {n}, {M} training graphs; positive eigenvalues per graph: min {min(pos)})", "", f"Mean graph: {int((w > th).sum())} positive eigenvalues above its noise level ({th:.2f}); subspaces reproduced by the two halves: d = {rep}", "", "| d | re-emission, no flow (3 splits) | flow, no denoising | flow, Tweedie no divergence (eps .2) |", "|---|---|---|---|"]
    for d in ds:
        R = []
        for v in range(3):
            pm = np.random.default_rng(v).permutation(M); m = int(round(.25 * M)); va, tr = np.sort(pm[:m]), pm[m:]; ref = sp.summary([A[i] for i in va], d); g = []
            for i in np.random.default_rng(1).choice(tr, 200): e, V = W[i]; g.append(V[:, ::-1][:, :d] * np.sqrt(np.maximum(e[::-1][:d], 0)))
            R.append(sp.score(sp.summary(sp.graphs(np.stack(g), 5), d), ref)["score"])
        name = k if d == cfg["d"] else f"{'abided' if k == 'abide' else 'taxid'}{d}"; st = 40000 if k == "abide" else 80000; F = [os.path.join(sp.OUT, f"select_{name}_base_v{v}.json") for v in range(3)]; f = lambda q: f"{np.mean([json.load(open(x))['rows'][f'{st}|{q}']['score'] for x in F]):.2f}" if all(map(os.path.exists, F)) else "-"
        L.append(f"| {d} | {np.mean(R):.2f} ({'/'.join(f'{x:.2f}' for x in R)}) | {f('none')} | {f('tw-0.2-all-0')} |"); print(L[-1], flush=True)
    L.append("")
open(os.path.join(sp.ROOT, "results", "real", "dim_population.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
