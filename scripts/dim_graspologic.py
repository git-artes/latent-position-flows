"""Embedding dimension as graspologic chooses it (2026-12-13). Re-implements, without installing the package,
graspologic.embed.select_dimension (svd.py, main branch, read 2026-12-13): top k = ceil(log2 n) singular values, Zhu &
Ghodsi (2006) profile likelihood, elbow 2 (the default n_elbows = 2; ASE keeps elbows[-1]). For a collection of graphs,
MultipleASE takes the MAXIMUM of the per-graph dimensions. Training graphs only. Also: size of the two parts of the
covariance removed by the denoiser (CLT part S and blur part tau^2, eps = .2). Writes results/real/dim_graspologic.md."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import norm
from select_pipeline import DATA, ROOT, make_dataset
from tweedie import clt_cov


def lik(a):
    n = len(a); out = np.zeros(n)
    for i in range(1, n + 1):
        s, t = a[:i], a[i:]
        if len(s) == 1 and len(t) == 1: out[i - 1] = -np.inf; continue
        v = (((s - s.mean()) ** 2).sum() + (((t - t.mean()) ** 2).sum() if len(t) else 0)) / (n - 1 - (i < n)); q = np.sqrt(v)
        out[i - 1] = norm.logpdf(s, s.mean(), q).sum() + (norm.logpdf(t, t.mean(), q).sum() if len(t) else 0)
    return out


def select_dimension(A, n_elbows=2):
    D = np.sort(np.abs(np.linalg.eigvalsh(A)))[::-1][:int(np.ceil(np.log2(len(A))))]; i, e = 0, []          # symmetric: singular values = |eigenvalues|
    for _ in range(n_elbows):
        if len(D[i:]) <= 1: break
        i += int(np.argmax(lik(D[i:]))) + 1; e.append(i)
    return e


if __name__ == "__main__":
    L = ["# Embedding dimension as in graspologic (training graphs)", "", "| data | n | d used | first elbow: share of graphs | second elbow (the default): share of graphs | median | max (MultipleASE) | mean graph | negative eigenvalues among the second-elbow ones |", "|---|" + "---|" * 8]
    N = ["", "Noise removed per dimension (trace / d, mean over nodes and graphs)", "", "| data | sigma | CLT part S | blur part tau^2 (eps .2) | ratio |", "|---|---|---|---|---|"]
    for k in ("abide", "taxi100", "t3", "famspmid"):
        sub, b, suf, _ = DATA[k]; cfg = json.load(open(os.path.join(ROOT, "configs", sub, f"{b}_{suf}_s0.json"))); raw = make_dataset(cfg["dataset"], cfg["d"], cfg["num_train"] if sub != "real" else 10_000, seed=cfg["seed"])[:400]; As = [np.asarray(i["A"], float) for i in raw]
        E = [select_dimension(A) for A in As]; a, z = np.array([e[0] for e in E]), np.array([e[-1] for e in E]); sh = lambda x: ", ".join(f"{v}: {np.mean(x == v):.0%}" for v in np.unique(x)); neg = np.mean([(lambda w: (w[np.argsort(-np.abs(w))[:q]] < 0).sum())(np.linalg.eigvalsh(A)) for A, q in zip(As, z)])
        L.append(f"| {k} | {len(As[0])} | {cfg['d']} | {sh(a)} | {sh(z)} | {np.median(z):.0f} | {z.max()} | {select_dimension(np.mean(As, 0))} | {neg:.1f} |")
        sg = json.load(open(os.path.join(ROOT, "results", sub, f"final_{k}_s0", "metrics.json")))["sigma"]; S = np.mean([np.trace(clt_cov(i["X"].astype(float)), axis1=1, axis2=2).mean() / cfg["d"] for i in raw[:100]]); t = (.2 * sg / .8) ** 2; N.append(f"| {k} | {sg:.3f} | {S:.5f} | {t:.5f} | {t / S:.2f} |")
    open(os.path.join(ROOT, "results", "real", "dim_graspologic.md"), "w").write("\n".join(L + N) + "\n"); print("\n".join(L + N))
