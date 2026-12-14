"""Per-node empirical Bayes: uses node identity without a flow (overnight 2026-12-02/03; identity report, next steps).

    python scripts/node_eb.py --data n64|n32|n128|t3|j15|t3j15|abide_d4|abide_d6|taxi100|taxi80

1. Align the training ASEs to a common frame (generalized Procrustes: align to the running mean, 5 rounds).
2. Per node i: mean mu_i and covariance C_i of its aligned rows across training graphs; noise S_bar_i = mean of its
   (rotated) CLT plug-in covariance c S_i; clean spread T_i = [C_i - S_bar_i]_+.
3. A new graph: align its ASE to the reference mean; per node, Gaussian posterior with prior N(mu_i, T_i) and noise
   c S_i(new graph): m_i = mu_i + T_i (T_i + S_i)^-1 (xhat_i - mu_i). Also the prior mean alone (m_i = mu_i, no
   information from the graph beyond its alignment).
Synthetic populations: relative P error on the 64 test graphs of identity_eval.py (compare with eval_<pop>.json).
Real data: AUC / AP for a held-out realization as in real_identity_eval.py (compare with identity_<data>.json).
c = noise calibration (ABIDE) or 1. Writes results/identity/node_eb_<data>.{json,md} or results/real/node_eb_<data>.*.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asefm.data import ase, make_dataset, make_graph  # noqa: E402
from tweedie import clt_cov  # noqa: E402

SYN = {"n64": "dcsbm_aligned_n64", "n32": "dcsbm_aligned_n32", "n128": "dcsbm_aligned_n128", "t3": "dcsbm_aligned_t3_n64",
       "j15": "dcsbm_aligned_j15_n64", "t3j15": "dcsbm_aligned_t3j15_n64"}


def rot(A, B):
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def psd(M):
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.maximum(w, 0)) @ V.T


def fit(Xs, c, rounds=5):
    ref = Xs[0]
    for _ in range(rounds):
        Qs = [rot(x, ref) for x in Xs]
        ref = np.mean([x @ Q for x, Q in zip(Xs, Qs)], 0)
    Al = np.stack([x @ Q for x, Q in zip(Xs, Qs)])                       # (G, n, d)
    mu = Al.mean(0); Cv = np.einsum("gni,gnj->nij", Al - mu, Al - mu) / (len(Xs) - 1)
    Sb = np.mean([np.einsum("ai,nab,bj->nij", Q, c * clt_cov(x), Q) for x, Q in zip(Xs, Qs)], 0)
    T = np.stack([psd(C - S) for C, S in zip(Cv, Sb)])
    return ref, mu, T


def denoise(X, c, ref, mu, T):
    Q = rot(X, ref); Xa = X @ Q
    S = np.einsum("ai,nab,bj->nij", Q, c * clt_cov(X), Q)
    m = mu + np.einsum("nij,nj->ni", T @ np.linalg.inv(T + S + 1e-12 * np.eye(X.shape[1])), Xa - mu)
    return m, mu


def Pof(X):
    return np.clip(X @ X.T, 0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    lines = [f"# Per-node empirical Bayes (identity without a flow): {a.data}", ""]
    if a.data in SYN or a.data.startswith("fam"):   # fam*: finite-family populations (2026-12-03)
        from stat_baselines import prefix_of
        pre = prefix_of(a.data)
        cfg = json.load(open(os.path.join(ROOT, "configs", "identity", f"{pre}_design_a_ids_s0.json")))
        spec, d = cfg["dataset"], cfg["d"]; c = 1.0
        train = make_dataset(spec, d, 1024, seed=cfg["seed"], gauge="raw")
        ref, mu, T = fit([it["X"].astype(np.float64) for it in train], c)
        rng = np.random.default_rng(7202); test = [make_graph(spec, rng) for _ in range(64)]
        n = test[0]["A"].shape[0]; off = ~np.eye(n, dtype=bool)
        err = {"node EB posterior": [], "node EB prior mean": []}
        for g in test:
            m, m0 = denoise(ase(g["A"], d)[0].astype(np.float64), c, ref, mu, T)
            for k, M in [("node EB posterior", m), ("node EB prior mean", m0)]:
                err[k].append(np.linalg.norm((Pof(M) - g["P"])[off]) / np.linalg.norm(g["P"][off]))
        res = {k: float(np.mean(v)) for k, v in err.items()}
        evf = os.path.join(ROOT, "results", "identity", f"eval_{pre.replace('dcsbm_aligned_', '') if a.data not in ('n32', 'n64', 'n128') else a.data}.json")
        ev = json.load(open(evf))["use1"] if os.path.exists(evf) else {}
        lines += ["Relative P error on the 64 test graphs of identity_eval.py:", "", "| estimate | P error |", "|---|---|"]
        for k, v in list(res.items()) + [(f"(from eval) {k}", v) for k, v in ev.items()]:
            lines.append(f"| {k} | {v:.4f} |")
        out = os.path.join(ROOT, "results", "identity", f"node_eb_{a.data}")
    else:
        from real_identity_eval import CAL, DATA, abide_pairs, score, taxi_pairs
        base, c, _ = DATA[a.data]
        cfg = json.load(open(os.path.join(ROOT, "configs", "real", f"{base}_design_a_independent_tunif_s0.json")))
        spec, d = cfg["dataset"], cfg["d"]; npz = os.path.join(ROOT, spec["path"])
        train = make_dataset(spec, d, 10_000, seed=0, split="train")
        ref, mu, T = fit([it["X"].astype(np.float64) for it in train], c)
        if a.data.startswith("abide"):
            pairs = abide_pairs(npz, "test", None, None)
        else:
            pairs = taxi_pairs(npz, "test", 128, np.random.default_rng(2), 1 if a.data == "taxi100" else 2)
        H = [h for p in pairs for h in (p[0], p[1])]; Tg = [h for p in pairs for h in (p[1], p[0])]
        sc = {"node EB posterior": [], "node EB prior mean": []}
        for h, t in zip(H, Tg):
            m, m0 = denoise(ase(h, d)[0].astype(np.float64), c, ref, mu, T)
            sc["node EB posterior"].append(score(Pof(m), t)); sc["node EB prior mean"].append(score(Pof(m0), t))
        res = {k: {"auc": float(np.nanmean(np.array(v)[:, 0])), "ap": float(np.nanmean(np.array(v)[:, 1]))} for k, v in sc.items()}
        lines += [f"Held-out realization ({len(pairs)} pairs, both directions):", "", "| estimate | AUC | AP |", "|---|---|---|"]
        for k, v in res.items():
            lines.append(f"| {k} | {v['auc']:.4f} | {v['ap']:.4f} |")
        f = os.path.join(ROOT, "results", "real", f"identity_{a.data}.json")
        if os.path.exists(f):
            for k, v in json.load(open(f))["denoising"].items():
                if isinstance(v, dict) and "auc" in v:
                    lines.append(f"| (from identity eval) {k} | {v['auc']:.4f} | {v['ap']:.4f} |")
        out = os.path.join(ROOT, "results", "real", f"node_eb_{a.data}")
    json.dump(res, open(out + ".json", "w"), indent=2)
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
