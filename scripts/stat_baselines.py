"""Statistical baselines for aligned (identity) populations: family-mean ASE, MASE/COSIE, MASE + clustering of R
(2026-12-03; the authors proposal + the COSIE comparison).

    python scripts/stat_baselines.py --data n64|n32|n128|t3|j15|t3j15|famshmid|famspmid|famshlo|...

Estimators of a test graph's P (relative off-diagonal Frobenius error, the same 64 test graphs as identity_eval.py and
node_eb.py, seed 7202):
- ASE: the test graph's own rank-d ASE.
- family-mean ASE (oracle labels): ASE_d of the mean adjacency of the training graphs of the test graph's family
  (family = meta["family"] for finite-family populations, else the node template). Ignores the test graph itself.
  Exact when P is shared within a family (finite families, no jitter).
- family subspace + own R (oracle labels): V = top-d eigenvectors (by |lambda|) of that family mean, R = V^T A V of
  the test graph, P = V R V^T.
- MASE (no labels; Arroyo et al. 2021, COSIE model A_g ~ Bern(V R_g V^T)): top-d eigenvectors (by |lambda|) of every
  training graph, concatenated (n x dM); V = its top-d' left singular vectors; R_g = V^T A_g V. d' in {d, d x templates,
  scree}; scree = number of squared singular values above 0.1 M (directions used by >= ~10% of the graphs), which
  needs neither labels nor the number of families.
- MASE + R clustering (no labels; "identify the family, then pool"): GMM (full covariances, K in 1..8 by BIC) on
  vech(R_g) of the training graphs; a test graph's R is replaced by the responsibility-weighted cluster means (soft) or
  the mean of its most likely cluster (hard). d' = scree. Family recovery: adjusted Rand index of the hard clusters vs
  the true families on the test graphs.
- cluster-mean ASE (no labels; the authors two-step with an estimated step 1): the training graphs are assigned to the
  GMM's hard clusters above, and a test graph gets ASE_d of the mean adjacency of the training graphs in its cluster.
- Bayes oracle (finite families without jitter: exact discrete posterior over (family, template); continuous
  populations: copied from identity_eval.py). Its MAP family accuracy is the best possible family recovery.
Writes results/identity/stat_baselines_<data>.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asefm.data import ase, make_dataset, make_graph  # noqa: E402

SYN = {"n64": "dcsbm_aligned_n64", "n32": "dcsbm_aligned_n32", "n128": "dcsbm_aligned_n128", "t3": "dcsbm_aligned_t3_n64",
       "j15": "dcsbm_aligned_j15_n64", "t3j15": "dcsbm_aligned_t3j15_n64"}


def prefix_of(data):
    if data in SYN:
        return SYN[data]
    import re
    return f"dcsbm_aligned_{data}" if re.search(r"_n\d+$", data) else f"dcsbm_aligned_{data}_n64"   # famshmid_n32 etc.


def eval_key(data):
    if data in ("n64", "n32", "n128"):
        return data
    return prefix_of(data).replace("dcsbm_aligned_", "")


def top_abs_eigvecs(M, k):
    w, U = np.linalg.eigh((M + M.T) / 2)
    return U[:, np.argsort(-np.abs(w))[:k]]


def relerr(Ph, P, off):
    return float(np.linalg.norm((np.clip(Ph, 0, 1) - P)[off]) / np.linalg.norm(P[off]))


def vech(R):
    return R[np.triu_indices(len(R))]


def unvech(v, k):
    R = np.zeros((k, k)); R[np.triu_indices(k)] = v
    return R + np.triu(R, 1).T


def family(it):
    m = it["meta"]
    return int(m["family"]) if "family" in m else int(m.get("template", 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "configs", "identity", f"{prefix_of(a.data)}_design_a_ids_s0.json")))
    spec, d = cfg["dataset"], cfg["d"]
    train = make_dataset(spec, d, 1024, seed=cfg["seed"], gauge="raw")
    rng = np.random.default_rng(7202); test = [make_graph(spec, rng) for _ in range(64)]   # as node_eb.py / identity_eval.py
    n = test[0]["A"].shape[0]; off = ~np.eye(n, dtype=bool); M = len(train)
    fams = sorted({family(it) for it in train}); T = int(spec.get("templates", 1))
    Abar = {f: np.mean([it["A"].astype(np.float64) for it in train if family(it) == f], 0) for f in fams}
    Xbar = {f: ase(Abar[f], d)[0].astype(np.float64) for f in fams}
    Vf = {f: top_abs_eigvecs(Abar[f], d) for f in fams}
    Ucat = np.concatenate([top_abs_eigvecs(it["A"].astype(np.float64), d) for it in train], 1)
    Uall, s, _ = np.linalg.svd(Ucat, full_matrices=False)
    d_scree = int(max(d, np.sum(s ** 2 > 0.1 * M)))
    dps = sorted({d, d * T, d_scree})
    names = {dp: f"MASE, d'={dp}" + (" (scree)" if dp == d_scree else "") + " (no labels)" for dp in dps}
    err = {"ASE (own graph)": [], "family-mean ASE (oracle labels)": [], "family subspace + own R (oracle labels)": []}
    for dp in dps:
        err[names[dp]] = []
    # MASE + clustering of R (d' = scree)
    V = Uall[:, :d_scree]
    Rtr = np.stack([vech(V.T @ it["A"].astype(np.float64) @ V) for it in train])
    mu, sd = Rtr.mean(0), Rtr.std(0) + 1e-9; Z = (Rtr - mu) / sd
    gms = [GaussianMixture(K, covariance_type="full", n_init=3, random_state=0, reg_covar=1e-4).fit(Z) for K in range(1, 9)]
    gm = min(gms, key=lambda g: g.bic(Z)); K = gm.n_components
    Rmeans = gm.means_ * sd + mu
    err["MASE + R clustering, soft (no labels)"] = []; err["MASE + R clustering, hard (no labels)"] = []
    err["cluster-mean ASE (no labels)"] = []
    ctr = gm.predict(Z); Xc = {}
    for c in np.unique(ctr):
        Xc[int(c)] = ase(np.mean([it["A"].astype(np.float64) for it, cc in zip(train, ctr) if cc == c], 0), d)[0].astype(np.float64)
    hard_lab, true_lab = [], []
    use_oracle = float(spec.get("jitter", 0.0)) == 0
    if use_oracle:
        from identity_eval import family_oracle, oracle
        err["Bayes oracle"] = []; or_correct = []
    for g in test:
        A, P, f = g["A"].astype(np.float64), g["P"], family(g)
        X = ase(A, d)[0].astype(np.float64); err["ASE (own graph)"].append(relerr(X @ X.T, P, off))
        X = Xbar[f]; err["family-mean ASE (oracle labels)"].append(relerr(X @ X.T, P, off))
        W = Vf[f]; err["family subspace + own R (oracle labels)"].append(relerr(W @ (W.T @ A @ W) @ W.T, P, off))
        for dp in dps:
            W = Uall[:, :dp]; err[names[dp]].append(relerr(W @ (W.T @ A @ W) @ W.T, P, off))
        z = (vech(V.T @ A @ V) - mu) / sd; r = gm.predict_proba(z[None])[0]
        Rs = unvech(r @ Rmeans, d_scree); Rh = unvech(Rmeans[int(np.argmax(r))], d_scree)
        err["MASE + R clustering, soft (no labels)"].append(relerr(V @ Rs @ V.T, P, off))
        err["MASE + R clustering, hard (no labels)"].append(relerr(V @ Rh @ V.T, P, off))
        hard_lab.append(int(np.argmax(r))); true_lab.append(f)
        c = int(np.argmax(r)); Xh = Xc.get(c)
        if Xh is None:   # cluster without training members (cannot happen with predict on the same GMM, kept for safety)
            Xh = ase(np.mean([it["A"].astype(np.float64) for it in train], 0), d)[0].astype(np.float64)
        err["cluster-mean ASE (no labels)"].append(relerr(Xh @ Xh.T, P, off))
        if use_oracle:
            if "families" in spec:
                Po, post = family_oracle(g["A"], spec); or_correct.append(int(np.argmax(post) == f))
            else:
                Po = oracle(g["A"], spec)
            err["Bayes oracle"].append(relerr(Po, P, off))
    res = {k: float(np.mean(v)) for k, v in err.items()}
    info = {"d_scree": d_scree, "K_bic": K, "ari_mase_clusters": float(adjusted_rand_score(true_lab, hard_lab))}
    if use_oracle and "families" in spec:
        info["oracle_family_accuracy"] = float(np.mean(or_correct))
    res["_info"] = info
    lines = [f"# Statistical baselines (aligned nodes): {a.data}", "",
             f"{M} training graphs, {len(fams)} families, {T} template(s), d={d}; relative P error on the 64 test graphs "
             f"of node_eb.py / identity_eval.py.", "",
             f"MASE scree d' = {d_scree}; GMM on R: K = {K} (BIC); family recovery ARI (MASE clusters) = "
             f"{info['ari_mase_clusters']:.3f}" + (f"; Bayes-oracle family accuracy = {info['oracle_family_accuracy']:.3f}"
                                                   if "oracle_family_accuracy" in info else ""), "",
             "| estimate | P error |", "|---|---|"]
    for k, v in res.items():
        if not k.startswith("_"):
            lines.append(f"| {k} | {v:.4f} |")
    eb = os.path.join(ROOT, "results", "identity", f"node_eb_{a.data}.json")
    if os.path.exists(eb):
        for k, v in json.load(open(eb)).items():
            lines.append(f"| (node_eb) {k} | {v:.4f} |")
    evf = os.path.join(ROOT, "results", "identity", f"eval_{eval_key(a.data)}.json")
    if os.path.exists(evf):
        for k, v in json.load(open(evf))["use1"].items():
            lines.append(f"| (identity eval) {k} | {v:.4f} |")
    else:
        lines.append("| (identity eval) | not yet available |")
    out = os.path.join(ROOT, "results", "identity", f"stat_baselines_{a.data}")
    json.dump(res, open(out + ".json", "w"), indent=2)
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
