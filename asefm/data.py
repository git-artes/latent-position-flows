"""Graph generators, ASE, and size-bucketed datasets.

All graphs are simple, undirected, without self-loops. Adjacencies are stored as
uint8 numpy arrays; embeddings as float32.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------

def sample_from_P(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Symmetric Bernoulli sample with zero diagonal."""
    n = P.shape[0]
    U = rng.random((n, n))
    A = np.triu((U < np.clip(P, 0.0, 1.0)).astype(np.uint8), k=1)
    return A + A.T


def _block_counts(rng, n, k, sizes="equal"):
    """Block sizes for an n-node, k-block partition ("equal" or "dirichlet")."""
    if sizes == "equal":
        counts = np.full(k, n // k)
        counts[: n - counts.sum()] += 1
    elif sizes == "dirichlet":
        props = rng.dirichlet(np.full(k, 3.0))
        counts = np.maximum(1, np.round(props * n).astype(int))
        counts[-1] = n - counts[:-1].sum()
        if counts[-1] < 1:  # fall back if rounding went wrong
            counts = np.full(k, n // k)
            counts[: n - counts.sum()] += 1
    else:
        raise ValueError(sizes)
    return counts


def _block_matrix(k, p_in, p_out):
    B = np.full((k, k), p_out)
    np.fill_diagonal(B, p_in)
    return B


def sbm(rng, n, k, p_in, p_out, sizes="equal"):
    """Planted-partition SBM. Returns (A, labels, P).

    With p_in > p_out the block matrix (p_in - p_out) I + p_out 11^T is PSD,
    so the model is an RDPG of rank k. Equal sizes give eigenvalue
    multiplicity k-1 (the hard case for canonicalization).
    """
    labels = np.repeat(np.arange(k), _block_counts(rng, n, k, sizes))
    P = _block_matrix(k, p_in, p_out)[labels][:, labels]
    return sample_from_P(P, rng), labels, P


def dcsbm(rng, n, k, p_in, p_out, sizes="equal", theta=(0.5, 1.0)):
    """Degree-corrected planted-partition SBM: P_ij = theta_i theta_j B_{z_i z_j},
    theta_i ~ U(theta). Still an RDPG of rank k (x_i = theta_i nu_{z_i}), but with
    real within-block heterogeneity (a per-graph GMM is misspecified).
    Returns (A, labels, P). (Added 2026-11-26 for the denoising experiments.)"""
    labels = np.repeat(np.arange(k), _block_counts(rng, n, k, sizes))
    th = rng.uniform(theta[0], theta[1], n)
    P = np.outer(th, th) * _block_matrix(k, p_in, p_out)[labels][:, labels]
    return sample_from_P(P, rng), labels, P


def mmsb(rng, n, k, p_in, p_out, alpha=0.5):
    """Mixed-membership SBM: pi_i ~ Dirichlet(alpha 1_k), P = Pi B Pi^T. RDPG of rank k
    with latent positions spread continuously over a simplex (neither clusters nor a
    manifold a per-graph GMM can fit). labels = argmax membership.
    Returns (A, labels, P). (Added 2026-11-26 for the denoising experiments.)"""
    Pi = rng.dirichlet(np.full(k, alpha), size=n)
    P = Pi @ _block_matrix(k, p_in, p_out) @ Pi.T
    return sample_from_P(P, rng), Pi.argmax(1), P


def rgg(rng, n, radius):
    """Random geometric graph on the unit square (NOT low rank: a stress test)."""
    pts = rng.random((n, 2))
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    A = (D < radius).astype(np.uint8)
    np.fill_diagonal(A, 0)
    return A, None, None


# ----------------------------------------------------------------------------
# ASE and gauges
# ----------------------------------------------------------------------------

def ase(A: np.ndarray, d: int, signature=None) -> tuple[np.ndarray, np.ndarray]:
    """RDPG ASE: top-d (largest algebraic) eigenpairs, X = U Lambda^{1/2}.

    Negative eigenvalues among the top-d are clipped to 0 (they cannot be
    represented by an RDPG). Returns (X, eigenvalues). The eigenvector signs
    are whatever the solver returns: that is the point (Proposition 2).

    signature = (p, q), p + q = d (gRDPG, added 2026-12-07; Rubin-Delanchy et al. 2022): the top-p positive and the
    top-q negative eigenpairs, X = [U+ |L+|^1/2, U- |L-|^1/2], so that P ~ X I_pq X^T (see gram). The signature is fixed
    for the whole population (chosen from the training graphs' mean adjacency), not per graph, so that noise cannot
    change it graph by graph. Returns the signed eigenvalues. signature None or q = 0 is the RDPG ASE above.
    """
    if signature is not None and int(signature[1]) > 0:
        p, q = int(signature[0]), int(signature[1])
        assert p + q == d, (signature, d)
        w, U = np.linalg.eigh(A.astype(np.float64))
        pos, neg = np.argsort(-w)[:p], np.argsort(w)[:q]
        lp, ln = np.clip(w[pos], 0.0, None), np.clip(-w[neg], 0.0, None)
        X = np.concatenate([U[:, pos] * np.sqrt(lp)[None, :], U[:, neg] * np.sqrt(ln)[None, :]], 1)
        return X.astype(np.float32), np.r_[lp, -ln].astype(np.float32)
    w, U = np.linalg.eigh(A.astype(np.float64))
    idx = np.argsort(-w)[:d]
    lam = np.clip(w[idx], 0.0, None)
    X = U[:, idx] * np.sqrt(lam)[None, :]
    return X.astype(np.float32), lam.astype(np.float32)


def ipq_diag(signature, d: int) -> np.ndarray:
    """Diagonal of I_pq (ones for RDPG / signature None)."""
    if signature is None:
        return np.ones(d)
    p, q = int(signature[0]), int(signature[1])
    return np.r_[np.ones(p), -np.ones(q)]


def gram(X: np.ndarray, signature=None) -> np.ndarray:
    """X I_pq X^T (gRDPG edge-probability matrix before clipping); X X^T for signature None (added 2026-12-07)."""
    X = np.asarray(X, dtype=np.float64)
    return (X * ipq_diag(signature, X.shape[-1])) @ np.swapaxes(X, -1, -2)


def knn_denoise(X: np.ndarray, k: int) -> np.ndarray:
    """Replace each row by the mean of its k nearest rows (itself included).

    Motivation: X_hat = X + noise, and sampling A ~ Bernoulli(X_hat X_hat^T) adds
    Bernoulli noise a SECOND time, roughly doubling degree variance (observed:
    21 -> 45 on a fixed 2-block SBM, n = 128). Averaging over latent neighbours
    shrinks the ASE noise. O(d)- and permutation-equivariant. k <= 1 is a no-op.
    """
    if k is None or k <= 1:
        return X
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(D, axis=1)[:, :k]
    return X[idx].mean(1).astype(X.dtype)


def canonicalize_signs(X: np.ndarray) -> np.ndarray:
    """Sign convention: largest-magnitude entry of each column is positive."""
    idx = np.argmax(np.abs(X), axis=0)
    s = np.sign(X[idx, np.arange(X.shape[1])])
    s[s == 0] = 1
    return X * s[None, :]


def haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed matrix on O(d) (including reflections)."""
    Z = rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    Q = Q * np.sign(np.diag(R))[None, :]
    if rng.random() < 0.5:  # make sure reflections appear
        Q[:, 0] = -Q[:, 0]
    return Q


def apply_gauge(X: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """mode in {'raw', 'canonical', 'random'}; 'random' also permutes rows."""
    if mode == "raw":
        return X
    if mode == "canonical":
        return canonicalize_signs(X)
    if mode == "random":
        Q = haar_orthogonal(X.shape[1], rng)
        return X[rng.permutation(X.shape[0])] @ Q
    raise ValueError(mode)


# ----------------------------------------------------------------------------
# Dataset construction
# ----------------------------------------------------------------------------

def _uniform(rng, rng_spec):
    lo, hi = rng_spec
    return float(rng.uniform(lo, hi))


def aligned_templates(spec: dict, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Node templates (theta, labels) of a dcsbm_aligned population. Template 0: theta ~ U(spec["theta"]) with
    spec["theta_seed"] and blocks in node order (as in the first version); template m > 0: its own theta (seed
    theta_seed + m) and a random fraction spec["switch"] of nodes moved to another block (seed theta_seed + 1000 + m)."""
    k = int(spec["k"]); lo, hi = spec.get("theta", (0.5, 1.0)); seed = int(spec.get("theta_seed", 12345))
    base = np.repeat(np.arange(k), [n // k + (1 if r < n % k else 0) for r in range(k)])
    out = []
    for m in range(int(spec.get("templates", 1))):
        if spec.get("theta_lognormal") is not None:   # (2026-12-05) heavy-tailed degree factors: exp(s N(0,1))
            theta = np.exp(float(spec["theta_lognormal"]) * np.random.default_rng(seed + m).normal(size=n))
        else:
            theta = np.random.default_rng(seed + m).uniform(lo, hi, n)
        labels = base.copy()
        if m > 0 and float(spec.get("switch", 0.0)) > 0:
            r = np.random.default_rng(seed + 1000 + m)
            idx = r.choice(n, int(round(float(spec["switch"]) * n)), replace=False)
            labels[idx] = (labels[idx] + r.integers(1, k, size=len(idx))) % k
        out.append((theta, labels))
    return out


def make_graph(spec: dict, rng: np.random.Generator) -> dict:
    """One graph from a dataset spec (see configs/*.json, key 'dataset')."""
    n = int(rng.choice(spec["n"])) if isinstance(spec["n"], list) else int(spec["n"])
    kind = spec["type"]
    if kind in ("sbm", "dcsbm", "mmsb"):
        k = int(rng.choice(spec["k"])) if isinstance(spec["k"], list) else int(spec["k"])
        p_in = _uniform(rng, spec["p_in"])
        p_out = _uniform(rng, spec["p_out"])
        p_out = min(p_out, 0.95 * p_in)
        meta = {"n": n, "k": k, "p_in": p_in, "p_out": p_out}
        if kind == "sbm":
            A, labels, P = sbm(rng, n, k, p_in, p_out, spec.get("sizes", "equal"))
        elif kind == "dcsbm":
            A, labels, P = dcsbm(rng, n, k, p_in, p_out, spec.get("sizes", "equal"), tuple(spec.get("theta", (0.5, 1.0))))
        else:
            A, labels, P = mmsb(rng, n, k, p_in, p_out, float(spec.get("alpha", 0.5)))
    elif kind == "dcsbm_aligned":
        # aligned population (added 2026-12-02): node i keeps its identity across graphs. Each graph draws its own
        # (p_in, p_out). Node-level structure comes from aligned_templates: one template (default) or spec["templates"]
        # of them (each its own theta and, for a fraction spec["switch"] of nodes, a different block); a graph picks a
        # template uniformly. spec["jitter"] = s perturbs theta per graph, theta_i * exp(s * N(0, 1)) (individual
        # variation). With templates = 1 and jitter = 0 no extra random numbers are drawn (populations unchanged).
        # spec["families"] = [[p_in, p_out], ...] (added 2026-12-03, statistical-baseline track): a finite set of
        # graph-level parameters; each graph picks a family uniformly. With spec["family_templates"] = true, family f
        # uses node template f (needs templates = len(families)); otherwise the template is drawn as before.
        k = int(spec["k"]); f = None
        if "families" in spec:
            f = int(rng.integers(len(spec["families"]))); p_in, p_out = map(float, spec["families"][f])
        else:
            p_in = _uniform(rng, spec["p_in"]); p_out = min(_uniform(rng, spec["p_out"]), 0.95 * p_in)
        temps = aligned_templates(spec, n)
        if f is not None and spec.get("family_templates", False):
            m = f
        else:
            m = int(rng.integers(len(temps))) if len(temps) > 1 else 0
        theta, labels = temps[m]
        if float(spec.get("jitter", 0.0)) > 0:
            theta = np.clip(theta * np.exp(float(spec["jitter"]) * rng.normal(size=n)), 0.1, 0.95 / np.sqrt(p_in))  # P <= 0.9
        B = np.full((k, k), p_out); np.fill_diagonal(B, p_in)
        P = np.outer(theta, theta) * B[labels][:, labels]; np.fill_diagonal(P, 0)
        if spec.get("theta_lognormal") is not None:
            P = np.clip(P, 0.0, 1.0)                  # heavy-tailed theta can push P above 1 (2026-12-05)
        A = sample_from_P(P, rng)
        meta = {"n": n, "k": k, "p_in": p_in, "p_out": p_out, "template": m, **({"family": f} if f is not None else {})}
        return {"A": A, "labels": labels, "meta": meta, "P": P, "theta": theta}
    elif kind == "rgg":
        r = _uniform(rng, spec["radius"])
        A, labels, P = rgg(rng, n, r)
        meta = {"n": n, "radius": r}
    else:
        raise ValueError(kind)
    # "P" (true edge probabilities, None for RGG) is for evaluation scripts; make_dataset drops it
    return {"A": A, "labels": labels, "meta": meta, "P": P}


def load_file_graphs(spec: dict, split: str) -> list[np.ndarray]:
    """Real graph populations stored as npz (scripts/real_abide_build.py): arrays A (N, n, n) and split (N,).
    spec = {"type": "file", "path": <relative to the repo>, "train_split": "train", "test_split": "test"}.
    (Added 2026-12-01 for the real-data generation track.)"""
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    z = np.load(os.path.join(root, spec["path"]))
    return [a for a, s in zip(z["A"], z["split"]) if s == spec.get(f"{split}_split", split)]


def make_dataset(spec: dict, d: int, num: int, seed: int, gauge: str = "raw",
                 denoise: dict | None = None, keep_P: bool = False, split: str = "train",
                 align: dict | None = None, signature=None) -> list[dict]:
    """List of items {A, X, lam, labels, meta}. X is the ASE in the given gauge,
    optionally denoised (denoise = {"type": "knn", "k": 10}).
    For spec["type"] == "file" (real graphs) the graphs of the given split are used (at most num, in stored
    order); P and labels are None. For synthetic specs `split` is ignored.
    signature = (p, q): gRDPG embedding (see ase); alignment is then over O(p) x O(q). Only the raw gauge and no
    RDPG-specific denoising (gmm_soft, mase) are supported with q > 0."""
    rng = np.random.default_rng(seed)
    if signature is not None and int(signature[1]) > 0:
        if gauge != "raw" or (denoise and denoise.get("type") in ("gmm_soft", "mase", "knn")):
            raise NotImplementedError("gRDPG (q > 0): raw gauge and no training-side denoising only")
    items = []
    if spec.get("type") == "file":
        for A in load_file_graphs(spec, split)[:num]:
            X, lam = ase(A, d, signature)
            if denoise and denoise.get("type") == "knn":
                X = knn_denoise(X, int(denoise["k"]))
            items.append({"A": A, "X": apply_gauge(X, gauge, rng), "lam": lam, "labels": None,
                          "meta": {"type": "file"}, **({"P": None} if keep_P else {})})
        if denoise and denoise.get("type") == "mase":       # real aligned populations (added 2026-12-04)
            if gauge != "raw":
                raise NotImplementedError("mase denoising is implemented for the raw gauge only")
            mase_denoise(items, d, denoise.get("d_prime", "scree"))
        return _align_items(_precomputed_items(_gmm_soft_items(items, denoise), denoise, split), align, signature)
    for _ in range(num):
        g = make_graph(spec, rng)
        if not keep_P:
            g.pop("P", None)                 # keep dataset memory as before (keep_P=True for evaluation sets)
            g.pop("theta", None)
        X, lam = ase(g["A"], d, signature)
        if denoise and denoise.get("type") == "knn":
            X = knn_denoise(X, int(denoise["k"]))
        g["X"] = apply_gauge(X, gauge, rng)
        g["lam"] = lam
        items.append(g)
    if denoise and denoise.get("type") == "mase":
        if gauge != "raw":
            raise NotImplementedError("mase denoising is implemented for the raw gauge only")
        mase_denoise(items, d, denoise.get("d_prime", "scree"))
    return _align_items(_precomputed_items(_gmm_soft_items(items, denoise), denoise, split), align, signature)


def _precomputed_items(items: list[dict], denoise: dict | None, split: str) -> list[dict]:
    """denoise = {"type": "precomputed", "path": npz with X (num, n, d)} (2026-12-11): training targets computed elsewhere
    (e.g. denoised embeddings, scripts/make_targets.py), in the order of the TRAINING items. Applied only to split
    "train"; other sets (test, held-out) keep their ASE. Synthetic sets must be generated with the same spec and seed."""
    if denoise and denoise.get("type") == "precomputed" and split == "train":
        import os
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        X = np.load(os.path.join(root, denoise["path"]))["X"]
        assert len(X) >= len(items) and X.shape[1:] == items[0]["X"].shape, (X.shape, len(items), items[0]["X"].shape)
        for it, x in zip(items, X):
            it["X"] = x.astype(np.float32)
    return items


def gmm_soft_denoise(X: np.ndarray, S_scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Soft-GMM empirical-Bayes denoiser of one ASE (added 2026-12-04; same computation as gmm_posterior in
    scripts/denoise_flow_vs_gmm.py, "soft" output): GMM on the rows (K <= 6 by BIC, full covariances), per-component CLT
    noise S_k at the component mean (times S_scale, the calibrated noise level), clean spread T_k = [C_k - S_k]_+, and the
    posterior mean sum_k gamma_ik [mu_k + T_k C_k^-1 (x_i - mu_k)]."""
    from sklearn.mixture import GaussianMixture
    X = np.asarray(X, np.float64); n, d = X.shape
    best, best_bic = None, np.inf
    for K in range(1, 7):
        if K * (d + d * (d + 1) // 2 + 1) >= n:
            break
        gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=seed, reg_covar=1e-6).fit(X)
        b = gm.bic(X)
        if b < best_bic:
            best, best_bic = gm, b
    gamma, mu, C, pi = best.predict_proba(X), best.means_, best.covariances_, best.weights_
    Dinv = np.linalg.inv(X.T @ X / n)
    psd = lambda M: (lambda w, V: (V * np.maximum(w, 0)) @ V.T)(*np.linalg.eigh((M + M.T) / 2))
    soft = np.zeros_like(X)
    for k in range(len(pi)):
        p = np.clip(mu @ mu[k], 0, 1)
        S = S_scale * Dinv @ np.einsum("l,li,lj->ij", pi * p * (1 - p), mu, mu) @ Dinv / n
        T = psd(C[k] - S)
        soft += gamma[:, [k]] * (mu[k] + (X - mu[k]) @ (T @ np.linalg.inv(C[k])).T)
    return soft


def _gmm_soft_items(items: list[dict], denoise: dict | None) -> list[dict]:
    """denoise = {"type": "gmm_soft", "S_scale": c} (2026-12-04): every item's X replaced by its soft-GMM posterior mean
    (training targets for the noise-removal design axis). Parallel over graphs (joblib)."""
    if denoise and denoise.get("type") == "gmm_soft":
        from joblib import Parallel, delayed
        out = Parallel(n_jobs=int(denoise.get("jobs", 8)))(
            delayed(gmm_soft_denoise)(it["X"], float(denoise.get("S_scale", 1.0))) for it in items)
        for it, x in zip(items, out):
            it["X"] = x.astype(np.float32)
    return items


def _block_p(signature):
    """Number of positive columns for block (O(p) x O(q)) Procrustes; None = plain O(d)."""
    return None if signature is None or int(signature[1]) == 0 else int(signature[0])


def _align_items(items: list[dict], align: dict | None, signature=None) -> list[dict]:
    """align = {"type": "procrustes"} (added 2026-12-04): rotate every item's X to the set's generalized Procrustes
    reference (aligned nodes, common n). For a non-O(d)-equivariant model on aligned populations.
    gRDPG (signature with q > 0): block Procrustes over O(p) x O(q) (2026-12-07)."""
    if align and align.get("type") == "procrustes":
        ref = alignment_reference(items, align, signature)
        for it in items:
            it["X"] = procrustes_align(it["X"], ref, _block_p(signature)).astype(np.float32)
    return items


def alignment_reference(items: list[dict], align: dict, signature=None) -> np.ndarray:
    """Reference frame for align = {"type": "procrustes", ...} computed from a set of items (shared by make_dataset and
    the evaluation scripts, so that a model's inputs are put in the frame it was trained in)."""
    if True:
        # options (2026-12-04): "init": "first" (default) | "mean_ase" (rank-d ASE of the set's mean adjacency) | int
        # (index of the start graph); "tol": iterate to convergence (with "rounds" as the cap). Defaults reproduce the
        # first aligned runs (start Xs[0], 5 rounds).
        init = align.get("init", "first"); d = items[0]["X"].shape[1]
        if init == "mean_ase":
            init = ase(np.mean([it["A"].astype(np.float64) for it in items], 0), d, signature)[0]
        elif init == "first":
            init = None
        else:
            init = items[int(init)]["X"]
        return procrustes_reference([it["X"] for it in items], rounds=int(align.get("rounds", 5)), init=init,
                                    tol=align.get("tol"), p=_block_p(signature))


def procrustes_reference(Xs: list, rounds: int = 5, init=None, tol: float | None = None, p: int | None = None) -> np.ndarray:
    """Generalized Procrustes reference frame of aligned-node latents (added 2026-12-04): start from `init` (default
    Xs[0]), rotate every X to the current reference (orthogonal Procrustes), take the mean, repeat (as in
    scripts/node_eb.py). Default: 5 rounds (the setting of the first aligned runs). With tol, iterate until the relative
    change of the reference is below tol (at most `rounds` rounds). On ABIDE d8, 5 rounds are NOT converged (about 30
    are) and the converged frame depends on the start (flat objective); see NOTES.md 2026-12-04."""
    ref = np.asarray(Xs[0] if init is None else init, dtype=np.float64)
    for _ in range(rounds):
        new = np.mean([procrustes_align(x, ref, p) for x in Xs], 0)
        done = tol is not None and np.linalg.norm(new - ref) / np.linalg.norm(new) < tol
        ref = new
        if done:
            break
    return ref


def procrustes_align(X: np.ndarray, ref: np.ndarray, p: int | None = None) -> np.ndarray:
    """X Q with Q = argmin_{Q in O(d)} ||X Q - ref||_F (aligned nodes, same n).
    p (gRDPG, 2026-12-07): Q block-diagonal in O(p) x O(q), i.e. orthogonal Procrustes on the first p and the last
    d - p columns separately (the rotations that keep X I_pq X^T; boosts are not used: on taxi100 a full O(p,q)
    refinement changed the alignment residual by < 1%, scripts/grdpg_check.py)."""
    X = np.asarray(X, dtype=np.float64)
    if p is not None:
        out = X.copy()
        for sl in (slice(0, p), slice(p, X.shape[1])):
            if X[:, sl].shape[1]:
                U, _, Vt = np.linalg.svd(X[:, sl].T @ ref[:, sl])
                out[:, sl] = X[:, sl] @ (U @ Vt)
        return out
    U, _, Vt = np.linalg.svd(X.T @ ref)
    return X @ (U @ Vt)


def mase_denoise(items: list[dict], d: int, d_prime="scree") -> int:
    """MASE (Arroyo et al. 2021, COSIE model A_g ~ Bern(V R_g V^T)) as a training-set denoiser (added 2026-12-03).
    V = top-d' left singular vectors of the concatenated top-d (by |lambda|) eigenvectors of all graphs in `items`;
    each item's X is replaced in place by the rank-d ASE of V (V^T A V) V^T. d_prime = int or "scree" (number of
    squared singular values above 0.1 x number of graphs). Needs aligned nodes and a common n. Returns d'."""
    def top_abs(M, k):
        w, U = np.linalg.eigh((M + M.T) / 2)
        return U[:, np.argsort(-np.abs(w))[:k]]
    As = [it["A"].astype(np.float64) for it in items]
    U, s, _ = np.linalg.svd(np.concatenate([top_abs(A, d) for A in As], 1), full_matrices=False)
    dp = int(max(d, np.sum(s ** 2 > 0.1 * len(As)))) if d_prime == "scree" else int(d_prime)
    V = U[:, :dp]
    for it, A in zip(items, As):
        X, lam = ase(V @ (V.T @ A @ V) @ V.T, d)
        it["X"], it["lam"] = X, lam
    return dp


class BucketSampler:
    """Samples batches of graphs that share the same n (no padding needed)."""

    def __init__(self, items: list[dict], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.buckets: dict[int, list[int]] = {}
        for i, it in enumerate(items):
            self.buckets.setdefault(it["A"].shape[0], []).append(i)
        self.sizes = sorted(self.buckets)
        counts = np.array([len(self.buckets[s]) for s in self.sizes], dtype=float)
        self.probs = counts / counts.sum()

    def sample(self, batch_size: int) -> list[int]:
        s = self.sizes[self.rng.choice(len(self.sizes), p=self.probs)]
        return list(self.rng.choice(self.buckets[s], size=batch_size, replace=True))

    def size_distribution(self) -> tuple[list[int], np.ndarray]:
        return self.sizes, self.probs
