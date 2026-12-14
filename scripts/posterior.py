"""Posterior moments of clean latents from the flow's score (denoising track, DENOISING_PLAN.md Experiment A).

Conventions (as in scripts/tweedie.py): flow time t in [0, 1], data at t = 1, source N(0, sigma^2 I).
At t = 1 - eps the denoiser D(y) = t y + eps v(t y, t) = E[X_1 | X_t / t = y] removes isotropic blur of std
tau = eps sigma / t. With the ASE CLT noise S_i (scripts/tweedie.clt_cov) and Sigma_tot,i = S_i + tau^2 I:
    score        g = (D(y) - y) / tau^2                       (grad log q_tau, q_tau = p_Xhat * N(0, tau^2))
    mean         m_i = y_i + Sigma_tot,i g_i
    covariance   C_i = Sigma_tot,i + Sigma_tot,i H_ii Sigma_tot,i,   H_ii = (J_ii - I) / tau^2
with J_ii the d x d diagonal block of the Jacobian of D. These are exact posterior moments of X given Y = y when
Y = X + N(0, Sigma_tot) row-wise (Gaussian, rows independent). See scripts/denoise_analytic_check.py.
"""
from __future__ import annotations

import numpy as np
import torch

from tweedie import clt_cov


def _D(model, y, eps):
    t = 1.0 - eps
    tt = torch.full((y.shape[0],), t, device=y.device)
    return t * y + eps * model(t * y, tt)


def denoiser_jacobian_blocks(model, Y: np.ndarray, eps: float, dev, mode: str = "exact", probes: int = 32,
                             chunk: int = 4, seed: int = 0, vchunk: int = 16):
    """D(Y) and the diagonal Jacobian blocks J_ii of D, for Y (B, n, d).
    mode 'exact': n*d vector-Jacobian products (batched over graphs and over output coordinates).
    mode 'probe': random-sign probing, u = s * e_k (s_j = +-1 per node), J_ii[k, :] ~ mean_r s_i (J^T u)_i
                  (unbiased; noise from off-diagonal blocks)."""
    B, n, d = Y.shape
    Ds, Js = [], []
    g = torch.Generator(device=dev); g.manual_seed(seed)
    for b0 in range(0, B, chunk):
        y = torch.as_tensor(Y[b0:b0 + chunk], dtype=torch.float32, device=dev).requires_grad_(True)
        out = _D(model, y, eps)
        bs = y.shape[0]
        J = torch.zeros(bs, n, d, d, device=dev)
        if mode == "exact":
            # grad of out[:, i, k] w.r.t. y gives row (i, k) of each graph's Jacobian (graphs are independent)
            eye = torch.eye(n * d, device=dev).reshape(n * d, n, d)
            for c0 in range(0, n * d, vchunk):
                V = eye[c0:c0 + vchunk][:, None].expand(-1, bs, n, d)
                G = torch.autograd.grad(out, y, V, retain_graph=True, is_grads_batched=True)[0]  # (m, bs, n, d)
                for r, idx in enumerate(range(c0, min(c0 + vchunk, n * d))):
                    i, k = divmod(idx, d)
                    J[:, i, k, :] = G[r, :, i, :]
        else:
            for _ in range(probes):
                s = (torch.randint(0, 2, (bs, n), generator=g, device=dev) * 2 - 1).float()
                for k in range(d):
                    u = torch.zeros(bs, n, d, device=dev); u[..., k] = s
                    G = torch.autograd.grad(out, y, u, retain_graph=True)[0]        # (J^T u): row k of J_ii in G_i
                    J[:, :, k, :] += s[..., None] * G
            J /= probes
        Ds.append(out.detach().double().cpu().numpy()); Js.append(J.double().cpu().numpy())
    return np.concatenate(Ds), np.concatenate(Js)


def project_cov(C: np.ndarray, cap: np.ndarray):
    """Symmetrize and clip eigenvalues to [0, cap_i]. Returns (C_proj, chol-like factor L with L L^T = C, clipped)."""
    C = 0.5 * (C + np.swapaxes(C, -1, -2))
    w, V = np.linalg.eigh(C)
    neg, over = (w < 0).any(-1), (w > cap[..., None]).any(-1)
    # clipped magnitude relative to the cap: how far outside [0, cap] the raw eigenvalues are
    mag = (np.clip(-w, 0, None).sum(-1) + np.clip(w - cap[..., None], 0, None).sum(-1)) / cap
    w = np.clip(w, 0, cap[..., None])
    L = V * np.sqrt(w)[..., None, :]
    stats = {"clip_neg_frac": float(neg.mean()), "clip_over_frac": float(over.mean()),
             "clip_any_frac": float((neg | over).mean()), "clip_mag_mean": float(mag.mean())}
    return L @ np.swapaxes(L, -1, -2), L, stats


def posterior(model, Y: np.ndarray, eps: float, sigma: float, dev, S: np.ndarray | None = None,
              S_scale: float = 1.0, cov_with: str = "tot", jac_mode: str = "exact", probes: int = 32,
              need_cov: bool = True, signature=None):
    """Posterior mean (B, n, d) and covariance factor (B, n, d, d) for inputs Y.
    S: (B, n, d, d) noise covariances (default: CLT plug-in from Y) times S_scale.
    cov_with 'tot' (Sigma_tot, consistent with the mean) or 'S' (ablation (a): S + S H S)."""
    B, n, d = Y.shape
    tau2 = (eps * sigma / (1 - eps)) ** 2
    if S is None:
        S = np.stack([clt_cov(y.astype(np.float64), signature=signature) for y in Y])   # gRDPG: signature
    S = S * S_scale
    St = S + tau2 * np.eye(d)
    if need_cov:
        D, J = denoiser_jacobian_blocks(model, Y, eps, dev, mode=jac_mode, probes=probes)
    else:
        from tweedie import flow_denoiser
        D, J = flow_denoiser(model, Y, eps, dev), None
    g = (D - Y) / tau2
    m = Y + np.einsum("bnij,bnj->bni", St, g)
    out = {"mean": m, "tau2": tau2, "S": S}
    if need_cov:
        H = (J - np.eye(d)) / tau2
        W = St if cov_with == "tot" else S
        C = W + W @ H @ W
        cap = np.linalg.eigvalsh(W)[..., -1]
        C, L, stats = project_cov(C, cap)
        out.update(C=C, L=L, **stats)
    return out


def draw(post, rng, k: int = 1):
    """k posterior samples per graph, rows independent: m_i + L_i z_i."""
    m, L = post["mean"], post["L"]
    return [m + np.einsum("bnij,bnj->bni", L, rng.normal(size=m.shape)) for _ in range(k)]


def one_step_mle(X: np.ndarray, A: np.ndarray, clamp=1e-3) -> np.ndarray:
    """Efficient per-graph estimator without a prior (one Fisher-scoring step from the ASE; Xie & Xu, JASA 2023):
    x_i <- x_i + I_i^{-1} sum_{j != i} (A_ij - p_ij) / (p_ij (1 - p_ij)) x_j,  I_i = sum_{j != i} x_j x_j^T / (p (1-p))."""
    X = X.astype(np.float64)
    P = np.clip(X @ X.T, clamp, 1 - clamp)
    W = 1.0 / (P * (1 - P)); np.fill_diagonal(W, 0.0)
    R = (A - P) * W; np.fill_diagonal(R, 0.0)
    I = np.einsum("ij,jk,jl->ikl", W, X, X)
    g = R @ X
    return X + np.linalg.solve(I, g[..., None])[..., 0]


def clt_cov_divergence(X: np.ndarray, clip=(0.0, 1.0), Delta: np.ndarray | None = None, signature=None) -> np.ndarray:
    """Row-wise divergence of the CLT covariance, (div S)_i,l = sum_k dS_i[l, k] / dx_i[k], with S_i = S(x_i) as in
    tweedie.clt_cov and the other rows (and Delta) held fixed:
        S(x) = Delta^-1 M(x) Delta^-1 / n,  M(x) = (1/n) sum_j p_j (1 - p_j) x_j x_j^T,  p_j = x^T x_j
        dM/dx_k = (1/n) sum_j (1 - 2 p_j) x_jk x_j x_j^T     (p_j clipped: zero derivative outside the clip range)
    Heteroscedastic Tweedie (noise covariance depending on the clean point): E[x | y] ~ y + S grad log p(y) + div S(y)
    to first order in S; the last term points towards larger noise (added 2026-12-01).
    gRDPG (signature (p, q), 2026-12-07): p_j = x^T I_pq x_j, so dp_j/dx = I_pq x_j, and S = I_pq Delta^-1 M Delta^-1 I_pq / n."""
    X = X.astype(np.float64)
    n, d = X.shape
    Dinv = np.linalg.inv(X.T @ X / n if Delta is None else Delta)     # Delta: optional noise-corrected second moment
    s = np.ones(d) if signature is None else np.r_[np.ones(int(signature[0])), -np.ones(int(signature[1]))]
    Dinv_s = s[:, None] * Dinv                                          # I_pq Delta^-1 (left factor); right: Delta^-1 I_pq
    P = (X * s) @ X.T
    inside = ((P > clip[0]) & (P < clip[1])).astype(np.float64)
    W = (1 - 2 * np.clip(P, *clip)) * inside                               # (n, n): (1 - 2 p_ij)
    # dM_i/dx_k = (1/n) sum_j W_ij (I X)_jk X_j X_j^T  -> (n, k, d, d)
    dM = np.einsum("ij,jk,jl,jm->iklm", W, X * s, X, X) / n
    dS = np.einsum("la,ikab,bm->iklm", Dinv_s, dM, Dinv_s.T) / n               # (n, k, l, m): dS_i[l, m] / dx_k
    return np.einsum("iklk->il", dS)                                            # sum_k dS_i[l, k] / dx_k
