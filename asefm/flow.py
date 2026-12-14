"""Conditional flow matching on ASE embeddings: training, sampling, likelihood."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .coupling import align, minibatch_ot_pairing


def haar_batch(B: int, d: int, device, dtype=torch.float32) -> torch.Tensor:
    Z = torch.randn(B, d, d, device=device, dtype=dtype)
    Q, R = torch.linalg.qr(Z)
    Q = Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))[:, None, :]
    flip = (torch.rand(B, device=device) < 0.5).float() * -2 + 1
    Q[:, :, 0] = Q[:, :, 0] * flip[:, None]
    return Q


def gram_t(X: torch.Tensor, signature=None) -> torch.Tensor:
    """Batched X I_pq X^T (gRDPG, 2026-12-07); X X^T for signature None or q = 0."""
    if signature is None or int(signature[1]) == 0:
        return X @ X.transpose(-1, -2)
    p, q = int(signature[0]), int(signature[1])
    s = torch.cat([torch.ones(p, device=X.device, dtype=X.dtype), -torch.ones(q, device=X.device, dtype=X.dtype)])
    return (X * s) @ X.transpose(-1, -2)


def sample_t(B: int, dist: str, device) -> torch.Tensor:
    if dist == "uniform":
        return torch.rand(B, device=device)
    if dist == "logit_normal":
        return torch.sigmoid(torch.randn(B, device=device))
    if dist == "late_mix":
        # added 2026-12-02 : half uniform (generation needs every t), half near t = 1 with 1 - t log-uniform
        # on [0.005, 0.5], so that the small-blur scores used by the Tweedie decoders are trained (Noise2Score lesson)
        u = torch.rand(B, device=device)
        late = 1 - torch.exp(torch.empty(B, device=device).uniform_(float(np.log(0.005)), float(np.log(0.5))))
        return torch.where(torch.rand(B, device=device) < 0.5, u, late)
    raise ValueError(dist)


def train_step(model, X1: torch.Tensor, A: torch.Tensor, cfg: dict) -> tuple[torch.Tensor, dict]:
    """One CFM step. X1: (B, n, d) data embeddings, A: (B, n, n) float adjacencies.

    cfg keys: sigma, coupling ('independent'|'procrustes'|'procrustes_hungarian'),
    alternations, minibatch_ot (bool), augment (bool: random O(d) x S_n gauge per
    batch), lam_bce (float), t_dist.
    """
    B, n, d = X1.shape
    dev = X1.device
    sig = cfg.get("signature")
    if sig is not None and int(sig[1]) > 0:
        # gRDPG (2026-12-07): O(d) rotations are not symmetries of X I_pq X^T, so O(d) augmentation and Procrustes
        # couplings are not valid; aligned populations with independent coupling only.
        if cfg.get("augment", False) or cfg.get("coupling", "procrustes") != "independent" or cfg.get("minibatch_ot", False):
            raise NotImplementedError("gRDPG: independent coupling, no augmentation, no minibatch OT")
    if cfg.get("augment", False) == "rotation":     # aligned populations (2026-12-04): random O(d) only, rows kept
        X1 = X1 @ haar_batch(B, d, dev, X1.dtype)
    elif cfg.get("augment", False):
        Q = haar_batch(B, d, dev, X1.dtype)
        perm = torch.stack([torch.randperm(n, device=dev) for _ in range(B)])
        X1 = torch.gather(X1, 1, perm[..., None].expand(-1, -1, d)) @ Q
        A = torch.stack([A[b][perm[b]][:, perm[b]] for b in range(B)])
    X0 = cfg["sigma"] * torch.randn_like(X1)
    if cfg.get("minibatch_ot", False):
        j = minibatch_ot_pairing(X0, X1)
        X1, A = X1[j], A[j]
    X1, A = align(X0, X1, A, cfg.get("coupling", "procrustes"), cfg.get("alternations", 5))
    t = sample_t(B, cfg.get("t_dist", "logit_normal"), dev)
    tt = t[:, None, None]
    Xt = (1 - tt) * X0 + tt * X1
    u = X1 - X0
    v = model(Xt, t)
    fm = ((v - u) ** 2).sum(-1).mean()
    loss = fm
    stats = {"fm": fm.item(), "path_sq": (u ** 2).sum((-1, -2)).mean().item()}
    lam = cfg.get("lam_bce", 0.0)
    if lam > 0:
        X1_hat = Xt + (1 - tt) * v
        P_hat = gram_t(X1_hat, sig).clamp(1e-4, 1 - 1e-4)
        offdiag = 1.0 - torch.eye(n, device=dev)
        w = offdiag[None] * tt                     # weight by t: x1-extrapolation is good near t=1
        bce = F.binary_cross_entropy(P_hat, A, weight=w.expand_as(P_hat))
        loss = loss + lam * bce
        stats["bce"] = bce.item()
    return loss, stats


@torch.no_grad()
def sample(model, n: int, d: int, num: int, sigma: float, steps: int = 32,
           solver: str = "heun", device="cpu", seed: int | None = None, signature=None):
    """Integrate dX/dt = v(X, t) from N(0, sigma^2 I). Returns (X1, A) with A uint8."""
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    X = sigma * torch.randn(num, n, d, device=device, generator=g)
    ts = torch.linspace(0, 1, steps + 1, device=device)
    for k in range(steps):
        t0, t1 = ts[k], ts[k + 1]
        dt = t1 - t0
        v0 = model(X, t0.expand(num))
        if solver == "euler":
            X = X + dt * v0
        else:
            Xe = X + dt * v0
            v1 = model(Xe, t1.expand(num))
            X = X + 0.5 * dt * (v0 + v1)
    P = gram_t(X, signature).clamp(0, 1)
    U = torch.rand(P.shape, device=device, generator=g)
    A = torch.triu((U < P).to(torch.uint8), diagonal=1)
    A = A + A.transpose(1, 2)
    return X, A


def divergence(model, X, t, exact: bool, probes: int = 4):
    """div_X v(X, t) per batch element, exact (n*d backprops) or Hutchinson."""
    with torch.enable_grad():
        X = X.detach().requires_grad_(True)
        v = model(X, t)
        if exact:
            div = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
            flat_v = v.reshape(X.shape[0], -1)
            for k in range(flat_v.shape[1]):
                g = torch.autograd.grad(flat_v[:, k].sum(), X, retain_graph=True)[0]
                div = div + g.reshape(X.shape[0], -1)[:, k]
        else:
            div = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
            for _ in range(probes):
                eps = torch.randn_like(X)
                g = torch.autograd.grad((v * eps).sum(), X, retain_graph=True)[0]
                div = div + (g * eps).sum((-1, -2))
            div = div / probes
    return v.detach(), div.detach()


def log_likelihood(model, X: torch.Tensor, sigma: float, steps: int = 32,
                   exact: bool | None = None, probes: int = 4) -> torch.Tensor:
    """log p_1^theta(X) by backward Euler integration of the instantaneous
    change of variables (Chen et al. 2018): log p1(X) = log p0(X(0)) - int div v dt.
    Gauge-invariant by Proposition 1 (up to integration error)."""
    B, n, d = X.shape
    if exact is None:
        exact = n * d <= 512
    ts = torch.linspace(1, 0, steps + 1, device=X.device, dtype=X.dtype)
    acc = torch.zeros(B, device=X.device, dtype=X.dtype)
    for k in range(steps):
        t1, t0 = ts[k], ts[k + 1]
        dt = t1 - t0
        v, div = divergence(model, X, t1.expand(B), exact, probes)
        acc = acc + div * dt
        X = X - dt * v
    D = n * d
    logp0 = -(X ** 2).sum((-1, -2)) / (2 * sigma ** 2) - 0.5 * D * math.log(2 * math.pi * sigma ** 2)
    return logp0 - acc


def orbit_correction(X: torch.Tensor) -> torch.Tensor:
    """0.5 * sum_{i<j} log(s_i^2 + s_j^2): density per O(d)-orbit vs per matrix (note, 8.5)."""
    s2 = torch.linalg.svdvals(X) ** 2                       # (B, d)
    S = s2[:, :, None] + s2[:, None, :]
    iu = torch.triu_indices(s2.shape[1], s2.shape[1], offset=1)
    return 0.5 * torch.log(S[:, iu[0], iu[1]].clamp_min(1e-12)).sum(-1)


def rdpg_residual_loglik(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """sum_{i<j} log Bernoulli(A_ij; clip(x_i^T x_j))."""
    P = (X @ X.transpose(1, 2)).clamp(1e-4, 1 - 1e-4)
    ll = A * torch.log(P) + (1 - A) * torch.log(1 - P)
    return torch.triu(ll, diagonal=1).sum((-1, -2))
