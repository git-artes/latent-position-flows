"""Exact score / posterior mean of the known population (importance sampling) and torch versions of the CLT covariance
and its divergence (2026-12-10; extracted from known_score_test.py, where they are checked against the library)."""
import numpy as np
import torch

dev = torch.device("cuda:0"); torch.set_default_dtype(torch.float64); n, d, K = 116, 8, 1500
t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)


def S_of(x, Xref):
    """CLT covariance at positions x (..., d), other rows = Xref (n, d)."""
    Di = torch.linalg.inv(Xref.T @ Xref / n); p = (x @ Xref.T).clamp(0, 1); XX = (Xref[:, :, None] * Xref[:, None, :]).reshape(n, -1)
    return Di @ ((p * (1 - p)) @ XX / n).reshape(*x.shape[:-1], d, d) @ Di / n


def div_S(x, Xref):
    Di = torch.linalg.inv(Xref.T @ Xref / n); p = x @ Xref.T
    W = (1 - 2 * p) * ((p > 0) & (p < 1))
    a = Xref @ Di                                                        # dS_lk/dx_k summed: sum_j W a_jl (x_j . a_j) / n^2
    return (W * (Xref * a).sum(1)) @ a / n ** 2


def exact(y, mu, T, Xref, gen):
    """y, mu (B, d), T (B, d, d): exact score of p(y), exact posterior mean, relative effective sample size."""
    S0 = S_of(mu, Xref) + 1e-9 * torch.eye(d, device=dev); G = T @ torch.linalg.inv(T + S0)
    m0 = mu + torch.einsum("bij,bj->bi", G, y - mu); C0 = 1.5 * (T - G @ T); C0 = (C0 + C0.mT) / 2 + 1e-9 * torch.eye(d, device=dev)
    L = torch.linalg.cholesky(C0); z = torch.randn(len(y), K, d, device=dev, generator=gen); x = m0[:, None] + torch.einsum("bij,bkj->bki", L, z)
    S = S_of(x, Xref) + 1e-9 * torch.eye(d, device=dev); Ls = torch.linalg.cholesky(S); e = y[:, None] - x
    q = lambda Lc, v: torch.linalg.solve_triangular(Lc, v[..., None], upper=False)[..., 0].pow(2).sum(-1)
    Lt = torch.linalg.cholesky(T)[:, None]
    lw = -0.5 * q(Ls, e) - torch.log(torch.diagonal(Ls, dim1=-2, dim2=-1)).sum(-1) - 0.5 * q(Lt.expand(-1, K, -1, -1), x - mu[:, None]) + 0.5 * z.pow(2).sum(-1)
    w = torch.softmax(lw, 1)
    return -(w[..., None] * torch.cholesky_solve(e[..., None], Ls)[..., 0]).sum(1), (w[..., None] * x).sum(1), 1 / w.pow(2).sum(1) / K
