"""Couplings between source samples X0 and data samples X1 (both (B, n, d)).

independent            : X1 used as is (Section 5 of the note)
procrustes             : X1 <- X1 Q*, Q* = argmin_Q ||X0 - X1 Q||  (Section 6.1)
procrustes_hungarian   : alternate Hungarian row matching and Procrustes (6.3)
minibatch_ot (flag)    : re-pair X0 and X1 inside the batch with Procrustes cost
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def procrustes(X0: torch.Tensor, X1: torch.Tensor) -> torch.Tensor:
    """Batched orthogonal Procrustes: Q* = U V^T with X1^T X0 = U S V^T."""
    M = X1.transpose(-1, -2) @ X0
    U, _, Vh = torch.linalg.svd(M)
    return U @ Vh


def procrustes_sqdist(X0: torch.Tensor, X1: torch.Tensor) -> torch.Tensor:
    """min_Q ||X0 - X1 Q||^2 = ||X0||^2 + ||X1||^2 - 2 ||X1^T X0||_*  (= d_BW^2)."""
    M = X1.transpose(-1, -2) @ X0
    nuc = torch.linalg.svdvals(M).sum(-1)
    return (X0 ** 2).sum((-1, -2)) + (X1 ** 2).sum((-1, -2)) - 2 * nuc


def hungarian_rows(X0: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Permutation c such that Y[c] best matches X0 row by row (squared distance)."""
    C = ((X0[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    _, c = linear_sum_assignment(C)
    return c


_POOL = None


def _pool() -> ThreadPoolExecutor:
    """Thread pool for per-graph Hungarian matching. scipy's linear_sum_assignment
    releases the GIL, so threads give a ~5x speed-up with bit-identical results
    (each graph is solved independently and deterministically). ASEFM_THREADS=1 disables."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max(1, int(os.environ.get("ASEFM_THREADS", min(8, os.cpu_count() or 1)))))
    return _POOL


def _hungarian_procrustes_perm(X0b: np.ndarray, Yb: np.ndarray, alternations: int) -> np.ndarray:
    """Alternate Hungarian row matching and Procrustes for one graph; return the row permutation."""
    perm = np.arange(X0b.shape[0])
    for _ in range(alternations):
        c = hungarian_rows(X0b, Yb)
        Yb = Yb[c]
        perm = perm[c]
        M = Yb.T @ X0b
        U, _, Vt = np.linalg.svd(M)
        Yb = Yb @ (U @ Vt)
    return perm


def align(X0: torch.Tensor, X1: torch.Tensor, A: torch.Tensor | None,
          mode: str, alternations: int = 5):
    """Return aligned (X1, A). A (B, n, n) is permuted consistently with rows of X1."""
    if mode == "independent":
        return X1, A
    if mode == "procrustes":
        return X1 @ procrustes(X0, X1), A
    if mode == "procrustes_hungarian":
        Y = X1 @ procrustes(X0, X1)
        X0n = X0.detach().cpu().numpy()
        Yn = Y.detach().cpu().numpy()
        perms = list(_pool().map(lambda b: _hungarian_procrustes_perm(X0n[b], Yn[b], alternations),
                                 range(X0.shape[0])))
        P = torch.as_tensor(np.stack(perms), device=X1.device)
        idx = P[..., None].expand(-1, -1, X1.shape[-1])
        X1p = torch.gather(X1, 1, idx)
        X1p = X1p @ procrustes(X0, X1p)
        if A is not None:
            Ap = torch.stack([A[b][P[b]][:, P[b]] for b in range(A.shape[0])])
        else:
            Ap = None
        return X1p, Ap
    raise ValueError(mode)


def minibatch_ot_pairing(X0: torch.Tensor, X1: torch.Tensor) -> np.ndarray:
    """Assignment j(i) minimizing sum_i d_BW^2(X0_i, X1_j(i)) within the batch."""
    B = X0.shape[0]
    X0e = X0[:, None].expand(B, B, *X0.shape[1:])
    X1e = X1[None, :].expand(B, B, *X1.shape[1:])
    C = procrustes_sqdist(X0e.reshape(-1, *X0.shape[1:]), X1e.reshape(-1, *X1.shape[1:]))
    C = C.reshape(B, B).detach().cpu().numpy()
    _, j = linear_sum_assignment(C)
    return j
