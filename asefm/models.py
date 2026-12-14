"""Velocity fields v(X, t): (B, n, d) x (B,) -> (B, n, d).

DesignA   S_n x O(d)-equivariant, full pairwise messages, O(n^2 d) per layer
DesignB   S_n x O(d)-equivariant, low-rank graph filters, O(n d^2) per layer
NaiveTransformer  S_n-equivariant only (NOT O(d)): the ablation baseline

Every O(d)-equivariant field has the form V = F(XX^T, t) X (Villar et al. 2021).
Design A builds F from pairwise invariants; Design B restricts F to products of
low-rank matrices so it never forms an n x n matrix.

Note: no translation equivariance (unlike EGNN): in an RDPG the origin matters.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 32):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
        ang = t[:, None] * freqs[None, :] * 1000.0 / 10.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(emb)


def mlp(i, h, o, act=nn.SiLU):
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, o))


def _zero(m: nn.Linear):
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


# ----------------------------------------------------------------------------
# Design A
# ----------------------------------------------------------------------------

class DesignA(nn.Module):
    """EGNN-like network on the complete graph with 'coordinates' in R^d.

    Invariants: node s_i = ||x_i||^2, deg_i = x_i^T xbar; edge g_ij = x_i^T x_j.
    Messages m_ij = phi(W1 h_i + W2 h_j + W3 e_ij); edge and node states updated
    residually. Output v_i = (1/n) sum_j a(e_ij) x_j + b(h_i) x_i.

    Node identities (added 2026-12-02): with num_ids > 0, node i carries an integer identity id_i in
    {1, ..., num_ids} (0 = anonymous) and a learned embedding u_{id_i} is added to its initial state. Identities enter
    only through the scalar weights a_ij, b_i, so the velocity stays exactly O(d)-equivariant; it is equivariant to
    permutations applied JOINTLY to rows and identities, and anonymous nodes are exchangeable (all anonymous =
    the permutation-equivariant model). id_dropout: during training each identity is replaced by 0 with this
    probability, so that unseen nodes (e.g. new senators) fall back to structural behaviour. ids: (B, n) or (n,) long
    tensor passed to forward, or a fixed default set with set_default_ids (aligned node sets, e.g. brain regions).
    """

    def __init__(self, hidden: int = 64, layers: int = 4, num_ids: int = 0, id_dropout: float = 0.0,
                 aligned: bool = False, **_):
        super().__init__()
        self.temb = TimeEmbedding(hidden)
        self.num_ids, self.id_dropout = num_ids, id_dropout
        if num_ids > 0:
            self.id_emb = nn.Embedding(num_ids + 1, hidden)
            nn.init.normal_(self.id_emb.weight, std=0.02)
            # aligned=True: every graph has nodes 1..num_ids in the same order (fixed at construction so that the
            # buffer has the same shape when a checkpoint is loaded)
            self.register_buffer("default_ids", torch.arange(1, num_ids + 1) if aligned else torch.zeros(0, dtype=torch.long))
        self.node_in = mlp(2, hidden, hidden)
        self.edge_in = mlp(1, hidden, hidden)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({
                "wi": nn.Linear(hidden, hidden),
                "wj": nn.Linear(hidden, hidden, bias=False),
                "we": nn.Linear(hidden, hidden, bias=False),
                "phi": mlp(hidden, hidden, hidden),
                "psi": mlp(2 * hidden, hidden, hidden),
                "tfilm": nn.Linear(hidden, hidden),
                "ln_h": nn.LayerNorm(hidden),
                "ln_e": nn.LayerNorm(hidden),
            }))
        self.edge_out = _zero(nn.Linear(hidden, 1))
        self.node_out = _zero(nn.Linear(hidden, 1))

    def set_default_ids(self, ids):
        """Identities used when forward is called without ids (aligned populations: same nodes in every graph)."""
        self.default_ids = torch.as_tensor(ids, dtype=torch.long, device=self.id_emb.weight.device)

    def forward(self, X: torch.Tensor, t: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        B, n, d = X.shape
        te = self.temb(t)                                    # (B, H)
        xbar = X.mean(1, keepdim=True)                       # (B, 1, d)
        s = (X ** 2).sum(-1, keepdim=True)
        deg = (X * xbar).sum(-1, keepdim=True)
        h = self.node_in(torch.cat([s, deg], -1)) + te[:, None, :]
        if self.num_ids > 0:
            if ids is None:
                ids = self.default_ids if self.default_ids.numel() == n else torch.zeros(n, dtype=torch.long, device=X.device)
            ids = ids.to(X.device).expand(B, n) if ids.dim() == 1 else ids.to(X.device)
            if self.training and self.id_dropout > 0:
                ids = torch.where(torch.rand(ids.shape, device=X.device) < self.id_dropout, torch.zeros_like(ids), ids)
            h = h + self.id_emb(ids)
        G = X @ X.transpose(1, 2)                            # (B, n, n)
        e = self.edge_in(G[..., None])                       # (B, n, n, H)
        for L in self.layers:
            hh = L["ln_h"](h)
            m = L["phi"](L["wi"](hh)[:, :, None, :] + L["wj"](hh)[:, None, :, :] + L["we"](L["ln_e"](e)))
            e = e + m
            h = h + L["psi"](torch.cat([hh, m.mean(2)], -1)) + L["tfilm"](te)[:, None, :]
        a = self.edge_out(e).squeeze(-1)                     # (B, n, n), invariant
        b = self.node_out(h)                                 # (B, n, 1), invariant
        return (a @ X) / n + b * X


# ----------------------------------------------------------------------------
# Design B
# ----------------------------------------------------------------------------

class DesignB(nn.Module):
    """Low-rank graph filters with node-wise gates, O(n d^2).

    Global d x d matrices: C = X^T X / n, its powers, and gated covariances
    M_r = X^T diag(beta_r(h)) X / n. Node invariants q_i = x_i^T M x_i feed the
    node state h. Output v = sum_r alpha_r(h) * (X M_r) (+ alpha_0(h) X).
    Since X M with M = Q^T M Q transforms as X M Q, v is O(d)-equivariant.
    Limitation: each v_i is a node-dependent mix of global linear maps of x_i.
    """

    def __init__(self, hidden: int = 64, layers: int = 3, powers: int = 3, gated: int = 4, **_):
        super().__init__()
        self.powers, self.gated = powers, gated
        n_mats = 1 + powers + gated                          # I, C^1..C^p, M_1..M_r
        self.temb = TimeEmbedding(hidden)
        self.node_in = mlp(1 + powers + 1, hidden, hidden)   # s, x^T C^k x, deg
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({
                "beta": nn.Linear(hidden, gated),
                "upd": mlp(2 * hidden + gated, hidden, hidden),
                "tfilm": nn.Linear(hidden, hidden),
                "ln": nn.LayerNorm(hidden),
            }))
        self.alpha = _zero(nn.Linear(hidden, n_mats))

    @staticmethod
    def _quad(X, M):  # x_i^T M x_i for all i: (B, n)
        return ((X @ M) * X).sum(-1)

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, n, d = X.shape
        te = self.temb(t)
        C = X.transpose(1, 2) @ X / n                        # (B, d, d)
        Cp = [C]
        for _ in range(self.powers - 1):
            Cp.append(Cp[-1] @ C)
        xbar = X.mean(1, keepdim=True)
        feats = [(X ** 2).sum(-1)] + [self._quad(X, M) for M in Cp] + [(X * xbar).sum(-1)]
        h = self.node_in(torch.stack(feats, -1)) + te[:, None, :]
        Ms = None
        for L in self.layers:
            hh = L["ln"](h)
            beta = torch.sigmoid(L["beta"](hh))              # (B, n, r) invariant gates
            Ms = torch.einsum("bnd,bnr,bne->brde", X, beta, X) / n   # (B, r, d, d)
            q = torch.einsum("bnd,brde,bne->bnr", X, Ms, X)
            h = h + L["upd"](torch.cat([hh, hh.mean(1, keepdim=True).expand_as(hh), q], -1)) \
                + L["tfilm"](te)[:, None, :]
        alpha = self.alpha(h)                                # (B, n, n_mats)
        eye = torch.eye(d, device=X.device).expand(B, 1, d, d)
        mats = torch.cat([eye, torch.stack(Cp, 1), Ms], 1)  # (B, n_mats, d, d)
        Y = torch.einsum("bnd,bmde->bmne", X, mats)          # (B, n_mats, n, d)
        return torch.einsum("bnm,bmne->bne", alpha, Y)


# ----------------------------------------------------------------------------
# Naive (not O(d)-equivariant) baseline
# ----------------------------------------------------------------------------

class NaiveTransformer(nn.Module):
    """Permutation-equivariant transformer over node tokens, no positional
    encodings, raw coordinates as input: NOT O(d)-equivariant."""

    def __init__(self, d: int, hidden: int = 128, layers: int = 4, heads: int = 4, num_ids: int = 0,
                 aligned: bool = False, **_):
        super().__init__()
        self.temb = TimeEmbedding(hidden)
        self.inp = nn.Linear(d, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = _zero(nn.Linear(hidden, d))
        # node identities for aligned populations (added 2026-12-04; num_ids = 0 keeps the model unchanged): a learned
        # embedding per node, nodes 1..num_ids in the same order in every graph
        self.num_ids = num_ids
        if num_ids > 0:
            if not aligned:
                raise NotImplementedError("NaiveTransformer identities: aligned populations only")
            self.id_emb = nn.Embedding(num_ids, hidden)

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.inp(X) + self.temb(t)[:, None, :]
        if self.num_ids > 0:
            h = h + self.id_emb.weight[None, :X.shape[1], :]
        return self.out(self.enc(h))


class EqTransformer(nn.Module):
    """O(d)-equivariant transformer (added 2026-12-04: compare equivariance vs alignment with the same
    architecture family as NaiveTransformer). Node tokens are built from rotation-invariant quantities only
    (||x_i||^2, x_i^T xbar, identity embedding, time); self-attention gets an additive per-head bias from the Gram
    entry G_ij = x_i^T x_j; the output is v_i = (1/n) sum_j a_ij x_j + b_i x_i with invariant scalars a_ij (from h_i, h_j,
    G_ij) and b_i (from h_i). Hence v(XQ) = v(X)Q exactly. Identities as in NaiveTransformer (aligned populations)."""

    def __init__(self, hidden: int = 64, layers: int = 4, heads: int = 4, num_ids: int = 0, aligned: bool = False,
                 hidden_out: int = 32, **_):
        super().__init__()
        assert hidden % heads == 0
        self.h, self.heads = hidden, heads
        self.temb = TimeEmbedding(hidden)
        self.node_in = mlp(2, hidden, hidden)
        self.num_ids = num_ids
        if num_ids > 0:
            if not aligned:
                raise NotImplementedError("EqTransformer identities: aligned populations only")
            self.id_emb = nn.Embedding(num_ids, hidden)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict({
                "ln1": nn.LayerNorm(hidden), "qkv": nn.Linear(hidden, 3 * hidden), "proj": nn.Linear(hidden, hidden),
                "gbias": mlp(1, 16, heads), "ln2": nn.LayerNorm(hidden), "ffn": mlp(hidden, 4 * hidden, hidden)}))
        self.ln_out = nn.LayerNorm(hidden)
        self.qo, self.ko = nn.Linear(hidden, hidden_out), nn.Linear(hidden, hidden_out, bias=False)
        self.go = mlp(1, hidden_out, hidden_out)
        self.a_out = _zero(nn.Linear(hidden_out, 1))
        self.b_out = _zero(nn.Linear(hidden, 1))

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, n, d = X.shape
        s = (X ** 2).sum(-1, keepdim=True); m = (X * X.mean(1, keepdim=True)).sum(-1, keepdim=True)
        h = self.node_in(torch.cat([s, m], -1)) + self.temb(t)[:, None, :]
        if self.num_ids > 0:
            h = h + self.id_emb.weight[None, :n, :]
        G = (X @ X.transpose(1, 2))[..., None]                                   # (B, n, n, 1), invariant
        dh = self.h // self.heads
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["ln1"](h)).view(B, n, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + blk["gbias"](G).permute(0, 3, 1, 2)
            o = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, n, self.h)
            h = h + blk["proj"](o)
            h = h + blk["ffn"](blk["ln2"](h))
        h = self.ln_out(h)
        a = self.a_out(torch.nn.functional.silu(self.qo(h)[:, :, None, :] + self.ko(h)[:, None, :, :] + self.go(G)))[..., 0]
        return (a @ X) / n + self.b_out(h) * X


def build_model(cfg: dict, d: int) -> nn.Module:
    kind = cfg["type"]
    kw = {k: v for k, v in cfg.items() if k != "type"}
    if kind == "design_a":
        return DesignA(**kw)
    if kind == "design_b":
        return DesignB(**kw)
    if kind == "naive":
        return NaiveTransformer(d=d, **kw)
    if kind == "eqtransformer":
        return EqTransformer(**kw)
    raise ValueError(kind)
