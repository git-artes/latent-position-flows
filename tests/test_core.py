"""Sanity tests. Run:  python tests/test_core.py   (or: pytest tests/)

They check the properties the method relies on (note, Sections 5-8):
equivariance of the velocity networks, Procrustes optimality, the per-sample
identity behind Proposition 2, and gauge invariance of the likelihood.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from asefm.coupling import align, procrustes, procrustes_sqdist   # noqa: E402
from asefm.data import ase, make_dataset, sbm                      # noqa: E402
from asefm.flow import haar_batch, log_likelihood, orbit_correction, train_step  # noqa: E402
from asefm.models import DesignA, DesignB, NaiveTransformer        # noqa: E402

torch.manual_seed(0)
DT = torch.float64


def _gauge(X):
    B, n, d = X.shape
    Q = haar_batch(B, d, X.device, X.dtype)
    perm = torch.stack([torch.randperm(n) for _ in range(B)])
    PX = torch.gather(X, 1, perm[..., None].expand(-1, -1, d))
    return PX @ Q, perm, Q


def _randomize(model):
    # outputs are zero-initialised; perturb so the test is not trivial
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return model


def test_equivariance():
    for M in [DesignA(hidden=16, layers=2), DesignB(hidden=16, layers=2)]:
        M = _randomize(M.to(DT))
        X = torch.randn(3, 20, 3, dtype=DT) * 0.5
        t = torch.rand(3, dtype=DT)
        v = M(X, t)
        gX, perm, Q = _gauge(X)
        gv = torch.gather(v, 1, perm[..., None].expand(-1, -1, 3)) @ Q
        err = (M(gX, t) - gv).abs().max().item()
        assert err < 1e-6, (type(M).__name__, err)
        assert v.abs().max() > 1e-3
    print("equivariance OK")


def test_naive_not_orthogonally_equivariant():
    M = _randomize(NaiveTransformer(d=3, hidden=16, layers=1, heads=2).to(DT))
    X = torch.randn(2, 10, 3, dtype=DT)
    t = torch.rand(2, dtype=DT)
    Q = haar_batch(2, 3, X.device, DT)
    err = (M(X @ Q, t) - M(X, t) @ Q).abs().max().item()
    assert err > 1e-3, err
    print("naive baseline is not O(d)-equivariant (as intended) OK")


def test_procrustes():
    X0 = torch.randn(4, 30, 3, dtype=DT)
    X1 = torch.randn(4, 30, 3, dtype=DT)
    Q = procrustes(X0, X1)
    best = ((X0 - X1 @ Q) ** 2).sum((-1, -2))
    assert torch.allclose(best, procrustes_sqdist(X0, X1), atol=1e-8)
    for _ in range(50):
        R = haar_batch(4, 3, X0.device, DT)
        assert (((X0 - X1 @ R) ** 2).sum((-1, -2)) >= best - 1e-9).all()
    # aligned cross-Gram is symmetric PSD (horizontality, note 6.4)
    M = (X1 @ Q).transpose(1, 2) @ X0
    assert torch.allclose(M, M.transpose(1, 2), atol=1e-8)
    assert (torch.linalg.eigvalsh(M) > -1e-8).all()
    print("Procrustes OK")


def test_hungarian_coupling_shortens_paths():
    X1 = torch.randn(2, 40, 2, dtype=DT)
    X0 = torch.randn(2, 40, 2, dtype=DT)
    A = torch.zeros(2, 40, 40, dtype=DT)
    d_ind = ((X1 - X0) ** 2).sum().item()
    Y, _ = align(X0, X1, A, "procrustes")
    d_pro = ((Y - X0) ** 2).sum().item()
    Y, _ = align(X0, X1, A, "procrustes_hungarian")
    d_hun = ((Y - X0) ** 2).sum().item()
    assert d_hun <= d_pro + 1e-9 <= d_ind + 1e-9, (d_ind, d_pro, d_hun)
    print(f"couplings: independent {d_ind:.1f} >= procrustes {d_pro:.1f} >= hungarian {d_hun:.1f} OK")


def test_prop2_identity():
    """Per-sample identity in the proof of Proposition 2:
    ||v(g Xt) - g(X1 - X0)|| = ||v(Xt) - (X1 - X0)|| for equivariant v."""
    M = _randomize(DesignA(hidden=16, layers=2).to(DT))
    X0 = torch.randn(3, 15, 2, dtype=DT); X1 = torch.randn(3, 15, 2, dtype=DT)
    t = torch.rand(3, dtype=DT); tt = t[:, None, None]
    l1 = ((M((1 - tt) * X0 + tt * X1, t) - (X1 - X0)) ** 2).sum()
    Q = haar_batch(3, 2, X0.device, DT)
    gX0, gX1 = X0 @ Q, X1 @ Q
    l2 = ((M((1 - tt) * gX0 + tt * gX1, t) - (gX1 - gX0)) ** 2).sum()
    assert abs(l1.item() - l2.item()) < 1e-8
    print("Proposition 2 identity OK")


def test_likelihood_gauge_invariance():
    M = _randomize(DesignB(hidden=16, layers=2).to(DT))
    X = torch.randn(2, 12, 2, dtype=DT) * 0.5
    gX, _, _ = _gauge(X)
    l1 = log_likelihood(M, X, sigma=0.5, steps=16, exact=True)
    l2 = log_likelihood(M, gX, sigma=0.5, steps=16, exact=True)
    assert torch.allclose(l1, l2, atol=1e-6), (l1, l2)
    c1, c2 = orbit_correction(X), orbit_correction(gX)
    assert torch.allclose(c1, c2, atol=1e-8)
    print("likelihood gauge invariance OK", l1.tolist())


def test_ase_sbm():
    rng = np.random.default_rng(0)
    A, labels, _ = sbm(rng, 200, 2, 0.5, 0.1)
    X, lam = ase(A, 2)
    m0, m1 = X[labels == 0].mean(0), X[labels == 1].mean(0)
    assert abs(np.linalg.norm(m0) - np.sqrt(0.5)) < 0.03
    cos = m0 @ m1 / np.linalg.norm(m0) / np.linalg.norm(m1)
    assert abs(cos - 0.2) < 0.05
    print("ASE on SBM OK (norm %.3f, cos %.3f)" % (np.linalg.norm(m0), cos))


def test_new_generators():
    """dcsbm / mmsb (added 2026-11-26): valid PSD rank-k P in [0, 1], exact ASE of P,
    degree correction creates within-block heterogeneity, make_dataset runs and drops P."""
    from asefm.data import make_graph
    rng = np.random.default_rng(0)
    for spec in [{"type": "dcsbm", "n": 90, "k": 2, "p_in": [0.4, 0.6], "p_out": [0.05, 0.1], "theta": [0.5, 1.0]},
                 {"type": "mmsb", "n": 90, "k": 3, "p_in": [0.4, 0.6], "p_out": [0.05, 0.1], "alpha": 0.5}]:
        g = make_graph(spec, rng)
        P, A, k = g["P"], g["A"], spec["k"]
        assert P.min() >= 0 and P.max() <= 1 and np.allclose(P, P.T)
        w = np.linalg.eigvalsh(P)
        assert w.min() > -1e-10 and (w > 1e-8).sum() == k, w[-4:]
        X, _ = ase(P, k)
        assert np.abs(X.astype(np.float64) @ X.T - P).max() < 1e-5
        assert A.shape == (90, 90) and (A == A.T).all() and A.diagonal().sum() == 0
        items = make_dataset(spec, d=k, num=3, seed=1)
        assert all("P" not in it for it in items)
    g = make_graph({"type": "dcsbm", "n": 200, "k": 2, "p_in": [0.5, 0.5], "p_out": [0.1, 0.1],
                    "theta": [0.5, 1.0]}, np.random.default_rng(1))
    r = g["P"].sum(1)[g["labels"] == 0]
    assert r.std() / r.mean() > 0.1     # expected degrees vary within a block
    print("new generators (dcsbm, mmsb) OK")


def test_train_step_runs():
    items = make_dataset({"type": "sbm", "n": 24, "k": 2, "p_in": [0.4, 0.6], "p_out": [0.05, 0.1]},
                         d=2, num=4, seed=0)
    X1 = torch.as_tensor(np.stack([it["X"] for it in items]))
    A = torch.as_tensor(np.stack([it["A"] for it in items])).float()
    M = DesignA(hidden=16, layers=1)
    for coupling in ["independent", "procrustes", "procrustes_hungarian"]:
        cfg = {"sigma": 0.4, "coupling": coupling, "minibatch_ot": True, "augment": True, "lam_bce": 0.1}
        loss, stats = train_step(M, X1, A, cfg)
        loss.backward()
        assert np.isfinite(loss.item())
    print("train_step OK")


def test_denoising_metrics():
    """Degree-variance decomposition, signal_ratio, within-block CV and unbiased MMD (added 2026-11-30)."""
    from asefm.data import sample_from_P
    from asefm.metrics import (_gaussian_tv_mmd2_unbiased, degree_variance_decomposition, within_block_cv)
    rng = np.random.default_rng(0)
    n = 200
    theta = rng.uniform(0.5, 1.0, n); lab = np.repeat([0, 1], n // 2)
    B = np.array([[0.5, 0.1], [0.1, 0.5]])
    P = np.outer(theta, theta) * B[lab][:, lab]
    out = degree_variance_decomposition([P], [P])
    assert abs(out["signal_ratio"] - 1) < 1e-12 and abs(out["degvar_bern_ratio"] - 1) < 1e-12
    # E[within-graph degree variance] ~= signal + bernoulli (up to the 1/n of the sample-variance and pair correlations)
    dv = np.mean([sample_from_P(P, rng).sum(1).var() for _ in range(200)])
    assert abs(dv / (out["degvar_signal_test"] + out["degvar_bern_test"]) - 1) < 0.05, dv
    # pure SBM: no true signal -> ratio undefined (NaN), CV 0; DC-SBM: CV > 0
    Ps = B[lab][:, lab]
    assert np.isnan(degree_variance_decomposition([P], [Ps])["signal_ratio"])
    assert within_block_cv(Ps, lab) < 1e-12 and within_block_cv(P, lab) > 0.1
    # unbiased MMD: mean ~ 0 under the null
    H = lambda m: rng.dirichlet(np.ones(10), size=m)
    u = [_gaussian_tv_mmd2_unbiased(H(60), H(60)) for _ in range(40)]
    assert abs(np.mean(u)) < 3 * np.std(u) / np.sqrt(len(u)) + 1e-4, (np.mean(u), np.std(u))
    print("denoising metrics OK")


def test_identity_design_a():
    """Node identities (2026-12-02): exact O(d) equivariance; equivariance under joint permutation of rows and
    identities; num_ids = 0 or all-anonymous behaves like the permutation-equivariant model."""
    from asefm.models import DesignA
    torch.manual_seed(0)
    n, d, B = 12, 3, 2
    m = DesignA(hidden=32, layers=2, num_ids=n).eval()
    with torch.no_grad():
        for p_ in m.parameters():
            p_.add_(0.05 * torch.randn_like(p_))                      # leave the zero-initialised output layers
    X = torch.randn(B, n, d); t = torch.rand(B); ids = torch.arange(1, n + 1)
    Q = torch.linalg.qr(torch.randn(d, d))[0]
    v = m(X, t, ids)
    assert torch.allclose(m(X @ Q, t, ids), v @ Q, atol=1e-5)
    perm = torch.randperm(n)
    assert torch.allclose(m(X[:, perm], t, ids[perm]), v[:, perm], atol=1e-5)
    assert not torch.allclose(m(X[:, perm], t, ids), v[:, perm], atol=1e-4)  # identities matter
    z = torch.zeros(n, dtype=torch.long)
    v0 = m(X, t, z)
    assert torch.allclose(m(X[:, perm], t, z), v0[:, perm], atol=1e-5)       # all anonymous: S_n-equivariant
    m.set_default_ids(ids)
    assert torch.allclose(m(X, t), v, atol=1e-6)
    print("identity Design A OK")


def test_eqtransformer_equivariance():
    """EqTransformer (2026-12-04): exactly O(d)-equivariant; NaiveTransformer is not."""
    from asefm.models import EqTransformer, NaiveTransformer
    n, d, B = 12, 3, 2
    m = EqTransformer(hidden=32, layers=2, heads=4, num_ids=n, aligned=True).eval()
    nv = NaiveTransformer(d=d, hidden=32, layers=2, num_ids=n, aligned=True).eval()
    with torch.no_grad():
        for mod in (m, nv):
            for p_ in mod.parameters():
                p_.add_(0.05 * torch.randn_like(p_))                  # leave the zero-initialised output layers
    X = torch.randn(B, n, d); t = torch.rand(B)
    Q = torch.linalg.qr(torch.randn(d, d))[0]
    assert torch.allclose(m(X @ Q, t), m(X, t) @ Q, atol=1e-5)
    assert not torch.allclose(nv(X @ Q, t), nv(X, t) @ Q, atol=1e-3)
    print("EqTransformer equivariance OK")


def test_grdpg():
    """gRDPG support (2026-12-07): signature (p, q) embedding, X I_pq X^T, block Procrustes, CLT noise and its
    divergence, flow training / sampling."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from asefm.data import gram, procrustes_align, sample_from_P
    from asefm.flow import sample
    from posterior import clt_cov_divergence
    from tweedie import clt_cov
    rng = np.random.default_rng(0)
    # disassortative 2-block SBM: B = [[.1, .5], [.5, .1]] has eigenvalues .6 and -.4 -> signature (1, 1)
    n = 200; z = np.repeat([0, 1], n // 2); B = np.array([[0.1, 0.5], [0.5, 0.1]]); P = B[z][:, z]
    X, lam = ase(P, 2, (1, 1))
    assert np.allclose(gram(X, (1, 1)), P, atol=1e-6) and lam[0] > 0 > lam[1]
    A = sample_from_P(P, rng).astype(np.float64)
    err_g = np.linalg.norm(gram(ase(A, 2, (1, 1))[0], (1, 1)) - P) / np.linalg.norm(P)
    err_r = np.linalg.norm(gram(ase(A, 2)[0]) - P) / np.linalg.norm(P)
    assert err_g < 0.25 < err_r, (err_g, err_r)
    # block Procrustes recovers O(p) x O(q) rotations, which keep X I_pq X^T
    Y = rng.normal(size=(50, 4)); Q = np.zeros((4, 4))
    Q[:2, :2] = np.linalg.qr(rng.normal(size=(2, 2)))[0]; Q[2:, 2:] = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    assert np.allclose(procrustes_align(Y @ Q, Y, p=2), Y, atol=1e-8)
    assert np.allclose(gram(Y @ Q, (2, 2)), gram(Y, (2, 2)), atol=1e-8)
    # q = 0 reduces to the RDPG noise covariance
    Xr = np.abs(rng.normal(size=(60, 3))) * 0.3
    assert np.allclose(clt_cov(Xr, signature=(3, 0)), clt_cov(Xr), atol=1e-12)
    # divergence of the gRDPG CLT covariance against central finite differences (other rows and Delta fixed)
    Xg = rng.normal(size=(40, 3)) * 0.25; sig = (2, 1); D = Xg.T @ Xg / 40; i = 3; h = 1e-6
    div_fd = np.zeros(3)
    for k in range(3):
        Xp, Xm = Xg.copy(), Xg.copy(); Xp[i, k] += h; Xm[i, k] -= h
        dS = (clt_cov(Xp, D, sig)[i] - clt_cov(Xm, D, sig)[i]) / (2 * h)
        div_fd += dS[:, k]
    assert np.allclose(clt_cov_divergence(Xg, Delta=D, signature=sig)[i], div_fd, atol=1e-6)
    # flow: BCE with signature runs; O(d) couplings are refused; sampling uses X I_pq X^T
    m = NaiveTransformer(3, hidden=16, layers=1, heads=2)
    X1 = torch.randn(4, 8, 3) * 0.3; A1 = (torch.rand(4, 8, 8) < 0.3).float(); A1 = torch.triu(A1, 1); A1 = A1 + A1.transpose(1, 2)
    cfg = {"sigma": 0.3, "coupling": "independent", "lam_bce": 0.1, "signature": [2, 1], "t_dist": "uniform"}
    loss, st = train_step(m, X1, A1, cfg); loss.backward(); assert "bce" in st
    try:
        train_step(m, X1, A1, {**cfg, "coupling": "procrustes"}); raise AssertionError("procrustes coupling accepted")
    except NotImplementedError:
        pass
    Xs, As = sample(m, 8, 3, 2, 0.3, steps=2, signature=(2, 1))
    assert As.shape == (2, 8, 8)
    print("gRDPG OK")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
    print("all tests passed")
