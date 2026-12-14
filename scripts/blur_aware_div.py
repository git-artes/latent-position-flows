"""Blur-aware divergence term (2026-12-11).
Exact identity for y = x + N(0, Sigma(x)), Sigma(x) = S(x) + tau^2 I:
    E[x|y] = y + Sb(y) grad log p(y) + div Sb(y),   Sb(y) = E[Sigma(x) | y]          (from div_y(Sigma N) = -(y - x) N)
The decoder replaces Sb(y) by Sigma(y) at the (blurred) y and div Sb by div S(y). To first order around the posterior mean,
Sb(y) ~ S(m) + tau^2 I and d Sb / dy = dS/dx(m) J, J = dE[x|y]/dy ~ C Sigma^-1 (C = posterior covariance, already computed
by the decoder). Estimators of x from a blurred ASE:
    none  y + Sigma(y) g | old  + div S(y) | new  y + Sigma(m) g + sum_mk d_m S_lk(m) J_mk, m = the 'none' estimate
Part 1 known population, EXACT blurred score (importance sampling). Part 2 semi-synthetic ABIDE, the flow's score, 3 seeds.
Errors against the clean latents: in X (mean squared, per node) and in P (relative). Writes results/real/blur_aware_div.md."""
import json, os, sys
import numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
from anomaly import load
from asefm.data import alignment_reference, ase, make_dataset, procrustes_align
from known_score_lib import S_of, d, dev, div_S, n, t
from posterior import posterior
R = os.path.join(ROOT, "results", "real"); EPS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5); off = ~np.eye(n, dtype=bool); I = torch.eye(d, device=dev, dtype=torch.float64)
Pof = lambda x: np.clip(x @ x.T, 0, 1)[off]


def div_J(x, Xref, J):
    """sum_mk d_m S_lk(x) J_mk for every row of x; J (n, d, d). J = I gives div S."""
    Di = torch.linalg.inv(Xref.T @ Xref / n); p = x @ Xref.T; W = (1 - 2 * p) * ((p > 0) & (p < 1)); a = Xref @ Di
    return (W * torch.einsum("jm,imk,jk->ij", Xref, J, a)) @ a / n ** 2


def estimators(y, g, C, tau2):
    """y, g (n, d): blurred point and score; C (n, d, d): posterior covariance."""
    mv = lambda M, v: torch.einsum("nij,nj->ni", M, v); Sy = S_of(y, y) + tau2 * I; m = y + mv(Sy, g); J = C @ torch.linalg.inv(Sy)
    return {"none": m, "old": m + div_S(y, y), "new": y + mv(S_of(m, m) + tau2 * I, g) + div_J(m, m, J)}


def exact(y, mu, T, X, tau2, gen, K=1500):
    """Exact score, posterior mean and covariance under S(.; X) + tau^2 I (importance sampling as known_score_lib.exact)."""
    S0 = S_of(mu, X) + tau2 * I; G = T @ torch.linalg.inv(T + S0); m0 = mu + torch.einsum("bij,bj->bi", G, y - mu); C0 = 1.5 * (T - G @ T); L = torch.linalg.cholesky((C0 + C0.mT) / 2 + 1e-9 * I)
    z = torch.randn(n, K, d, device=dev, dtype=torch.float64, generator=gen); x = m0[:, None] + torch.einsum("bij,bkj->bki", L, z); Ls = torch.linalg.cholesky(S_of(x, X) + (tau2 + 1e-9) * I)
    q = lambda Lc, v: torch.linalg.solve_triangular(Lc, v[..., None], upper=False)[..., 0].pow(2).sum(-1); e = y[:, None] - x; Lt = torch.linalg.cholesky(T)[:, None].expand(-1, K, -1, -1)
    w = torch.softmax(-0.5 * q(Ls, e) - torch.log(torch.diagonal(Ls, dim1=-2, dim2=-1)).sum(-1) - 0.5 * q(Lt, x - mu[:, None]) + 0.5 * z.pow(2).sum(-1), 1)
    pm = (w[..., None] * x).sum(1); D = x - pm[:, None]
    return -(w[..., None] * torch.cholesky_solve(e[..., None], Ls)[..., 0]).sum(1), pm, torch.einsum("bk,bki,bkj->bij", w, D, D)


def score(acc, key, V, X):
    P = Pof(X); v = V.cpu().numpy() if torch.is_tensor(V) else V
    acc.setdefault(key, []).append((((v - X) ** 2).sum(1).mean(), np.linalg.norm(Pof(v) - P) / np.linalg.norm(P)))


def main():
    L = ["# Blur-aware divergence term", "", "Each cell: squared error in X / relative error in P (lower is better)."]; A, B = {}, {}
    assert torch.allclose(div_J(x := torch.randn(n, d, device=dev, dtype=torch.float64) * .3, x, I.expand(n, d, d)), div_S(x, x))
    z = np.load(os.path.join(ROOT, "data_real", "knownpop_n392.npz")); Xs = z["Xclean"][z["split"] == "test"].astype(float)[:50]; As = z["A"][z["split"] == "test"][:50]
    mu, T = t(z["mu"]), t(z["T"]); gen = torch.Generator(device=dev); gen.manual_seed(0); rng = np.random.default_rng(0); sigma = 0.274
    for X, Ad in zip(Xs, As):
        y0 = procrustes_align(ase(Ad.astype(float), d)[0], X); w = rng.normal(size=y0.shape)
        for e in EPS:
            tau = e * sigma / (1 - e); y = t(y0 + tau * w); g, pm, C = exact(y, mu, T, t(X), tau ** 2, gen)
            for k, v in estimators(y, g, C, tau ** 2).items(): score(A, (e, k), v, X)
            score(A, (e, "exact"), pm, X)
    torch.set_default_dtype(torch.float32)                              # known_score_lib sets float64; the flow is float32
    z = np.load(os.path.join(ROOT, "data_real", "abide_semisyn_d8.npz")); Xc = z["Xclean"][z["split"] == "test"].astype(float)
    for s in range(3):
        rd = os.path.join(R, f"abidesyn_d8_naive_alignrec_tunif_ids_s{s}"); model, cfg, _ = load(os.path.join(rd, "model.pt"), dev); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]
        ref = alignment_reference(make_dataset(cfg["dataset"], d, 10_000, seed=0, split="train"), cfg["align"]); Y = np.stack([procrustes_align(it["X"], ref) for it in make_dataset(cfg["dataset"], d, 10_000, seed=0, split="test")])
        X = np.stack([procrustes_align(x, y) for x, y in zip(Xc, Y)]); w = np.random.default_rng(s).normal(size=Y.shape)
        for e in EPS:
            tau = e * sg / (1 - e); Yb = Y + tau * w; po = posterior(model, Yb, e, sg, dev, jac_mode="probe", probes=32)
            for i in range(len(Y)):
                y = t(Yb[i]); g = torch.linalg.solve(S_of(y, y) + tau ** 2 * I, (t(po["mean"][i]) - y)[..., None])[..., 0]
                for k, v in estimators(y, g, t(po["C"][i]), tau ** 2).items(): score(B, (e, k), v, X[i])
    for title, D, ks in (("Known population, exact score (50 graphs)", A, ("none", "old", "new", "exact")), ("Semi-synthetic ABIDE, the flow's score (99 held-out graphs, 3 seeds)", B, ("none", "old", "new"))):
        L += ["", f"## {title}", "", "| eps | " + " | ".join({"none": "no divergence", "old": "div S(y), as used", "new": "blur-aware", "exact": "exact posterior mean"}[k] for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for e in EPS: L.append(f"| {e} | " + " | ".join("{:.4f} / {:.3f}".format(*np.mean(D[(e, k)], 0)) for k in ks) + " |")
    open(os.path.join(R, "blur_aware_div.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
