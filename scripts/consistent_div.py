"""Learned score with a plug-in divergence: are we mixing two models? (2026-12-12, the authors.)
Exact: E[x|y] = y + Sb(y) g(y) + div Sb(y), Sb(y) = E[Sigma(x) | y], Sigma(x) = S(x) + tau^2 I, g = grad log p(y). Sb depends on
the population, as g does. The decoder uses the learned g but the CLT plug-in S(y), div S(y).
Consistent version: both terms from ONE posterior q(x|y) = N(m, C) (C from the score's Jacobian, as in the decoder):
   Sb = E_q[Sigma(x)],  (div Sb)_l = sum_k Cov_q( S_lk(x), [Sigma(x)^-1 (x - y)]_k )        (grad_y log p(y|x) = Sigma(x)^-1 (x - y))
   m <- y + Sb g + div Sb, iterated (K = 200 draws per node, common random numbers).
Part 1 known population with the EXACT score: size of the true div Sb against the plug-in, and errors in X / P. Part 2
semi-synthetic ABIDE with the flow's score (3 seeds). Errors against the clean latents. Writes results/real/consistent_div.md."""
import json, os, sys
import numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
from anomaly import load
from asefm.data import alignment_reference, ase, make_dataset, procrustes_align
from blur_aware_div import I, R, exact, score
from known_score_lib import S_of, d, dev, div_S, n, t
from posterior import posterior
K = 200; EPS = (0.05, 0.1, 0.2, 0.3); mv = lambda M, v: torch.einsum("nij,nj->ni", M, v)


def psd(C):
    w, V = torch.linalg.eigh((C + C.mT) / 2); return V @ torch.diag_embed(w.clamp(min=1e-10)) @ V.mT


def consistent(y, g, C, tau2, z, iters=4, ref=None, m=None):
    """ref: the rows that define S(.) (second moment and edge probabilities); default y, whose energy is close to the clean
    one (a shrunken m inflates S through Delta^-1). m: starting point (default: Tweedie without divergence)."""
    ref = y if ref is None else ref; m = y + mv(S_of(y, y) + tau2 * I, g) if m is None else m; L = torch.linalg.cholesky(psd(C)); hist = []
    for _ in range(iters):
        x = m[:, None] + torch.einsum("nij,nkj->nki", L, z); S = S_of(x, ref); Sg = S + (tau2 + 5e-4) * I;   # floor: S(x) = 0 where every p is clipped (CLT noise is about .01)
        h = torch.linalg.solve(Sg, (x - y[:, None])[..., None])[..., 0]
        Sb = S.mean(1); dv = (torch.einsum("nkij,nkj->ni", S - Sb[:, None], h - h.mean(1, keepdim=True))) / K; m = y + mv(Sb + tau2 * I, g) + dv; hist.append(m)
    return hist[0], hist[-1], dv


def main():
    A, B, sz = {}, {}, {}; z0 = np.load(os.path.join(ROOT, "data_real", "knownpop_n392.npz")); Xs = z0["Xclean"][z0["split"] == "test"].astype(float)[:40]; As = z0["A"][z0["split"] == "test"][:40]
    mu, T = t(z0["mu"]), t(z0["T"]); gen = torch.Generator(device=dev); gen.manual_seed(0); rng = np.random.default_rng(0); z = torch.randn(n, K, d, device=dev, dtype=torch.float64, generator=gen); z = z - z.mean(1, keepdim=True)
    for X, Ad in zip(Xs, As):
        y0 = procrustes_align(ase(Ad.astype(float), d)[0], X); w = rng.normal(size=y0.shape)
        for e in (0.0,) + EPS:
            tau2 = (e * 0.274 / (1 - e)) ** 2; y = t(y0 + np.sqrt(tau2) * w); g, pm, C = exact(y, mu, T, t(X), tau2 + 1e-9, gen); Sy = S_of(y, y) + tau2 * I; m = y + mv(Sy, g); one, many, dv = consistent(y, g, C, tau2, z)
            for k, v in (("none", m), ("plug-in", m + div_S(y, y)), ("consistent, 1 step", one), ("consistent", many), ("exact", pm), ("CHECK: from the exact posterior, true rows", consistent(y, g, C, tau2, z, 1, t(X), pm)[0])): score(A, (e, k), v, X)
            q = div_S(y, y); sz.setdefault(e, []).append([(dv.norm(dim=1).mean() / q.norm(dim=1).mean()).item(), ((dv * q).sum() / (q * q).sum()).item()])
    torch.set_default_dtype(torch.float32); zz = np.load(os.path.join(ROOT, "data_real", "abide_semisyn_d8.npz")); Xc = zz["Xclean"][zz["split"] == "test"].astype(float)
    for s in range(3):
        rd = os.path.join(R, f"abidesyn_d8_naive_alignrec_tunif_ids_s{s}"); model, cfg, _ = load(os.path.join(rd, "model.pt"), dev); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]
        ref = alignment_reference(make_dataset(cfg["dataset"], d, 10_000, seed=0, split="train"), cfg["align"]); Y = np.stack([procrustes_align(i["X"], ref) for i in make_dataset(cfg["dataset"], d, 10_000, seed=0, split="test")]).astype(float); X = np.stack([procrustes_align(a, b) for a, b in zip(Xc, Y)])
        for e in EPS:
            p = posterior(model, Y[:40], e, sg, dev, jac_mode="probe", probes=32); tau2 = p["tau2"]              # unblurred y, as the decoder at t = 1
            for i in range(40):
                y = t(Y[i]); Sy = S_of(y, y) + tau2 * I; m = t(p["mean"][i]); g = torch.linalg.solve(Sy, (m - y)[..., None])[..., 0]; one, many, dv = consistent(y, g, t(p["C"][i]), tau2, z)
                for k, v in (("ASE", y), ("none", m), ("plug-in", m + div_S(y, y)), ("consistent, 1 step", one), ("consistent", many)): score(B, (e, k), v, X[i])
                q = div_S(y, y); sz.setdefault(("flow", e), []).append([(dv.norm(dim=1).mean() / q.norm(dim=1).mean()).item(), ((dv * q).sum() / (q * q).sum()).item()])
    L = ["# One posterior for the score and the divergence", "", "Cells: squared error in X / relative error in P (lower is better)."]
    for ti, D, ks, es, f in (("Known population, exact score (40 graphs, y blurred by tau)", A, ("none", "plug-in", "consistent, 1 step", "consistent", "exact", "CHECK: from the exact posterior, true rows"), (0.0,) + EPS, lambda e: e), ("Semi-synthetic ABIDE, the flow's score (40 graphs, 3 seeds, y unblurred)", B, ("ASE", "none", "plug-in", "consistent, 1 step", "consistent"), EPS, lambda e: ("flow", e))):
        L += ["", f"## {ti}", "", "| eps | " + " | ".join(ks) + " | size of consistent div / plug-in div | projection on the plug-in |", "|---|" + "---|" * (len(ks) + 2)]
        for e in es: L.append(f"| {e} | " + " | ".join("{:.4f} / {:.3f}".format(*np.mean(D[(e, k)], 0)) for k in ks) + " | {:.2f} | {:.2f} |".format(*np.mean(sz[f(e)], 0)))
    open(os.path.join(R, "consistent_div.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
