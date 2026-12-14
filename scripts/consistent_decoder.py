"""The consistent decoder for generation (2026-12-12): score AND averaged CLT covariance from one learned
posterior (scripts/consistent_div.py). Names cs-<eps>-<ase|all>-<it>: score at blur eps; removing the ASE noise only or ASE
noise + blur; it = number of fixed-point steps (1 or 4). Posterior sample: consistent mean + the decoder's own noise.
    python scripts/consistent_decoder.py val    score on the held-out TRAINING graphs at the selected checkpoints (3 splits),
                                                same score and flow samples as select_pipeline -> results/selection/cs_val.md"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from posterior import posterior, project_cov
dev = torch.device("cuda:0"); CS = [f"cs-{e}-{r}-{i}" for e in sp.EPS for r in ("ase", "all") for i in (1, 4)]


def S_of(x, Y):
    """CLT covariance at positions x (n, K, d), the other rows = Y (n, d)."""
    n, d = Y.shape; Di = torch.linalg.inv(Y.T @ Y / n); p = (x @ Y.T).clamp(0, 1); return Di @ ((p * (1 - p)) @ (Y[:, :, None] * Y[:, None, :]).reshape(n, -1) / n).reshape(*x.shape[:-1], d, d) @ Di / n


def shift(y, g, C, tau2, m0, z, iters):
    """Sb g + div Sb (without the blur part tau^2 g) after the given numbers of fixed-point steps; m0 = Tweedie mean."""
    n, d = y.shape; I = torch.eye(d, device=dev, dtype=torch.float64); w, V = torch.linalg.eigh((C + C.mT) / 2); L = V * w.clamp(min=1e-10).sqrt()[:, None]; m, out = m0, {}
    for i in range(1, max(iters) + 1):
        x = m[:, None] + torch.einsum("nij,nkj->nki", L, z); S = S_of(x, y); h = torch.linalg.solve(S + (tau2 + 5e-4) * I, (x - y[:, None])[..., None])[..., 0]; Sb = S.mean(1)
        s = torch.einsum("nij,nj->ni", Sb, g) + torch.einsum("nkij,nkj->ni", S - Sb[:, None], h - h.mean(1, keepdim=True)) / z.shape[1]; m = y + s + tau2 * g
        if i in iters: out[i] = s
    return out


def decode(model, y, sigma, names, seed, K=100):
    rng = np.random.default_rng(seed); out = {}; e0 = rng.normal(size=y.shape); B, n, d = y.shape; t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev); mv = lambda M, v: np.einsum("bnij,bnj->bni", M, v)
    gen = torch.Generator(device=dev); gen.manual_seed(seed); z = torch.randn(n, K, d, device=dev, dtype=torch.float64, generator=gen); z = z - z.mean(1, keepdim=True)
    for e in sp.EPS:
        use = [q for q in names if q.startswith(f"cs-{e}-")]
        if not use: continue
        its = sorted({int(q[-1]) for q in use}); p = posterior(model, y, e, sigma, sp.dev, **sp.FAST); S, t2 = p["S"], p["tau2"]; St = S + t2 * np.eye(d); Sti = np.linalg.inv(St); g = mv(Sti, p["mean"] - y)
        _, Ls, _ = project_cov(S + S @ (Sti @ (p["C"] - St) @ Sti) @ S, np.linalg.eigvalsh(S)[..., -1]); sh = [shift(t(y[b]), t(g[b]), t(p["C"][b]), t2, t(p["mean"][b]), z, its) for b in range(B)]
        for q in use:
            r, i = q.split("-")[2], int(q[-1]); s = np.stack([a[i].cpu().numpy() for a in sh]); out[q] = y + s + (t2 * g + mv(p["L"], e0) if r == "all" else mv(Ls, e0))
    return out


def val():
    ch = json.load(open(os.path.join(sp.OUT, "choice_20261212.json"))); L = ["# Consistent decoder on the held-out training graphs (selected checkpoints, 3 splits; score = mean of 7 statistics)", ""]; res = {}
    for k in ("abide", "taxi100", "t3", "famspmid"):
        net, st, old = ch[k]["net"], ch[k]["steps"], ch[k]["decoder"]; R = []
        for v in range(3):
            name = f"select_{k}_{net}_v{v}"; rd = os.path.join(sp.ROOT, "results", sp.DATA[k][0], name); cfg = json.load(open(os.path.join(rd, "config.json"))); d = cfg["d"]; raw = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=cfg["seed"])
            pm = np.random.default_rng(cfg["val"]["seed"]).permutation(len(raw)); V = [raw[i]["A"] for i in np.sort(pm[:int(round(cfg["val"]["frac"] * len(raw)))])]; ref = sp.summary(V, d); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]
            m = sp.net_from(cfg, torch.load(os.path.join(rd, "ckpt", f"step{st}.pt"), map_location="cpu", weights_only=False)["ema"]); y = sp.flow_samples(m, V[0].shape[0], d, 200, sg, sp.dev, seed=1).astype(float)
            r = {q: sp.score(sp.summary(sp.graphs(X, 5), d), ref) for q, X in decode(m, y, sg, CS, 1).items()}; o = json.load(open(os.path.join(sp.OUT, name + ".json")))["rows"]; r.update({q: o[f"{st}|{q}"] for q in sp.DEC}); R.append(r)
        mean = {q: {a: float(np.mean([r[q][a] for r in R])) for a in ["score"] + sp.KEYS} for q in R[0]}; res[k] = {"rows": R}; o = sorted(mean, key=lambda q: mean[q]["score"]); f = lambda P: min((q for q in o if P(q)), key=lambda q: mean[q]["score"])
        show = dict.fromkeys(o[:4] + [f(lambda q: q[:2] == "cs"), old, f(lambda q: q[:2] == "tw" and q[-1] == "1"), f(lambda q: q[:2] == "tw" and q[-1] == "0"), "gmm", "none"]); L += [f"## {k} ({net}, {st} steps)", "", "| decoder | score (splits) | " + " | ".join(sp.KEYS) + " |", "|---|---|" + "---|" * len(sp.KEYS)]
        L += [f"| {q}{' (current choice)' if q == old else ''} | {mean[q]['score']:.2f} ({'/'.join(format(r[q]['score'], '.2f') for r in R)}) | " + " | ".join(f"{mean[q][a]:.2f}" for a in sp.KEYS) + " |" for q in show] + [""]; print("\n".join(L[-len(show) - 5:]), flush=True)
    json.dump(res, open(os.path.join(sp.OUT, "cs_val.json"), "w"), indent=1); open(os.path.join(sp.OUT, "cs_val.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"val": val}[sys.argv[1]]()
