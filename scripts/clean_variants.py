"""Clean comparison of the divergence term (2026-12-14). Until now 'no divergence' = y + (S(y) + tau^2) g with the PLUG-IN covariance and
'with divergence' = y + (Sb + tau^2) g + div Sb with the AVERAGED one: two changes at once. Here the full set, eps .2, held-out
TRAINING graphs (3 splits), same posterior noise:
   flow stop | full  x  covariance plug (S(y)) | avg (Sb)  x  divergence 0 | 1 (div Sb)
(plug + div = plug-in covariance with the averaged divergence, for completeness.) Also the expected density.
-> results/selection/clean_variants.{json,md};  argument: data split"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from consistent_decoder import S_of
from eps_sensitivity import dev
from posterior import posterior
E, K = .2, 100; O = os.path.join(sp.OUT, "clean"); RUN = {"t3": ("base", 30000), "famspmid": ("large", 3000), "abided7": ("base", 40000), "taxid4": ("base", 80000)}; t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)


def parts(m, y, sg, e=E):
    """score terms (plug-in, averaged; both with the blur part), divergence of the averaged covariance, posterior noise."""
    n, d = y.shape[1:]; p = posterior(m, y, e, sg, dev, **sp.FAST); t2 = p["tau2"]; g = np.linalg.solve(p["S"] + t2 * np.eye(d), (p["mean"] - y)[..., None])[..., 0]; z = torch.randn(n, K, d, device=dev, dtype=torch.float64, generator=torch.Generator(device=dev).manual_seed(1)); z = z - z.mean(1, keepdim=True); s, v = np.zeros_like(y), np.zeros_like(y)
    for b in range(len(y)):
        Y = t(y[b]); w, V = torch.linalg.eigh(t((p["C"][b] + np.swapaxes(p["C"][b], -1, -2)) / 2)); x = t(p["mean"][b])[:, None] + torch.einsum("nij,nkj->nki", V * w.clamp(min=1e-10).sqrt()[:, None], z); S = S_of(x, Y); h = torch.linalg.solve(S + (t2 + 5e-4) * torch.eye(d, device=dev, dtype=torch.float64), (x - Y[:, None])[..., None])[..., 0]; Sb = S.mean(1)
        s[b] = (torch.einsum("nij,nj->ni", Sb, t(g[b])) + t2 * t(g[b])).cpu().numpy(); v[b] = (torch.einsum("nkij,nkj->ni", S - Sb[:, None], h - h.mean(1, keepdim=True)) / K).cpu().numpy()
    return {"plug": p["mean"] - y, "avg": s}, v, np.einsum("bnij,bnj->bni", p["L"], np.random.default_rng(1).normal(size=y.shape))


def run(k, v):
    net, st = RUN[k]; rd = os.path.join(sp.ROOT, "results", sp.DATA[k][0], f"select_{k}_{net}_v{v}"); cfg = json.load(open(os.path.join(rd, "config.json"))); d = cfg["d"]; raw = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=cfg["seed"]); pm = np.random.default_rng(cfg["val"]["seed"]).permutation(len(raw)); V = [raw[i]["A"] for i in np.sort(pm[:int(round(cfg["val"]["frac"] * len(raw)))])]; ref = sp.summary(V, d)
    sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; m = sp.net_from(cfg, torch.load(os.path.join(rd, "ckpt", f"step{st}.pt"), map_location="cpu", weights_only=False)["ema"]); n = len(V[0]); out = {}; rms = lambda a: float(np.sqrt((a ** 2).sum(-1).mean()))
    for f, T in (("stop", 1 - E), ("full", 1.0)):
        y = sp.flow_samples(m, n, d, 200, sg, dev, seed=1, t_stop=T, steps=max(8, round(64 * T))).astype(float) / T; s, dv, N = parts(m, y, sg); out[f"{f}|none"] = sp.score(sp.summary(sp.graphs(y, 5), d), ref)
        for c in s:
            for q in (0, 1): G = sp.graphs(y + s[c] + q * dv + N, 5); r = out[f"{f}|{c}|{q}"] = sp.score(sp.summary(G, d), ref); r["dens"] = float(np.mean([np.asarray(a, float).sum() / (n * (n - 1)) for a in G]))
        out[f"{f}|size"] = {"plug": rms(s["plug"]), "avg": rms(s["avg"]), "avg-plug": rms(s["avg"] - s["plug"]), "div": rms(dv)}
    out["dens_ref"] = float(np.mean([np.asarray(a, float).sum() / (n * (n - 1)) for a in V])); json.dump(out, open(os.path.join(O, f"{k}_v{v}.json"), "w"), indent=1); print(k, v, {q: round(r["score"], 2) for q, r in out.items() if isinstance(r, dict) and "score" in r}, flush=True)


def table():
    L = ["# Divergence and covariance, separated (validation score, 3 splits, eps .2; lower is better)", "", "| data | none | flow | plug-in cov., no div (strong) | averaged cov., no div | averaged cov. + div (exact) | plug-in cov. + div | density: real / plug no div / avg no div / avg + div | RMS: score plug / score avg / difference / div |", "|---|" + "---|" * 8]
    for k in RUN:
        R = [json.load(open(os.path.join(O, f"{k}_v{v}.json"))) for v in range(3)]; a = lambda q, x="score": np.mean([r[q][x] for r in R]); c = lambda q: f"{a(q):.2f} ({min(r[q]['score'] for r in R):.2f}-{max(r[q]['score'] for r in R):.2f})"
        for f in ("stop", "full"): L.append(f"| {k} | {a('full|none'):.2f} | {f} | " + " | ".join(c(f"{f}|{q}") for q in ("plug|0", "avg|0", "avg|1", "plug|1")) + f" | {np.mean([r['dens_ref'] for r in R]):.4f} / " + " / ".join(f"{a(f'{f}|{q}', 'dens'):.4f}" for q in ("plug|0", "avg|0", "avg|1")) + " | " + " / ".join(f"{a(f'{f}|size', q):.3f}" for q in ("plug", "avg", "avg-plug", "div")) + " |")
    open(os.path.join(sp.OUT, "clean_variants.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); run(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 1 else table()
