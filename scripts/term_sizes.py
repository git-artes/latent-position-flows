"""How big are the two corrections? (2026-12-14) Final models, eps .2, 64
generated embeddings, seed 0. m = y + (Sb + tau^2) g + div Sb. Per node: RMS size of the score term and of the divergence term;
and their SYSTEMATIC effect: relative change of the expected density (mean of clip(x_i^T x_j, 0, 1), as the
graphs are drawn), without and with the decoder's posterior noise. Also E over nodes of the cosine with the position (negative = towards the origin).
-> results/selection/term_sizes.md"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from consistent_decoder import S_of
from eps_sensitivity import sp_model, dev
from posterior import posterior
E = .2; K = 200; t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
den = lambda X: np.mean([np.clip(x @ x.T, 0, 1)[np.triu_indices(len(x), 1)].mean() for x in X]); rms = lambda a: float(np.sqrt((a ** 2).sum(-1).mean())); cos = lambda a, y: float(((a * y).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-12)).mean())
L = ["# Size of the score and divergence corrections (eps .2, final models)", "", "| data | flow | score term (RMS) | divergence term (RMS) | ratio div / score | cosine with the position: score | div | expected density: test graphs (sd) | flow sample | score only | score + div | same with the posterior noise: score only | score + div |", "|" + "---|" * 13]
for k in ("t3", "famspmid", "abided7", "taxid4"):
    rd = os.path.join(sp.ROOT, "results", sp.DATA[k][0], sp_model(k) + "_s0"); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; d = cfg["d"]; m = sp.net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; real = sp.DATA[k][0] == 'real'; te = sp.make_dataset(cfg['dataset'], d, 10_000 if real else 512, seed=0 if real else cfg['seed'] + 10_000, split='test'); n = len(te[0]['A'])
    for lab, T in (("stopped", 1 - E), ("full", 1.0)):
        y = sp.flow_samples(m, n, d, 64, sg, dev, seed=1, t_stop=T, steps=max(8, round(64 * T))).astype(float) / T; p = posterior(m, y, E, sg, dev, **sp.FAST); t2 = p["tau2"]; g = np.linalg.solve(p["S"] + t2 * np.eye(d), (p["mean"] - y)[..., None])[..., 0]; z = torch.randn(n, K, d, device=dev, dtype=torch.float64, generator=torch.Generator(device=dev).manual_seed(0)); z = z - z.mean(1, keepdim=True); s, v = np.zeros_like(y), np.zeros_like(y)
        for b in range(len(y)):      # same estimator as consistent_decoder.shift (1 step), the two parts kept apart
            Y = t(y[b]); w, V = torch.linalg.eigh(t((p["C"][b] + np.swapaxes(p["C"][b], -1, -2)) / 2)); x = t(p["mean"][b])[:, None] + torch.einsum("nij,nkj->nki", V * w.clamp(min=1e-10).sqrt()[:, None], z); S = S_of(x, Y); h = torch.linalg.solve(S + (t2 + 5e-4) * torch.eye(d, device=dev, dtype=torch.float64), (x - Y[:, None])[..., None])[..., 0]; Sb = S.mean(1)
            s[b] = (torch.einsum("nij,nj->ni", Sb, t(g[b])) + t2 * t(g[b])).cpu().numpy(); v[b] = (torch.einsum("nkij,nkj->ni", S - Sb[:, None], h - h.mean(1, keepdim=True)) / K).cpu().numpy()
        N = np.einsum('bnij,bnj->bni', p['L'], np.random.default_rng(1).normal(size=y.shape)); D = [np.asarray(i['A'], float).sum() / (n * (n - 1)) for i in te]; L.append(f"| {k} | {lab} | {rms(s):.3f} | {rms(v):.3f} | {rms(v) / rms(s):.2f} | {cos(s, y):+.2f} | {cos(v, y):+.2f} | {np.mean(D):.4f} ({np.std(D):.4f}) | {den(y):.4f} | {den(y + s):.4f} | {den(y + s + v):.4f} | {den(y + s + N):.4f} | {den(y + s + v + N):.4f} |"); print(L[-1], flush=True)
open(os.path.join(sp.OUT, "term_sizes.md"), "w").write("\n".join(L) + "\n")
