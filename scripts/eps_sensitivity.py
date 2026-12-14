"""Two denoisers, exact and stronger shrinkage, and the sensitivity to eps (2026-12-13). Final models, TEST graphs;
eps = .2 was fixed beforehand, nothing is chosen from this.
  flow:  stop  stopped at 1 - eps and rescaled, so the blur tau = eps sigma / (1 - eps) IS in the sample
         end   run to t = 1 (blur removed although it is not there)
  mean:  div   y + Sb g + div Sb + tau^2 g, score and averaged CLT covariance from the same learned posterior (1 step)
         nodiv y + (S + tau^2) g
EXACT = stop + div (theory as is); STRONG = end + nodiv (real graphs). One posterior sample, then Bernoulli edges.
    python scripts/eps_sensitivity.py run <data> <seed>   -> results/selection/eps/<model>.json
    python scripts/eps_sensitivity.py table               -> results/selection/eps_sensitivity.md"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from consistent_decoder import shift
from posterior import posterior
EPS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5); D4 = ("t3", "famspmid", "abide", "taxi100"); O = os.path.join(sp.OUT, "eps"); dev = torch.device("cuda:0"); MAIN = 0.2


def both(model, y, e, sigma, seed, K=100):
    """{'div', 'nodiv'}: latent samples for flow outputs y, from one evaluation of the posterior (as in consistent_decoder)."""
    n, d = y.shape[1:]; t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev); mv = lambda M, v: np.einsum("bnij,bnj->bni", M, v); e0 = np.random.default_rng(seed).normal(size=y.shape)
    gen = torch.Generator(device=dev); gen.manual_seed(seed); z = torch.randn(n, K, d, device=dev, dtype=torch.float64, generator=gen); z = z - z.mean(1, keepdim=True)
    p = posterior(model, y, e, sigma, dev, **sp.FAST); t2 = p["tau2"]; g = np.linalg.solve(p["S"] + t2 * np.eye(d), (p["mean"] - y)[..., None])[..., 0]; w = mv(p["L"], e0)
    s = np.stack([shift(t(y[b]), t(g[b]), t(p["C"][b]), t2, t(p["mean"][b]), z, [1])[1].cpu().numpy() for b in range(len(y))])
    return {"div": y + s + t2 * g + w, "nodiv": p["mean"] + w}


def run(k, s):
    from asefm.metrics import mmd_ratios
    from real_gen_eval import nearest_latent, save_graphs
    name = sp_model(k) + f"_s{s}"; sub = sp.DATA[k][0]; real = sub == "real"; rd = os.path.join(sp.ROOT, "results", sub, name); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; d = cfg["d"]
    tr = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=0 if real else cfg["seed"]); te = sp.make_dataset(cfg["dataset"], d, 10_000 if real else 512, seed=0 if real else cfg["seed"] + 10_000, split="test"); TA = [i["A"] for i in te]; ref = sp.summary(TA, d); n = len(TA[0]); Ab = np.mean(TA, 0)
    RX, TX = ([i["X"].astype(float) for i in q] for q in (tr, te)); nt = np.median(nearest_latent(TX[:256], RX, dev)); m = sp.net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; out = {}
    end = sp.flow_samples(m, n, d, 256, sg, dev, seed=1).astype(float); out["none"] = sp.score(sp.summary(sp.graphs(end, 5), d), ref)
    if k in sp.DVAR: out["gmm"] = sp.score(sp.summary(sp.graphs(sp.decode(m, end, sg, ["gmm"], 1)["gmm"], 5), d), ref)
    for e in EPS:
        t = 1 - e; stop = sp.flow_samples(m, n, d, 256, sg, dev, seed=1, t_stop=t, steps=max(8, round(64 * t))).astype(float) / t
        for f, y in (("stop", stop), ("end", end)):
            for q, X in both(m, y, e, sg, 1).items():
                G = sp.graphs(X, 5); r = out[f"{e}|{f}-{q}"] = sp.score(sp.summary(G, d), ref)
                if e == MAIN:
                    r["abar_err"] = float(np.linalg.norm(np.mean(G, 0) - Ab) / np.linalg.norm(Ab)); r["novelty"] = float(np.median(nearest_latent(list(X), RX, dev)) / nt); save_graphs(f"eps_{name}", f"{f}-{q}", G)
                    if not real: r["mmd_ratio"] = float(mmd_ratios(G, TA, [i["A"] for i in tr])["mmd_ratio_avg"])
        print(name, e, {q: round(out[f"{e}|{q}"]["score"], 2) for q in ("stop-div", "stop-nodiv", "end-div", "end-nodiv")}, flush=True)
    json.dump(out, open(os.path.join(O, f"{name}.json"), "w"), indent=1)


def sp_model(k):
    if k in sp.DVAR: return f"final_{k}"                      # final models at other d (2026-12-13)
    return json.load(open(os.path.join(sp.OUT, "choice_round2.json")))[k]["model"]


def table():
    L = ["# Two denoisers and eps (final models, test graphs, 3 seeds; lower is better)", "", "exact = flow stopped at 1 - eps, consistent divergence; strong = flow run to the end, no divergence."]; R = {k: [json.load(open(f)) for f in (os.path.join(O, f"{sp_model(k)}_s{s}.json") for s in range(3)) if os.path.exists(f)] for k in D4}; c = lambda k, q, a="score": "-" if not R[k] or a not in R[k][0][q] else f"{np.mean([r[q][a] for r in R[k]]):.2f} ± {np.std([r[q][a] for r in R[k]]):.2f}"
    for lab, q in (("Exact method (stop-div)", "stop-div"), ("Stronger shrinkage (end-nodiv)", "end-nodiv"), ("Stopped, no divergence (stop-nodiv)", "stop-nodiv"), ("Run to the end, with divergence (end-div)", "end-div")):
        L += ["", f"## {lab}", "", "| data | none | " + " | ".join(f"eps {e}" for e in EPS) + " |", "|---|" + "---|" * (len(EPS) + 1)] + [f"| {k} | {c(k, 'none')} | " + " | ".join(c(k, f"{e}|{q}") for e in EPS) + " |" for k in D4]
    L += ["", f"## At eps {MAIN}", "", "| data | method | score | " + " | ".join(sp.KEYS) + " | mean-A | novelty | MMD ratio |", "|---|---|---|" + "---|" * (len(sp.KEYS) + 3)] + [f"| {k} | {q} | " + " | ".join(c(k, f"{MAIN}|{q}", a) for a in ["score"] + sp.KEYS + ["abar_err", "novelty", "mmd_ratio"]) + " |" for k in D4 for q in ("stop-div", "end-nodiv")]
    open(os.path.join(sp.OUT, "eps_sensitivity.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); a = sys.argv; run(a[2], int(a[3])) if a[1] == "run" else table()
