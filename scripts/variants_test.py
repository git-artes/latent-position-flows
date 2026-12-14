"""All eight variants on the TEST graphs (final models, 3 seeds, eps .2; 2026-12-14: show the variants). Same code as
scripts/clean_variants.py: flow stop | full, covariance plug S(y) | avg Sb, divergence 0 | 1. Headline methods unchanged:
exact = stop, avg, 1; strong = full, plug, 0. -> results/selection/variants_test.md"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from clean_variants import E, parts
from eps_sensitivity import dev, sp_model
O = os.path.join(sp.OUT, "variants"); D = (("t3", "t3"), ("famspmid", "famspmid"), ("abided7", "ABIDE"), ("taxid4", "taxi100"))


def run(k, s):
    sub = sp.DATA[k][0]; real = sub == "real"; rd = os.path.join(sp.ROOT, "results", sub, f"{sp_model(k)}_s{s}"); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; d = cfg["d"]; TA = [i["A"] for i in sp.make_dataset(cfg["dataset"], d, 10_000 if real else 512, seed=0 if real else cfg["seed"] + 10_000, split="test")]; ref = sp.summary(TA, d); m = sp.net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; out = {}
    for f, T in (("stop", 1 - E), ("full", 1.0)):
        y = sp.flow_samples(m, len(TA[0]), d, 256, sg, dev, seed=1, t_stop=T, steps=max(8, round(64 * T))).astype(float) / T; t, v, N = parts(m, y, sg); out[f"{f}|none"] = sp.score(sp.summary(sp.graphs(y, 5), d), ref)
        for c in t:
            for q in (0, 1): out[f"{f}|{c}|{q}"] = sp.score(sp.summary(sp.graphs(y + t[c] + q * v + N, 5), d), ref)
    json.dump(out, open(os.path.join(O, f"{k}_s{s}.json"), "w"), indent=1); print(k, s, {q: round(r["score"], 2) for q, r in out.items()}, flush=True)


def table():
    R = {k: [json.load(open(os.path.join(O, f"{k}_s{s}.json"))) for s in range(3)] for k, _ in D}; c = lambda k, q: f"{np.mean([r[q]['score'] for r in R[k]]):.2f} ± {np.std([r[q]['score'] for r in R[k]]):.2f}"; L = ["# Variants of the denoiser (final models, test graphs, 3 seeds, eps .2; mean of seven statistics, lower is better)", "", "| flow | covariance | divergence | " + " | ".join(n for _, n in D) + " |", "|---|---|---|---|---|---|---|", "| run to the end | no denoising | | " + " | ".join(c(k, "full|none") for k, _ in D) + " |"]
    for f, fl in (("stop", "stopped at 1 - eps"), ("full", "run to the end")):
        for a, al in (("avg", "averaged over the posterior"), ("plug", "CLT at y")):
            for q in (1, 0): L.append(f"| {fl} | {al} | {'yes' if q else 'no'}{' (**exact**)' if (f, a, q) == ('stop', 'avg', 1) else ' (**stronger shrinkage**)' if (f, a, q) == ('full', 'plug', 0) else ''} | " + " | ".join(c(k, f"{f}|{a}|{q}") for k, _ in D) + " |")
    open(os.path.join(sp.OUT, "variants_test.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); run(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 1 else table()
