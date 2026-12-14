"""Choice of d (2026-12-13; rule fixed before the results): the smallest d whose validation score is within the split-to-split
noise of the best, and no drop in latent novelty. Noise: the standard error of the PAIRED difference to the best d over the 3
splits (same splits for every d), i.e. d qualifies if mean(diff) <= sd(diff) / sqrt(3); also printed: the unpaired version
(sd of the best d's score over splits). Strong denoiser, eps .2, uniform times, base network. -> results/selection/dsweep.{md,json}"""
import json, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); S = os.path.join(ROOT, "results", "selection"); nov = json.load(open(os.path.join(S, "dsweep_novelty.json"))); out = {}; L = ["# Embedding dimension on held-out training graphs", "", "Mean of 7 statistics, 3 splits, lower is better. strong = flow run to the end, no divergence; exact = stopped at 1 - eps, consistent divergence."]
for lab, main, d0, pre, ds, st in (("ABIDE", "abide", 8, "abided", (4, 5, 6, 7, 8, 10, 12, 16, 24, 32), 40000), ("taxi100", "taxi100", 3, "taxid", (2, 3, 4, 5, 6, 7, 8, 12, 16), 80000)):
    L += ["", f"## {lab} ({st} steps)", "", "| d | no denoising | strong, eps .2 (splits) | strong, eps .1 | strong, eps .3 | exact, eps .2 | latent novelty | diff. to best (s.e.) |", "|---|---|---|---|---|---|---|---|"]; V = {}
    for d in ds:
        k = main if d == d0 else f"{pre}{d}"; R = [json.load(open(os.path.join(S, "tlate", f"{k}_v{v}.json"))) for v in range(3)]; V[d] = {q: np.array([r[f"uniform|{st}|{q}"]["score"] for r in R]) for q in ("none", "0.1|end-nodiv", "0.2|end-nodiv", "0.3|end-nodiv", "0.2|stop-div")}; V[d]["nov"] = np.mean([r["latent"] for r in nov[k]])
    q = "0.2|end-nodiv"; b = min(ds, key=lambda d: V[d][q].mean()); D = {d: V[d][q] - V[b][q] for d in ds}; se = {d: D[d].std(ddof=1) / np.sqrt(3) for d in ds}; ok = [d for d in ds if D[d].mean() <= se[d] + 1e-12]; ok2 = [d for d in ds if D[d].mean() <= V[b][q].std(ddof=1)]
    for d in ds: L.append(f"| {d} | {V[d]['none'].mean():.2f} | {V[d][q].mean():.2f} ({'/'.join(f'{x:.2f}' for x in V[d][q])}) | {V[d]['0.1|end-nodiv'].mean():.2f} | {V[d]['0.3|end-nodiv'].mean():.2f} | {V[d]['0.2|stop-div'].mean():.2f} | {V[d]['nov']:.2f} | {D[d].mean():.2f} ({se[d]:.2f}) |")
    L += ["", f"Best d = {b}. Within the paired noise of the best: {ok} -> d = {min(ok)}. Within one sd of the best d's score over splits: {ok2} -> d = {min(ok2)}."]; out[main] = {"best": b, "paired": min(ok), "unpaired": min(ok2)}
open(os.path.join(S, "dsweep.md"), "w").write("\n".join(L) + "\n"); json.dump(out, open(os.path.join(S, "dsweep.json"), "w"), indent=1); print("\n".join(L))
