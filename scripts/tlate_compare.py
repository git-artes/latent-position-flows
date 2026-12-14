"""Training times: uniform against 'late_mix' (half uniform, half with eps = 1 - t log-uniform on [.005, .5]), current models
and denoisers (2026-12-13; the December 3 test used Design A and the old denoiser). Held-out TRAINING graphs, same
3 splits, network and checkpoints; only t_dist differs. Both methods of eps_sensitivity.py at several eps.
    configs | score <data> <split> | table   -> results/selection/tlate/*.json, results/selection/tlate.md"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from eps_sensitivity import both
O = os.path.join(sp.OUT, "tlate"); EPS = (0.05, 0.1, 0.2, 0.3); M = ("stop-div", "end-nodiv"); NAME = {"stop-div": "exact", "end-nodiv": "strong"}
RUN = {"t3": ("base", (20_000, 30_000)), "famspmid": ("large", (3000, 6000)), "abide": ("long", (40_000, 80_000)), "taxi100": ("base", (40_000, 80_000))}; folder = lambda k: sp.DATA[k][0]
# Same comparison at other d (2026-12-13). LATE: d trained
# with both time distributions; the others uniform only.
DS = {**{f"abided{q}": ("base", (20_000, 40_000)) for q in (4, 5, 6, 7, 10, 12, 16, 24, 32)}, **{f"taxid{q}": ("base", (40_000, 80_000)) for q in (2, 4, 5, 6, 7, 8, 12, 16)}}; LATE = ("abided7", "abided12", "abided16", "abided24", "taxid5", "taxid8", "taxid12")
MAIN4 = tuple(RUN); RUN.update(DS)


def configs():
    L = []
    for v in range(3):
        for k in LATE:                                   # the four main ones were written on 2026-12-13 (logs/tlate_runs.txt)
            net = RUN[k][0]
            c = json.load(open(os.path.join(sp.ROOT, "configs", folder(k), f"select_{k}_{net}_v{v}.json"))); c["train"]["t_dist"] = "late_mix"; n = f"tlate_{k}_v{v}"; c["name"] = f"{folder(k)}/{n}"; json.dump(c, open(os.path.join(sp.ROOT, "configs", folder(k), n + ".json"), "w"), indent=2); L.append(f"{folder(k)} {n} {k} {v}")
    open(os.path.join(sp.ROOT, "logs", "tlate_d_runs.txt"), "w").write("\n".join(L) + "\n")


def score(k, v, part=None):
    """part 'uniform' / 'late': only that model, saved apart (the other d: uniform first, late_mix at the end of the queue)."""
    net, steps = RUN[k]; out = {}
    for lab, name in (("uniform", f"select_{k}_{net}_v{v}"), ("late", f"tlate_{k}_v{v}")):
        if (part and lab != part) or (lab == "late" and k not in MAIN4 + LATE): continue
        rd = os.path.join(sp.ROOT, "results", folder(k), name); cfg = json.load(open(os.path.join(rd, "config.json"))); d = cfg["d"]; raw = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=cfg["seed"]); assert cfg["train"]["t_dist"] == {"uniform": "uniform", "late": "late_mix"}[lab]
        pm = np.random.default_rng(cfg["val"]["seed"]).permutation(len(raw)); V = [raw[i]["A"] for i in np.sort(pm[:int(round(cfg["val"]["frac"] * len(raw)))])]; ref = sp.summary(V, d); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; n = len(V[0])
        for st in steps:
            m = sp.net_from(cfg, torch.load(os.path.join(rd, "ckpt", f"step{st}.pt"), map_location="cpu", weights_only=False)["ema"]); s = lambda X: sp.score(sp.summary(sp.graphs(X, 5), d), ref)
            end = sp.flow_samples(m, n, d, 200, sg, sp.dev, seed=1).astype(float); out[f"{lab}|{st}|none"] = s(end)
            for e in EPS:
                t = 1 - e; stop = sp.flow_samples(m, n, d, 200, sg, sp.dev, seed=1, t_stop=t, steps=max(8, round(64 * t))).astype(float) / t
                out[f"{lab}|{st}|{e}|stop-div"] = s(both(m, stop, e, sg, 1)["div"]); out[f"{lab}|{st}|{e}|end-nodiv"] = s(both(m, end, e, sg, 1)["nodiv"])
            print(k, v, lab, st, {q.split("|", 2)[2]: round(x["score"], 2) for q, x in out.items() if q.startswith(f"{lab}|{st}|")}, flush=True)
    json.dump(out, open(os.path.join(O, f"{k}_v{v}{"_late" if part == "late" else ""}.json"), "w"), indent=1)


def table():
    L = ["# Training times: uniform / late_mix (validation score, mean of 3 splits; lower is better)", "", "exact = flow stopped at 1 - eps, consistent divergence; strong = run to the end, no divergence. Cells: uniform / late (splits where late is better).", "", "| data | steps | none | " + " | ".join(f"{NAME[q]}, eps {e}" for q in M for e in EPS) + " |", "|---|---|---|" + "---|" * 8]
    for k, (_, steps) in RUN.items():
        F = [[os.path.join(O, f"{k}_v{v}{x}.json") for x in ("", "_late")] for v in range(3)]; R = [{q: r for f in fs if os.path.exists(f) for q, r in json.load(open(f)).items()} for fs in F if os.path.exists(fs[0])]
        for st in steps if R and all(any(x.startswith("late") for x in r) for r in R) else ():
            c = []
            for q in ["none"] + [f"{e}|{a}" for a in M for e in EPS]:
                u, l = (np.array([r[f"{x}|{st}|{q}"]["score"] for r in R]) for x in ("uniform", "late")); c.append(f"{u.mean():.2f} / {l.mean():.2f} ({(l < u).sum()}/{len(R)})")
            L.append(f"| {k} | {st} | " + " | ".join(c) + " |")
    open(os.path.join(sp.OUT, "tlate.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); a = sys.argv; {"configs": configs, "score": lambda: score(a[2], int(a[3]), *a[4:]), "table": table}[a[1]]()
