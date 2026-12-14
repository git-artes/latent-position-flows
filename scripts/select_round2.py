"""Second selection round (2026-12-12): the plug-in divergence is replaced by the consistent one
(scripts/consistent_decoder.py). Same score, splits, checkpoints and flow samples as select_pipeline.py.
Candidates: none | gmm | tw-<eps>-<ase|all>-0 (Tweedie, no divergence) | cs-<eps>-<ase|all>-<1|4> (consistent).
  score <val run>   consistent decoders at every checkpoint -> cs_<val run>.json
  choose            choice_round2.{json,md}; final models of round 1 are reused when network and steps are unchanged,
                    otherwise configs final2_<data>_s<seed>; logs/select_round2_runs.txt
  final <data> <s>  test graphs: the chosen decoder, none and gmm (with mean-A error, novelty, MMD), and every other
                    decoder for the appendix (nothing is chosen from it) -> final2_<data>_s<s>.json"""
import json, os, re, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import select_pipeline as sp
from consistent_decoder import CS, decode as cs_decode
DEC2 = ["none", "gmm"] + [f"tw-{e}-{r}-0" for e in sp.EPS for r in ("ase", "all")] + CS; J = lambda f: json.load(open(os.path.join(sp.OUT, f))); size = lambda n: "large" if n == "large" else "base"


def decode(m, y, sg, names, seed):
    return {**sp.decode(m, y, sg, [q for q in names if q[:2] != "cs"], seed), **cs_decode(m, y, sg, [q for q in names if q[:2] == "cs"], seed)}


def score(name):
    _, k, net, v = re.match(r"(select)_(\w+)_(base|large|long)_v(\d)", name).groups(); rd = os.path.join(sp.ROOT, "results", sp.DATA[k][0], name); cfg = json.load(open(os.path.join(rd, "config.json"))); d = cfg["d"]
    raw = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=cfg["seed"]); pm = np.random.default_rng(cfg["val"]["seed"]).permutation(len(raw)); V = [raw[i]["A"] for i in np.sort(pm[:int(round(cfg["val"]["frac"] * len(raw)))])]
    ref = sp.summary(V, d); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; rows = {}
    for st in sp.DATA[k][3][net][2]:
        m = sp.net_from(cfg, torch.load(os.path.join(rd, "ckpt", f"step{st}.pt"), map_location="cpu", weights_only=False)["ema"]); y = sp.flow_samples(m, V[0].shape[0], d, 200, sg, sp.dev, seed=1).astype(float)
        for q, X in cs_decode(m, y, sg, CS, 1).items(): rows[f"{st}|{q}"] = sp.score(sp.summary(sp.graphs(X, 5), d), ref)
        print(name, st, "done", flush=True)
    json.dump({"rows": rows}, open(os.path.join(sp.OUT, f"cs_{name}.json"), "w"), indent=1)


def val_rows(k, n):
    """Rows of both rounds for network n of dataset k, one dict per split, candidates of round 2 only; None if incomplete."""
    f = [(f"select_{k}_{n}_v{v}.json", f"cs_select_{k}_{n}_v{v}.json") for v in range(3)]
    if not all(os.path.exists(os.path.join(sp.OUT, a)) for p in f for a in p): return None
    return [{q: r for a in p for q, r in J(a)["rows"].items() if q.split("|")[1] in DEC2} for p in f]


def choose():
    r1, ch, runs = J("choice.json"), {}, []; L = ["# Selection, round 2: consistent divergence instead of the plug-in one (held-out training graphs, 3 splits)", ""]
    for k, (sub, b, suf, nets) in sp.DATA.items():
        if k in sp.DVAR: continue
        R = {n: val_rows(k, n) for n in nets}; M = {(n, q): [x[q] for x in v] for n, v in R.items() if v for q in v[0]}; m = {a: np.mean([x["score"] for x in v]) for a, v in M.items()}; o = sorted(m, key=m.get); w = o[0]; st, dec = w[1].split("|"); st = int(st)
        same = size(w[0]) == size(r1[k]["net"]) and st == r1[k]["steps"]; pre = "final" if same else "final2"; ch[k] = {"net": size(w[0]), "steps": st, "decoder": dec, "val_score": float(m[w]), "model": f"{pre}_{k}", "round1": r1[k]}
        L += [f"## {k} (round 1: {r1[k]['net']}, {r1[k]['steps']}, {r1[k]['decoder']}, {r1[k]['val_score']:.2f})", "", "| network | steps | decoder | score (splits) | " + " | ".join(sp.KEYS) + " |", "|---|---|---|---|" + "---|" * len(sp.KEYS)]; fam = lambda a: a[1].split("|")[1][:2]
        for a in dict.fromkeys(o[:5] + [next(x for x in o if fam(x) == f) for f in ("no", "gm", "tw", "cs")]):
            L.append(f"| {size(a[0])} | {a[1].split('|')[0]} | {a[1].split('|')[1]}{' **chosen**' if a == w else ''} | {m[a]:.2f} ({'/'.join(format(x['score'], '.2f') for x in M[a])}) | " + " | ".join(f"{np.mean([x[t] for x in M[a]]):.2f}" for t in sp.KEYS) + " |")
        L.append("")
        for s in range(3):
            if not same:
                c = json.load(open(os.path.join(sp.ROOT, "configs", sub, f"{b}_{suf}_s{s}.json"))); c["model"].update(sp.LARGE if size(w[0]) == "large" else {}); c["train"]["steps"] = st; c["name"] = f"{sub}/final2_{k}_s{s}"
                if sub == "real": c["num_train"] = 10_000
                json.dump(c, open(os.path.join(sp.ROOT, "configs", sub, f"final2_{k}_s{s}.json"), "w"), indent=2)
            runs.append(f"{sub} {pre}_{k}_s{s} {k} {s}")
    json.dump(ch, open(os.path.join(sp.OUT, "choice_round2.json"), "w"), indent=2); open(os.path.join(sp.OUT, "choice_round2.md"), "w").write("\n".join(L) + "\n"); open(os.path.join(sp.ROOT, "logs", "select_round2_runs.txt"), "w").write("\n".join(runs) + "\n"); print("\n".join(L))


def final(k, s):
    from asefm.metrics import mmd_ratios
    from real_gen_eval import nearest_latent, save_graphs
    c = J("choice_round2.json")[k]; sub = sp.DATA[k][0]; real = sub == "real"; rd = os.path.join(sp.ROOT, "results", sub, f"{c['model']}_s{s}"); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; d = cfg["d"]
    tr = sp.make_dataset(cfg["dataset"], d, cfg["num_train"], seed=0 if real else cfg["seed"]); te = sp.make_dataset(cfg["dataset"], d, 10_000 if real else 512, seed=0 if real else cfg["seed"] + 10_000, split="test"); TA = [i["A"] for i in te]; ref = sp.summary(TA, d)
    RX, TX = ([i["X"].astype(float) for i in q] for q in (tr, te)); nt = np.median(nearest_latent(TX[:256], RX, sp.dev)); Ab = np.mean(TA, 0); m = sp.net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; main = list(dict.fromkeys([c["decoder"], "none", "gmm"]))
    y = sp.flow_samples(m, TA[0].shape[0], d, 512, sg, sp.dev, seed=1).astype(float); out = {"chosen": c["decoder"], "model": c["model"], "rows": {}}
    for q, X in decode(m, y, sg, main, 1).items():
        G = sp.graphs(X, 5); save_graphs(f"round2_{k}_s{s}", q, G); r = sp.score(sp.summary(G[:256], d), ref); r["abar_err"] = float(np.linalg.norm(np.mean(G, 0) - Ab) / np.linalg.norm(Ab)); r["novelty"] = float(np.median(nearest_latent(list(X[:256]), RX, sp.dev)) / nt)
        if not real: r["mmd_ratio"] = float(mmd_ratios(G, TA, [i["A"] for i in tr])["mmd_ratio_avg"])
        out["rows"][q] = r; print(k, s, q, {a: round(b, 2) for a, b in r.items()}, flush=True)
    for q, X in decode(m, y[:256], sg, [a for a in DEC2 + sp.DEC if a not in main], 1).items(): out["rows"].setdefault(q, sp.score(sp.summary(sp.graphs(X, 5), d), ref))
    json.dump(out, open(os.path.join(sp.OUT, f"final2_{k}_s{s}.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv; {"score": lambda: score(a[2]), "choose": choose, "final": lambda: final(a[2], int(a[3]))}[a[1]]()
