"""One selection rule for the whole generator (2026-12-12, agreed with): network, steps and decoder chosen by the
indicators of the paper table on held-out TRAINING graphs; test graphs used once at the end.
Score = mean of 7 statistics, W1(generated, reference) / std(reference): density, degree variance, lambda_1, modularity,
clustering, triangles, Laplacian low end. 25% of the training graphs held out, 3 splits; the candidate with the lowest
mean score wins. The flow always runs to t = 1. Decoders (CLT noise, c = 1): none | gmm (per-graph soft-GMM posterior
sample) | tw-<eps>-<ase|all>-<0|1>: Tweedie posterior sample, score at blur eps, removing the ASE noise only or ASE noise
+ blur, div S off / on.
  python scripts/select_pipeline.py configs            validation configs + logs/select_val_runs.txt
  python scripts/select_pipeline.py score <val run>    scores of every checkpoint x decoder -> select_<val run>.json
  python scripts/select_pipeline.py choose             results/selection/choice.{json,md} + final configs (3 seeds)
  python scripts/select_pipeline.py final <run>        the chosen decoder (and none, gmm) against the TEST graphs"""
import glob, json, os, re, sys, warnings
import numpy as np, torch
from joblib import Parallel, delayed
from scipy.stats import wasserstein_distance
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(__file__))
from asefm.data import alignment_reference, make_dataset, procrustes_align, sample_from_P
from asefm.models import build_model
from denoise_expA import FAST, flow_samples
from paper_table_real import lap_low
from posterior import clt_cov_divergence, posterior, project_cov
from ppc_eval import stats
from softgmm_vs_flow import graph_gmm, sdv
OUT = os.path.join(ROOT, "results", "selection"); os.makedirs(OUT, exist_ok=True); dev = torch.device("cuda:0"); EPS = (0.1, 0.2, 0.3, 0.4)
STAT = ["density", "degree variance", "lambda_1", "modularity", "clustering", "triangles"]; KEYS = STAT + ["laplacian"]; LARGE = {"hidden": 256, "layers": 6}
# name: (folder, base config prefix, suffix, {net: (total steps, checkpoint every, checkpoints scored)})
SMALL = {"base": (40_000, 5000, (5000, 10_000, 20_000, 30_000, 40_000)), "large": (12_000, 1000, (1000, 2000, 3000, 4000, 6000, 9000, 12_000))}
# "long": the base network trained up to 80k steps, added 2026-12-12  because ABIDE chose the last step of its range
DATA = {"abide": ("real", "abide_dens0.1_d8_naive_alignrec", "tunif_ids", {**SMALL, "long": (80_000, 10_000, (50_000, 60_000, 70_000, 80_000))}),
        "taxi100": ("real", "taxi_green_boro_top100_k1_d3_naive_alignrec", "tunif_ids", {"base": (80_000, 10_000, (10_000, 20_000, 40_000, 60_000, 80_000)), "large": (30_000, 3000, (3000, 6000, 12_000, 18_000, 30_000))}),
        "t3": ("identity", "dcsbm_aligned_t3_n64_naive_alignrec", "ids", SMALL), "famspmid": ("identity", "dcsbm_aligned_famspmid_n64_naive_alignrec", "ids", SMALL)}
# Same rule for the equivariant models on the synthetic populations (2026-12-12; existing sizes only)
EQ = {"base": SMALL["base"]}
for _p in ("t3", "famspmid"):
    for _a, _t in (("design_a", "da"), ("eqtf", "eq")): DATA[_p + _t] = ("identity", f"dcsbm_aligned_{_p}_n64_{_a}", "ids", EQ)
# Sensitivity to the embedding dimension d (appendix; validation only, no final runs): base network at the selected lengths
DVAR = {**{f"abided{q}": ("abide", q, {"base": (40_000, 20_000, (20_000, 40_000))}) for q in (4, 5, 6, 7, 10, 12, 16, 24, 32)}, **{f"taxid{q}": ("taxi100", q, {"base": (80_000, 40_000, (40_000, 80_000))}) for q in (2, 4, 5, 6, 7, 8, 12, 16)}}
for _k, (_b, _q, _n) in DVAR.items(): DATA[_k] = (*DATA[_b][:3], _n)
Pof = lambda x: np.clip(x @ x.T, 0, 1)
DEC = ["none", "gmm"] + [f"tw-{e}-{r}-{v}" for e in EPS for r in ("ase", "all") for v in (0, 1)]


def summary(G, d):
    S = Parallel(4)(delayed(stats)(np.asarray(g), None, d) for g in G); return {**{k: np.array([s[k] for s in S]) for k in STAT}, "lap": lap_low(G, cap=10_000)}


def score(a, ref):
    w = {k: float(wasserstein_distance(a[k], ref[k]) / sdv(ref[k])) for k in STAT}
    w["laplacian"] = float(np.mean([wasserstein_distance(a["lap"][:, r], ref["lap"][:, r]) / sdv(ref["lap"][:, r]) for r in range(1, 8)])); w["score"] = float(np.mean([w[k] for k in KEYS])); return w


def decode(model, y, sigma, names, seed):
    """{decoder name: (B, n, d)} for flow samples y at t = 1; the posterior is computed once per eps."""
    rng = np.random.default_rng(seed); out = {}; z = rng.normal(size=y.shape); d = y.shape[-1]; mv = lambda M, v: np.einsum("bnij,bnj->bni", M, v)
    if "none" in names: out["none"] = y
    if "gmm" in names: out["gmm"] = np.stack(Parallel(4)(delayed(graph_gmm)(x, np.random.default_rng(seed * 10_000 + i)) for i, x in enumerate(y)))
    D = np.stack([clt_cov_divergence(x) for x in y]) if any(k.endswith("-1") for k in names) else 0
    for e in EPS:
        if not any(k.startswith(f"tw-{e}-") for k in names): continue
        p = posterior(model, y, e, sigma, dev, **FAST); S = p["S"]; St = S + p["tau2"] * np.eye(d); Sti = np.linalg.inv(St); g = mv(Sti, p["mean"] - y)
        _, Ls, _ = project_cov(S + S @ (Sti @ (p["C"] - St) @ Sti) @ S, np.linalg.eigvalsh(S)[..., -1])
        for r, v in (("ase", y + mv(S, g) + mv(Ls, z)), ("all", p["mean"] + mv(p["L"], z))):
            for q in (0, 1):
                if f"tw-{e}-{r}-{q}" in names: out[f"tw-{e}-{r}-{q}"] = v + D * q if q else v
    return out


def graphs(Xs, seed):
    r = np.random.default_rng(seed); return [sample_from_P(Pof(x), r) for x in Xs]


def net_from(cfg, state):
    m = build_model(cfg["model"], cfg["d"]).to(dev); m.load_state_dict(state); return m.eval()


def configs(only=None, path="select_val_runs.txt"):
    names = []
    for k, (sub, b, suf, nets) in DATA.items():
        for net, (total, every, _) in nets.items():
            if only and f"{k}_{net}" not in only: continue
            for v in range(3):
                c = json.load(open(os.path.join(ROOT, "configs", sub, f"{b}_{suf}_s0.json"))); c["model"].update(LARGE if net == "large" else {}); c["train"]["steps"] = total; c["seed"] = v
                if sub == "real": c["num_train"] = 10_000
                if k in DVAR: c["d"] = DVAR[k][1]
                c["val"] = {"frac": 0.25, "seed": v, "every": 1000, "ckpt_every": every}; c["eval"]["steps"] = [16]; c["eval"]["num_samples"] = 32
                n = f"select_{k}_{net}_v{v}"; c["name"] = f"{sub}/{n}"; json.dump(c, open(os.path.join(ROOT, "configs", sub, n + ".json"), "w"), indent=2); names.append(f"{sub} {n}")
    open(os.path.join(ROOT, "logs", path), "w").write("\n".join(names) + "\n")


def score_run(name, num=200):
    _, k, net, v = re.match(r"(select)_(\w+)_(base|large|long)_v(\d)", name).groups(); sub, _, _, nets = DATA[k]; rd = os.path.join(ROOT, "results", sub, name); cfg = json.load(open(os.path.join(rd, "config.json"))); d = cfg["d"]
    raw = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=cfg["seed"]); pm = np.random.default_rng(cfg["val"]["seed"]).permutation(len(raw)); V = [raw[i]["A"] for i in np.sort(pm[:int(round(cfg["val"]["frac"] * len(raw)))])]
    ref = summary(V, d); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; out = {"val_graphs": len(V), "rows": {}}
    for st in nets[net][2]:
        m = net_from(cfg, torch.load(os.path.join(rd, "ckpt", f"step{st}.pt"), map_location="cpu", weights_only=False)["ema"]); y = flow_samples(m, V[0].shape[0], d, num, sg, dev, seed=1).astype(float)
        for n_, X in decode(m, y, sg, DEC, 1).items(): out["rows"][f"{st}|{n_}"] = score(summary(graphs(X, 5), d), ref)
        b = min((q for q in out["rows"] if q.startswith(f"{st}|")), key=lambda q: out["rows"][q]["score"]); print(name, b, round(out["rows"][b]["score"], 3), "none", round(out["rows"][f"{st}|none"]["score"], 3), flush=True)
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


def choose():
    ch, fin = {}, []; L = ["# Selection on held-out training graphs (score = mean of the 7 paper statistics; 3 splits)", ""]
    for k, (sub, b, suf, nets) in DATA.items():
        if k in DVAR: continue
        fs = {n: [os.path.join(OUT, f"select_{k}_{n}_v{v}.json") for v in range(3)] for n in nets}
        fs = {n: q for n, q in fs.items() if all(os.path.exists(f) for f in q)}        # networks scored on every split so far
        if not fs: continue
        M = {(n, q): [json.load(open(f))["rows"][q] for f in fs[n]] for n in fs for q in json.load(open(fs[n][0]))["rows"]}; m = {q: np.mean([r["score"] for r in v]) for q, v in M.items()}; o = sorted(m, key=m.get); w = o[0]; st, dec = w[1].split("|")
        ch[k] = {"net": w[0], "steps": int(st), "decoder": dec, "val_score": float(m[w])}; L += [f"## {k}", "", "| network | steps | decoder | score (splits) | " + " | ".join(KEYS) + " |", "|---|---|---|---|" + "---|" * len(KEYS)]
        fam = lambda q: q[1].split("|")[1].split("-")[0]; show = o[:5] + [min((q for q in o if fam(q) == f), key=m.get) for f in ("none", "gmm", "tw")]
        for q in dict.fromkeys(show):
            s_, d_ = q[1].split("|"); L.append(f"| {q[0]} | {s_} | {d_}{' **chosen**' if q == w else ''} | {m[q]:.2f} ({'/'.join(format(r['score'], '.2f') for r in M[q])}) | " + " | ".join(f"{np.mean([r[t] for r in M[q]]):.2f}" for t in KEYS) + " |")
        L.append("")
        for s in range(3):
            c = json.load(open(os.path.join(ROOT, "configs", sub, f"{b}_{suf}_s{s}.json"))); c["model"].update(LARGE if w[0] == "large" else {}); c["train"]["steps"] = int(st); n = f"final_{k}_s{s}"; c["name"] = f"{sub}/{n}"
            if sub == "real": c["num_train"] = 10_000
            json.dump(c, open(os.path.join(ROOT, "configs", sub, n + ".json"), "w"), indent=2); fin.append(f"{sub} {n}")
    json.dump(ch, open(os.path.join(OUT, "choice.json"), "w"), indent=2); open(os.path.join(OUT, "choice.md"), "w").write("\n".join(L) + "\n"); open(os.path.join(ROOT, "logs", "select_final_runs.txt"), "w").write("\n".join(fin) + "\n"); print("\n".join(L))


def final(name):
    from asefm.metrics import mmd_ratios
    from real_gen_eval import nearest_latent, save_graphs
    k = name.split("_")[1]; sub = DATA[k][0]; rd = os.path.join(ROOT, "results", sub, name); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; d = cfg["d"]; real = sub == "real"
    tr = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=0 if real else cfg["seed"]); te = make_dataset(cfg["dataset"], d, 10_000 if real else 512, seed=0 if real else cfg["seed"] + 10_000, split="test"); TA = [i["A"] for i in te]; ref = summary(TA, d)
    RX, TX = ([i["X"].astype(float) for i in q] for q in (tr, te)); nt = np.median(nearest_latent(TX[:256], RX, dev)); Ab = np.mean(TA, 0); m = net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; dec = json.load(open(os.path.join(OUT, "choice.json")))[k]["decoder"]
    y = flow_samples(m, TA[0].shape[0], d, 512, sg, dev, seed=1).astype(float); out = {"chosen": dec, "rows": {}}
    for n_, X in decode(m, y, sg, list(dict.fromkeys([dec, "none", "gmm"])), 1).items():
        G = graphs(X, 5); save_graphs(name, n_, G); r = score(summary(G[:256], d), ref); r["abar_err"] = float(np.linalg.norm(np.mean(G, 0) - Ab) / np.linalg.norm(Ab)); r["novelty"] = float(np.median(nearest_latent(list(X[:256]), RX, dev)) / nt)
        if not real: r["mmd_ratio"] = float(mmd_ratios(G, TA, [i["A"] for i in tr])["mmd_ratio_avg"])
        out["rows"][n_] = r; print(name, n_, {a: round(b, 2) for a, b in r.items()}, flush=True)
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


def sens(name):
    """Appendix: every decoder of the grid, and the flow stopped at 1 - eps, for a FINAL model on the test graphs (after the
    selection; nothing is chosen from it)."""
    k = name.split("_")[1]; sub = DATA[k][0]; rd = os.path.join(ROOT, "results", sub, name); ck = torch.load(os.path.join(rd, "model.pt"), map_location="cpu", weights_only=False); cfg = ck["cfg"]; d = cfg["d"]; real = sub == "real"
    TA = [i["A"] for i in make_dataset(cfg["dataset"], d, 10_000 if real else 512, seed=0 if real else cfg["seed"] + 10_000, split="test")]; ref = summary(TA, d); m = net_from(cfg, ck["ema"]); sg = json.load(open(os.path.join(rd, "metrics.json")))["sigma"]; n = TA[0].shape[0]
    y = flow_samples(m, n, d, 256, sg, dev, seed=1).astype(float); out = {a: score(summary(graphs(X, 5), d), ref) for a, X in decode(m, y, sg, DEC, 1).items()}
    for e in EPS:
        t = 1 - e; y = flow_samples(m, n, d, 256, sg, dev, seed=1, t_stop=t, steps=max(8, round(64 * t))).astype(float) / t
        for a, X in decode(m, y, sg, [f"tw-{e}-all-0", f"tw-{e}-all-1"], 1).items(): out["stopped-" + a[3:]] = score(summary(graphs(X, 5), d), ref)
    json.dump(out, open(os.path.join(OUT, f"sens_{name}.json"), "w"), indent=1); print(name, {a: round(v["score"], 2) for a, v in out.items()}, flush=True)


if __name__ == "__main__":
    {"configs": lambda: configs(), "score": lambda: score_run(sys.argv[2]), "choose": lambda: choose(), "final": lambda: final(sys.argv[2]), "sens": lambda: sens(sys.argv[2])}[sys.argv[1]]()
