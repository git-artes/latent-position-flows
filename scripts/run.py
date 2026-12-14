"""Train and evaluate one configuration.

Usage:
    python scripts/run.py configs/phase2/sbm2_design_a_independent.json [--device cuda:0] [--quick]

Writes results/<name>/: config.json, train_log.jsonl, model.pt, metrics.json, plots/*.png
--quick shrinks everything (for smoke tests only; results are not meaningful).
--eval-only skips training: loads <out_dir>/model.pt (EMA weights) and re-runs the evaluation with
the settings in the given config. Used to re-evaluate finished runs when evaluation settings change
(see scripts/reeval.py). The evaluation RNG stream is the same as in a full run, so the result is
what a full run with that model would have produced (up to GPU nondeterminism).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from asefm.baselines import empirical_resample          # noqa: E402
from asefm.data import BucketSampler, alignment_reference, knn_denoise, make_dataset, procrustes_align, sample_from_P  # noqa: E402
from asefm.flow import sample, train_step                # noqa: E402
from asefm.metrics import block_stats_summary, degree_variance_decomposition, mmd_ratios, novelty_summary  # noqa: E402
from asefm.models import build_model                     # noqa: E402


def quick(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["num_train"], cfg["num_test"] = 64, 32
    cfg["train"].update(steps=60, batch_size=8, log_every=20)
    cfg["eval"].update(num_samples=16, steps=[4])
    cfg["eval"]["novelty_max_query"] = 8
    if "n" not in cfg["dataset"]:
        pass                                              # real graphs (type "file"): n is fixed by the data
    elif isinstance(cfg["dataset"]["n"], list):
        cfg["dataset"]["n"] = [min(x, 48) for x in cfg["dataset"]["n"]]
    else:
        cfg["dataset"]["n"] = min(cfg["dataset"]["n"], 48)
    if "model" in cfg:
        cfg["model"]["hidden"] = min(cfg["model"].get("hidden", 64), 32)
    return cfg


def save_plots(out_dir, gen, test, X_gen, X_data, d):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, A in zip(axes[0], gen[:4]):
        ax.imshow(_sorted(A), cmap="Greys", interpolation="nearest"); ax.set_title("generated"); ax.axis("off")
    for ax, A in zip(axes[1], test[:4]):
        ax.imshow(_sorted(A), cmap="Greys", interpolation="nearest"); ax.set_title("test"); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plots", "adjacency.png"), dpi=120); plt.close(fig)
    if d == 2 and X_gen is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
        for ax, X, title in [(axes[0], X_gen[:4], "generated latents"), (axes[1], X_data[:4], "data ASE (raw gauge)")]:
            for Xi in X:
                ax.scatter(Xi[:, 0], Xi[:, 1], s=3, alpha=0.5)
            ax.set_title(title); ax.set_aspect("equal")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plots", "latents.png"), dpi=120); plt.close(fig)


def _sorted(A):
    """Order nodes by the leading eigenvector for a readable picture."""
    w, U = np.linalg.eigh(A.astype(float))
    o = np.lexsort((U[:, -1], np.sign(U[:, -2])))
    return A[o][:, o]


T_BINS = [(0.0, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.0)]


@torch.no_grad()
def heldout_loss(model, X, sigma, dev, draws=8, batch=64, seed=12345):
    """Flow-matching loss (independent coupling, t uniform) on fixed latents X (G, n, d), with the same noise and times at
    every call, so that values along training are comparable. Returns the overall mean and the mean per flow-time bin."""
    g = torch.Generator(device=dev); g.manual_seed(seed); T, E = [], []
    for _ in range(draws):
        for i in range(0, len(X), batch):
            x1 = X[i:i + batch]; x0 = sigma * torch.randn(x1.shape, device=dev, generator=g)
            t = torch.rand(len(x1), device=dev, generator=g); tt = t[:, None, None]
            E.append(((model((1 - tt) * x0 + tt * x1, t) - (x1 - x0)) ** 2).sum(-1).mean(-1)); T.append(t)
    T, E = torch.cat(T), torch.cat(E)
    return {"all": E.mean().item(), **{f"t{a}-{b}": E[(T >= a) & (T < b)].mean().item() for a, b in T_BINS}}


def evaluate(cfg, gen, gen_X, test, test_X, train_graphs, train_X, extra, test_P=None):
    ev = cfg["eval"]
    m = mmd_ratios(gen, test, train_graphs, unbiased=ev.get("unbiased_mmd", False))
    if ev.get("degvar_decomp") and test_P is not None:
        # generated P from the generated latents (or the replayed training latents for the empirical baseline)
        m.update(degree_variance_decomposition([np.asarray(x, np.float64) @ np.asarray(x, np.float64).T for x in gen_X],
                                               test_P))
    if ev.get("block_k"):
        m.update(block_stats_summary(gen, test, ev["block_k"]))
    if ev.get("novelty", True):
        m.update(novelty_summary(gen_X, test_X, train_X,
                                 max_query=ev.get("novelty_max_query", 32),
                                 max_train=ev.get("novelty_max_train"),
                                 prefilter=ev.get("novelty_prefilter", 16)))
    m.update(extra)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    if args.quick:
        cfg = quick(cfg)
        cfg["name"] = cfg["name"] + "_quick"
    out_dir = os.path.join(args.results, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    ck = None
    if args.eval_only:
        ck = torch.load(os.path.join(out_dir, "model.pt"), map_location="cpu", weights_only=False)
        # the trained run's sigma ("auto" was resolved before saving) and training settings are
        # authoritative; only the "eval" block of the new config is used
        trained = ck["cfg"]
        for key in ("train", "model", "dataset", "d", "num_train", "gauge", "denoise", "seed", "method"):
            if trained.get(key) != cfg.get(key) and key != "train":
                raise SystemExit(f"--eval-only: config key {key!r} differs from the trained model's")
        cfg["train"] = trained["train"]
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    seed = cfg.get("seed", 0)
    np.random.seed(seed); torch.manual_seed(seed)
    d = cfg["d"]
    t0 = time.time()
    den = cfg.get("denoise")
    sig = cfg.get("signature")          # gRDPG (p, q) (2026-12-07); None = RDPG
    train_items = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=seed,
                               gauge=cfg.get("gauge", "raw"), denoise=den, align=cfg.get("align"), signature=sig)
    # Validation graphs taken from the TRAINING graphs (2026-12-10), off by default. cfg["val"] = {"frac": .1, "seed": 0,
    # "every": 500, "ckpt_every": 2500 or None}: they are not trained on, the alignment reference is computed without
    # them, and the EMA model's loss on them is logged to val_log.jsonl. Used to choose the number of steps.
    val, val_items, val_ref = cfg.get("val"), [], None
    if val:
        raw = make_dataset(cfg["dataset"], d, cfg["num_train"], seed=seed, gauge=cfg.get("gauge", "raw"), denoise=den, signature=sig)
        perm = np.random.default_rng(val.get("seed", 0)).permutation(len(raw)); nv = int(round(val.get("frac", 0.1) * len(raw)))
        val_items, train_items = [raw[i] for i in np.sort(perm[:nv])], [raw[i] for i in np.sort(perm[nv:])]
        if (cfg.get("align") or {}).get("type") == "procrustes":
            val_ref = alignment_reference(train_items, cfg["align"], sig); bp = None if sig is None or int(sig[1]) == 0 else int(sig[0])
            for it in train_items + val_items:
                it["X"] = procrustes_align(it["X"], val_ref, bp).astype(np.float32)
    test_items = make_dataset(cfg["dataset"], d, cfg["num_test"], seed=seed + 10_000, gauge="raw", denoise=den,
                              keep_P=bool(cfg["eval"].get("degvar_decomp")), split="test", signature=sig)
    test_P = [it.get("P") for it in test_items] if cfg["eval"].get("degvar_decomp") else None
    train_graphs = [it["A"] for it in train_items]
    test_graphs = [it["A"] for it in test_items]
    train_X = [it["X"] for it in train_items]
    test_X = [it["X"] for it in test_items]
    ev = cfg["eval"]
    sampler = BucketSampler(train_items, seed=seed)
    sizes, probs = sampler.size_distribution()
    rng = np.random.default_rng(seed + 1)

    if cfg.get("method", "flow") == "empirical":
        gen, gen_X = empirical_resample(train_items, ev["num_samples"], seed=seed + 2)
        metrics = {"nfe": {"0": evaluate(cfg, gen, gen_X, test_graphs, test_X, train_graphs, train_X, {"nfe": 0},
                                         test_P=test_P)}}
        metrics["data_time_s"] = time.time() - t0
        save_plots(out_dir, gen, test_graphs, None, None, d)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print(json.dumps(metrics["nfe"]["0"], indent=2))
        return

    dev = torch.device(args.device)
    tr = cfg["train"]
    if sig is not None:
        tr["signature"] = sig                                        # read by train_step (BCE term, coupling checks)
    if tr.get("sigma", "auto") == "auto":
        rms = np.sqrt(np.mean([np.mean((it["X"] ** 2).sum(1)) for it in train_items]) / d)
        tr["sigma"] = float(rms)
    model = build_model(cfg["model"], d).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    if args.eval_only:
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    opt = torch.optim.AdamW(model.parameters(), lr=tr.get("lr", 3e-4), weight_decay=tr.get("wd", 0.0))
    n_params = sum(p.numel() for p in model.parameters())
    log_path = os.path.join(out_dir, "train_log.jsonl")
    logf = open(log_path, "a" if args.eval_only else "w")
    t_train = time.time()
    if val and not args.eval_only:
        Xv = torch.as_tensor(np.stack([it["X"] for it in val_items]), dtype=torch.float32, device=dev)
        Xt = torch.as_tensor(np.stack([it["X"] for it in train_items[:len(val_items)]]), dtype=torch.float32, device=dev)   # same size, for the gap
        vlog = open(os.path.join(out_dir, "val_log.jsonl"), "w"); os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)
    for step in range(1, 0 if args.eval_only else tr["steps"] + 1):
        idx = sampler.sample(tr["batch_size"])
        X1 = torch.as_tensor(np.stack([train_items[i]["X"] for i in idx]), device=dev)
        A = torch.as_tensor(np.stack([train_items[i]["A"] for i in idx]), device=dev).float()
        loss, stats = train_step(model, X1, A, tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if tr.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
        opt.step()
        with torch.no_grad():
            # EMA with warm-up: plain decay 0.999 from a zero-output init keeps ~22% of
            # the initial weights after 1500 steps (observed: badly biased samples)
            decay = min(tr.get("ema", 0.999), (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        if val and (step % val.get("every", 500) == 0 or step == 1):
            ema.eval()
            vlog.write(json.dumps({"step": step, "val": heldout_loss(ema, Xv, tr["sigma"], dev), "train": heldout_loss(ema, Xt, tr["sigma"], dev)}) + "\n"); vlog.flush()
        if val and val.get("ckpt_every") and step % val["ckpt_every"] == 0:
            torch.save({"ema": ema.state_dict(), "cfg": cfg, "step": step, "ref": val_ref}, os.path.join(out_dir, "ckpt", f"step{step}.pt"))
        if step % tr.get("log_every", 200) == 0 or step == 1:
            rec = {"step": step, "loss": loss.item(), **stats, "elapsed_s": time.time() - t_train}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(rec, flush=True)
    logf.close()
    train_time = time.time() - t_train
    if args.eval_only:
        train_time = None
        prev = os.path.join(out_dir, "metrics_train_info.json")   # written by scripts/reeval.py
        if os.path.exists(prev):
            train_time = json.load(open(prev)).get("train_time_s")
    else:
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "cfg": cfg}, os.path.join(out_dir, "model.pt"))

    eval_model = ema if tr.get("ema", 0.999) > 0 else model
    eval_model.eval()
    metrics = {"n_params": n_params, "train_time_s": train_time, "sigma": tr["sigma"], "nfe": {}}
    if args.eval_only:
        metrics["eval_only"] = True
    X_gen_keep = None
    for steps in ev["steps"]:
        gen, Xg = [], []
        t_s = time.time()
        remaining = ev["num_samples"]
        while remaining > 0:
            n = int(sizes[rng.choice(len(sizes), p=probs)])
            b = min(ev.get("sample_batch", 32), remaining)
            X, A = sample(eval_model, n, d, b, tr["sigma"], steps=steps,
                          solver=ev.get("solver", "heun"), device=dev, seed=int(rng.integers(1 << 30)), signature=sig)
            Xn = X.cpu().numpy()
            if ev.get("post_denoise_k"):
                # decode-side denoising ablation: smooth generated latents, re-sample edges
                Xn = np.stack([knn_denoise(x, ev["post_denoise_k"]) for x in Xn])
                A = np.stack([sample_from_P(x.astype(np.float64) @ x.T.astype(np.float64), rng) for x in Xn])
            else:
                A = A.cpu().numpy()
            gen += [a for a in A]
            Xg += [x for x in Xn]
            remaining -= b
        nfe = steps * (2 if ev.get("solver", "heun") == "heun" else 1)
        m = evaluate(cfg, gen, Xg, test_graphs, test_X, train_graphs, train_X,
                     {"nfe": nfe, "sample_time_s": time.time() - t_s, "solver_steps": steps}, test_P=test_P)
        metrics["nfe"][str(nfe)] = m
        X_gen_keep = (gen, Xg)
        print(f"steps={steps} nfe={nfe}", json.dumps({k: round(v, 4) for k, v in m.items() if "ratio" in k}), flush=True)
    gen, Xg = X_gen_keep
    save_plots(out_dir, gen, test_graphs, Xg, [it["X"] for it in train_items], d)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
