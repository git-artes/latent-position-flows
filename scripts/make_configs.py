"""Generate the experiment configs for all phases into configs/phase*/.

    python scripts/make_configs.py

Edit DATASETS / defaults here rather than hand-editing JSON files.
"""
from __future__ import annotations

import copy
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "configs")

DATASETS = {
    # two blocks, distinct eigenvalues: canonicalization works here
    "sbm2": {"dataset": {"type": "sbm", "n": 128, "k": 2, "p_in": [0.3, 0.7], "p_out": [0.02, 0.2],
                         "sizes": "equal"}, "d": 2, "block_k": 2, "batch_size": 32},
    # three equal blocks: eigenvalue p_in - p_out with multiplicity 2 (hard for canonicalization)
    "sbm3eq": {"dataset": {"type": "sbm", "n": 150, "k": 3, "p_in": [0.4, 0.7], "p_out": [0.02, 0.15],
                           "sizes": "equal"}, "d": 3, "block_k": 3, "batch_size": 32},
    # heterogeneous family: sizes, number of blocks and proportions vary
    "sbm_mixed": {"dataset": {"type": "sbm", "n": [64, 128, 192], "k": [2, 3, 4], "p_in": [0.3, 0.7],
                              "p_out": [0.02, 0.15], "sizes": "dirichlet"}, "d": 4, "block_k": None,
                  "batch_size": 16},
    # not low rank: stress test of the edge-independence ceiling
    "rgg": {"dataset": {"type": "rgg", "n": 128, "radius": [0.15, 0.3]}, "d": 4, "block_k": None,
            "batch_size": 32},
}

# Datasets for the "denoise" phase (2026-11-26, population-prior denoising;).
# Kept separate from DATASETS so that phases 1-4 are unchanged.
DENOISE_DATASETS = {
    "sbm2": DATASETS["sbm2"],                       # control: a per-graph GMM is the right model here
    "dcsbm2": {"dataset": {"type": "dcsbm", "n": 128, "k": 2, "p_in": [0.3, 0.7], "p_out": [0.02, 0.2],
                           "sizes": "equal", "theta": [0.5, 1.0]}, "d": 2, "block_k": 2, "batch_size": 32},
    "mmsb3": {"dataset": {"type": "mmsb", "n": 128, "k": 3, "p_in": [0.4, 0.8], "p_out": [0.02, 0.15],
                          "alpha": 0.5}, "d": 3, "block_k": None, "batch_size": 32},
    # 2026-11-28: small / sparse regime, where one graph's ASE is noisiest and a population prior should help most
    "sbm2_n64": {"dataset": {"type": "sbm", "n": 64, "k": 2, "p_in": [0.3, 0.7], "p_out": [0.02, 0.2],
                             "sizes": "equal"}, "d": 2, "block_k": 2, "batch_size": 32},
    "dcsbm2_n64": {"dataset": {"type": "dcsbm", "n": 64, "k": 2, "p_in": [0.3, 0.7], "p_out": [0.02, 0.2],
                               "sizes": "equal", "theta": [0.5, 1.0]}, "d": 2, "block_k": 2, "batch_size": 32},
    "sbm2_sparse": {"dataset": {"type": "sbm", "n": 128, "k": 2, "p_in": [0.06, 0.14], "p_out": [0.005, 0.03],
                                "sizes": "equal"}, "d": 2, "block_k": 2, "batch_size": 32},
}

TRAIN = {"steps": 20000, "lr": 3e-4, "sigma": "auto", "coupling": "procrustes", "alternations": 5,
         "minibatch_ot": False, "augment": False, "lam_bce": 0.0, "t_dist": "logit_normal",
         "ema": 0.999, "log_every": 200, "grad_clip": 1.0}
# 2026-11-25: num_samples and num_test raised 256 -> 512 : MMD ratios were too noisy
EVAL = {"num_samples": 512, "steps": [4, 8, 16, 32, 64], "solver": "heun", "sample_batch": 32,
        "novelty": True, "novelty_max_query": 32, "novelty_prefilter": 16}
# Set after Phase 1 (knn denoising, not used in the paper): None or {"type": "knn", "k": K}
# 2026-11-25: the authors decided NOT to use latent denoising (ad hoc, not used in previous papers).
# Phase 1 still sweeps K (it sets "denoise" explicitly) as a measurement of the double-noise effect.
DEFAULT_DENOISE = None

MODELS = {
    "design_a": {"type": "design_a", "hidden": 64, "layers": 4},
    "design_b": {"type": "design_b", "hidden": 64, "layers": 3, "powers": 3, "gated": 4},
    "naive": {"type": "naive", "hidden": 128, "layers": 4, "heads": 4},
}


def base(ds_name, seed, num_train=1024, datasets=None):
    ds = (datasets or DATASETS)[ds_name]
    ev = copy.deepcopy(EVAL)
    ev["block_k"] = ds["block_k"]
    tr = copy.deepcopy(TRAIN)
    tr["batch_size"] = ds["batch_size"]
    return {"seed": seed, "dataset": copy.deepcopy(ds["dataset"]), "d": ds["d"],
            "num_train": num_train, "num_test": 512, "gauge": "raw", "method": "flow",
            "denoise": copy.deepcopy(DEFAULT_DENOISE),
            "train": tr, "eval": ev}


def write(phase, name, cfg):
    cfg["name"] = f"{phase}/{name}"
    path = os.path.join(ROOT, phase, name + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def main():
    seeds = [0, 1, 2]
    # Phase 1: empirical baseline, with and without latent denoising.
    # Validates the metrics (novelty_ratio ~ 0 for this memorizer) and measures the
    # double-noise effect (deg_var_ratio > 1 without denoising).
    for ds in DATASETS:
        for s in seeds:
            for k in [0, 5, 10, 20, 40]:
                c = base(ds, s); c["method"] = "empirical"
                c["denoise"] = {"type": "knn", "k": k} if k > 1 else None
                write("phase1", f"{ds}_empirical_knn{k}_s{s}", c)

    # Phase 2: does O(d) equivariance matter? (sbm2: distinct eigenvalues; sbm3eq: repeated)
    for ds in ["sbm2", "sbm3eq"]:
        for s in seeds:
            for gauge, aug, tag in [("raw", False, "raw"), ("canonical", False, "canonical"),
                                    ("raw", True, "augment")]:
                c = base(ds, s); c["model"] = copy.deepcopy(MODELS["naive"])
                c["gauge"] = gauge; c["train"]["augment"] = aug; c["train"]["coupling"] = "independent"
                write("phase2", f"{ds}_naive_{tag}_s{s}", c)
            for m in ["design_a", "design_b"]:
                c = base(ds, s); c["model"] = copy.deepcopy(MODELS[m]); c["train"]["coupling"] = "independent"
                write("phase2", f"{ds}_{m}_independent_s{s}", c)

    # Phase 3: the coupling / loss ladder for the equivariant models, all datasets
    ladder = [
        ("design_a", "independent", False, 0.0, "independent"),
        ("design_a", "procrustes", False, 0.0, "procrustes"),
        ("design_a", "procrustes_hungarian", False, 0.0, "hungarian"),
        ("design_a", "procrustes_hungarian", True, 0.0, "hungarian_mbot"),
        ("design_a", "procrustes_hungarian", True, 0.1, "hungarian_mbot_bce"),
        ("design_b", "procrustes", False, 0.0, "procrustes"),
    ]
    for ds in DATASETS:
        for s in seeds:
            for m, coup, mbot, lam, tag in ladder:
                c = base(ds, s); c["model"] = copy.deepcopy(MODELS[m])
                c["train"].update(coupling=coup, minibatch_ot=mbot, lam_bce=lam)
                write("phase3", f"{ds}_{m}_{tag}_s{s}", c)

    # Phase 4: memorization regime (small training sets)
    for M in [16, 64, 256]:
        for s in seeds:
            c = base("sbm2", s, num_train=M); c["model"] = copy.deepcopy(MODELS["design_a"])
            c["train"]["coupling"] = "procrustes"
            write("phase4", f"sbm2_design_a_procrustes_M{M}_s{s}", c)
            e = base("sbm2", s, num_train=M); e["method"] = "empirical"
            write("phase4", f"sbm2_empirical_M{M}_s{s}", e)
    # Denoise phase: independent coupling (required for Tweedie with the flow's score) and
    # uniform t (logit-normal almost never visits t > 0.95, where the score is read off).
    for ds in DENOISE_DATASETS:
        c = base(ds, 0, datasets=DENOISE_DATASETS); c["model"] = copy.deepcopy(MODELS["design_a"])
        c["train"].update(coupling="independent", t_dist="uniform")
        write("denoise", f"{ds}_design_a_independent_tunif_s0", c)
        # same flow trained with more weight near t = 1 (2026-12-02): small-blur scores for observed-graph denoising
        c2 = copy.deepcopy(c); c2["train"]["t_dist"] = "late_mix"
        write("denoise", f"{ds}_design_a_independent_tlate_s0", c2)
    # Equivariance track E1 (EQUIVARIANCE_PLAN.md, 2026-11-30): data efficiency. Same 20k-step budget for all;
    # extra evaluation: unbiased MMD^2 and the degree-variance decomposition; NFE {32, 128}.
    e1_sets = {"sbm2": DATASETS, "sbm3eq": DATASETS, "dcsbm2": DENOISE_DATASETS}
    e1_models = {
        "design_a_independent": (MODELS["design_a"], dict(coupling="independent"), "raw"),
        "design_a_procrustes": (MODELS["design_a"], dict(coupling="procrustes"), "raw"),
        "naive_raw": (MODELS["naive"], dict(coupling="independent"), "raw"),
        "naive_aug": (MODELS["naive"], dict(coupling="independent", augment=True), "raw"),
        "naive_canonical": (MODELS["naive"], dict(coupling="independent"), "canonical"),
        # ~165k parameters like Design A (158,762 vs 165,058), same depth
        "naive_small": ({"type": "naive", "hidden": 56, "layers": 4, "heads": 4}, dict(coupling="independent"), "raw"),
    }

    def e1_base(ds, s, M):
        c = base(ds, s, num_train=M, datasets=e1_sets[ds])
        c["eval"].update(steps=[16, 64], unbiased_mmd=True, degvar_decomp=True)
        return c
    for ds in e1_sets:
        for s in seeds:
            for M in [16, 64, 256, 1024]:
                for name, (model, tr, gauge) in e1_models.items():
                    c = e1_base(ds, s, M); c["model"] = copy.deepcopy(model); c["gauge"] = gauge
                    c["train"].update(**tr)
                    write("equiv_e1", f"{ds}_{name}_M{M}_s{s}", c)
                e = e1_base(ds, s, M); e["method"] = "empirical"
                write("equiv_e1", f"{ds}_empirical_M{M}_s{s}", e)
    # epochs sub-study (sbm2, M = 64): 5k / 80k steps (20k is in the main grid)
    for s in seeds:
        for steps in [5000, 80000]:
            for name in ["design_a_independent", "naive_aug"]:
                model, tr, gauge = e1_models[name]
                c = e1_base("sbm2", s, 64); c["model"] = copy.deepcopy(model); c["gauge"] = gauge
                c["train"].update(steps=steps, **tr)
                write("equiv_e1", f"sbm2_{name}_M64_steps{steps}_s{s}", c)
    # Real-data generation track (2026-12-01): ABIDE functional connectomes (AAL, 116 ROIs), controls,
    # site-stratified 80/20 split built by scripts/real_abide_build.py; densities 0.1 (first) and 0.2; d in {4, 6}
    # (PSD check: 5-7 positive eigenvalues above the noise edge). Same recipe as the denoise phase (independent
    # coupling, uniform t) so the Tweedie decoders apply; eval on the 99 held-out control graphs.
    real_sets = {f"abide_dens{dens}": {"dataset": {"type": "file", "path": f"data_real/abide_aal_dens{dens}.npz",
                                                   "train_split": "train", "test_split": "test"},
                                       "d": 4, "block_k": None, "batch_size": 32} for dens in [0.1, 0.2]}
    for name in real_sets:
        for d in [4, 6]:
            c = base(name, 0, num_train=1024, datasets=real_sets); c["d"] = d
            c["model"] = copy.deepcopy(MODELS["design_a"])
            c["train"].update(coupling="independent", t_dist="uniform")
            c["eval"].update(steps=[16, 64], unbiased_mmd=True)
            write("real", f"{name}_d{d}_design_a_independent_tunif_s0", c)
    # NYC green taxi daily graphs (2026-12-02, overnight dataset search): 100 busiest Boro Zones, edge = >= 1 trip that
    # day, 2015-2019 pooled, split by week (scripts/real_taxi_build.py). d = 3 (ZG) and 5 (significant eigenvalues).
    taxi = {"taxi_green_boro_top100_k1": {"dataset": {"type": "file", "path": "data_real/taxi_green_boro_top100_k1.npz",
                                                      "train_split": "train", "test_split": "test"},
                                          "d": 3, "block_k": None, "batch_size": 32}}
    for d in [3, 5]:
        c = base("taxi_green_boro_top100_k1", 0, num_train=10_000, datasets=taxi); c["d"] = d
        c["model"] = copy.deepcopy(MODELS["design_a"])
        c["train"].update(coupling="independent", t_dist="uniform")
        c["eval"].update(steps=[16, 64], unbiased_mmd=True)
        write("real", f"taxi_green_boro_top100_k1_d{d}_design_a_independent_tunif_s0", c)
    # variant chosen from the 2019 screen (results/real/taxi_screen_green_2019_boro_skip20_top80.md): Boro Zones ranked
    # 21-100 by activity (hubs excluded), edge = >= 2 trips that day: PSD, retest degree noise 0.93, latent 0.85 x CLT,
    # resampled/observed degree variance 1.26 (double noise visible), modularity 0.51. d = 3 (ZG).
    taxi2 = {"taxi_green_boro_skip20_top80_k2": {"dataset": {"type": "file", "path": "data_real/taxi_green_boro_skip20_top80_k2.npz",
                                                             "train_split": "train", "test_split": "test"},
                                                 "d": 3, "block_k": None, "batch_size": 32}}
    c = base("taxi_green_boro_skip20_top80_k2", 0, num_train=10_000, datasets=taxi2)
    c["model"] = copy.deepcopy(MODELS["design_a"])
    c["train"].update(coupling="independent", t_dist="uniform")
    c["eval"].update(steps=[16, 64], unbiased_mmd=True)
    write("real", "taxi_green_boro_skip20_top80_k2_d3_design_a_independent_tunif_s0", c)
    # Node-identity track (2026-12-02): aligned DC-SBM (node i always same block and same theta_i; p_in,
    # p_out vary per graph), identity-aware Design A vs anonymous (permutation-equivariant) Design A, n in {32, 64, 128}.
    for n in [32, 64, 128]:
        al = {f"dcsbm_aligned_n{n}": {"dataset": {"type": "dcsbm_aligned", "n": n, "k": 2, "p_in": [0.3, 0.7],
                                                   "p_out": [0.02, 0.2], "theta": [0.5, 1.0], "theta_seed": 12345},
                                       "d": 2, "block_k": None, "batch_size": 32}}
        for tag, extra in [("anon", {}), ("ids", {"num_ids": n, "aligned": True})]:
            c = base(f"dcsbm_aligned_n{n}", 0, datasets=al)
            c["model"] = {**copy.deepcopy(MODELS["design_a"]), **extra}
            c["train"].update(coupling="independent", t_dist="uniform")
            c["eval"].update(steps=[16, 64])
            write("identity", f"dcsbm_aligned_n{n}_design_a_{tag}_s0", c)
    # Identity track, intermediate populations (2026-12-02): more than one node template, and/or individual
    # variation of theta across graphs; n = 64, otherwise identical to the n = 64 identity runs above.
    for cond, extra_ds in [("j15", {"jitter": 0.15}), ("t3", {"templates": 3, "switch": 0.25}),
                           ("t3j15", {"templates": 3, "switch": 0.25, "jitter": 0.15})]:
        ds = {f"dcsbm_aligned_{cond}_n64": {"dataset": {"type": "dcsbm_aligned", "n": 64, "k": 2, "p_in": [0.3, 0.7],
                                                         "p_out": [0.02, 0.2], "theta": [0.5, 1.0], "theta_seed": 12345,
                                                         **extra_ds},
                                             "d": 2, "block_k": None, "batch_size": 32}}
        for tag, extra in [("anon", {}), ("ids", {"num_ids": 64, "aligned": True})]:
            c = base(f"dcsbm_aligned_{cond}_n64", 0, datasets=ds)
            c["model"] = {**copy.deepcopy(MODELS["design_a"]), **extra}
            c["train"].update(coupling="independent", t_dist="uniform")
            c["eval"].update(steps=[16, 64])
            write("identity", f"dcsbm_aligned_{cond}_n64_design_a_{tag}_s0", c)
    # Identity on real aligned populations (2026-12-02): ABIDE (116 AAL regions) and green taxi (fixed zones).
    # Identical to the anonymous real runs above except for the identity embedding (num_ids = n, aligned node order).
    import glob
    for f, n in [("abide_dens0.1_d4", 116), ("abide_dens0.1_d6", 116), ("taxi_green_boro_top100_k1_d3", 100),
                 ("taxi_green_boro_skip20_top80_k2_d3", 80)]:
        c = json.load(open(os.path.join(ROOT, "real", f"{f}_design_a_independent_tunif_s0.json")))
        c["model"] = {**c["model"], "num_ids": n, "aligned": True}
        c["name"] = c["name"].replace("_s0", "_ids_s0")
        write("real", f"{f}_design_a_independent_tunif_ids_s0", c)
    # Overnight 2026-12-02/03: (a) seeds 1, 2 of the n = 64 identity comparison; (b) late-time training on real data.
    for seed in [1, 2]:
        for tag in ["anon", "ids"]:
            c = json.load(open(os.path.join(ROOT, "identity", f"dcsbm_aligned_n64_design_a_{tag}_s0.json")))
            c["seed"] = seed
            write("identity", f"dcsbm_aligned_n64_design_a_{tag}_s{seed}", c)
    for f in ["abide_dens0.1_d4", "taxi_green_boro_top100_k1_d3"]:
        for suf in ["_s0", "_ids_s0"]:
            c = json.load(open(os.path.join(ROOT, "real", f"{f}_design_a_independent_tunif{suf}.json")))
            c["train"]["t_dist"] = "late_mix"
            write("real", f"{f}_design_a_independent_tlate{suf}", c)
    # Larger d on ABIDE (2026-12-03): the rank-d limit was binding; identity flows at d = 8 and 12.
    for d_ in [8, 12]:
        c = json.load(open(os.path.join(ROOT, "real", "abide_dens0.1_d4_design_a_independent_tunif_ids_s0.json")))
        c["d"] = d_
        write("real", f"abide_dens0.1_d{d_}_design_a_independent_tunif_ids_s0", c)
    print("configs written to", os.path.abspath(ROOT))


if __name__ == "__main__":
    main()
