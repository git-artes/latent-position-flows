"""Sample graphs from trained GGSD models into our npz format (2026-12-06). Run through the wrapper (GGSD's python):
    external/GGSD/.venv/bin/python scripts/ggsd_run.py $PWD/scripts/ggsd_sample.py --diffusion <ckpt> --predictor <ckpt> \
        --dataset abide --num 512 --out results/real/baselines/ggsd_abide.npz
Same steps as GGSD's generate_graph.py: DDIM sampling of the k eigenpairs (sample_eigs, best of 4 by orthonormality),
column normalisation, the predictor generator with zero noise, threshold 0.5. Differences: every graph has the full n
nodes of our datasets (n is fixed; generate_graph.py drops isolated nodes, which would change n and the density), and
the result is saved as A: uint8 (num, n, n), symmetric, zero diagonal (as scripts/defog_pkl_to_npz.py)."""
import argparse
import os
import time

import numpy as np
import torch

from dataset.load_data_generated import LaplacianDatasetNX
from models.diffusion import SpectralDiffusion
from models.predictor import Predictor

ap = argparse.ArgumentParser()
ap.add_argument("--diffusion", required=True); ap.add_argument("--predictor", required=True)
ap.add_argument("--dataset", required=True); ap.add_argument("--num", type=int, default=512)
ap.add_argument("--steps", type=int, default=200); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device(a.device)
diff = SpectralDiffusion.load_from_checkpoint(a.diffusion, map_location=dev, strict=False).to(dev).eval()
pred = Predictor.load_from_checkpoint(a.predictor, map_location=dev, nodefeatures=False, strict=False).generator.to(dev).eval()
h = diff.hparams
train_set = LaplacianDatasetNX(a.dataset, "data/" + a.dataset, point_dim=h.k, smallest=h.smallest, split="train",
                               nodefeatures=False)
n = train_set.n_max
out, t0 = [], time.time()
with torch.no_grad():
    while sum(len(x) for x in out) < a.num:
        b = min(a.batch, a.num - sum(len(x) for x in out))
        xx, yy = diff.sample_eigs([n] * b, h.k + h.feature_size, scale_xy=train_set.scale_xy, unscale_xy=train_set.unscale_xy,
                                  num_graphs=b, device=dev, reproject=False, sampling_steps=a.steps)
        mask = xx.abs().sum(-1) > 1e-6
        xx = xx / (xx.norm(dim=1)[:, None, :] + 1e-12)
        noise = torch.zeros(list(mask.shape[:2]) + [pred.latent_dim], device=dev)
        fake_adj, _, _ = pred(noise, yy[:, 0], xx, mask)
        A = (fake_adj.cpu().numpy() > 0.5).astype(np.uint8)
        A = A | A.transpose(0, 2, 1)
        A[:, np.arange(n), np.arange(n)] = 0
        out.append(A)
        print(f"{sum(len(x) for x in out)}/{a.num} graphs, {time.time() - t0:.0f}s", flush=True)
A = np.concatenate(out)[:a.num]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez_compressed(a.out, A=A, seconds=time.time() - t0)
print(a.out, A.shape, "mean density", A.mean(), f"{time.time() - t0:.0f}s")
