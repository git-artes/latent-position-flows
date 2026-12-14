"""The empirical baseline: pick a training embedding at random, sample A ~ Bernoulli(XX^T).

A perfectly trained flow-matching model reproduces this baseline up to gauge
(note, Section 11.4), so any advantage of the flow must show up as novelty,
generalization in size, conditioning, or likelihoods, not as lower MMD.
"""
from __future__ import annotations

import numpy as np

from .data import sample_from_P


def empirical_resample(train_items: list[dict], num: int, seed: int = 0):
    """Returns (graphs, latents): the latents are the chosen training embeddings."""
    rng = np.random.default_rng(seed)
    graphs, latents = [], []
    for _ in range(num):
        it = train_items[rng.integers(len(train_items))]
        X = it["X"].astype(np.float64)
        graphs.append(sample_from_P(X @ X.T, rng))
        latents.append(it["X"])
    return graphs, latents
