"""Flow matching on Adjacency Spectral Embeddings (ASE).

Modules
-------
data      graph generators (SBM, RGG), ASE, datasets bucketed by size
coupling  Procrustes / Hungarian / mini-batch OT couplings
models    velocity fields: Design A (full pairwise), Design B (low-rank), naive baseline
flow      training step, ODE sampling, likelihood
metrics   MMD metrics, SBM block statistics, novelty / memorization
baselines empirical "resample a training P" baseline
"""
