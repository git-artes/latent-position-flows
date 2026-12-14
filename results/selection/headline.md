# Real data: selected generators vs baselines (test graphs)

Mean of 7 statistics, W1 / held-out std; lower is better. Ours: 3 seeds.

## abide

| generator | score | density | degree variance | lambda_1 | modularity | clustering | triangles | laplacian | mean-A error | novelty |
|---|---|---|---|---|---|---|---|---|---|---|
| **ours** (long, 80000 steps, tw-0.2-all-0) | 0.91 ± 0.03 | 0.05 ± 0.00 | 0.80 ± 0.04 | 0.16 ± 0.02 | 0.61 ± 0.10 | 2.46 ± 0.08 | 0.47 ± 0.11 | 1.81 ± 0.05 | 0.36 ± 0.00 | 0.96 ± 0.00 |
| ours without denoising | 2.07 ± 0.02 | 0.09 ± 0.01 | 0.89 ± 0.03 | 0.28 ± 0.01 | 3.27 ± 0.03 | 4.67 ± 0.03 | 1.38 ± 0.05 | 3.88 ± 0.06 | 0.41 ± 0.00 | 0.97 ± 0.00 |
| ours + soft-GMM | 2.16 ± 0.02 | 0.11 ± 0.00 | 0.28 ± 0.02 | 0.24 ± 0.01 | 3.54 ± 0.03 | 5.19 ± 0.03 | 1.64 ± 0.03 | 4.10 ± 0.07 | 0.43 ± 0.00 | 0.97 ± 0.00 |
| real training graphs (floor) | 0.12 | 0.00 | 0.20 | 0.11 | 0.16 | 0.12 | 0.16 | 0.13 | 0.13 | n/a |
| re-emitted training ASEs (copies) | 1.61 | 0.07 | 1.02 | 0.31 | 2.24 | 3.67 | 0.77 | 3.17 | 0.39 | 0.00 |
| best statistical: MASE re-emission (d'=16) | 2.65 | 0.06 | 0.70 | 0.63 | 3.98 | 6.19 | 2.71 | 4.26 | 0.32 | 0.66 |
| DeFoG | 0.38 | 0.02 | 0.50 | 0.44 | 0.25 | 0.57 | 0.67 | 0.23 | n/a | 0.95 |
| DiffeoCFM | 1.33 | 0.00 | 0.16 | 0.49 | 2.49 | 2.82 | 1.38 | 1.98 | 0.29 | 1.09 |
| GGSD | 1.10 | 0.29 | 1.95 | 0.37 | 2.54 | 0.18 | 0.75 | 1.63 | n/a | 0.89 |

## taxi100

| generator | score | density | degree variance | lambda_1 | modularity | clustering | triangles | laplacian | mean-A error | novelty |
|---|---|---|---|---|---|---|---|---|---|---|
| **ours** (base, 80000 steps, tw-0.1-ase-0) | 0.43 ± 0.01 | 0.20 ± 0.02 | 0.78 ± 0.01 | 0.32 ± 0.02 | 0.11 ± 0.02 | 0.75 ± 0.02 | 0.31 ± 0.01 | 0.51 ± 0.00 | 0.26 ± 0.00 | 0.93 ± 0.00 |
| ours without denoising | 0.50 ± 0.01 | 0.14 ± 0.01 | 0.61 ± 0.01 | 0.24 ± 0.01 | 0.56 ± 0.01 | 1.04 ± 0.01 | 0.32 ± 0.01 | 0.55 ± 0.00 | 0.27 ± 0.00 | 1.04 ± 0.00 |
| ours + soft-GMM | 0.57 ± 0.01 | 0.16 ± 0.01 | 0.83 ± 0.01 | 0.31 ± 0.01 | 0.46 ± 0.02 | 1.26 ± 0.01 | 0.39 ± 0.01 | 0.58 ± 0.01 | 0.28 ± 0.00 | 1.20 ± 0.01 |
| real training graphs (floor) | 0.11 | 0.12 | 0.10 | 0.12 | 0.06 | 0.15 | 0.11 | 0.13 | 0.04 | n/a |
| re-emitted training ASEs (copies) | 0.47 | 0.08 | 0.53 | 0.13 | 0.74 | 1.01 | 0.21 | 0.61 | 0.27 | 0.00 |
| best statistical: cluster-mean ASE (K=4) | 0.56 | 0.27 | 0.74 | 0.31 | 0.51 | 1.12 | 0.35 | 0.62 | 0.27 | 0.77 |
| DeFoG | 0.73 | 0.79 | 0.74 | 0.81 | 0.53 | 0.80 | 0.83 | 0.59 | n/a | 1.00 |
| GGSD | 1.41 | 0.56 | 3.16 | 0.96 | 1.37 | 2.19 | 0.88 | 0.77 | n/a | 1.21 |

