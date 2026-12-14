# Denoisers (final models, test graphs, 3 seeds)

Mean of the seven statistics, lower is better. eps = .2; d = 2 (synthetic), 7 (ABIDE), 4 (taxi100). Soft-GMM: one mixture per generated graph.

| | t3 | famspmid | ABIDE | taxi100 |
|---|---|---|---|---|
| no denoising | 0.26 ± 0.01 | 0.37 ± 0.01 | 2.09 ± 0.01 | 0.49 ± 0.00 |
| soft-GMM | 0.13 ± 0.01 | 0.22 ± 0.01 | 2.16 ± 0.01 | 0.56 ± 0.00 |
| averaged covariance + divergence | 0.13 ± 0.02 | 0.14 ± 0.01 | 1.91 ± 0.05 | 0.44 ± 0.01 |
| averaged covariance | 0.19 ± 0.01 | 0.17 ± 0.01 | 1.72 ± 0.04 | 0.44 ± 0.01 |
| plug-in covariance + divergence | 0.37 ± 0.01 | 0.55 ± 0.04 | 1.11 ± 0.02 | 0.38 ± 0.01 |
| plug-in covariance (stronger shrinkage) | 0.44 ± 0.01 | 0.63 ± 0.03 | 0.97 ± 0.02 | 0.38 ± 0.01 |
| flow stopped at 1 - eps, averaged covariance + divergence (exact) | 0.15 ± 0.01 | 0.20 ± 0.01 | 2.54 ± 0.01 | 0.51 ± 0.01 |

Tweedie rows: flow run to the end unless stated. Averaged: E[S(x) | y] over the flow's posterior; plug-in: the CLT covariance at y. All eight combinations: results/selection/variants_test.md.

## Other embedding dimensions (stronger shrinkage / exact, eps .2; the headline d was fixed on held-out training graphs before these scores)

| data | d | no denoising | exact | stronger shrinkage | latent novelty |
|---|---|---|---|---|---|
| ABIDE | 7 (headline) | 2.09 ± 0.01 | 2.54 ± 0.01 | 0.97 ± 0.02 | 0.95 ± 0.00 |
| ABIDE | 8 | 2.07 ± 0.02 | 2.67 ± 0.05 | 0.91 ± 0.03 | 0.96 ± 0.00 |
| ABIDE | 12 | 1.95 ± 0.04 | 4.06 ± 0.00 | 0.83 ± 0.06 | 1.05 ± 0.01 |
| taxi100 | 3 | 0.50 ± 0.01 | 0.52 ± 0.01 | 0.44 ± 0.01 | 0.75 ± 0.00 |
| taxi100 | 4 (headline) | 0.49 ± 0.00 | 0.51 ± 0.01 | 0.38 ± 0.01 | 0.75 ± 0.00 |
| taxi100 | 5 | 0.52 ± 0.00 | 0.52 ± 0.01 | 0.37 ± 0.01 | 0.80 ± 0.00 |
