# Variants of the denoiser (final models, test graphs, 3 seeds, eps .2; mean of seven statistics, lower is better)

| flow | covariance | divergence | t3 | famspmid | ABIDE | taxi100 |
|---|---|---|---|---|---|---|
| run to the end | no denoising | | 0.26 ± 0.01 | 0.37 ± 0.01 | 2.09 ± 0.01 | 0.49 ± 0.00 |
| stopped at 1 - eps | averaged over the posterior | yes (**exact**) | 0.15 ± 0.01 | 0.20 ± 0.01 | 2.54 ± 0.01 | 0.51 ± 0.01 |
| stopped at 1 - eps | averaged over the posterior | no | 0.19 ± 0.00 | 0.23 ± 0.01 | 2.40 ± 0.02 | 0.51 ± 0.01 |
| stopped at 1 - eps | CLT at y | yes | 0.41 ± 0.01 | 0.81 ± 0.04 | 1.42 ± 0.02 | 0.37 ± 0.01 |
| stopped at 1 - eps | CLT at y | no | 0.49 ± 0.01 | 0.89 ± 0.04 | 1.32 ± 0.02 | 0.37 ± 0.01 |
| run to the end | averaged over the posterior | yes | 0.13 ± 0.02 | 0.14 ± 0.01 | 1.91 ± 0.05 | 0.44 ± 0.01 |
| run to the end | averaged over the posterior | no | 0.19 ± 0.01 | 0.17 ± 0.01 | 1.72 ± 0.04 | 0.44 ± 0.01 |
| run to the end | CLT at y | yes | 0.37 ± 0.01 | 0.55 ± 0.04 | 1.11 ± 0.02 | 0.38 ± 0.01 |
| run to the end | CLT at y | no (**stronger shrinkage**) | 0.44 ± 0.01 | 0.63 ± 0.03 | 0.97 ± 0.02 | 0.38 ± 0.01 |
