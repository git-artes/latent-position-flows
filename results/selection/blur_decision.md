# How the blur of the score is handled (final models, test graphs, 3 seeds, eps .2; lower is better)

| covariance | flow | noise removed | t3 | famspmid | ABIDE | taxi100 |
|---|---|---|---|---|---|---|
| no denoising | run to the end | none | 0.26 ± 0.01 | 0.37 ± 0.01 | 2.09 ± 0.01 | 0.49 ± 0.00 |
| averaged, with divergence (**exact**) | stopped at 1 - eps | S + tau^2 (matches) | 0.15 ± 0.01 | 0.20 ± 0.01 | 2.54 ± 0.01 | 0.51 ± 0.01 |
| averaged, with divergence | run to the end | S + tau^2 (tau^2 not in the sample) | 0.13 ± 0.02 | 0.14 ± 0.01 | 1.91 ± 0.05 | 0.44 ± 0.01 |
| averaged, with divergence | run to the end | S only (score still blurred) | 0.24 ± 0.01 | 0.30 ± 0.04 | 2.40 ± 0.03 | 0.51 ± 0.00 |
| averaged | stopped at 1 - eps | S + tau^2 (matches) | 0.19 ± 0.00 | 0.23 ± 0.01 | 2.40 ± 0.02 | 0.51 ± 0.01 |
| averaged | run to the end | S + tau^2 (tau^2 not in the sample) | 0.19 ± 0.01 | 0.17 ± 0.01 | 1.72 ± 0.04 | 0.44 ± 0.01 |
| averaged | run to the end | S only (score still blurred) | 0.20 ± 0.01 | 0.27 ± 0.03 | 2.18 ± 0.03 | 0.50 ± 0.00 |
| plug-in, with divergence | stopped at 1 - eps | S + tau^2 (matches) | 0.41 ± 0.01 | 0.81 ± 0.04 | 1.42 ± 0.02 | 0.37 ± 0.01 |
| plug-in, with divergence | run to the end | S + tau^2 (tau^2 not in the sample) | 0.37 ± 0.01 | 0.55 ± 0.04 | 1.11 ± 0.02 | 0.38 ± 0.01 |
| plug-in, with divergence | run to the end | S only (score still blurred) | 0.29 ± 0.00 | 0.47 ± 0.03 | 1.46 ± 0.02 | 0.43 ± 0.00 |
| plug-in | stopped at 1 - eps | S + tau^2 (matches) | 0.49 ± 0.01 | 0.89 ± 0.04 | 1.32 ± 0.02 | 0.37 ± 0.01 |
| plug-in (**stronger shrinkage**) | run to the end | S + tau^2 (tau^2 not in the sample) | 0.44 ± 0.01 | 0.63 ± 0.03 | 0.97 ± 0.02 | 0.38 ± 0.01 |
| plug-in | run to the end | S only (score still blurred) | 0.35 ± 0.01 | 0.54 ± 0.03 | 1.33 ± 0.02 | 0.43 ± 0.00 |

Size of the blur, tau^2 / (trace S / d): t3 0.66, famspmid 0.70, ABIDE 0.62, taxi100 1.68.
