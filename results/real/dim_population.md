# Dimensions supported by one graph and by the training set

## abide (n = 116, 392 training graphs; positive eigenvalues per graph: min 41)

Mean graph: 26 positive eigenvalues above its noise level (0.31); subspaces reproduced by the two halves: d = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19, 21, 22]

| d | re-emission, no flow (3 splits) | flow, no denoising | flow, Tweedie no divergence (eps .2) |
|---|---|---|---|
| 4 | 2.01 (2.05/2.06/1.93) | 2.31 | 1.79 |
| 6 | 1.76 (1.79/1.82/1.67) | 2.13 | 1.18 |
| 7 | 1.65 (1.68/1.70/1.59) | 2.08 | 0.98 |
| 8 | 1.60 (1.61/1.64/1.53) | 2.09 | 1.00 |
| 10 | 1.52 (1.54/1.57/1.45) | 2.09 | 0.97 |
| 12 | 1.47 (1.48/1.52/1.41) | 2.02 | 0.88 |
| 16 | 1.41 (1.42/1.45/1.35) | - | - |
| 24 | 1.32 (1.34/1.39/1.24) | - | - |
| 32 | 1.23 (1.26/1.28/1.14) | - | - |

## taxi100 (n = 100, 1465 training graphs; positive eigenvalues per graph: min 39)

Mean graph: 14 positive eigenvalues above its noise level (0.20); subspaces reproduced by the two halves: d = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]

| d | re-emission, no flow (3 splits) | flow, no denoising | flow, Tweedie no divergence (eps .2) |
|---|---|---|---|
| 2 | 1.07 (1.03/1.09/1.09) | 1.08 | 1.09 |
| 3 | 0.45 (0.43/0.44/0.49) | 0.47 | 0.41 |
| 4 | 0.48 (0.46/0.47/0.52) | 0.47 | 0.38 |
| 5 | 0.50 (0.48/0.49/0.55) | 0.49 | 0.35 |
| 6 | 0.54 (0.51/0.52/0.59) | 0.63 | 0.61 |
| 7 | 0.57 (0.54/0.55/0.61) | 0.60 | 0.57 |
| 8 | 0.60 (0.57/0.58/0.64) | 0.61 | 0.57 |
| 12 | 0.65 (0.62/0.64/0.70) | - | - |
| 16 | 0.68 (0.65/0.66/0.74) | - | - |

