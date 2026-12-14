# Sensitivity to the choices of the method

## A. Denoiser (final models, test graphs)

Score on the test graphs for every denoising option (mean of the seven statistics, lower is better; mean ± sd over 3 seeds). Bold: the option chosen beforehand on held-out training graphs.

| denoiser | ABIDE | taxi100 | t3 | famspmid |
|---|---|---|---|---|
| no denoising | 2.07 ± 0.02 | 0.50 ± 0.01 | 0.26 ± 0.01 | 0.37 ± 0.01 |
| soft-GMM | 2.16 ± 0.02 | 0.57 ± 0.01 | **0.13 ± 0.01** | 0.22 ± 0.01 |
| Tweedie, eps 0.1, ASE noise only | 1.31 ± 0.03 | **0.43 ± 0.01** | 0.48 ± 0.01 | 0.86 ± 0.04 |
| Tweedie, eps 0.1, ASE noise only, div | 2.75 ± 0.04 | 0.59 ± 0.00 | 0.17 ± 0.02 | 0.21 ± 0.04 |
| Tweedie, eps 0.1, ASE noise + blur | 1.40 ± 0.04 | 0.45 ± 0.01 | 0.52 ± 0.01 | 0.93 ± 0.06 |
| Tweedie, eps 0.1, ASE noise + blur, div | 2.76 ± 0.05 | 0.56 ± 0.01 | 0.14 ± 0.02 | **0.18 ± 0.03** |
| Tweedie, eps 0.2, ASE noise only | 1.23 ± 0.01 | 0.45 ± 0.00 | 0.35 ± 0.01 | 0.54 ± 0.03 |
| Tweedie, eps 0.2, ASE noise only, div | 3.13 ± 0.03 | 0.66 ± 0.00 | 0.39 ± 0.01 | 0.62 ± 0.07 |
| Tweedie, eps 0.2, ASE noise + blur | **0.91 ± 0.03** | 0.44 ± 0.01 | 0.44 ± 0.01 | 0.63 ± 0.03 |
| Tweedie, eps 0.2, ASE noise + blur, div | 2.82 ± 0.04 | 0.64 ± 0.01 | 0.21 ± 0.02 | 0.42 ± 0.03 |
| Tweedie, eps 0.3, ASE noise only | 1.68 ± 0.00 | 0.47 ± 0.00 | 0.32 ± 0.02 | 0.44 ± 0.02 |
| Tweedie, eps 0.3, ASE noise only, div | 3.66 ± 0.08 | 0.67 ± 0.00 | 0.66 ± 0.02 | 1.01 ± 0.06 |
| Tweedie, eps 0.3, ASE noise + blur | 0.98 ± 0.04 | 0.47 ± 0.00 | 0.36 ± 0.01 | 0.40 ± 0.04 |
| Tweedie, eps 0.3, ASE noise + blur, div | 3.22 ± 0.05 | 0.69 ± 0.00 | 0.33 ± 0.02 | 0.66 ± 0.05 |
| Tweedie, eps 0.4, ASE noise only | 2.02 ± 0.03 | 0.47 ± 0.00 | 0.39 ± 0.02 | 0.54 ± 0.02 |
| Tweedie, eps 0.4, ASE noise only, div | 3.97 ± 0.08 | 0.67 ± 0.00 | 0.86 ± 0.02 | 1.29 ± 0.05 |
| Tweedie, eps 0.4, ASE noise + blur | 1.26 ± 0.07 | 0.51 ± 0.00 | 0.29 ± 0.02 | 0.27 ± 0.03 |
| Tweedie, eps 0.4, ASE noise + blur, div | 3.63 ± 0.05 | 0.74 ± 0.00 | 0.45 ± 0.01 | 0.79 ± 0.03 |
| Tweedie, eps 0.1, flow stopped at 1 - eps, ASE noise + blur | 1.57 ± 0.06 | 0.48 ± 0.01 | 0.53 ± 0.02 | 1.02 ± 0.06 |
| Tweedie, eps 0.1, flow stopped at 1 - eps, ASE noise + blur, div | 2.58 ± 0.10 | 0.51 ± 0.01 | 0.14 ± 0.01 | 0.19 ± 0.01 |
| Tweedie, eps 0.2, flow stopped at 1 - eps, ASE noise + blur | 1.28 ± 0.01 | 0.44 ± 0.01 | 0.49 ± 0.01 | 0.89 ± 0.04 |
| Tweedie, eps 0.2, flow stopped at 1 - eps, ASE noise + blur, div | 2.21 ± 0.00 | 0.52 ± 0.01 | 0.15 ± 0.02 | 0.17 ± 0.00 |
| Tweedie, eps 0.3, flow stopped at 1 - eps, ASE noise + blur | 1.40 ± 0.01 | 0.43 ± 0.00 | 0.40 ± 0.02 | 0.69 ± 0.04 |
| Tweedie, eps 0.3, flow stopped at 1 - eps, ASE noise + blur, div | 2.18 ± 0.01 | 0.52 ± 0.00 | 0.17 ± 0.01 | 0.18 ± 0.01 |
| Tweedie, eps 0.4, flow stopped at 1 - eps, ASE noise + blur | 1.68 ± 0.02 | 0.47 ± 0.01 | 0.29 ± 0.01 | 0.47 ± 0.02 |
| Tweedie, eps 0.4, flow stopped at 1 - eps, ASE noise + blur, div | 2.21 ± 0.01 | 0.52 ± 0.01 | 0.19 ± 0.02 | 0.21 ± 0.02 |

## B. Network and training length (held-out training graphs)

Validation score by network and number of training steps (3 splits): with the denoiser chosen for the dataset, with the best denoiser for that checkpoint, and without denoising. Bold: chosen.

| data | network | steps | chosen denoiser | best denoiser | no denoising |
|---|---|---|---|---|---|
| ABIDE | base (0.2M) | 5,000 | 1.86 | 1.70 | 2.57 |
| ABIDE | base (0.2M) | 10,000 | 1.44 | 1.44 | 2.35 |
| ABIDE | base (0.2M) | 20,000 | 1.15 | 1.12 | 2.21 |
| ABIDE | base (0.2M) | 30,000 | 1.05 | 1.03 | 2.14 |
| ABIDE | base (0.2M) | 40,000 | 1.00 | 1.00 | 2.09 |
| ABIDE | base (0.2M) | 50,000 | 0.98 | 0.98 | 2.07 |
| ABIDE | base (0.2M) | 60,000 | 0.97 | 0.97 | 2.04 |
| ABIDE | base (0.2M) | 70,000 | 0.97 | 0.97 | 2.02 |
| ABIDE | base (0.2M) | 80,000 | **0.96** | 0.96 | 2.01 |
| ABIDE | large (4.8M) | 1,000 | 1.80 | 1.80 | 2.38 |
| ABIDE | large (4.8M) | 2,000 | 1.35 | 1.35 | 2.11 |
| ABIDE | large (4.8M) | 3,000 | 1.26 | 1.26 | 2.01 |
| ABIDE | large (4.8M) | 4,000 | 1.21 | 1.21 | 1.95 |
| ABIDE | large (4.8M) | 6,000 | 1.12 | 1.12 | 1.87 |
| ABIDE | large (4.8M) | 9,000 | 1.05 | 1.05 | 1.80 |
| ABIDE | large (4.8M) | 12,000 | 1.10 | 1.10 | 1.81 |
| taxi100 | base (0.2M) | 10,000 | 0.47 | 0.45 | 0.50 |
| taxi100 | base (0.2M) | 20,000 | 0.44 | 0.41 | 0.48 |
| taxi100 | base (0.2M) | 40,000 | 0.42 | 0.42 | 0.48 |
| taxi100 | base (0.2M) | 60,000 | 0.41 | 0.41 | 0.47 |
| taxi100 | base (0.2M) | 80,000 | **0.41** | 0.41 | 0.47 |
| taxi100 | large (4.8M) | 3,000 | 0.53 | 0.48 | 0.52 |
| taxi100 | large (4.8M) | 6,000 | 0.52 | 0.48 | 0.52 |
| taxi100 | large (4.8M) | 12,000 | 0.48 | 0.46 | 0.51 |
| taxi100 | large (4.8M) | 18,000 | 0.44 | 0.44 | 0.48 |
| taxi100 | large (4.8M) | 30,000 | 0.42 | 0.42 | 0.48 |
| t3 | base (0.2M) | 5,000 | 0.16 | 0.16 | 0.26 |
| t3 | base (0.2M) | 10,000 | 0.16 | 0.16 | 0.27 |
| t3 | base (0.2M) | 20,000 | 0.16 | 0.16 | 0.26 |
| t3 | base (0.2M) | 30,000 | **0.15** | 0.15 | 0.26 |
| t3 | base (0.2M) | 40,000 | 0.16 | 0.16 | 0.25 |
| t3 | large (4.8M) | 1,000 | 0.21 | 0.21 | 0.26 |
| t3 | large (4.8M) | 2,000 | 0.22 | 0.22 | 0.27 |
| t3 | large (4.8M) | 3,000 | 0.19 | 0.19 | 0.26 |
| t3 | large (4.8M) | 4,000 | 0.19 | 0.19 | 0.26 |
| t3 | large (4.8M) | 6,000 | 0.20 | 0.20 | 0.26 |
| t3 | large (4.8M) | 9,000 | 0.20 | 0.20 | 0.25 |
| t3 | large (4.8M) | 12,000 | 0.22 | 0.22 | 0.25 |
| famspmid | base (0.2M) | 5,000 | 0.20 | 0.20 | 0.38 |
| famspmid | base (0.2M) | 10,000 | 0.18 | 0.18 | 0.39 |
| famspmid | base (0.2M) | 20,000 | 0.19 | 0.19 | 0.39 |
| famspmid | base (0.2M) | 30,000 | 0.19 | 0.19 | 0.38 |
| famspmid | base (0.2M) | 40,000 | 0.24 | 0.18 | 0.39 |
| famspmid | large (4.8M) | 1,000 | 0.20 | 0.20 | 0.41 |
| famspmid | large (4.8M) | 2,000 | 0.21 | 0.21 | 0.39 |
| famspmid | large (4.8M) | 3,000 | **0.18** | 0.18 | 0.38 |
| famspmid | large (4.8M) | 4,000 | 0.18 | 0.18 | 0.39 |
| famspmid | large (4.8M) | 6,000 | 0.21 | 0.21 | 0.38 |
| famspmid | large (4.8M) | 9,000 | 0.23 | 0.23 | 0.38 |
| famspmid | large (4.8M) | 12,000 | 0.33 | 0.22 | 0.37 |

## C. Embedding dimension d (held-out training graphs)

Validation score by embedding dimension (base network, 3 splits): with the training length and denoiser chosen at the paper's d (bold), and with the best of both for each d.

| data | d | chosen settings | best settings | which |
|---|---|---|---|---|
| ABIDE | 4 | 1.79 | 1.68 | 40,000; Tweedie, eps 0.1, ASE noise + blur |
| ABIDE | 6 | 1.18 | 1.18 | 40,000; Tweedie, eps 0.2, ASE noise + blur |
| ABIDE | 8 | **1.00** | 1.00 | 40,000; Tweedie, eps 0.2, ASE noise + blur |
| ABIDE | 10 | 0.97 | 0.92 | 40,000; Tweedie, eps 0.3, ASE noise + blur |
| ABIDE | 12 | 0.88 | 0.88 | 40,000; Tweedie, eps 0.3, ASE noise + blur |
| taxi100 | 2 | 1.03 | 1.01 | 80,000; Tweedie, eps 0.4, ASE noise only |
| taxi100 | 3 | **0.41** | 0.41 | 80,000; Tweedie, eps 0.1, ASE noise only |
| taxi100 | 5 | 0.35 | 0.35 | 80,000; Tweedie, eps 0.2, ASE noise + blur |
| taxi100 | 8 | 0.56 | 0.45 | 40,000; Tweedie, eps 0.4, ASE noise + blur |

