# Notes for working on this code (people and Claude Code)

Read `README.md` first: setup, datasets and how to reproduce the tables. This file lists what is not obvious from the code.

## The method in five lines
1. ASE of every training graph, aligned to a common reference (`asefm/data.py`).
2. A flow-matching model learns the distribution of the aligned embeddings (`asefm/flow.py`, `scripts/run.py`).
3. Each generated embedding `y` still has the ASE noise. Tweedie: `y + (S + tau^2 I) score(y) + divergence`, where `S` is the
   RDPG CLT covariance and `tau = eps * sigma / (1 - eps)` is the blur at which the flow's score is evaluated.
4. One posterior sample, not the posterior mean, is used.
5. Edges are independent Bernoulli variables.

## Names used in the code
| name | meaning |
|---|---|
| `avg` / `plug` | covariance averaged over the flow's posterior, `E[S(x) given y]` / CLT covariance at `y` |
| `stop` / `full` (or `end`) | flow stopped at `1 - eps` (the blur is in the sample) / run to `t = 1` (it is not) |
| exact = `stop-div` | stop, `avg`, with divergence: the formula as derived |
| strong = `end-nodiv` | full, `plug`, no divergence: stronger shrinkage, the variant used on real graphs |
| `tw-<eps>-<ase or all>-<0 or 1>` | older decoder names: `plug`; `all` removes `S + tau^2 I`, `ase` only `S`; last digit: divergence |
| `cs-<eps>-<ase or all>-<k>` | older names: `avg` with divergence, `k` fixed-point steps (the paper uses 1) |
| `abided7`, `taxid4` | ABIDE with d = 7 and taxi100 with d = 4, the paper's models. `abide` is d = 8 and `taxi100` is d = 3 |
| `select_*`, `final_*`, `tlate_*` | validation runs / final models / runs with more training times close to the data |

`no divergence` in older names also means `plug`: those decoders differ from `cs-*` in the covariance, not only in the divergence.

## Rules for experiments
- Never choose anything on the test graphs. Choices use 25% of the training graphs, 3 splits.
- The score is the mean of seven statistics (W1 / std); lower is better. Do not change it for one method only.
- Report 3 seeds. Use the same eps, steps and evaluation for every row of a comparison.
- New runs get new names; do not overwrite the saved scores in `results/selection/`.

## Checks
- `python tests/test_core.py` after any change in `asefm/` (equivariance, alignment, likelihood).
- `python scripts/variants_test.py t3 0` after a change in the denoiser (needs the trained `final_t3_s0`); the result must match
  the saved `results/selection/variants/t3_s0.json`. It overwrites that file, so compare with `git diff`.

## Pitfalls
- `S(y)` uses the second moment and edge probabilities of `y` itself. Computing them from an already denoised embedding
  inflates the noise.
- The learned score is unreliable for `eps <= 0.1`; every denoiser gets worse there.
- For ABIDE the density is fixed by construction, so its standard deviation is 0; the score divides by the mean instead.
