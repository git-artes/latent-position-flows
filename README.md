# Latent Position Flows for Random Dot Product Graph Generation

Code for the paper (in preparation). A flow-matching model learns the distribution of adjacency spectral embeddings (ASEs) of a
population of graphs. Each generated embedding is denoised with Tweedie's formula, using the flow's own score and the
RDPG central limit theorem for the noise, and edges are then drawn as independent Bernoulli variables.

<p align="center">
  <img src="assets/method.png" width="100%" alt="The method in five steps: training graphs, their spectral embeddings, a flow from Gaussian noise to a new embedding, denoising, and the generated graph.">
</p>

## Setup
Python 3.12 and one CUDA GPU.
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt      # choose the torch build for your CUDA version
python tests/test_core.py
```

## Reproduce
```bash
bash reproduce.sh data       # builds the two real datasets from the raw files (see below) and checks their hashes
bash reproduce.sh train      # 12 final models: 4 datasets x 3 seeds
bash reproduce.sh evaluate   # test-graph scores of every denoiser, all values of eps
bash reproduce.sh tables     # tables and figures
```
The saved scores are in `results/selection/`, so the last step runs without training (it needs the real datasets for the
re-emission rows). `evaluate` overwrites them. The synthetic datasets (`t3`, `famspmid`) are generated on the fly.

| dataset | config | d | network | steps |
|---|---|---|---|---|
| t3 | `configs/identity/final_t3_s*.json` | 2 | base (0.2M) | 30,000 |
| famspmid | `configs/identity/final_famspmid_s*.json` | 2 | large (4.8M) | 3,000 |
| ABIDE | `configs/real/final_abided7_s*.json` | 7 | base | 80,000 |
| taxi100 | `configs/real/final_taxid4_s*.json` | 4 | base | 80,000 |

Network, training length and d were chosen on held-out training graphs (`bash reproduce.sh select`; scores in
`results/selection/`). eps = 0.2 and uniform training times everywhere.

## Data (not included)
- **ABIDE**: Preprocessed Connectomes Project, C-PAC pipeline, `filt_global`, AAL ROI time series. Put the
  `*_rois_aal.1D` files in `data_real/raw/abide/rois_aal/` and the phenotype file in `data_real/raw/abide/phenotypic.csv`.
  `scripts/real_abide_build.py` documents the graph construction, exclusions and split.
- **taxi100**: NYC green-taxi trips from Netzschleuder (`nyc_taxi_trips`). Put `green_<year>.csv.zip` (2015-2019) in
  `data_real/raw/nyc_taxi/`. See `scripts/real_taxi_build.py`.

## Where things are
| | |
|---|---|
| `asefm/` | ASE, alignment, networks, flow training and sampling, metrics |
| `scripts/run.py` | trains one config |
| `scripts/clean_variants.py` | `parts`: score term, averaged and plug-in covariance, divergence |
| `scripts/eps_sensitivity.py` | the two denoisers (exact, stronger shrinkage) and the study on eps |
| `scripts/select_pipeline.py`, `scripts/dsweep_rule.py` | selection on held-out training graphs |
| `scripts/paper_tables.py` | paper tables |
| `CLAUDE.md` | notes for developers: naming, rules, checks |
| `baselines/` | commits and changes for DeFoG and GGSD; `scripts/real_diffeocfm.py` for DiffeoCFM |

## License
Copyright (C) 2026 the authors of the paper. This code is free software under the GNU General Public License, version 3 or
(at your option) any later version; see `LICENSE`. The external generators (DeFoG, GGSD, DiffeoCFM) are not included and
keep their own terms; `baselines/` only describes our changes to them.
