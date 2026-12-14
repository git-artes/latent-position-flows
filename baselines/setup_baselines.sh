#!/bin/bash
# Environments for the deep baselines (2026-12-04). Everything inside external/: a tools venv with uv, a uv-managed
# Python 3.10 for DeFoG and GGSD (their pins predate 3.12), and a 3.12 venv for DiffeoCFM.
set -x
cd "$(dirname "$0")"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python" UV_CACHE_DIR="$PWD/.uv-cache"
python3 -m venv .tools && .tools/bin/pip install -q uv
UV=.tools/bin/uv
# DiffeoCFM (python 3.12, torch >= 2.9)
$UV venv -q -p /usr/bin/python3.12 DiffeoCFM/.venv
$UV pip install -q -p DiffeoCFM/.venv/bin/python -r DiffeoCFM/requirements.txt
# DeFoG (python 3.10; torch 2.4 cu121 as in environment.yaml; graph-tool/rdkit/psi4 omitted: molecular/SBM-validity only)
$UV python install 3.10
$UV venv -q -p 3.10 DeFoG/.venv
$UV pip install -q -p DeFoG/.venv/bin/python torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
$UV pip install -q -p DeFoG/.venv/bin/python -r DeFoG/requirements.txt
$UV pip install -q -p DeFoG/.venv/bin/python -e DeFoG
# GGSD (python 3.10; torch 2.2.1 cu118 as in its README; open3d/laspy/plyfile are only for its point-cloud code)
$UV venv -q -p 3.10 GGSD/.venv
$UV pip install -q -p GGSD/.venv/bin/python torch==2.2.1 --index-url https://download.pytorch.org/whl/cu118
grep -v -E "^(open3d|laspy|plyfile|torch_cluster|torch_scatter)" GGSD/requirements.txt > GGSD/.req_noviz.txt
$UV pip install -q -p GGSD/.venv/bin/python -r GGSD/.req_noviz.txt
for v in DiffeoCFM DeFoG GGSD; do $v/.venv/bin/python -c "import torch; print('$v', torch.__version__, torch.cuda.is_available())"; done
echo SETUP_DONE
# fixes applied after the first run (2026-12-04): GGSD without torchnet (unused; its visdom dependency does not build)
# and with huggingface_hub < 0.26 (diffusers 0.27 imports cached_download)
# grep -v -E "^(torchnet|open3d|laspy|plyfile|torch_cluster|torch_scatter)" GGSD/requirements.txt > GGSD/.req_noviz.txt
# $UV pip install -p GGSD/.venv/bin/python -r GGSD/.req_noviz.txt "huggingface_hub<0.26"
# DeFoG: sentry-sdk<2 (wandb 0.15 uses sentry_sdk.Hub)
# DeFoG: rdkit==2023.3.2 via pip; graph_tool imports made optional in src/main.py and src/analysis/spectre_utils.py
# DeFoG: ModelCheckpoint(save_last=True) in src/main.py
# DeFoG: ModelCheckpoint(save_on_train_epoch_end=True) in src/main.py
# 2026-12-06: GGSD imports plotly (utils/misc.py, models/predictor.py) but does not list it
# $UV pip install -p GGSD/.venv/bin/python plotly
# 2026-12-06: GGSD code needs pytorch_lightning 2.x (trainer.val_dataloaders.dataset) despite its 1.8 pin
# $UV pip install -p GGSD/.venv/bin/python "pytorch_lightning==2.2.5"
# 2026-12-06: GGSD predictor imports rdkit (molecular metrics, unused for our data)
# $UV pip install -p GGSD/.venv/bin/python "rdkit==2023.3.2"
