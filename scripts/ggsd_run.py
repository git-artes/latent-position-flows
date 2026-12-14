"""Run a GGSD entry script (external/GGSD) with our compatibility fix applied at import time (2026-12-06), so the GGSD
clone itself stays unmodified except for the fixed-split loader patch (dataset/load_data_generated.py).
    external/GGSD/.venv/bin/python scripts/ggsd_run.py train_diffusion.py --dataset abide --k 32 ...
    external/GGSD/.venv/bin/python scripts/ggsd_run.py train_predictor.py --dataset abide ...
Fix: pytorch_lightning 1.8 (GGSD's pin) rejects torch>=2 LR schedulers unless the LightningModule overrides
lr_scheduler_step. SpectralDiffusion steps its scheduler manually in on_train_epoch_end (manual optimization), so the
added hook only satisfies the API check and does not change training.
Also: wandb.Image of torch tensors, Predictor.evaluate without node features (see below), and skips SpectralDiffusion's in-training evaluation (see below).
Runs with cwd = external/GGSD (its scripts read data/<dataset>.pkl and write lightning_logs/ relative to the cwd)."""
import os
import runpy
import sys

GGSD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "external", "GGSD"))
os.chdir(GGSD); sys.path.insert(0, GGSD)

from models.diffusion import SpectralDiffusion  # noqa: E402


def _lr_scheduler_step(self, scheduler, optimizer_idx, metric):
    scheduler.step()


SpectralDiffusion.lr_scheduler_step = _lr_scheduler_step
# In-training evaluation (samples graphs, computes MMDs, logs figures to wandb) is monitoring only: checkpoints are
# selected on the training loss. Skipped, as DeFoG's validation sampling (and it needs a wandb logger).
SpectralDiffusion.on_validation_epoch_end = lambda self: None

# CPU smoke tests only: GGSD's predictor logs metrics with .cuda(); make that a no-op when no GPU is visible.
import torch  # noqa: E402
if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *a, **k: self

# The predictor's monitoring logs 2-D torch tensors with wandb.Image; wandb 0.31 permutes tensors as CHW and fails.
# Pass them as numpy arrays (the 2-D image wandb expects). Logging only.
import wandb  # noqa: E402
_Image = wandb.Image


class _ImageNP(_Image):
    def __init__(self, data, *a, **k):
        if torch.is_tensor(data):
            data = data.detach().cpu().float().numpy()
        super().__init__(data, *a, **k)


wandb.Image = _ImageNP

# Predictor.evaluate (monitoring and checkpoint selection on training graphs) calls .argmax on the node/edge feature
# outputs, which are None for datasets without node features (only QM9 has them; the results are used only for QM9).
# Re-compile the method with those two lines guarded; nothing else changes.
import inspect  # noqa: E402
import textwrap  # noqa: E402
import models.predictor as _pm  # noqa: E402
_src = textwrap.dedent(inspect.getsource(_pm.Predictor.evaluate))
for _v in ("node", "edge"):
    _old = f"all_{_v}_features.append(fake_{_v}_features.argmax(-1).cpu())"
    assert _old in _src, _old
    _src = _src.replace(_old, f"all_{_v}_features.append(fake_{_v}_features.argmax(-1).cpu() if fake_{_v}_features is not None "
                              f"else torch.zeros(0))")
_ns = {}
exec(compile(_src, inspect.getsourcefile(_pm.Predictor), "exec"), _pm.__dict__, _ns)
_pm.Predictor.evaluate = _ns["evaluate"]

# Wall-clock budget: GGSD_MAX_TIME="DD:HH:MM:SS" is passed to every pl.Trainer as max_time (training stops cleanly
# and the last checkpoint is kept), so each stage keeps to its share of the 24 h per-dataset budget.
import pytorch_lightning as _pl  # noqa: E402
if os.environ.get("GGSD_MAX_TIME"):
    _init = _pl.Trainer.__init__

    def _trainer_init(self, *a, **k):
        k["max_time"] = os.environ["GGSD_MAX_TIME"]
        _init(self, *a, **k)

    _pl.Trainer.__init__ = _trainer_init

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(os.path.join(GGSD, script), run_name="__main__")
