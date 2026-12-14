#!/bin/bash
# Reproduces the final tables. Usage: bash reproduce.sh <data|train|evaluate|tables|select> [cuda:0]
set -e; cd "$(dirname "$0")"; DEV=${2:-cuda:0}; mkdir -p logs paper results/plots; PY=${PYTHON:-python}
FINAL="identity/t3 identity/famspmid real/abided7 real/taxid4"
case "$1" in
  data)      $PY scripts/real_abide_build.py --density 0.1; $PY scripts/real_taxi_build.py; sha256sum -c data_real_SHA256;;
  train)     for m in $FINAL; do for s in 0 1 2; do $PY scripts/run.py configs/${m%/*}/final_${m#*/}_s$s.json --device $DEV; done; done;;
  evaluate)  for m in $FINAL; do for s in 0 1 2; do for f in eps_sensitivity; do $PY scripts/$f.py run ${m#*/} $s; done; $PY scripts/variants_test.py ${m#*/} $s; $PY scripts/blur_decision.py ${m#*/} $s; done; done;;
  tables)    $PY scripts/paper_tables.py; $PY scripts/variants_test.py; $PY scripts/blur_decision.py; $PY scripts/plot_eps_sensitivity.py; $PY scripts/plot_dsweep.py;;
  select)    # validation runs behind the choice of network, steps and d (about two days on one GPU)
             for c in configs/real/select_*.json configs/identity/select_*.json; do n=$(basename $c .json); k=$(basename $(dirname $c)); $PY scripts/run.py configs/$k/$n.json --device $DEV; $PY scripts/select_pipeline.py score $n; done;;
  *)         grep -m1 Usage "$0"; exit 1;;
esac
