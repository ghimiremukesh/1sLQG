#!/usr/bin/env bash
# Use a dedicated work directory. Keep the original long-grid fits separate.
set -eu
: "${PY:?}" "${J:?}" "${CAMS_MPC:?}" "${1:?provide an unused work directory}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false" JAX_ENABLE_X64=True JAX_PLATFORMS=cpu
work=$1
mkdir -p "$work"
mkdir "$work/official"
"$PY" -m experiments.cams_inputs "$work/games"
game="$work/games/manipulation.npz"
for seed in 0 1 2 3 4; do
  "$J" -m experiments.cams_train "$game" "$work/official/manipulation-sample-$seed" \
    --seed "$seed" --delayed --samples 256 --scale 3 --times .1 .5 1 2 5 10 15 20
done
"$PY" -m experiments.cams_score "$work/games" "$work"/official/*
"$PY" -m experiments.cams_dual_start "$work" "$work/dual"
"$J" -m experiments.cams_dual_train "$game" "$work/dual" --sample --atoms 2 --scale 3 --delayed
"$PY" -m experiments.cams_dual_score "$work" "$work"/dual/*
"$PY" -m experiments.cams_delayed --collect "$work" --folder "$work/analysis/delayed"
