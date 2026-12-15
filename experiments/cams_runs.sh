#!/usr/bin/env bash
# Set CAMS_MPC to the pinned external MPC directory. J and PY are the JAX
# and Torch Python executables. W keeps all checkpoints outside version control.
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false" JAX_ENABLE_X64=True JAX_PLATFORMS=cpu
: "${CAMS_MPC:?}" "${J:?}" "${W:?}" "${PY:?}"
mkdir -p "$W/official"
for seed in 0 1 2 3 4; do
 for name in hexner landing flight-bullet manipulation; do
  case "$name" in
    hexner|landing) arms="full sample"; control=(--unrestricted) ;;
    *) arms="sample"; control=(--scale 3) ;;
  esac
  if [[ ${WITH_TREE:-1} == 1 ]]; then
    if ((seed % 2)); then arms="tree $arms"; else arms="$arms tree"; fi
  fi
  for method in $arms; do
    out="$W/official/$name-$method-$seed"
    if [[ -f "$out/train.json" ]]; then continue; fi
    echo "starting $name $method $seed"
    if [[ $method == tree ]]; then
      "$PY" -m experiments.cams_tree "$W/games/$name.npz" "$out" --seed "$seed"
    else
      samples=0
      if [[ $method == sample ]]; then samples=256; fi
      "$J" -m experiments.cams_train "$W/games/$name.npz" "$out" --seed "$seed" --samples "$samples" "${control[@]}" --times .1 .5 1 2 5 10 15 20
    fi
  done
 done
done
