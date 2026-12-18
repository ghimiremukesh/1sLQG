#!/usr/bin/env bash
# Five independent single-threaded seed processes, one arm at a time per seed.
set -euo pipefail
out=${1:?Supply a fresh output directory}
mkdir -p "$(dirname "$out")"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
jobs=()
for seed in 0 1 2 3 4; do
    (
        if (( seed % 2 )); then arms=(joint riccati); else arms=(riccati joint); fi
        for arm in "${arms[@]}"; do
            python -m experiments.landing_match "$arm" "$seed" "$out/full"
        done
        for lr in 0.01 0.003 0.1 0.3 0.5 1 3; do
            python -m experiments.landing_match joint "$seed" "$out/rate-$lr" --lr "$lr"
        done
    ) >"$out/seed-$seed.log" 2>&1 &
    jobs+=("$!")
done
for job in "${jobs[@]}"; do wait "$job"; done
python -m experiments.landing_report "$out" "$out/comparison.pdf" --replay
