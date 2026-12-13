#!/usr/bin/env bash
# One evaluator per learned policy, plus the single immediate baseline.
set -euo pipefail
root=${1:?Supply a directory containing policies and pool-1729}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m experiments.full_duration_check flight-bullet "$root" "$root/model.json"
pids=()
for run in immediate-0 learned-{0..4}; do
    (
        python -m oslqg_bench evaluate --checkpoint "$root/${run#*-}.pt" \
            --mode "${run%-*}" --trace --start 1200000 --scenarios 100 \
            --opponent-checkpoint "$root/pool-1729/ppo.pt" \
            --opponent-checkpoint "$root/pool-1729/recurrent.pt" --output "$root/$run.json"
        python -m experiments.flight_altitudes "$root" "$run"
    ) >"$root/$run.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -m experiments.full_duration_scores "$root"
