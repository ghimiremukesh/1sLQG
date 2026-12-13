#!/usr/bin/env bash
# Reproduce the learned navigation experiment using the original frozen pool.
set -euo pipefail
original=${1:?supply the original navigation directory}
out=${2:?supply a new output directory}
mkdir "$out"
mkdir "$out/900000" "$out/1200000"
for seed in 0 1 2 3 4; do
    train=(python -m oslqg_bench train --task navigation --method riccati --depth 4 --seed "$seed" --updates 300)
    "${train[@]}" --align-horizon --backward-stage-updates 60 --output "$out/both-$seed.pt"
    "${train[@]}" --align-horizon --output "$out/aligned-$seed.pt"
    "${train[@]}" --backward-stage-updates 60 --output "$out/backwards-$seed.pt"
    for start in 900000 1200000; do
        count=100
        if [[ "$start" == 900000 ]]; then count=30; fi
        for tag in orig both; do
            ck="$out/both-$seed.pt"
            if [[ "$tag" == orig ]]; then ck="$original/seed-$seed/policies/riccati.pt"; fi
            python -m oslqg_bench evaluate --mode learned --checkpoint "$ck" --trace \
                --start "$start" --scenarios "$count" \
                --opponent-checkpoint "$original/pool-1729/ppo.pt" \
                --opponent-checkpoint "$original/pool-1729/recurrent.pt" \
                --output "$out/$start/$tag-$seed.json"
        done
    done
    python -m experiments.navigation_training "$original" "$out" --replay-seed "$seed"
done
python -m experiments.navigation_training "$original" "$out"
