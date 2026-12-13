#!/usr/bin/env bash
# Reproduce the navigation study and the separate flight validation check.
set -euo pipefail
pool=${1:?supply the original navigation pool-1729 directory}
root=${2:?supply a fresh output directory}
mkdir "$root"
for task in navigation flight-bullet manipulation; do
    out="$root/$task"
    mkdir "$out"
    options=(--start 900000 --scenarios 30)
    if [[ $task == navigation ]]; then
        options=(--start 1200000 --scenarios 100 --opponent-checkpoint "$pool/ppo.pt"
                 --opponent-checkpoint "$pool/recurrent.pt")
    fi
    for i in 0 1 2 3 4; do
        python -m oslqg_bench train --task "$task" --method riccati --seed "$i" \
            --updates 300 --output "$out/$i.pt" > "$out/$i.log"
        if [[ $task == manipulation ]]; then continue; fi
        # Immediate disclosure collapses the posterior, making all later
        # on-path commands independent of the learned strength. Replay once.
        for mode in learned immediate; do
            if [[ $mode == immediate && $i != 0 ]]; then continue; fi
            python -m oslqg_bench evaluate --checkpoint "$out/$i.pt" --mode "$mode" \
                --trace "${options[@]}" --output "$out/$mode-$i.json"
        done
    done
done
python -m experiments.full_horizon_audit "$root"
