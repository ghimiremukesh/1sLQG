#!/usr/bin/env bash
# Reproduce the post-hoc checks in a fresh output folder. Never modify the paper fits.
set -euo pipefail
paper=${1:?supply the paper folder with cartpole and navigation}
out=${2:?supply a new output directory}
mkdir "$out"
mkdir "$out/curve" "$out/fresh"
for task in cartpole navigation; do
    python -m experiments.single_state --task "$task" --output "$out/direct-$task.json"
done
python -m experiments.single_state --task cartpole --bullet-substeps --output "$out/direct-substeps.json"
python -m experiments.revelation_audit --task navigation --original "$paper/navigation" \
    --start 1000000 --scenarios 100 --output "$out/nav.json"
for i in 0 1 2 3 4; do
    train=(python -m oslqg_bench train --task cartpole --method riccati --depth 4 --seed "$i")
    "${train[@]}" --updates 300 --unit-state --output "$out/$i.pt"
    for variant in raw unit; do
        src="$paper/cartpole/seed-$i/policies/riccati.pt"
        options=()
        if [[ "$variant" == unit ]]; then
            src="$out/$i.pt"
            options=(--unit-state)
        fi
        for n in 600 900; do
            target="$out/curve/$variant-$i-$n.pt"
            cp "$src" "$target"
            "${train[@]}" --resume --updates "$n" "${options[@]}" --output "$target"
            src="$target"
        done
    done
    for method in riccati immediate unit; do
        ck="$paper/cartpole/seed-$i/policies/$method.pt"
        if [[ "$method" == unit ]]; then ck="$out/$i.pt"; fi
        python -m oslqg_bench evaluate --checkpoint "$ck" --trace --start 1100000 --scenarios 100 \
            --opponent-checkpoint "$paper/cartpole/pool-1729/ppo.pt" \
            --opponent-checkpoint "$paper/cartpole/pool-1729/recurrent.pt" \
            --output "$out/fresh/$method-$i.json"
    done
    python -m oslqg_bench evaluate --checkpoint "$paper/navigation/seed-$i/policies/riccati.pt" \
        --trace --mode guarded --start 1000000 --scenarios 100 \
        --opponent-checkpoint "$paper/navigation/pool-1729/ppo.pt" \
        --opponent-checkpoint "$paper/navigation/pool-1729/recurrent.pt" \
        --output "$out/test-guard-navigation-$i.json"
    for variant in raw guard; do
        mode=learned
        if [[ "$variant" == guard ]]; then mode=guarded; fi
        python -m oslqg_bench evaluate --checkpoint "$paper/navigation/seed-$i/policies/riccati.pt" \
            --trace --mode "$mode" --start 1100000 --scenarios 100 \
            --opponent-checkpoint "$paper/navigation/pool-1729/ppo.pt" \
            --opponent-checkpoint "$paper/navigation/pool-1729/recurrent.pt" \
            --output "$out/fresh-$variant-navigation-$i.json"
    done
done
for start in 1000000 1100000; do
    python -m experiments.cartpole_audit --original "$paper/cartpole" --unit "$out" \
        --start "$start" --scenarios 100 --output "$out/audit-$start.json"
done
python -m experiments.cartpole_prediction "$out"/fresh/unit-*.json
python -m experiments.check_planning "$paper" "$out"
