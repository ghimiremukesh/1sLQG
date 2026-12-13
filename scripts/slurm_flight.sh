#!/bin/bash
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --job-name=icml-flight
#SBATCH --time=04:00:00
#SBATCH --array=0-33
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --output=runs/flight/logs/%A_%a.log
#SBATCH --error=runs/flight/logs/%A_%a.err
# Submit from the checkout in scratch. Each array task runs on one assigned CPU.
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
base="$(cd "${SCRATCH_BASE:-/scratch/$(id -un)}" && pwd -P)"
[[ "$(pwd -P)" == "$base/"* && -f experiments/run.py ]] || exit 1
work="$PWD/runs/flight"
py="$work/env/bin/python"
[[ -x "$py" ]] || { echo 'Create runs/flight/env first.' >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export MPLCONFIGDIR="$work/cache/mpl-${SLURM_ARRAY_TASK_ID:-check}"
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR"
tasks=(flight-bullet flight-landing)
case "${1:-train}" in
    train|smoke)
        i="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
        [[ "$i" =~ ^[0-9]+$ ]] && (( i < 34 )) || exit 1
        task="${tasks[i%2]}"
        rank=$((i/2))
        profile=paper
        if [[ "${1:-train}" == smoke ]]; then
            (( i < 2 )) || exit 1
            profile=smoke
        fi
        echo "host=$(hostname) job=$SLURM_JOB_ID task=$task rank=$rank profile=$profile"
        exec "$py" experiments/run.py --task "$task" --root "$work" --profile "$profile" \
            --phase train-shard --workers 17 --rank "$rank"
        ;;
    verify)
        for task in "${tasks[@]}"; do
            (
                cd "$work/paper/$task"
                files=(pool-1729/{ppo,recurrent}.pt seed-{0..4}/policies/{ppo,recurrent,riccati,immediate,nonrevealing,cams,extragradient}.pt)
                "$py" - "${files[@]}" <<'PY'
import sys
from pathlib import Path
import torch
for filename in sys.argv[1:]:
    p = Path(filename)
    d = torch.load(p, map_location="cpu", weights_only=True)
    c = d["config"]
    method = "riccati" if p.stem in ("immediate", "nonrevealing") else p.stem
    signal = p.stem if method != p.stem else "learned"
    count = 1500 if method in ("ppo", "recurrent") else 300
    if (c["task"] != Path.cwd().name or c["method"] != method or c["signal"] != signal
            or c["seed"] != int(p.parts[0].split("-")[1]) or len(d["updates"]) != count
            or d["updates"][-1]["update"] != count or c["depth"] != 4 or c["steps"] != 30):
        raise SystemExit(f"Unexpected or incomplete checkpoint: {p}")
PY
                sha256sum "${files[@]}" > SHA256SUMS.tmp
                mv SHA256SUMS.tmp SHA256SUMS
            )
        done
        ;;
    *) exit 1 ;;
esac
