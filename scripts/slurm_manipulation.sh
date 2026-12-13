#!/usr/bin/env bash
# From the experiment checkout in scratch, use an existing single-node Slurm allocation.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="${SCRATCH_BASE:-/scratch/$USER}"
[[ -d "$base" && -w "$base" ]] || { echo "Scratch unavailable: $base" >&2; exit 1; }
base="$(cd "$base" && pwd -P)"
[[ "$PWD" == "$base/"* ]] || { echo "Clone this checkout under $base first." >&2; exit 1; }
work="$PWD/runs/slurm"
mkdir -p "$work"/{cache,tmp,logs,home,bin}
export HOME="$work/home" XDG_CACHE_HOME="$work/cache" TMPDIR="$work/tmp"
export UV_CACHE_DIR="$work/cache/uv" UV_PYTHON_INSTALL_DIR="$work/python"
export PIP_CACHE_DIR="$work/cache/pip" TORCH_HOME="$work/cache/torch"
export MPLCONFIGDIR="$work/cache/mpl" PYTHONNOUSERSITE=1 PYTHONPATH="$PWD"
export PATH="$work/bin:$PATH" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
case "${1:-}" in
  setup)
    if ! command -v uv >/dev/null; then
        python3 -m pip install --disable-pip-version-check --no-cache-dir --target "$work/bootstrap" 'uv>=0.8,<1'
        ln -sf "$work/bootstrap/bin/uv" "$work/bin/uv"
    fi
    uv venv --allow-existing --python 3.12 "$work/env"
    uv pip install --python "$work/env/bin/python" --torch-backend cpu \
        torch==2.9.1 scipy==1.14.1 numpy==1.26.4 matplotlib==3.8.4 tqdm 'pandas<3' \
        robosuite==1.5.2 mujoco==3.3.7 opencv-python==4.11.0.86 numba==0.68.1
    uv pip freeze --python "$work/env/bin/python" > "$work/versions.txt"
    ;;
  smoke|train)
    job="${2:-${SLURM_JOB_ID:-}}"
    [[ "$job" =~ ^[0-9]+$ ]] || { echo 'Supply a running Slurm job ID.' >&2; exit 1; }
    export PYNPUT_BACKEND=dummy
    py="$work/env/bin/python"
    [[ -x "$py" ]] || { echo 'Run setup first.' >&2; exit 1; }
    workers="${WORKERS:-16}"
    [[ "$workers" =~ ^[1-9][0-9]*$ ]] || exit 1
    opts=(--jobid="$job" --nodes=1 --cpus-per-task=1 --cpu-bind=cores --exact)
    if [[ "$1" == smoke ]]; then
        srun "${opts[@]}" --ntasks=1 "$py" experiments/run.py --task manipulation \
          --root "$work/checks/$job" --profile smoke --phase train-shard --rank 0 --workers 16
    else
        export WORKERS="$workers"
        git rev-parse HEAD > "$work/logs/$job-revision.txt"
        srun "${opts[@]}" --ntasks="$workers" --kill-on-bad-exit=0 \
          --output="$work/logs/%J-%t.log" --error="$work/logs/%J-%t.err" \
          bash -c 'export NUMBA_CACHE_DIR="$1/cache/numba-$SLURM_PROCID"
            exec "$1/env/bin/python" experiments/run.py --task manipulation --root "$1" \
              --profile paper --phase train-shard --rank "$SLURM_PROCID" --workers "$WORKERS"' _ "$work"
        (cd "$work/paper/manipulation" && sha256sum pool-*/{ppo,recurrent}.pt seed-*/policies/*.pt > SHA256SUMS)
    fi
    ;;
  *) echo 'Usage: bash scripts/slurm_manipulation.sh setup | smoke [JOBID] | train [JOBID]' >&2; exit 1 ;;
esac
