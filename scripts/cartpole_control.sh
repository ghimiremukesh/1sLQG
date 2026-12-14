#!/usr/bin/env bash
# Run in the repository root with the control and simulator packages installed.
set -euo pipefail
root=${1:?Supply a fresh output directory}
workers=${2:-6}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$(dirname "$root")"
mkdir "$root" "$root/net" "$root/summary"
python - "$root/net" "$workers" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from pathlib import Path

directory=Path(sys.argv[1])
def fit(pair):
    arm,seed=pair
    with (directory/f"{arm}-{seed}.log").open("w") as log:
        subprocess.run([sys.executable,"-m","experiments.cartpole_amortized",
                        str(directory),arm,str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
    print(arm,seed,flush=True)
with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
    list(pool.map(fit,[(arm,seed) for arm in ("native","tangent","lq","original") for seed in range(5)]))
PY
for variant in test triple separation; do
    opts=()
    case "$variant" in
        test) opts=(--scale 1) ;;
        triple) opts=(--scale 3) ;;
        separation) opts=(--delta 1e-5) ;;
    esac
    python -m experiments.cartpole_transfer "$root/net" "$root/$variant" --workers "$workers" "${opts[@]}"
    python -m experiments.cartpole_verify "$root/net" "$root/$variant" "$root/$variant-bullet.json" --workers "$workers"
    python -m experiments.cartpole_summary "$root/$variant" --replay "$root/$variant-bullet.json" >"$root/summary/$variant.json"
done
python -m experiments.cartpole_records "$root" "$root/summary"
