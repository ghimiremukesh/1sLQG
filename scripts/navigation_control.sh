#!/usr/bin/env bash
# Run from the repository root in the simulator environment.
set -euo pipefail
root=${1:?Supply a fresh output directory}
workers=${2:-6}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$(dirname "$root")"
mkdir "$root" "$root/net" "$root/refined"
python - "$root" "$workers" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys

base=Path(sys.argv[1])
def fit(pair):
    arm,seed=pair
    for name,args in [('net',[]),('refined',['--refine',str(base/'net'),'--size','8','--updates','1000'])]:
        out=base/name
        with (out/f'{arm}-{seed}.log').open('w') as log:
            subprocess.run([sys.executable,'-m','experiments.navigation_box',str(out),arm,str(seed),*args],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        print(name,arm,seed,flush=True)
with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
    list(pool.map(fit,[(arm,seed) for seed in range(5) for arm in ('box','lq')]))
PY
python -m experiments.navigation_curves "$root/net" "$root/curves" --workers "$workers"
python -m experiments.navigation_curves "$root/net" "$root/swap" --workers "$workers" --steps 5000 --swap
python -m experiments.navigation_curves "$root/refined" "$root/extra" --workers "$workers" --steps 6000
mv "$root/extra/6000" "$root/repeat"
for arm in immediate pool; do
    python -m experiments.navigation_box_score "$root/net" "$root/eval" "$arm" -1
done
python -m experiments.navigation_box_score "$root/refined" "$root/repeat" analytical -1 --iteration 6000
python -m experiments.navigation_box_report "$root" "$root/summary"
python -m experiments.navigation_box_figure "$root/summary/summary.json" "$root/summary/navigation_control.pdf"
