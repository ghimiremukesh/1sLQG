"""Compare fresh original-checkout and standalone arrays, excluding wall-clock timings."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('standalone', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original = np.load(args.original / 'raw_arrays.npz')
    standalone = np.load(args.standalone / 'raw_arrays.npz')
    compared = {}
    for key in original.files:
        if key.endswith('_solve_times_ms'):
            continue
        if key not in standalone:
            # w_traj was added to the export schema after the first full run started.
            if key.endswith('_w_traj'):
                continue
            raise KeyError(key)
        a, b = original[key], standalone[key]
        if a.shape != b.shape:
            if a.shape[1:] != b.shape[1:] or a.shape[0] > b.shape[0]:
                raise ValueError(f'Incompatible shapes for {key}: {a.shape} / {b.shape}')
            b = b[:len(a)]  # Compare the same first trial seeds in a short original run.
        np.testing.assert_allclose(a, b, rtol=0, atol=0, err_msg=key)
        compared[key] = {'shape': list(a.shape), 'max_absolute_difference': float(np.max(np.abs(a-b)))}
    report = {'original_run': json.loads((args.original / 'run.json').read_text()),
              'standalone_run': json.loads((args.standalone / 'run.json').read_text()),
              'comparison': 'exact_numeric_equality_excluding_elapsed_time', 'arrays': compared}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'{len(compared)} arrays match exactly.')

if __name__ == '__main__':
    main()
