"""Summarize paired homing costs from tools/reproduce.py noise, with shared-seed uncertainty."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(arrays, base_seed=123):
    costs = {}
    solve_times = []
    seed_records = defaultdict(dict)
    for key in arrays:
        group = re.fullmatch(r's(\d+)_type(\d+)_resolve_cost', key)
        if group is None:
            continue
        scenario, goal = map(int, group.groups())
        prefix = f's{scenario}_type{goal}'
        delta = arrays[key] - arrays[f'{prefix}_no_resolve_cost']
        costs[scenario, goal] = delta
        solve_times.extend(arrays[f'{prefix}_resolve_solve_times_ms'].ravel())
        for trial, value in enumerate(delta):
            seed = base_seed + 10000 * scenario + 100 * goal + trial
            seed_records[seed][scenario, goal] = value
    if not costs:
        raise ValueError('The archive has no paired homing costs')
    # The original seed schedule reuses 100 random streams across the two goals
    # in each 200-trial scenario. Resample shared draws together, conditional on
    # which scenario/goal groups they contribute to, to preserve the study design.
    strata = defaultdict(list)
    for records in seed_records.values():
        strata[tuple(sorted(records))].append(sum(records.values()))
    rng = np.random.default_rng(999)
    boot = np.zeros(8000)
    for values in strata.values():
        boot += rng.choice(values, (len(boot), len(values)), replace=True).sum(axis=1)
    all_deltas = np.concatenate(list(costs.values()))
    return {'n': len(all_deltas), 'distinct_seeds': len(seed_records),
            'mean_delta': float(all_deltas.mean()), 'sd_delta': float(all_deltas.std(ddof=1)),
            'ci95': np.quantile(boot / len(all_deltas), [0.025, 0.975]).tolist(),
            'interval': '8,000 paired bootstrap replicates grouped by shared RNG seed and stratified by scenario/goal membership',
            'mean_solve_ms': float(np.mean(solve_times)), 'solve_count': len(solve_times),
            'cases': [{'scenario': s, 'type_index': g, 'n': len(d), 'mean_delta': float(d.mean()),
                       'fraction_lower': float((d < 0).mean())} for (s,g), d in sorted(costs.items())]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arrays', type=Path, help='raw_arrays.npz from the noisy homing experiment')
    args = parser.parse_args()
    with np.load(args.arrays) as arrays:
        print(json.dumps(summarize(arrays), indent=2))
