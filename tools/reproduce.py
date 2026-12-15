"""Reproduce the homing experiments from the released Python scripts and checkpoints."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    'hexner': ('hexner_2d_demo-discrete.ipynb', list(range(1, 31))),
    'nominal': ('rollout_cases_hexner_mod_amortized.ipynb', list(range(1, 10))),
    'noise': ('noisy_obs_hexner_mod_amortized-backup_trace_term.ipynb', list(range(1, 12)) + [15, 16, 18]),
}


if __package__:
    from .restore_assets import restore
else:
    from restore_assets import restore


def verify_sources():
    restore("homing")
    manifest = json.loads((ROOT / 'docs/hexner-sources.json').read_text())
    for entry in manifest['files']:
        path = ROOT / entry['destination']
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError(f'Reproduction source changed: {path}')
    return manifest


def plain(value):
    import numpy as np
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def save_evidence(ns, case, out, timing):
    import numpy as np
    import pandas as pd
    summary = {'case': case, 'timing': timing, 'evidence': 'fresh_notebook_execution' if timing == 'original_checkout' else 'fresh_python_execution'}
    for key, val in ns.items():
        if isinstance(val, pd.DataFrame):
            val.to_csv(out / (key + '.csv'), index=False)
    arrays = {}
    if case == 'noise' and 'scenario_results' in ns:
        deltas = []
        for s_idx, (name, result) in enumerate(ns['scenario_results'].items()):
            for typ in range(ns['game'].I):
                if typ not in result['resolve_trials']:
                    continue
                costs = {}
                for mode in ('no_resolve', 'resolve'):
                    trials = result[mode + '_trials'][typ]
                    costs[mode] = np.array([t['cost'] for t in trials])
                    prefix = f's{s_idx}_type{typ}_{mode}'
                    arrays[prefix + '_cost'] = costs[mode]
                    for field in ('x_traj', 'u_traj', 'v_traj', 'belief_traj', 'w_traj', 'solve_times_ms'):
                        if trials and field in trials[0]['rollout']:
                            arrays[prefix + '_' + field] = np.asarray([plain(t['rollout'][field]) for t in trials])
                deltas.extend((costs['resolve'] - costs['no_resolve']).tolist())
        d = np.asarray(deltas)
        if len(d):
            summary.update(n=len(d), mean_delta=float(d.mean()), std_delta=float(d.std(ddof=1)))
        if 'overall_ci_lo' in ns:
            summary['bootstrap_95_ci'] = [ns['overall_ci_lo'], ns['overall_ci_hi']]
        if 'solve_time_long_df' in ns:
            times = ns['solve_time_long_df']['solve_ms'].to_numpy()
            summary['mean_solve_ms'] = float(times.mean())
            summary['std_solve_ms'] = float(times.std(ddof=1))
        summary['settings'] = {k: plain(ns[k]) for k in (
            'DYN_NOISE_STD', 'NUM_DYN_TRIALS', 'SAMPLE_ACTIONS', 'USE_BROWNIAN_SCALING',
            'ONLINE_ALPHA_ITERS', 'ONLINE_ALPHA_LR', 'ONLINE_INCLUDE_PROCESS_TRACE',
            'ONLINE_PROCESS_TRACE_FACTOR') if k in ns}
    elif case == 'nominal' and 'scenario_results' in ns:
        for s_idx, (name, result) in enumerate(ns['scenario_results'].items()):
            for typ, entry in result.get('rollouts', {}).items():
                ro = entry['rollout']
                for field in ('x_traj', 'u_traj', 'v_traj', 'belief_traj'):
                    arrays[f's{s_idx}_type{typ}_{field}'] = np.asarray(plain(getattr(ro, field)))
    elif case == 'hexner' and 'learned_rollouts' in ns:
        summary['root_value'] = float(ns['loss'].detach())
        summary['continuous_reveal_time'] = float(ns['gt_hexner'].tr)
        errors = {}
        realized_costs = {}
        for index, (typ, ro) in enumerate(ns['learned_rollouts'].items()):
            for field in ('x_traj', 'u_traj', 'v_traj', 'belief_traj'):
                arrays[f'type{typ}_{field}'] = np.asarray(plain(getattr(ro, field)))
            analytical = ns['gt_hexner']
            arrays[f'type{typ}_analytic_x1'] = np.asarray(plain(analytical.x1_paths[typ]))
            arrays[f'type{typ}_analytic_x2'] = np.asarray(plain(analytical.x2_paths[typ]))
            game = ns['game']
            running = ((ro.u_traj @ game.R[index]) * ro.u_traj).sum()
            running -= ((ro.v_traj @ game.S[index]) * ro.v_traj).sum()
            realized_costs[str(typ)] = float(game.terminal_cost_type(index, ro.x_traj[-1])
                                            + 0.5 * game.cfg.tau * running)
            gt = ns['gt_discrete']
            x = ro.x_traj.detach().cpu().numpy()
            truth = np.concatenate([plain(gt.x1_paths[typ]), plain(gt.x2_paths[typ])], axis=-1)
            errors[str(typ)] = float(np.max(np.abs(x - truth)))
        summary['max_state_error_vs_notebook_discrete_reference'] = errors
        summary['representative_path_cost'] = realized_costs
    if arrays:
        np.savez_compressed(out / 'raw_arrays.npz', **arrays)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original', type=Path)
    parser.add_argument('--trials', type=int, help='Smoke test override only; omit for the original 200/type/scenario')
    parser.add_argument('--threads', type=int, help='Explicit CPU thread count; default preserves torch default')
    args = parser.parse_args()
    verify_sources()
    source = args.original.resolve() if args.original else ROOT
    sys.path.insert(0, str(source.parent if args.original else ROOT))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists():
        raise FileExistsError('Use a fresh output directory to preserve earlier evidence')
    os.chdir(out)  # Figure files write here, not into the original checkout.
    if args.case == 'hexner' and args.original is None:
        from hexner_accuracy import run
        from plot_hexner import plot
        summary = run(ROOT, out, args.threads)
        plot(out / 'raw_arrays.npz', out / 'hexner_discrete.pdf')
        print(json.dumps(summary, indent=2))
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    package = importlib.import_module("MPC_2p0s1" if args.original else "oslqg_bench.lq")
    if args.original and Path(package.__file__).resolve().parent != source:
        raise RuntimeError("Imported MPC_2p0s1 does not match the supplied checkout.")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    torch.manual_seed(123)
    np.random.seed(123)
    if args.original is None:
        if args.trials is not None and args.trials < 1:
            parser.error('--trials must be positive')
        script = 'disturbed.py' if args.case == 'noise' else 'nominal.py'
        path = ROOT / 'scripts/homing' / script
        run = dict(case=args.case, timing='simultaneous', source=str(path.relative_to(ROOT)),
                   source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   trials_override=args.trials, threads=torch.get_num_threads(),
                   python=sys.version, platform=platform.platform(),
                   versions={x: importlib.metadata.version(x) for x in
                             ('torch', 'numpy', 'pandas', 'scipy', 'matplotlib')})
        (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
        start = time.perf_counter()
        ns = runpy.run_path(str(path), run_name='__main__',
                            init_globals={'trial_count': args.trials or 200})
        summary = save_evidence(ns, args.case, out, run['timing'])
        run.update(finished=True, elapsed_seconds=time.perf_counter() - start)
        (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
        print(json.dumps(summary, indent=2))
        return

    # Optional comparison with a separately supplied original checkout.
    notebook, selected = CASES[args.case]
    if args.case == 'noise' and args.trials is not None:
        # Later presentation cells select specific trial indices unavailable in smoke runs.
        selected = list(range(1, 12))
    path = source / 'notebooks' / notebook
    data = json.loads(path.read_text())
    timing = 'original_checkout' if args.original else 'simultaneous'
    run = {'case': args.case, 'timing': timing, 'notebook': notebook, 'cells': selected,
           'notebook_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
           'package_path': str(Path(package.__name__) / Path(package.__file__).name), 'original_checkout': bool(args.original),
           'python': sys.version, 'platform': platform.platform(), 'threads': torch.get_num_threads(),
           'versions': {x: importlib.metadata.version(x) for x in ('torch','numpy','pandas','scipy','matplotlib')},
           'trials_override': args.trials, 'completed_cells': []}
    (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    ns = {'__name__': '__notebook__', 'display': print}
    start = time.perf_counter()
    for index in selected:
        cell = data['cells'][index]
        if cell['cell_type'] != 'code':
            continue
        code = ''.join(cell['source'])
        print(f'Executing {notebook} cell {index}', flush=True)
        exec(compile(code, f'{notebook}:cell{index}', 'exec'), ns)
        if args.case == 'noise' and index == 5 and args.trials is not None:
            if args.trials < 1:
                raise ValueError('trials must be positive')
            ns['NUM_DYN_TRIALS'] = args.trials
        run['completed_cells'].append(index)
        run['elapsed_seconds'] = time.perf_counter() - start
        (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
        if (args.case == 'noise' and index in (7, 10)) or (args.case == 'nominal' and index == 7):
            save_evidence(ns, args.case, out, timing)
        for j, number in enumerate(plt.get_fignums()):
            plt.figure(number).savefig(out / f'cell_{index:02d}_figure_{j}.png', dpi=140, bbox_inches='tight')
        plt.close('all')
    summary = save_evidence(ns, args.case, out, timing)
    run['finished'] = True
    run['elapsed_seconds'] = time.perf_counter() - start
    (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__':
    main()
