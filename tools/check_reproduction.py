"""Check the archived unsampled runs in results/reproduction."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    result_dir = ROOT / 'results/reproduction'
    for case in ('hexner', 'nominal', 'noise'):
        run = json.loads((result_dir / case / 'run.json').read_text())
        if not run.get('finished') or run.get('trials_override') is not None:
            raise SystemExit(f'{case}: full reproduction is not complete')
    # Archived reference with SAMPLE_ACTIONS=False. The simultaneous runs use sampled actions.
    reference = dict(n=1600, mean_delta=-0.105058, std_delta=0.365639,
                     bootstrap_95_ci=[-0.123236, -0.087780])
    fresh = json.loads((result_dir / 'noise/summary.json').read_text())
    assert fresh['n'] == reference['n'] == 1600
    # The paper reports four decimal places. Allow less than half a printed unit.
    for key in ('mean_delta', 'std_delta', 'bootstrap_95_ci'):
        np.testing.assert_allclose(fresh[key], reference[key], rtol=0, atol=4e-5, err_msg=key)
    for case in ('hexner', 'nominal', 'noise'):
        comparison = json.loads((result_dir / (case + '_comparison.json')).read_text())
        assert comparison['arrays']
        assert all(v['max_absolute_difference'] == 0 for v in comparison['arrays'].values())
    report = {'passed': True, 'archived_reference': reference, 'fresh': fresh,
              'absolute_tolerance': 4e-5,
              'timing_note': 'Wall-clock timings are measured anew and are not required to equal the archived machine.'}
    (result_dir / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
