"""Copy the selected original files verbatim and record their SHA-256 hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

PACKAGE_FILES = '''
__init__.py
config/__init__.py config/base_config.py config/hexner_config.py
core/__init__.py core/types.py core/utils.py core/action_spaces.py core/tensor_ops.py
games/base_lq_game.py games/hexner_game.py games/hexner_mod_game.py
outer_opt/__init__.py outer_opt/alpha_param.py outer_opt/checkpointing.py
outer_opt/depth_schedule.py outer_opt/optimizer_loop.py outer_opt/optimizer_loop_adjoint.py
outer_opt/objective_primal.py outer_opt/objective_primal_adjoint.py
outer_opt/amortized_alpha.py outer_opt/amortized_alpha_adjoint.py
tree/indexing.py tree/belief_tree.py tree/averaged_costs.py
tree/riccati_tree.py tree/riccati_tree_adjoint.py tree/rollout.py
viz/make_report_hexner.py viz/plot_training_curves.py viz/plot_trajectories.py
viz/plot_beliefs.py viz/visualization_mod.py
tests/utils_small_hexner.py tests/test_primal_objective_and_grad.py tests/test_rollout_and_viz.py
runs/hexner_primal_test/checkpoint_step_001999.pt
runs/hexner_primal_adjoint_test/checkpoint_step_001999.pt
runs/hexner_mod_amortized_long/latest.pt
'''.split()
TOP_FILES = '''
LICENSE
scripts/train_hexner_primal.py scripts/train_hexner_primal_adjoint.py
scripts/train_hexner_mod_amortized.py scripts/train_hexner_mod_amortized_adjoint.py
notebooks/hexner_2d_demo-discrete.ipynb
notebooks/hexner_2d_demo-discrete-adjoint.ipynb
notebooks/rollout_cases_hexner_mod_amortized.ipynb
notebooks/noisy_obs_hexner_mod_amortized-backup_trace_term.ipynb
'''.split()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    entries = []
    for name in PACKAGE_FILES + TOP_FILES:
        source = args.original / name
        dest = root / ('MPC_2p0s1/' + name if name in PACKAGE_FILES else name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest
        entries.append({'source': name, 'destination': str(dest.relative_to(root)),
                        'sha256': digest, 'bytes': dest.stat().st_size})
    (root / 'source_manifest.json').write_text(json.dumps({
        'source_project': 'MPC_2p0s1', 'files': entries,
        'packaging_only': ['MPC_2p0s1/games/__init__.py', 'MPC_2p0s1/tree/__init__.py',
                           'MPC_2p0s1/viz/__init__.py', 'MPC_2p0s1/tests/__init__.py'],
        'note': 'All listed source files and checkpoints are byte-for-byte copies. '
                'Package initializers omit excluded games; reproduction tools are new wrappers.'
    }, indent=2) + '\n')
    print(f'Copied and verified {len(entries)} original files.')

if __name__ == '__main__':
    main()
