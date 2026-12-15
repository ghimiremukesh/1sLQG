"""Verify the Hexner release; optionally compare directly to the source checkout."""
import argparse
import hashlib
import json
from pathlib import Path


if __package__:
    from .restore_assets import restore
else:
    from restore_assets import restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    restore("homing")
    manifest = json.loads((root / 'docs/hexner-sources.json').read_text())
    for item in manifest['files']:
        paths = [(root / item['destination'], item['sha256'])]
        if args.original:
            paths.append((args.original / item['source'], item['original_sha256']))
        for path, expected in paths:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise SystemExit(f'Mismatch: {path}')
    print(f"Verified {len(manifest['files'])} Hexner sources and checkpoints.")

if __name__ == '__main__':
    main()
