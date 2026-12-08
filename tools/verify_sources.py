"""Verify the verbatim extraction; optionally compare directly to the source checkout."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'source_manifest.json').read_text())
    for item in manifest['files']:
        paths = [root / item['destination']]
        if args.original:
            paths.append(args.original / item['source'])
        for path in paths:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != item['sha256']:
                raise SystemExit(f'Mismatch: {path}')
    print(f"Verified {len(manifest['files'])} original files and checkpoints.")

if __name__ == '__main__':
    main()
