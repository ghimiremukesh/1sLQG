"""Reassemble large binary assets offline and verify their original SHA-256 digests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def restore(group="all", root=ROOT):
    assets = json.loads((root / "docs/assets-parts.json").read_text())
    for item in assets:
        if group not in ("all", item["group"]):
            continue
        target = root / item["path"]
        if target.exists():
            if sha256(target.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Existing file has the wrong digest: {target}")
            continue
        parts = root / "docs/parts" / target.name
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            digest = sha256()
            with tmp.open("wb") as out:
                for i in range(item["count"]):
                    block = (parts / f"{i:02}.bin").read_bytes()
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Corrupt or incomplete parts for {target}")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=["homing", "navigation", "all"], default="all", nargs="?"
    )
    restore(parser.parse_args().group)
