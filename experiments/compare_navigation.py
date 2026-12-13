"""Compare a frozen-policy replay with the archived navigation test episodes."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def compare(archive, replay, scenarios):
    count = 0
    errors = {"cost": 0.0, "first_posterior": 0.0}
    with ZipFile(archive) as source:
        for seed in range(5):
            for method in ("riccati", "cams", "extragradient", "ppo", "recurrent",
                           "immediate", "nonrevealing"):
                name = f"seed-{seed}/test/{method}.json"
                reference = json.loads(source.read(name))
                run = json.loads((replay / name).read_text())
                for key in ("config", "timing", "checkpoint", "opponents", "mode",
                            "online", "steps", "start", "actuator_noise", "updates"):
                    if run[key] != reference[key]:
                        raise ValueError(f"{name}: mismatched {key}")
                if run["scenarios"] != scenarios or not 1 <= scenarios <= reference["scenarios"]:
                    raise ValueError(f"{name}: unexpected scenario count")
                expected = {(o, i) for o in reference["opponents"]
                            for i in range(run["start"], run["start"] + scenarios)}
                def index(doc):
                    rows = doc["episodes"]
                    result = {(r["opponent"], r["scenario"]): r for r in rows}
                    if len(rows) != len(result):
                        raise ValueError(f"{name}: duplicate episodes")
                    return result
                old, new = index(reference), index(run)
                if new.keys() != expected or not expected <= old.keys():
                    raise ValueError(f"{name}: unpaired scenarios")
                for key in expected:
                    for field in ("reset_seed", "type", "prior", "native_terminated"):
                        if new[key][field] != old[key][field]:
                            raise ValueError(f"{name} {key}: mismatched {field}")
                    for field in errors:
                        delta = np.abs(np.asarray(new[key][field]) - old[key][field])
                        if not np.isfinite(delta).all():
                            raise ValueError(f"{name} {key}: nonfinite {field}")
                        errors[field] = max(errors[field], float(np.max(delta)))
                    count += 1
    return {"episodes": count, "max_absolute_difference": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--scenarios", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(compare(args.archive, args.replay, args.scenarios), indent=2))
