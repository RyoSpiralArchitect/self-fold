"""Describe opposed-donor distances and clause-order alignment at the two relay cuts."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.relay_distillation.role_stage_contrasts import DISPLAYS, EDITS, OPERATIONS

LAYERS = (10, 20, 31, 41)


def file_hash(path):
    with path.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summary(values):
    included = [x for x in values if x is not None]
    return dict(total=len(values), defined=len(included), zero=included.count(0.0),
                median=median(included) if included else None)


def reduce_cases(records):
    def panel(stats, display, ops):
        return {
            name: summary([v for (d, op, *_), v in cases.items() if d == display and op in ops])
            for name, cases in stats.items()
        }

    combined = defaultdict(lambda: defaultdict(list))
    for block in records.values():
        for name, cases in block.items():
            if name in ("ratio_to_capture", "clause_cosine"):
                for key, value in cases.items():
                    combined[name][key].append(value)
    collapsed = {
        name: {key: summary(vals)["median"] for key, vals in items.items()}
        for name, items in combined.items()
    }
    return {
        d: {
            group: {
                "across_blocks": panel(collapsed, d, ops),
                "by_block": {name: panel(block, d, ops) for name, block in records.items()},
            }
            for group, ops in {**{op: [op] for op in OPERATIONS}, "set": EDITS}.items()
        }
        for d in DISPLAYS
    }


def analyze(directory):
    closed = json.loads((directory / "closed.json").read_text())
    metadata = directory / "states.json"
    if closed["states"] != 1536 or file_hash(metadata) != closed["states_sha256"]:
        raise ValueError("Expected verified state identities for all development assignments")
    entries = json.loads(metadata.read_text())
    index = {
        tuple(r[k] for k in ("display", "op", "table", "form", "clause", "donor")): r["index"]
        for r in entries
    }
    if len(index) != 1536 or set(index.values()) != set(range(1536)):
        raise ValueError("Duplicate or missing state coordinates")
    groups = sorted({key[:4] for key in index})
    all_blocks = {}
    for layer in LAYERS:
        path = directory / f"layer-{layer}.npz"
        if file_hash(path) != closed["files"][path.name]["sha256"]:
            raise ValueError(f"State features changed at layer {layer}")
        with np.load(path, allow_pickle=False) as archive:
            features = archive["features"]
        if features.shape != (1536, 2, 2, 8, 256) or features.dtype != np.float32:
            raise ValueError("Unexpected layer feature axes or dtype")
        for channel, channel_name in enumerate(("key", "value")):
            norms, cosines = {}, {}
            for key in groups:
                differences = []
                for clause in (0, 1):
                    d0, d1 = [features[index[*key, clause, donor], channel].ravel() for donor in (0, 1)]
                    diff = np.subtract(d1, d0, dtype=np.float64)
                    norm = float(np.linalg.norm(diff))
                    norms[*key, clause] = norm
                    differences.append(diff)
                divisor = norms[*key, 0] * norms[*key, 1]
                cosines[key] = float(np.dot(*differences) / divisor) if divisor else None
            ratios = {}
            for (display, op, table, form, clause), norm in norms.items():
                initial = norms[display, "pre", table, form, clause]
                ratios[display, op, table, form, clause] = norm / initial if initial else None
            all_blocks[f"layer{layer}_{channel_name}"] = dict(
                raw_distance=norms, ratio_to_capture=ratios, clause_cosine=cosines
            )
    return dict(capture_sha256=file_hash(directory / "closed.json"), displays=reduce_cases(all_blocks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(analyze(args.features), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out.exists() and args.out.read_text() != payload:
        raise ValueError("Existing analysis differs")
    if not args.out.exists():
        args.out.write_text(payload)
