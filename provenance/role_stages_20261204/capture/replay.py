"""Verify the local feature files and link each state to the earlier native judgment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(directory, prior):
    root = read(directory / "closed.json")
    protocol = read(directory / "protocol.json")
    states = read(directory / "states.json")
    if (root["protocol_sha256"] != digest(directory / "protocol.json")
            or root["states_sha256"] != digest(directory / "states.json")
            or digest(prior / "closed.json") != protocol["source_evaluation"]
            or protocol["source_evaluation"] != "54f5c8071e6db822d9434c285b3a3b7bfa05824d50935f92b11f9b53a5661b85"
            or protocol["offset_tensor_sha256"] != "a3211c1c30cb352137516fd0d9302baf9e57224043ca3fceffbb3d756867d0b6"
            or protocol["transformers"] != "4.57.1"
            or root["final_opened"] is not False or protocol["final_opened"] is not False):
        raise ValueError("Capture or software identity mismatch")
    route = prior / "paired"
    if digest(route / "closed.json") != read(prior / "closed.json")["routes"]["paired"]:
        raise ValueError("Prior paired evaluation changed")
    expected = {}
    common = ("table", "display", "form", "donor", "clause", "op")
    fields = ("state_sha256", "physical", "next_position", "text_sha256", "initial_sha256")
    for relative, h in read(route / "closed.json")["files"].items():
        path = route / relative
        if digest(path) != h:
            raise ValueError("Changed paired evaluation log")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            k = tuple(r[f] for f in common)
            v = tuple(r[f] for f in fields)
            if expected.setdefault(k, v) != v:
                raise ValueError("Row queries point to conflicting states")
    seen = set()
    for i, r in enumerate(states):
        k = tuple(r[f] for f in common)
        if (i != r["index"] or k in seen or tuple(r[f] for f in fields) != expected[k]
                or r["menu"] != int(r["table"].split("-")[1]) or r["physical"] != 8):
            raise ValueError("Nonunique, reordered or unlinked feature record")
        seen.add(k)
    if set(expected) != seen or len(states) != root["states"] or len(states) != 1536:
        raise ValueError("Incomplete state panel")
    files = {f"layer-{i}.npz" for i in (10, 20, 31, 41)}
    if files != set(root["files"]) or protocol["feature_shape"] != [1536, 2, 2, 8, 256]:
        raise ValueError("Incomplete projection coverage")
    for name, receipt in root["files"].items():
        path = directory / name
        if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
            raise ValueError(f"Changed feature matrix in {name}")
        with np.load(path, allow_pickle=False) as npz:
            a = npz["features"]
            if (npz.files != ["features"] or a.shape != (1536, 2, 2, 8, 256)
                    or a.dtype != np.float32 or not np.isfinite(a).all()):
                raise ValueError(f"Invalid feature matrix in {name}")
    return dict(states=len(seen), forks=root["forks"], matrix_files=len(files),
                linked_native_readouts=len(states)*8, capture_sha256=digest(directory / "closed.json"),
                final_opened=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--evaluation", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.features, a.evaluation), indent=2, sort_keys=True))
