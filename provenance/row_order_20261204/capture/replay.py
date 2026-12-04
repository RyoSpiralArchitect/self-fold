"""Recheck the 24-order capture metadata and optional on-disk layer projections."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import OPERATIONS, render, tables

OLD = ROOT / "provenance/role_stages_20261204/capture"
LAYERS = (10, 20, 31, 41)
OPS = ("pre", *OPERATIONS)
KEYS = ("table", "form", "donor", "clause")
ANCHOR_KEYS = ("text_sha256", "initial_sha256", "state_sha256", "next_position", "physical")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(archive, old, features=None, old_features=None):
    require(sha((old / "closed.json").read_bytes()) == "b2dcb7e21fff4c7f2b9f5b0a033dc0f7adce67f3bff02f0041954ef6d5ba6b09",
            "Wrong historical panel")
    prior_raw = (old / "states.json").read_bytes()
    require(sha(prior_raw) == json.loads((old / "closed.json").read_text())["states_sha256"], "Old state index changed")
    bank = {t["id"]: t for t in tables("train")}
    prior = {}
    for r in json.loads(prior_raw):
        sequence = tuple(bank[r["table"]]["display"])
        if r["display"] == "reversed":
            sequence = sequence[::-1]
        prior[(*[r[k] for k in KEYS], sequence, r["op"])] = r
    if features:
        import numpy as np
        old_arrays = {}
        for layer in LAYERS:
            name = f"layer-{layer}.npz"
            file = old_features / name
            require(sha(file.read_bytes()) == json.loads((old / "closed.json").read_text())["files"][name]["sha256"],
                    "Historical pooled features changed")
            with np.load(file, allow_pickle=False) as a:
                old_arrays[layer] = a["features"]
    panels = {}
    anchor_count = cell_count = layer_elements = 0
    captured_forks = set()
    with tarfile.open(archive, "r:gz") as bundle:
        def get(name):
            return bundle.extractfile("capture/" + name).read()

        root_raw = get("closed.json")
        closure = json.loads(root_raw)
        protocol_raw = get("protocol.json")
        protocol = json.loads(protocol_raw)
        require(closure["protocol_sha256"] == sha(protocol_raw) and closure["final_opened"] is False
                and closure["states"] == 18432 and closure["forks"] == 3072 and closure["anchor_states"] == 1536
                and protocol["previous_capture"] == sha((old / "closed.json").read_bytes())
                and protocol["offset_tensor_sha256"] == "a3211c1c30cb352137516fd0d9302baf9e57224043ca3fceffbb3d756867d0b6",
                "Unexpected study or capture closure")
        seen_anchors = set()
        for menu in range(8):
            path = f"menu-{menu}"
            menu_raw = get(f"{path}/closed.json")
            meta_raw = get(f"{path}/states.json")
            closed = json.loads(menu_raw)
            require(sha(menu_raw) == closure["menus"][str(menu)] and sha(meta_raw) == closed["states_sha256"]
                    and closed["protocol_sha256"] == closure["protocol_sha256"] and closed["menu"] == menu
                    and closed["states"] == 2304 and closed["forks"] == 384 and closed["anchor_states"] == 192,
                    "Unexpected menu closure")
            states = json.loads(meta_raw)
            require(len(states) == 2304, "Wrong shard length")
            seen = set()
            parents = defaultdict(set)
            text_hashes = defaultdict(set)
            stage_groups = Counter()
            expected_old = []
            for i, r in enumerate(states):
                table, form, donor, clause = context = tuple(r[k] for k in KEYS)
                t = bank[table]
                perm = tuple(r["permutation"])
                op = r["op"]
                key = (*context, perm, op)
                require(t["menu"] == r["menu"] == menu and i == r["index"] and key not in seen and
                        r["physical"] == 8 and op in OPS and sorted(perm) == [0, 1, 2, 3] and
                        donor in (0, 1) and clause in (0, 1) and form in {f"{k}_train{1+menu%2}" for k in ("source", "faithful")},
                        "Wrong identity or repeated observation")
                seen.add(key)
                fork = (*context, perm)
                captured_forks.add(fork)
                parents[fork].add(r["initial_sha256"])
                text_hashes[fork].add(r["text_sha256"])
                if op == "pre":
                    src = render(t, form, donor, clause, perm)
                    require(sha(src.encode()) == r["text_sha256"] and r["state_sha256"] == r["initial_sha256"],
                            "Wrong captured input or root state")
                if key in prior:
                    original = prior[key]
                    require(all(r[k] == original[k] for k in ANCHOR_KEYS), "Exact historical replay differs")
                    seen_anchors.add(key)
                    expected_old.append((i, original["index"]))
                stage_groups[(*context, op)] += 1
            require(len(stage_groups) == 96 and set(stage_groups.values()) == {24}
                    and len(parents) == 384 and all(len(v) == 1 for v in parents.values())
                    and all(len(v) == 1 for v in text_hashes.values()),
                    "Expected all 24 orders and common pre-edit states")
            panels[str(menu)] = dict(states=len(seen), forks=len(parents), historical=len(expected_old))
            anchor_count += len(expected_old)
            cell_count += len(states)
            if features:
                new_idx, old_idx = zip(*expected_old, strict=True)
                for layer in LAYERS:
                    name = f"layer-{layer}.npy"
                    current = features / path / name
                    with current.open("rb") as stream:
                        require(hashlib.file_digest(stream, "sha256").hexdigest() == closed["files"][name]["sha256"],
                                "New feature shard hash changed")
                    mat = np.load(current, mmap_mode="r", allow_pickle=False)
                    require(mat.shape == (2304, 2, 2, 8, 256) and mat.dtype == np.float32
                            and np.array_equal(mat[list(new_idx)], old_arrays[layer][list(old_idx)]),
                            "Anchor layer coordinates differ")
                    layer_elements += len(new_idx) * int(np.prod(mat.shape[1:]))
    require(len(prior) == len(seen_anchors) == anchor_count == 1536 and len(captured_forks) == 3072,
            "Incomplete paired endpoint comparison")
    return dict(archive_sha256=sha(archive.read_bytes()), capture_closure_sha256=sha(root_raw),
                states=cell_count, captures=len(captured_forks), historical_states=anchor_count, new_states=cell_count-anchor_count,
                projected_coordinates_verified=layer_elements, menus=panels, final_opened=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--reference", type=Path, default=OLD)
    p.add_argument("--features", type=Path)
    p.add_argument("--old-features", type=Path)
    a = p.parse_args()
    if bool(a.features) != bool(a.old_features):
        p.error("Both matrix directories are required for full projection verification")
    print(json.dumps(run(a.archive, a.reference, a.features, a.old_features), indent=2, sort_keys=True))
