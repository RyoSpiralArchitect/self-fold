"""Freeze the exact previous menu/stage reader, and replay its archived decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

# Prior study code is adjacent in the research checkout or in the local evidence copy.
base = Path(__file__).resolve().parent.parent
for location in (base / "kv_midpoint_20261202", base / "raw-fork-20261202" / "nine"):
    if (location / "role_probe.py").is_file():
        sys.path.insert(0, str(location))
        break

import role_probe
from verify_roles import tensor

PINNED = {
    "index.json": "661804bbceb96597bfe1387ae4ae13d8477334f93af970ca9a3807a2aaa933a4",
    "lineage.json": "427146f1079820f51b995667af3d49abf532e563af3fc34898501f4b46201aa2",
    "role_result.json": "831115fdc53b10dbb9f5c1c3e032c4e069dcb95d3b69be006bc957690eb5b881",
}
AXIS_MANIFEST_SHA = "4666ad1c6ced5534f0ee059556e228926736dfa647dde3f7d96d954081c25d24"
PROBE_SHA = "13b0772348bc7e979a982eac0a7c69275555b66e471249d5bfe83a5cf9ff924a"
DIM = 42 * 2 * 8 * 8 * 256


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def find_state(previous, row, key, split):
    p = Path(row[key])
    if p.is_file():
        return p
    directory = previous.parent / "raw" / "midpoints" if key == "z1" and split == "support" else previous / "states"
    return directory / p.name


def load_axes(path):
    """Load verified, read-only old centers and directions keyed by (menu, stage)."""
    path = Path(path)
    if digest(path / "manifest.json") != AXIS_MANIFEST_SHA:
        raise ValueError("Reader differs from the pre-panel frozen coefficients")
    index = json.loads((path/"manifest.json").read_text())
    axes = {}
    for key in ("z1","z2"):
        for menu in range(4):
            name = f"{key}-{menu}.npy"
            if digest(path / name) != index["axis_files"][name]:
                raise ValueError(f"Axis hash mismatch: {name}")
            params = np.load(path / name, allow_pickle=False, mmap_mode="r")
            if params.shape != (2,DIM) or params.dtype != np.float64:
                raise ValueError(f"Axis shape or dtype mismatch: {name}")
            axes[menu,key] = params
    return axes


def margin(axes, menu, stage, state_path):
    center, direction = axes[int(menu), "z2" if stage=="zb2" else stage]
    state = role_probe._state(state_path)
    score = float(np.dot(state-center,direction))
    if not np.isfinite(score):
        raise ValueError("Non-finite frozen margin")
    return score


def freeze(previous, out):
    previous, out = Path(previous), Path(out)
    if digest(role_probe.__file__) != PROBE_SHA:
        raise ValueError("Wrong historical role_probe.py")
    if {n:digest(previous/n) for n in PINNED} != PINNED:
        raise ValueError("Wrong previous evidence")
    prior = json.loads((previous/"index.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    support_hashes = []
    axis_files = {}
    for key in ("z1","z2"):
        support = []
        for r in prior["support"]:
            p = find_state(previous,r,key,"support")
            # Explicitly authenticate raw BF16 data and layer order before fitting.
            tensor(p,r[key+"_sha"],None)
            support_hashes.append(dict(stage=key, menu=r["menu"],table=r["table_id"],donor=r["donor"],raw_sha=r[key+"_sha"]))
            support.append((r["menu"],r["table_id"],r["donor"],p))
        menus, _ = role_probe._group(support)
        if len(support)!=32 or set(menus)!=set(range(4)) or any(len(t)!=4 for t in menus.values()):
            raise ValueError("Incorrect historical support group")
        for menu,tables in menus.items():
            center,direction = role_probe._centroids(tables)
            name = f"{key}-{menu}.npy"
            np.save(out/name,np.stack((center,direction)),allow_pickle=False)
            axis_files[name]=digest(out/name)
    write_json(out/"manifest.json",dict(previous=PINNED, probe_sha=PROBE_SHA,
                                       support_hashes=support_hashes,axis_files=axis_files))

    axes = load_axes(out)
    history = json.loads((previous/"role_result.json").read_text())["routes"]
    replay = {}
    for key,expected in (("z1",12),("z2",12),("zb2",2)):
        details = {(r["menu"],r["table_id"]):r for r in history[key]["detail"]}
        max_error = 0.
        decisions = {}
        for r in prior["fresh"]:
            d = r["donor"]
            item = r["menu"],r["table_id"]
            old = details[item]
            p = find_state(previous,r,key,"fresh")
            v = margin(axes,r["menu"],key,p)
            pred = role_probe._predict(v)
            archived = old["margins"][d]
            max_error = max(max_error,abs(v-archived))
            if not np.isclose(v,archived,rtol=1e-10,atol=1e-8) or pred != old["predictions"][d]:
                raise ValueError(f"Historical score mismatch: {key}/{item}/{d}")
            decisions.setdefault(item,{})[d]=pred
        complete=sum(preds=={0:0,1:1} for preds in decisions.values())
        n = sum(len(p) for p in decisions.values())
        if n!=32 or complete!=expected:
            raise ValueError("Archived decisions not reproduced")
        replay[key]=dict(verified_margins=n,complete_pairs=complete,max_absolute_error=max_error)
    write_json(out/"historical_replay.json",dict(routes=replay,manifest_sha=digest(out/"manifest.json")))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--previous",type=Path,required=True)
    args.add_argument("--out",type=Path,required=True)
    ns = args.parse_args()
    freeze(ns.previous,ns.out)
