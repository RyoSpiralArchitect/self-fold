"""Capture new paired KV states and replay the preceding run's sealed post-edit states."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from kv_host import KVHost, REVISION, Snapshot
from panel import DISPLAYS, EDIT_INSTRUCTION, MENUS, _source, pairs
from study import HASHES, REPORT, file_hash, save_mid, write

ORIGINAL_COMMIT = "a78b4bd6f30305378590810937e3827762ea86c6"


def fresh_tables():
    original = pairs("final")
    excluded = set(DISPLAYS["dev"] + DISPLAYS["final"])
    unused = [p for p in permutations(range(4)) if p not in excluded]
    displays = [next(p for p in unused if p[0] == first) for first in range(4)]
    tables = []
    for menu, options in enumerate(MENUS["final"]):
        masks = {mask(t["rows"]) for t in original if t["options"] == list(options)}
        representatives = [n for n in range(1, 8) if n not in masks and (15 ^ n) not in masks][:2]
        fresh = [m for n in representatives for m in (n, 15 ^ n)]
        if len(set(fresh)) != 4 or len(masks) != 4 or masks.intersection(fresh):
            raise RuntimeError("Invalid allocation between original and fresh tables")
        for pattern, display in zip(fresh, displays, strict=True):
            key = f"fresh-{menu}-{pattern:02d}"
            rows = [(pattern >> i) & 1 for i in range(4)]
            tables.append(dict(id=key, rows=rows, display=list(display), options=list(options),
                               donors=[dict(id=f"{key}-d{d}", source=_source(options, rows, display, d))
                                       for d in (0, 1)]))
    return tables


def mask(rows):
    return sum(value << i for i, value in enumerate(rows))


def load_mid(path, layers):
    with np.load(path, allow_pickle=False) as data:
        keys = {f"{field}{i}" for i in range(layers) for field in "kv"}
        if set(data.files) != keys | {"pos"}:
            raise ValueError("Expected all K and V arrays")
        tensors = tuple(tuple(torch.from_numpy(data[f"{field}{i}"]).view(torch.bfloat16)
                              for field in "kv") for i in range(layers))
        return Snapshot(tensors, int(data["pos"]))


def inventory(table, d, path1, path2, z1, z2):
    return dict(menu=MENUS["final"].index(tuple(table["options"])),
                options=table["options"], display=table["display"], rows=table["rows"],
                pattern=mask(table["rows"]), table_id=table["id"], donor=d,
                z1=str(path1.resolve()), z2=str(path2.resolve()),
                z1_sha=z1.sha256(), z2_sha=z2.sha256())


def main():
    parser = argparse.ArgumentParser()
    for arg in ("original", "out", "checkpoint", "zero-step"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    original = args.original.resolve()
    manifest = json.loads((original / "manifest.json").read_text())
    previous_panel = json.loads((original / "panel.json").read_text())
    table_bank = pairs("final")
    is_original = (
        manifest["source"] == ORIGINAL_COMMIT and manifest["checkpoint"] == REVISION
        and manifest["edit"] == EDIT_INSTRUCTION and manifest["report"] == REPORT
        and manifest["max_report_tokens"] == 128 and manifest["endpoints"] == HASHES
        and file_hash(args.zero_step) == HASHES["zero_step"] and args.checkpoint.name == REVISION
        and json.loads((original / "selected.json").read_text())["selected"] == "zero_step"
        and previous_panel["final"] == table_bank
    )
    if not is_original:
        raise ValueError("Historical model, protocol, or support panel differs")
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True)
    if status.strip():
        raise RuntimeError("Tracked modifications at launch")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    (out / "states").mkdir()
    fresh = fresh_tables()
    write(out / "fresh-panel.json", fresh)
    host = KVHost(args.checkpoint, width=384, adapter=args.zero_step)
    write(out / "lineage.json", dict(source=head, historical=manifest, host=host.identity,
                                     support_manifest=file_hash(original / "manifest.json"),
                                     support_panel=file_hash(original / "panel.json"),
                                     support_selection=file_hash(original / "selected.json"),
                                     fresh_panel=file_hash(out / "fresh-panel.json")))
    index = {"support": [], "fresh": []}
    for table in table_bank:
        record_path = original / (table["id"] + ".json")
        record = json.loads(record_path.read_text())
        digest = file_hash(record_path)
        for d, (donor, old) in enumerate(zip(table["donors"], record["donors"], strict=True)):
            if donor["id"] != old["id"]:
                raise ValueError("Support donors not aligned")
            z1path = original / "midpoints" / (donor["id"] + ".npz")
            z2path = out / "states" / (donor["id"] + "-z2.npz")
            z1 = load_mid(z1path, old["layers"])
            if z1.sha256() != old["midpoint"] or z1.sha256() != old["direct_input"]:
                raise ValueError("Original raw midpoint mismatch")
            z2 = host.update(z1, EDIT_INSTRUCTION)
            if z2.sha256() != old["routes"]["L"]["z2"]:
                raise ValueError("Original post-edit hash mismatch")
            save_mid(z2path, z2)
            item = inventory(table, d, z1path, z2path, z1, z2)
            item.update(original_record_sha=digest, original_z2_sha=old["routes"]["L"]["z2"])
            index["support"].append(item)
        print("support", table["id"], flush=True)
    for table in fresh:
        for d, donor in enumerate(table["donors"]):
            prefix = out / "states" / donor["id"]
            z1path, z2path, zbpath = (Path(str(prefix) + postfix + ".npz")
                                      for postfix in ("-z1", "-z2", "-zb2"))
            z1 = save_mid(z1path, host.capture(donor["source"]))
            fork_id = z1.sha256()
            direct, bridge = z1.clone(), z1.clone()
            if not (fork_id == direct.sha256() == bridge.sha256()):
                raise RuntimeError("Fork mismatch")
            z2 = save_mid(z2path, host.update(direct, EDIT_INSTRUCTION))
            report = host.report(bridge, REPORT, 128)
            encoded = host.capture(report["text"])
            zb2 = save_mid(zbpath, host.update(encoded, EDIT_INSTRUCTION))
            if bridge.sha256() != fork_id or z1.sha256() != fork_id or direct.sha256() != fork_id:
                raise RuntimeError("Midpoint mutation")
            item = inventory(table, d, z1path, z2path, z1, z2)
            item.update(zb2=str(zbpath), zb2_sha=zb2.sha256(), encoded_report_sha=encoded.sha256(),
                        fork_sha=fork_id, decoder_input_sha=bridge.sha256(), report=report)
            index["fresh"].append(item)
        print("fresh", table["id"], flush=True)
    if len(index["support"]) != 32 or len(index["fresh"]) != 32:
        raise RuntimeError("Incomplete donor inventory")
    write(out / "index.json", index)


if __name__ == "__main__":
    main()
