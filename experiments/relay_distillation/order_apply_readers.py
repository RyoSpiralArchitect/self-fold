"""Apply immutable affine readouts to the closed 24-permutation cache panel."""

import argparse
from collections import defaultdict
import gzip
import io
from itertools import permutations
import json
from pathlib import Path
import platform
import sys

import numpy as np

from experiments.relay_distillation import order_fixed_heads as frozen
from experiments.relay_distillation import paired_boundary_probe as previous
from experiments.relay_distillation.pilot_panel import tables


def verify_file(path, expected):
    if path.stat().st_size != expected["bytes"] or previous.digest(path) != expected["sha256"]:
        raise ValueError(f"Unexpected feature file: {path}")


def load_reference():
    if previous.digest(frozen.REFERENCE) != frozen.REFERENCE_SHA:
        raise ValueError("Unexpected old predictions")
    with gzip.open(frozen.REFERENCE, "rt") as stream:
        return {tuple(r[k] for k in frozen.factor.KEYS): r for r in map(json.loads, stream)}


def score_menu(folder, menu, readers, reference, protocol_sha):
    manifest = json.loads((folder / "closed.json").read_bytes())
    states_path = folder / "states.json"
    if (
        manifest["states_sha256"] != previous.digest(states_path)
        or manifest["menu"] != menu or manifest["states"] != 2304 or manifest["forks"] != 384
        or manifest["protocol_sha256"] != protocol_sha or manifest["final_opened"] is not False
    ):
        raise ValueError(f"Unexpected capture shard {menu}")
    records = json.loads(states_path.read_bytes())
    bank = {t["id"]: t for t in tables("train") if t["menu"] == menu}
    wanted_orders = set(permutations(range(4)))
    context = defaultdict(set)
    ops = defaultdict(list)
    for i, r in enumerate(records):
        table = bank[r["table"]]
        order = tuple(r["permutation"])
        if (
            r["index"] != i or r["menu"] != menu or order not in wanted_orders
            or r["op"] not in previous.OPS or r["donor"] not in (0, 1) or r["clause"] not in (0, 1)
            or r["form"] not in (f"source_train{1 + menu % 2}", f"faithful_train{1 + menu % 2}")
        ):
            raise ValueError("Unexpected state coordinate")
        address = (table["id"], r["op"], r["form"], r["donor"], r["clause"])
        if order in context[address]:
            raise ValueError("Repeated state coordinate")
        context[address].add(order)
        ops[table["id"], r["op"]].append(i)
    if (
        len(records) != 2304 or len(context) != 96
        or any(v != wanted_orders for v in context.values())
    ):
        raise ValueError("Incomplete permutation panel")
    prefix = []
    for layer in previous.LAYERS:
        fname = f"layer-{layer}.npy"
        verify_file(folder / fname, manifest["files"][fname])
        m = np.load(folder / fname, allow_pickle=False, mmap_mode="r")
        if m.shape != (2304, 2, 2, 8, 256) or m.dtype != np.float32:
            raise ValueError("Wrong pooled K/V dimensions")
        prefix.append(m)
    result = np.zeros((2304, len(frozen.HEADS)), dtype=np.float64)
    for (table, op), ii in ops.items():
        for start in range(0, len(ii), 32):
            ids = ii[start:start+32]
            x = np.stack([m[ids] for m in prefix], axis=1)
            result[ids] = readers.batch(table, op, x)
    anchors = set()
    errors = np.zeros(len(frozen.HEADS))
    for i, r in enumerate(records):
        r.update(zip(frozen.HEADS, result[i].tolist(), strict=True))
        display = tuple(bank[r["table"]]["display"])
        order = tuple(r["permutation"])
        if order not in (display, display[::-1]):
            continue
        historic = "fitted" if order == display else "reversed"
        key = tuple(historic if k == "display" else r[k] for k in frozen.factor.KEYS)
        ref = reference[key]
        if key in anchors or ref["state_sha256"] != r["state_sha256"]:
            raise ValueError("Duplicate or changed historical feature anchor")
        anchors.add(key)
        old = np.asarray([ref[k] for k in frozen.HEADS])
        if np.any(np.sign(old) != np.sign(result[i])):
            raise ValueError("Anchor decision sign changed")
        errors = np.maximum(errors, np.abs(old - result[i]))
    if len(anchors) != 192 or np.max(errors) > frozen.PARITY_ATOL:
        raise ValueError(f"Failed historical parity on menu {menu}: {errors}")
    return records, anchors, errors


def run(capture, heads, export_receipt, out):
    close_file = capture / "closed.json"
    closure = json.loads(close_file.read_bytes())
    receipt = json.loads(export_receipt.read_bytes())
    heads_sha = previous.digest(heads)
    if (
        heads_sha != receipt["archive_sha256"] or receipt["verified_states"] != 1536
        or receipt["sign_mismatches"] != 0 or receipt["previous_scores_sha256"] != frozen.REFERENCE_SHA
    ):
        raise ValueError("Reader export differs from its checked reference")
    protocol_sha = previous.digest(capture / "protocol.json")
    if (
        closure["final_opened"] is not False or closure["protocol_sha256"] != protocol_sha
        or set(closure["menus"]) != {str(i) for i in range(8)}
    ):
        raise ValueError("Expected the entire closed row-permutation capture")
    readers = frozen.FixedReaders(heads)
    reference = load_reference()
    observed = set()
    peak_error = np.zeros(len(frozen.HEADS))
    raw = io.BytesIO()
    count = 0
    with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
        for menu in range(8):
            shard = capture / f"menu-{menu}"
            if previous.digest(shard / "closed.json") != closure["menus"][str(menu)]:
                raise ValueError(f"Menu {menu} closure mismatch")
            records, anchors, error = score_menu(shard, menu, readers, reference, protocol_sha)
            for r in records:
                stream.write((json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode())
            count += len(records)
            observed.update(anchors)
            peak_error = np.maximum(peak_error, error)
            print(f"Menu {menu} verified; {count} states projected", flush=True)
    if observed != set(reference) or count != 18432:
        raise ValueError("Missing known states or wrong overall grid size")
    out.mkdir(parents=True, exist_ok=True)
    preds = out / "predictions.jsonl.gz"
    previous.write_new(preds, raw.getvalue())
    summary = dict(
        states=count, new_order_states=count - len(observed), menus=8,
        reference_states=len(observed), reference_margins=len(observed)*len(frozen.HEADS),
        historical_score_sign_changes=0, max_absolute_reference_drift=dict(zip(frozen.HEADS, peak_error.tolist())),
        capture_closed_sha256=previous.digest(close_file), capture_protocol_sha256=protocol_sha,
        head_export_receipt_sha256=previous.digest(export_receipt), head_archive_sha256=heads_sha,
        predictions_sha256=previous.digest(preds), predictions_bytes=preds.stat().st_size,
        executable_sha256=previous.digest(Path(__file__)), projection_module_sha256=previous.digest(Path(frozen.__file__)),
        numpy=np.__version__, python=sys.version, host=platform.node(), reserved_final_opened=False,
    )
    previous.write_new(out / "score-closure.json", frozen.pack_bits(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "heads", "export-receipt", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    a = parser.parse_args()
    run(a.capture, a.heads, a.export_receipt, a.out)
