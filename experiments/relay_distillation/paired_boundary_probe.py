"""Grouped ridge readouts of default action identity before and after a public edit."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from experiments.relay_distillation.pilot_panel import tables


LAYERS = (10, 20, 31, 41)
OPS = ("pre", "noop", "set0", "set1", "set2", "set3")
DISPLAYS = ("fitted", "reversed")
STAGES = ("pre", "noop", "set")
REGULARIZATION = 0.1
RMS_FLOOR = 1e-8


def stage(op):
    return "set" if op.startswith("set") else op


def expected_metadata(records):
    bank = tables("train")
    expected = {
        (
            t["id"],
            t["menu"],
            disp,
            f"{kind}_train{1 + t['menu'] % 2}",
            donor,
            clause,
            op,
        )
        for t in bank
        for disp in DISPLAYS
        for kind in ("source", "faithful")
        for donor in (0, 1)
        for clause in (0, 1)
        for op in OPS
    }
    actual = []
    for i, r in enumerate(records):
        if r["index"] != i:
            raise ValueError("Feature indices must be aligned with their metadata")
        actual.append(
            tuple(
                r[k]
                for k in ("table", "menu", "display", "form", "donor", "clause", "op")
            )
        )
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(
            "Unexpected table, donor, presentation or update in the readout panel"
        )


def menu_grams(directory, records):
    """Keep only within-menu inner products; offsets and scales are fitted later."""
    indices = {
        m: [i for i, r in enumerate(records) if r["menu"] == m]
        for m in sorted({r["menu"] for r in records})
    }
    grams = defaultdict(list)
    for layer in LAYERS:
        with np.load(directory / f"layer-{layer}.npz", allow_pickle=False) as archive:
            features = archive["features"]
        if (
            features.shape != (len(records), 2, 2, 8, 256)
            or features.dtype != np.float32
        ):
            raise ValueError(
                "Expected FP32 state × key/value × position bin × KV head × coordinate"
            )
        for menu, ids in indices.items():
            for kind in range(2):
                flat = np.asarray(features[ids, kind], dtype=np.float64).reshape(
                    len(ids), -1
                )
                if not np.isfinite(flat).all():
                    raise ValueError("Nonfinite state features")
                grams[menu].append((flat @ flat.T, flat.shape[1]))
    return {m: ([records[i] for i in ids], grams[m]) for m, ids in indices.items()}


def ridge_scores(blocks, idx, labels):
    """Absolute out-of-sample scores with train-only centering, scaling and bias."""
    train = np.array(idx, dtype=int)
    y = np.asarray(labels, dtype=np.float64)
    if (
        len(train) != len(y)
        or set(y.tolist()) != {-1.0, 1.0}
        or len(np.unique(train)) != len(train)
    ):
        raise ValueError(
            "A supervised fit needs both classes on unique training states"
        )
    kernel = np.zeros((len(blocks[0][0]), len(train)), dtype=np.float64)
    for gram, coordinates in blocks:
        sub = gram[:, train]
        gram_train = sub[train]
        col_mean = gram_train.mean(axis=0)
        grand_mean = col_mean.mean()
        trace = np.diag(gram_train).mean() - grand_mean
        variance = max(trace / coordinates, RMS_FLOOR**2)
        centered = sub - sub.mean(axis=1, keepdims=True) - col_mean + grand_mean
        # An exactly constant training block has no usable training variation.
        # Zeroing avoids amplifying numerical cancellation after centering.
        if trace <= 0.0:
            continue
        kernel += centered / variance
    system = kernel[train].copy()
    ridge = REGULARIZATION * np.trace(system) / len(train)
    if ridge <= 0.0:
        return np.full(len(kernel), y.mean())
    system.flat[:: len(train) + 1] += ridge
    coefficients = np.linalg.solve(system, y - y.mean())
    return kernel @ coefficients + y.mean()


def fold_scores(records, blocks, held):
    training = [
        i
        for i, r in enumerate(records)
        if r["table"] != held and r["display"] == "fitted"
    ]
    heldout = [i for i, r in enumerate(records) if r["table"] == held]
    if len(training) != 48 or len(heldout) != 96:
        raise ValueError(
            "Each fold needs one fitted table and its entire complementary table"
        )
    if (
        len({r["menu"] for r in records}) != 1
        or len({r["table"] for r in records}) != 2
    ):
        raise ValueError("A fold must contain precisely the two tables in its menu")
    out = []

    def collect(method, split, indices, scores):
        for i in indices:
            r = records[i]
            out.append(
                dict(
                    method=method,
                    split=split,
                    held_table=held,
                    **{
                        f: r[f]
                        for f in (
                            "table",
                            "menu",
                            "display",
                            "form",
                            "donor",
                            "clause",
                            "op",
                        )
                    },
                    score=float(scores[i]),
                )
            )

    for st in STAGES:
        train = [i for i in training if stage(records[i]["op"]) == st]
        test = [i for i in heldout if stage(records[i]["op"]) == st]

        def estimate(indices, label):
            return ridge_scores(
                blocks, indices, [2 * records[i][label] - 1 for i in indices]
            )

        donor_scores = estimate(train, "donor")
        collect("stage", "fit", train, donor_scores)
        collect("stage", "test", test, donor_scores)
        if st == "pre":
            collect("capture_reader", "test", heldout, donor_scores)
        collect("clause_order", "test", test, estimate(train, "clause"))
        for clause in (0, 1):
            one_order = [i for i in train if records[i]["clause"] == clause]
            other_order = [i for i in test if records[i]["clause"] != clause]
            collect("cross_clause", "test", other_order, estimate(one_order, "donor"))
    return out


def correct(r):
    target = r["clause"] if r["method"] == "clause_order" else r["donor"]
    return r["score"] * (2 * target - 1) > 0.0


def counts(rows):
    units = defaultdict(list)
    for r in rows:
        units[r["table"], r["form"], r["op"]].append(correct(r))
    sizes = {len(group) for group in units.values()}
    if len(sizes) != 1 or not sizes <= {2, 4}:
        raise ValueError("Incomplete strict units")
    return dict(
        states=len(rows),
        correct=sum(map(correct, rows)),
        ties=sum(r["score"] == 0 for r in rows),
        units=len(units),
        strict=sum(all(values) for values in units.values()),
    )


def summarize(rows):
    result = {}
    for field, name in (
        ("menu", "by_menu"),
        ("table", "by_table"),
        ("form", "by_form"),
        ("clause", "by_clause"),
        ("op", "by_op"),
    ):
        partition = defaultdict(list)
        for r in rows:
            val = r[field].split("_")[0] if field == "form" else str(r[field])
            partition[val].append(r)
        result[name] = {key: counts(value) for key, value in sorted(partition.items())}
    return dict(overall=counts(rows), **result)


def screen(panel):
    all_units = panel["overall"]
    checks = dict(
        strict_three_quarters=4 * all_units["strict"] >= 3 * all_units["units"],
        six_menus=sum(2 * x["strict"] >= x["units"] for x in panel["by_menu"].values())
        >= 6,
        both_input_forms=all(
            5 * x["strict"] >= 3 * x["units"] for x in panel["by_form"].values()
        ),
    )
    return dict(passes=all(checks.values()), **checks)


def controls(rows):
    """Predictions after pair averaging and under a final-mention heuristic."""
    pairs = defaultdict(list)
    for r in rows:
        if r["method"] == "stage" and r["split"] == "test":
            pairs[r["table"], r["form"], r["display"], r["clause"], r["op"]].append(r)
    for pair in pairs.values():
        if sorted(r["donor"] for r in pair) != [0, 1]:
            raise ValueError("Erasure requires true opposed donor pairs")
        shared = sum(r["score"] for r in pair) / 2.0
        for r in pair:
            yield dict(r, method="erased_pair", score=shared)
            final = r["donor"] if r["clause"] else 1 - r["donor"]
            yield dict(r, method="last_mention", score=float(2 * final - 1))


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["split"], r["display"], stage(r["op"])].append(r)
    panels = {}
    for (method, split, display, st), group in sorted(groups.items()):
        panels.setdefault(method, {}).setdefault(split, {}).setdefault(display, {})[
            st
        ] = summarize(group)
    screens = {}
    for st in STAGES:
        per_display = {d: screen(panels["stage"]["test"][d][st]) for d in DISPLAYS}
        screens[st] = dict(
            passes=all(x["passes"] for x in per_display.values()), displays=per_display
        )
    return dict(panels=panels, screens=screens, reserved_final_opened=False)


def write_new(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing evidence differs at {path}")
    if not path.exists():
        path.write_bytes(data)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_closure(directory):
    closure = json.loads((directory / "closed.json").read_bytes())
    if (
        closure["final_opened"] is not False
        or closure["states"] != 1536
        or closure["forks"] != 256
        or closure["protocol_sha256"] != digest(directory / "protocol.json")
        or closure["states_sha256"] != digest(directory / "states.json")
    ):
        raise ValueError("Feature run is incomplete or its identity has changed")
    expected = {f"layer-{layer}.npz" for layer in LAYERS}
    if set(closure["files"]) != expected:
        raise ValueError("Wrong feature layers")
    for name, recorded in closure["files"].items():
        path = directory / name
        if (
            path.stat().st_size != recorded["bytes"]
            or digest(path) != recorded["sha256"]
        ):
            raise ValueError(f"Feature file differs from the closed extraction: {name}")
    return closure


def run(directory, out):
    closure = verified_closure(directory)
    records = json.loads((directory / "states.json").read_bytes())
    expected_metadata(records)
    rows = []
    for records, blocks in menu_grams(directory, records).values():
        for held in sorted({r["table"] for r in records}):
            rows.extend(fold_scores(records, blocks, held))
    rows.extend(list(controls(rows)))
    out.mkdir(parents=True, exist_ok=True)
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, filename="", mode="wb", mtime=0) as w:
        for row in rows:
            w.write(
                (
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    raw = packed.getvalue()
    write_new(out / "predictions.jsonl.gz", raw)
    summary = aggregate(rows)
    summary.update(
        states_sha256=closure["states_sha256"],
        capture_closed_sha256=digest(directory / "closed.json"),
        prediction_rows=len(rows),
        predictions_sha256=hashlib.sha256(raw).hexdigest(),
    )
    write_new(
        out / "result.json",
        (
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.features, args.out)
