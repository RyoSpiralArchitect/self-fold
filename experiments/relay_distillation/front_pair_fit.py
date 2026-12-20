"""Fit acquisition-matched last-name readouts on the closed 9B row permutation panel."""

import argparse
from collections import defaultdict
import gzip
import io
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

from experiments.relay_distillation import paired_boundary_probe as prior
from experiments.relay_distillation.factor_default_probe import training_targets


PROTOCOL_SHA = "e4c3eb7426c65fe1dc61fd89cd578ac74272d36df41706eb43726edb25359789"
SCHEDULE_SHA = "deab7e151da38751afe6506d19c83bd6ec4cb1efe774f7e33cafcf668eae9a91"
SCORE_CLOSURE_SHA = "90271a649adbc864d80675a2f7f8490672e5d38b854dbbcdae0aa79bc480d850"
NAMES = ("front", "random", "front_unpaired", "random_unpaired")


def check_digest(path, expected):
    if prior.digest(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def packed(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def compressed(data):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, filename="", mode="wb", mtime=0) as stream:
        stream.write(data)
    return buf.getvalue()


def kernels_for_stage(features, rows):
    blocks = []
    for arr in features:
        for kind in range(2):
            x = arr[rows, kind].reshape(len(rows), -1).astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite native input")
            blocks.append((x @ x.T, x.shape[1]))
    return blocks


def training_kernel(blocks, train):
    """For each block, center and scale strictly on the selected endpoints."""
    k = np.zeros((len(blocks[0][0]), len(train)), dtype=np.float64)
    scales = []
    for gram, width in blocks:
        sub = gram[:, train]
        fitted = sub[train]
        mean = fitted.mean(axis=0)
        grand = mean.mean()
        trace = np.diag(fitted).mean() - grand
        variance = max(trace / width, prior.RMS_FLOOR**2)
        scales.append(variance)
        if trace > 0:
            k += (sub - sub.mean(axis=1, keepdims=True) - mean + grand) / variance
    return k, scales


def paired_solution(kernel, train, labels, gamma):
    """Consecutive training rows are the two endpoints of disjoint equal-label pairs."""
    n = len(train)
    if (n % 2 or n != len(set(train)) or len(labels) != n
            or not np.array_equal(labels[::2], labels[1::2])
            or set(labels.tolist()) != {-1, 1} or gamma not in (0, 1)):
        raise ValueError("Wrong pair coordinates, labels, or coefficient")
    k = kernel[train]
    intercept = labels.mean()
    ridge = prior.REGULARIZATION * np.trace(k) / n
    if ridge <= 0:
        return np.full(len(kernel), intercept), np.zeros(n), intercept, ridge
    # A = I + gamma * (n / n_pairs) * D.T @ D. D contains +/- 1 per pair.
    # For disjoint pairs each inverse block is [[1-c, c], [c, 1-c]].
    # A^-1(y-mean(y)) == y-mean(y) because each pair shares a label.
    c = 2 * gamma / (1 + 4 * gamma)
    system = k.copy()
    ii = np.arange(n)
    system[ii, ii] += ridge * (1 - c)
    system[ii, ii ^ 1] += ridge * c
    alpha = np.linalg.solve(system, labels - intercept)
    scores = kernel @ alpha + intercept
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite name margin")
    return scores, alpha, intercept, ridge


def pair_indices(records, table, orders):
    """Adjacent entries have identical role text and operation, and different row orders."""
    lookup = {}
    for i, r in enumerate(records):
        if r["table"] != table:
            continue
        key = (tuple(r["permutation"]), r["form"], r["clause"], r["donor"], r["op"])
        if key in lookup:
            raise ValueError("Repeated fold coordinate")
        lookup[key] = i
    contexts = sorted({key[1:] for key in lookup})
    orders = [[tuple(order) for order in pair] for pair in orders]
    if len(orders) != 2 or any(len(pair) != 2 for pair in orders) or len(set(sum(orders, []))) != 4:
        raise ValueError("Expected four distinct training orders in two pairs")
    ids = [lookup[order, *context] for pair in orders for context in contexts for order in pair]
    expected = 128 if prior.stage(records[0]["op"]) == "set" else 32
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError("Incomplete fitting grid")
    return np.asarray(ids)


def load_shard(folder, menu, closure, archived):
    check_digest(folder / "closed.json", closure["menus"][str(menu)])
    meta = json.loads((folder / "closed.json").read_bytes())
    check_digest(folder / "states.json", meta["states_sha256"])
    states = json.loads((folder / "states.json").read_bytes())
    if len(states) != 2304 or len(archived) != len(states):
        raise ValueError("Capture or score inventory differs")
    for i, (r, old) in enumerate(zip(states, archived, strict=True)):
        if (r["index"] != i or r["menu"] != menu
                or any(old[k] != v for k, v in r.items())):
            raise ValueError("Archived readout state identity mismatch")
    features = []
    for layer in prior.LAYERS:
        name = f"layer-{layer}.npy"
        check_digest(folder / name, meta["files"][name]["sha256"])
        block = np.load(folder / name, mmap_mode="r", allow_pickle=False)
        if block.shape != (2304, 2, 2, 8, 256) or block.dtype != np.float32:
            raise ValueError("Wrong native shape/dtype")
        features.append(block)
    return states, features


def fit_menu(states, features, assignments):
    margins = np.full((len(states), 4, 8), np.nan)
    fits = []
    for stage in prior.STAGES:
        rows = np.asarray([i for i, r in enumerate(states) if prior.stage(r["op"]) == stage])
        records = [states[i] for i in rows]
        blocks = kernels_for_stage(features, rows)
        for assignment in assignments:
            held = assignment["held_table"]
            fit = assignment["fit_table"]
            draw = assignment["draw"]
            test = np.asarray([i for i, r in enumerate(records) if r["table"] == held])
            if (held == fit or {held, fit} != {r["table"] for r in records}
                    or len(test) * 2 != len(records)):
                raise ValueError("Unbalanced complementary fold")
            for arm in ("front", "random"):
                train = pair_indices(records, fit, assignment[arm])
                labels = training_targets(records, train)["last_name"]
                kernel, scales = training_kernel(blocks, train)
                for gamma in (1, 0):
                    scores, alpha, intercept, ridge = paired_solution(kernel, train, labels, gamma)
                    name = arm if gamma else arm + "_unpaired"
                    margins[rows[test], NAMES.index(name), draw] = scores[test]
                    fit_scores = scores[train]
                    fits.append(dict(menu=states[0]["menu"], draw=draw, stage=stage, arm=name,
                                     held_table=held, fit_table=fit, gamma=gamma,
                                     train_indices=rows[train].tolist(), pairs=len(train)//2,
                                     feature_variances=scales, ridge=ridge, intercept=intercept,
                                     dual_coefficients=alpha.tolist(),
                                     training_correct=int((fit_scores * labels > 0).sum()),
                                     train_label_mse=float(np.mean((fit_scores - labels)**2)),
                                     train_pair_mse=float(np.mean((fit_scores[::2] - fit_scores[1::2])**2))))
    if len(fits) != 192 or not np.isfinite(margins).all():
        raise ValueError("Missing a fold fit or held score")
    return margins, fits


def run(capture, heads, old_scores, plan, out):
    check_digest(plan / "assignments.json", SCHEDULE_SHA)
    check_digest(plan / "PROTOCOL.md", PROTOCOL_SHA)
    check_digest(old_scores / "score-closure.json", SCORE_CLOSURE_SHA)
    old = json.loads((old_scores / "score-closure.json").read_bytes())
    check_digest(heads, old["head_archive_sha256"])
    check_digest(old_scores / "predictions.jsonl.gz", old["predictions_sha256"])
    check_digest(capture / "closed.json", old["capture_closed_sha256"])
    check_digest(capture / "protocol.json", old["capture_protocol_sha256"])
    closure = json.loads((capture / "closed.json").read_bytes())
    if closure["final_opened"] or closure["states"] != 18432 or old["historical_score_sign_changes"]:
        raise ValueError("Unexpected previously closed panel")
    with gzip.open(old_scores / "predictions.jsonl.gz", "rt") as stream:
        archived = list(map(json.loads, stream))
    if len(archived) != closure["states"]:
        raise ValueError("Historical score inventory mismatch")
    by_menu = defaultdict(list)
    for a in json.loads((plan / "assignments.json").read_bytes())["assignments"]:
        by_menu[a["menu"]].append(a)
    raw = io.BytesIO()
    fits = []
    for menu in range(8):
        states, features = load_shard(capture / f"menu-{menu}", menu, closure, archived[menu*2304:(menu+1)*2304])
        margins, batch_fits = fit_menu(states, features, by_menu[menu])
        fits.extend(batch_fits)
        for r, m in zip(states, margins, strict=True):
            record = {k: r[k] for k in ("menu", "index", "state_sha256")}
            record.update(zip(NAMES, m.tolist(), strict=True))
            raw.write((json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n").encode())
        print(f"Finished complementary fits for menu {menu}", flush=True)
    out.mkdir(exist_ok=True, parents=True)
    pred = out / "predictions.jsonl.gz"
    weights = out / "fitted-heads.json.gz"
    prior.write_new(pred, compressed(raw.getvalue()))
    prior.write_new(weights, compressed(packed(fits)))
    receipt = dict(states=len(archived), held_scores=len(archived)*4*8, fits=len(fits),
                   draws=8, stages=list(prior.STAGES), arms=list(NAMES),
                   schedule_sha256=SCHEDULE_SHA, protocol_sha256=PROTOCOL_SHA,
                   archived_scores_sha256=old["predictions_sha256"], fixed_heads_sha256=old["head_archive_sha256"],
                   archived_score_closure_sha256=SCORE_CLOSURE_SHA, capture_sha256=old["capture_closed_sha256"],
                   predictions_sha256=prior.digest(pred), fitted_heads_sha256=prior.digest(weights),
                   reader_sha256=prior.digest(Path(__file__)), previous_module_sha256=prior.digest(Path(prior.__file__)),
                   python=sys.version, numpy=np.__version__, host=platform.node(),
                   blas_threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                   new_native_forwards=0, model_weight_updates=0, reserved_final_opened=False)
    prior.write_new(out / "fit-closure.json", packed(receipt))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "heads", "old-scores", "plan", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
