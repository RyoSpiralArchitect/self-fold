"""Export the previously fitted dual ridge readouts as affine maps on one 9B state."""

import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np

from experiments.relay_distillation import factor_default_probe as factor
from experiments.relay_distillation import paired_boundary_probe as previous
from experiments.relay_distillation.pilot_panel import tables

HEADS = ("direct", "last_name", "last_default")
STAGES = previous.STAGES
FEATURE_SHAPE = (4, 2, 2, 8, 256)
DIM = 32768
PARITY_ATOL = 1e-8
REFERENCE = factor.ROOT / "provenance/factor_default_20261204/predictions.jsonl.gz"
REFERENCE_SHA = "e01b11e728b234e79a948b4bb33b1a71949b593120bd672d0963ec889d61beaf"


def pack_bits(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def fit_affine(x, target):
    """Same centered/block-scaled dual system, with its affine primal parametrization."""
    n = len(x)
    if x.shape != (n, *FEATURE_SHAPE) or target.shape != (n, len(HEADS)):
        raise ValueError("Unexpected fitting coordinates")
    if not np.isfinite(x).all() or set(np.unique(target)) != {-1.0, 1.0}:
        raise ValueError("Invalid fitting feature or role label")
    # Compute block means/variances on the complementary table alone.
    flat = x.reshape(n, 8, -1).astype(np.float64)
    mean = flat.mean(axis=0)
    centered = flat - mean
    variance = np.mean(centered**2, axis=(0, 2))
    scale = np.maximum(variance, previous.RMS_FLOOR**2)
    k = np.zeros((n, n), dtype=np.float64)
    for piece, var in zip(centered.transpose(1, 0, 2), scale, strict=True):
        k += piece @ piece.T / var
    ridge = previous.REGULARIZATION * np.trace(k) / n
    if ridge <= 0.0:
        return np.zeros((len(HEADS), DIM), dtype=np.float64), target.mean(axis=0)
    k.flat[::n + 1] += ridge
    alpha = np.linalg.solve(k, target - target.mean(axis=0))
    w = np.einsum("nh,nbc->hbc", alpha, centered) / scale[None, :, None]
    bias = target.mean(axis=0) - np.einsum("hbc,bc->h", w, mean)
    return w.reshape(len(HEADS), DIM), bias


class FixedReaders:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as a:
            if tuple(a["heads"]) != HEADS or tuple(a["stages"]) != STAGES:
                raise ValueError("Unexpected names or stage order in the exported readouts")
            self.tables = {name: i for i, name in enumerate(a["tables"].tolist())}
            self.weights = a["weights"]
            self.bias = a["bias"]
        if (
            set(self.tables) != {t["id"] for t in tables("train")}
            or self.weights.shape != (16, 3, 3, DIM)
            or self.bias.shape != (16, 3, 3)
            or not all(v.dtype == np.float64 and np.isfinite(v).all() for v in (self.weights, self.bias))
        ):
            raise ValueError("Invalid affine reader artifact")

    def batch(self, table_id, op, x):
        if op not in previous.OPS or x.ndim != 6 or x.shape[1:] != FEATURE_SHAPE or x.dtype != np.float32:
            raise ValueError("Expected native pooled FP32 features at one registered operation")
        key = self.tables[table_id], STAGES.index(previous.stage(op))
        y = x.reshape(len(x), DIM).astype(np.float64) @ self.weights[key].T + self.bias[key]
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite readout score")
        return y

    def score(self, table_id, op, features):
        return dict(zip(HEADS, self.batch(table_id, op, features[None])[0].tolist(), strict=True))


def export(features, out, receipt):
    if previous.digest(features / "closed.json") != factor.CAPTURE_SHA:
        raise ValueError("Expected the original closed paired-state capture")
    previous.verified_closure(features)
    if previous.digest(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Expected the closed historical three-head scores")
    records = json.loads((features / "states.json").read_bytes())
    previous.expected_metadata(records)
    original = np.empty((len(records), *FEATURE_SHAPE), dtype=np.float32)
    for n, layer in enumerate(previous.LAYERS):
        with np.load(features / f"layer-{layer}.npz", allow_pickle=False) as a:
            original[:, n] = a["features"]
    fold_ids = sorted({r["table"] for r in records})
    weights = np.empty((16, 3, 3, DIM), dtype=np.float64)
    bias = np.empty((16, 3, 3), dtype=np.float64)
    for f, held in enumerate(fold_ids):
        test = [r for r in records if r["table"] == held]
        menu = test[0]["menu"]
        for j, stage in enumerate(STAGES):
            fit = [
                i for i, r in enumerate(records)
                if r["menu"] == menu and r["table"] != held and r["display"] == "fitted"
                and previous.stage(r["op"]) == stage
            ]
            if len(fit) != (32 if stage == "set" else 8):
                raise ValueError("Incomplete complementary fitting fold")
            target = factor.training_targets(records, fit)
            labels = np.stack([target[name] for name in HEADS], axis=1)
            weights[f, j], bias[f, j] = fit_affine(original[fit], labels)
    buf = io.BytesIO()
    np.savez_compressed(buf, tables=fold_ids, stages=STAGES, heads=HEADS, weights=weights, bias=bias)
    out.parent.mkdir(parents=True, exist_ok=True)
    previous.write_new(out, buf.getvalue())
    readers = FixedReaders(out)
    with gzip.open(REFERENCE, "rt") as stream:
        baseline = [json.loads(line) for line in stream]
    if len(baseline) != len(records):
        raise ValueError("Wrong historical prediction count")
    errors = np.zeros((len(records), len(HEADS)))
    sign_mismatches = 0
    smallest_margin = float("inf")
    for idx, (r, other) in enumerate(zip(records, baseline, strict=True)):
        if any(r[k] != other[k] for k in ("index", "state_sha256", *factor.KEYS)):
            raise ValueError("Incompatible reference state identity")
        raw = readers.batch(r["table"], r["op"], original[idx:idx+1])[0]
        truth = np.asarray([other[k] for k in HEADS])
        errors[idx] = np.abs(raw-truth)
        smallest_margin = min(smallest_margin, float(np.min(np.abs(truth))))
        sign_mismatches += int(np.count_nonzero(np.sign(raw) != np.sign(truth)))
    if sign_mismatches or errors.max() > PARITY_ATOL:
        raise ValueError(f"Export differs from reference decisions: {sign_mismatches}, {errors.max()}")
    summary = dict(
        heads=HEADS, layers=previous.LAYERS, stages=STAGES, held_tables=fold_ids,
        exporter_sha256=previous.digest(Path(__file__)), numpy=np.__version__,
        capture_sha256=factor.CAPTURE_SHA, previous_scores_sha256=REFERENCE_SHA,
        archive_sha256=previous.digest(out), archive_bytes=out.stat().st_size,
        verified_states=len(baseline), verified_margins=errors.size, sign_mismatches=sign_mismatches,
        parity_absolute_tolerance=PARITY_ATOL, max_absolute_error=dict(zip(HEADS, errors.max(axis=0).tolist())),
        min_historical_absolute_margin=smallest_margin,
        new_observations_used_for_fit=0, reserved_final_opened=False,
    )
    receipt.parent.mkdir(parents=True, exist_ok=True)
    previous.write_new(receipt, pack_bits(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    export(args.features, args.out, args.receipt)
