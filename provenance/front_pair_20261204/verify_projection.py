"""Reconstruct all readouts in feature space and compare their held margins."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.relay_distillation import order_fixed_heads as frozen
from experiments.relay_distillation import paired_boundary_probe as prior


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def verify(capture, heads, old, new, out):
    old_rows = read_gz(old)
    new_rows = read_gz(new / "predictions.jsonl.gz")
    fitted = json.load(gzip.open(new / "fitted-heads.json.gz", "rt"))
    fixed = frozen.FixedReaders(heads)
    checked = [0, 0]
    largest = [0.0, 0.0]
    for menu in range(8):
        folder = capture / f"menu-{menu}"
        rows = json.loads((folder / "states.json").read_bytes())
        arrays = [np.load(folder / f"layer-{layer}.npy", mmap_mode="r") for layer in prior.LAYERS]
        for table in sorted({r["table"] for r in rows}):
            for stage in prior.STAGES:
                ids = [i for i, r in enumerate(rows) if r["table"] == table and prior.stage(r["op"]) == stage]
                features = np.stack([a[ids] for a in arrays], axis=1)
                old_scores = fixed.batch(table, rows[ids[0]]["op"], features)
                expected = np.asarray([[old_rows[2304*menu+i][h] for h in frozen.HEADS] for i in ids])
                largest[0] = max(largest[0], float(np.max(np.abs(old_scores - expected))))
                if np.any(np.sign(expected) != np.sign(old_scores)):
                    raise ValueError("Historical sign mismatch")
                checked[0] += expected.size
                subset = [h for h in fitted if h["held_table"] == table and h["stage"] == stage]
                if len(subset) != 32:
                    raise ValueError("Incomplete fitted-head bank")
                weights = []
                biases = []
                for h in subset:
                    train = h["train_indices"]
                    if any(rows[i]["table"] != h["fit_table"] or prior.stage(rows[i]["op"]) != stage for i in train):
                        raise ValueError("Training row identity mismatch")
                    x = np.stack([a[train] for a in arrays], axis=1).reshape(len(train), 8, -1).astype(np.float64)
                    mean = x.mean(axis=0)
                    x -= mean
                    variance = np.maximum(np.mean(x*x, axis=(0, 2)), prior.RMS_FLOOR**2)
                    np.testing.assert_allclose(variance, h["feature_variances"], rtol=1e-8, atol=1e-14)
                    weight = (np.asarray(h["dual_coefficients"]) @ x.reshape(len(train), -1)).reshape(8, -1)
                    weight /= variance[:, None]
                    weights.append(weight.ravel())
                    biases.append(h["intercept"] - np.sum(mean * weight))
                actual = features.reshape(len(ids), -1).astype(np.float64) @ np.stack(weights).T + biases
                expected = np.asarray([[new_rows[2304*menu+i][h["arm"]][h["draw"]] for h in subset] for i in ids])
                largest[1] = max(largest[1], float(np.max(np.abs(actual - expected))))
                if np.any(np.sign(expected) != np.sign(actual)):
                    raise ValueError("Fitted sign mismatch")
                checked[1] += expected.size
    if checked != [55296, 589824] or max(largest) > 1e-8:
        raise ValueError(f"Margin parity failed: {checked}, {largest}")
    receipt = dict(protocol="dual to direct affine replay", absolute_tolerance=1e-8,
                   previous_margins=checked[0], fitted_margins=checked[1],
                   max_previous_error=largest[0], max_fitted_error=largest[1], sign_mismatches=0,
                   capture_sha256=prior.digest(capture / "closed.json"), fixed_heads_sha256=prior.digest(heads),
                   old_scores_sha256=prior.digest(old), new_scores_sha256=prior.digest(new / "predictions.jsonl.gz"),
                   fitted_heads_sha256=prior.digest(new / "fitted-heads.json.gz"),
                   verifier_sha256=prior.digest(Path(__file__)))
    prior.write_new(out, frozen.pack_bits(receipt))
    print(json.dumps(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "heads", "old", "new", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    verify(**vars(p.parse_args()))
