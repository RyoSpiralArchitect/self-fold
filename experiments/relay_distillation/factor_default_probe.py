"""Fit the last name and last clause role as independent binary cache readouts."""

import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np

from experiments.relay_distillation import paired_boundary_probe as previous

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "provenance/role_stages_20261204/readout/predictions.jsonl.gz"
PRIOR_SHA = "87346295ae367f57726fe807b8b8500111da502a906e228f5ba2653fd91f36b3"
CAPTURE_SHA = "b2dcb7e21fff4c7f2b9f5b0a033dc0f7adce67f3bff02f0041954ef6d5ba6b09"
KEYS = ("table", "menu", "display", "form", "donor", "clause", "op")
REFERENCE_METHODS = {
    "stage": "direct",
    "clause_order": "last_default",
    "cross_clause": "cross_clause_direct",
    "capture_reader": "capture_direct",
}


def training_targets(records, indices):
    """The final name is the default in order 1 and the alternative in order 0."""
    default_name = np.array([2 * records[i]["donor"] - 1 for i in indices])
    last_is_default = np.array([2 * records[i]["clause"] - 1 for i in indices])
    return dict(
        direct=default_name,
        last_name=last_is_default * default_name,
        last_default=last_is_default,
    )


def fit_fold(records, blocks, held):
    fit = [
        i
        for i, r in enumerate(records)
        if r["table"] != held and r["display"] == "fitted"
    ]
    test = [i for i, r in enumerate(records) if r["table"] == held]
    if (len(fit), len(test)) != (48, 96) or len({r["table"] for r in records}) != 2:
        raise ValueError("Expected one fitting table and one complementary test table")
    result = {
        i: {k: records[i][k] for k in ("index", "state_sha256", *KEYS)}
        | {"held_table": held}
        for i in test
    }
    accounting = []
    for stage in previous.STAGES:
        train = [i for i in fit if previous.stage(records[i]["op"]) == stage]
        held_stage = [i for i in test if previous.stage(records[i]["op"]) == stage]
        targets = training_targets(records, train)
        head_fits = {}
        for head, y in targets.items():
            margin = previous.ridge_scores(blocks, train, y)
            head_fits[head] = int((margin[train] * y > 0).sum())
            for i in held_stage:
                result[i][head] = float(margin[i])
            if stage == "pre":
                for i in test:
                    result[i]["capture_" + head] = float(margin[i])
        for train_clause in (0, 1):
            one_order = [i for i in train if records[i]["clause"] == train_clause]
            opposite = [i for i in held_stage if records[i]["clause"] != train_clause]
            one_order_targets = training_targets(records, one_order)
            for head in ("last_name", "direct"):
                margin = previous.ridge_scores(
                    blocks, one_order, one_order_targets[head]
                )
                for i in opposite:
                    result[i]["cross_clause_" + head] = float(margin[i])
        accounting.append(
            dict(
                held_table=held,
                stage=stage,
                n_train=len(train),
                correct_in_fit=head_fits,
            )
        )
    return list(result.values()), accounting


def check_reference(rows, path):
    if previous.digest(path) != PRIOR_SHA:
        raise ValueError("Expected the archived direct and role reader scores")
    lookup = {tuple(row[k] for k in KEYS): row for row in rows}
    if len(lookup) != 1536 or len(rows) != 1536:
        raise ValueError("Incomplete held-out state predictions")
    seen = {method: set() for method in REFERENCE_METHODS}
    with gzip.open(path, "rt") as stream:
        for line in stream:
            old = json.loads(line)
            method = old["method"]
            if old["split"] != "test" or method not in REFERENCE_METHODS:
                continue
            key = tuple(old[k] for k in KEYS)
            if key in seen[method] or lookup[key]["held_table"] != old["held_table"]:
                raise ValueError("Reference fold differs")
            if old["score"] != lookup[key][REFERENCE_METHODS[method]]:
                raise ValueError(f"Reference margin differs for {key} {method}")
            seen[method].add(key)
    if any(set(lookup) != keys for keys in seen.values()):
        raise ValueError("Reference does not cover every held-out state")
    return {REFERENCE_METHODS[m]: len(keys) for m, keys in seen.items()}


def run(directory, out):
    if previous.digest(directory / "closed.json") != CAPTURE_SHA:
        raise ValueError("Unexpected frozen Gemma feature closure")
    closure = previous.verified_closure(directory)
    records = json.loads((directory / "states.json").read_bytes())
    previous.expected_metadata(records)
    rows, fits = [], []
    for group, gram in previous.menu_grams(directory, records).values():
        for held in sorted({r["table"] for r in group}):
            predicted, fold_fit = fit_fold(group, gram, held)
            rows.extend(predicted)
            fits.extend(fold_fit)
    rows.sort(key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(1536)):
        raise ValueError("Unexpected prediction grid")
    parity = check_reference(rows, PRIOR)
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, filename="", mode="wb", mtime=0) as stream:
        for row in rows:
            stream.write(
                (
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions.jsonl.gz"
    previous.write_new(predictions, packed.getvalue())
    receipt = dict(
        states=len(rows),
        folds=16,
        stage_fits=fits,
        training_labels=["last_name", "last_default", "direct"],
        capture_closed_sha256=CAPTURE_SHA,
        metadata_sha256=closure["states_sha256"],
        reference_predictions_sha256=PRIOR_SHA,
        exact_replayed_margins=parity,
        predictions_sha256=previous.digest(predictions),
        numpy_version=np.__version__,
        source_sha256=previous.digest(Path(__file__)),
        base_solver_sha256=previous.digest(Path(previous.__file__)),
        reserved_final_opened=False,
    )
    previous.write_new(
        out / "fit-receipt.json",
        (
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.features, args.out)
