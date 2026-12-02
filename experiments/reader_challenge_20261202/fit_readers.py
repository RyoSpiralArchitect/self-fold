"""Fit the three sealed readouts. Requires only the distributed geometry and NumPy."""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np


READERS = ("centroid", "ridge", "rbf")
PANELS = ("last", "crossed")
ROUTES = ("direct", "report")


def maps(menu):
    gram = np.array(menu["gram"])
    queries = menu["queries"]
    dots = np.array([r["train_dots"] for r in queries])
    train_norms = gram.diagonal()
    squared = train_norms[:, None] + train_norms - 2 * gram
    distances = squared[np.triu_indices(len(gram), k=1)]
    width = np.median(distances[distances > 0])
    qsq = np.array([r["norm_sq"] for r in queries])[:, None] + train_norms - 2 * dots
    if min(squared.min(), qsq.min()) < -1e-6 or not width > 0:
        raise ValueError("Invalid distance geometry")
    kernel = np.exp(-np.maximum(0, squared) / width)
    qkernel = np.exp(-np.maximum(0, qsq) / width)
    kernel_col = kernel.mean(axis=0)
    kernel_mean = kernel_col.mean()
    centered = kernel - kernel_col - kernel_col[:, None] + kernel_mean
    qcentered = qkernel - kernel_col - qkernel.mean(axis=1, keepdims=True) + kernel_mean

    def ridge_predictor(train, test):
        penalty = .1 * np.trace(train) / len(train)
        return np.linalg.solve(train + penalty * np.eye(len(train)), test.T).T

    # Balanced donor classes (four each): margin = (x - center) @ (mu1 - mu0).
    return {"centroid": dots / 4, "ridge": ridge_predictor(gram, dots),
            "rbf": ridge_predictor(centered, qcentered)}


def label(score):
    return int(score > 0) if score != 0 else None


def by_table(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["table_id"]].append(row)
    result = set()
    for table, cells in groups.items():
        required_orders = ("default_last",) if cells[0]["panel"] == "last" else ("default_first", "default_last")
        keys = {(r["donor"], r["order"]) for r in cells}
        if keys != set(product((0, 1), required_orders)) or len(keys) != len(cells):
            raise ValueError("Incomplete or repeated evaluation cell")
        if all(r["pred"] == r["donor"] for r in cells):
            result.add(table)
    return result


def count(rows):
    strict = by_table(rows)
    correct = [r for r in rows if r["pred"] == r["donor"]]
    by_order = {}
    for order in sorted({r["order"] for r in rows}):
        subset = [r for r in rows if r["order"] == order]
        tables = {r["table_id"] for r in subset}
        wrong = {r["table_id"] for r in subset if r["pred"] != r["donor"]}
        by_order[order] = dict(singles=len(subset) - sum(r["pred"] != r["donor"] for r in subset),
                               both_donors=len(tables - wrong))
    menus = sorted({r["menu"] for r in rows})
    return dict(singles=len(correct), n_singles=len(rows), strict=len(strict),
                n_tables=len({r["table_id"] for r in rows}), by_order=by_order,
                strict_by_menu={m:len(strict & {r["table_id"] for r in rows if r["menu"] == m})
                                for m in menus}, ties=sum(r["pred"] is None for r in rows))


def score(data):
    predictions = []
    null_totals = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    collapse = defaultdict(int)
    for menu in data["menus"]:
        queries = menu["queries"]
        coefficients = maps(menu)
        labels = np.array([2*r["donor"] - 1 for r in menu["support"]])
        if labels.tolist() != [-1, 1] * 4:
            raise ValueError("Support pair ordering differs")
        keys = ("panel","table_id","order","route","donor")
        for reader in READERS:
            scores = coefficients[reader] @ labels
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite scores")
            if reader == "centroid":
                reference = np.array([q["centroid_reference"] for q in queries])
                np.testing.assert_allclose(scores, reference, rtol=1e-9, atol=1e-8)
                if not np.array_equal(np.sign(scores), np.sign(reference)):
                    raise ValueError("Nearest-mean decisions did not reproduce")
            rows = [dict(**{k:q[k] for k in keys}, reader=reader, menu=menu["menu"],
                         margin=float(m), pred=label(m)) for q,m in zip(queries,scores,strict=True)]
            predictions.extend(rows)
            for panel, route in product(PANELS, ROUTES):
                idx = [i for i,r in enumerate(rows) if r["panel"] == panel and r["route"] == route]
                cells = [rows[i] for i in idx]
                from_donor0 = {(r["table_id"],r["order"]):r["pred"] for r in cells if r["donor"] == 0}
                identical = [dict(r,pred=from_donor0[r["table_id"],r["order"]]) for r in cells]
                collapse[reader] += len(by_table(identical))
                for flips in product((-1,1), repeat=4):
                    null = coefficients[reader][idx] @ (labels * np.repeat(flips,2))
                    relabeled = [dict(r,pred=label(m)) for r,m in zip(cells,null,strict=True)]
                    null_totals[panel][route][reader] += len(by_table(relabeled))/16
    if len(predictions) != 528 or any(collapse.values()):
        raise ValueError("Incomplete predictions or failed identical-donor control")
    def subset(panel, route, reader):
        return [r for r in predictions if (r["panel"],r["route"],r["reader"]) == (panel,route,reader)]
    summaries = {p:{z:{k:count(subset(p,z,k)) for k in READERS} for z in ROUTES} for p in PANELS}
    def compare(left, right):
        a,b = by_table(left),by_table(right)
        return dict(both=len(a & b),left_only=len(a-b),right_only=len(b-a),
                    neither=len({r["table_id"] for r in left}-(a|b)))
    matched = {}
    for p in PANELS:
        matched[p] = dict(direct_vs_report={k:compare(subset(p,"direct",k),subset(p,"report",k))
                                           for k in READERS},
                          reader_vs_centroid={z:{k:compare(subset(p,z,k),subset(p,z,"centroid"))
                                                 for k in ("ridge","rbf")} for z in ROUTES})
    return dict(summary=summaries, comparisons=matched, predictions=predictions,
                null_expected_strict=null_totals, identical_donor_strict=dict(collapse),
                protocol_commit="eb431ddab57c4b6a60b1b98dbabd32e1a777effd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.geometry.read_bytes()
    result = score(json.loads(raw))
    result["geometry_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")
