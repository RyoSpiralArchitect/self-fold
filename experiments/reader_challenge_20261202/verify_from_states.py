"""Independently reconstruct and check three menu-conditional post-edit cache readers."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


MENU_COUNT = 4
LAYERS = 42
KV_SHAPE = (1, 8, 8, 256)
SUPPORT_INDEX = "661804bbceb96597bfe1387ae4ae13d8477334f93af970ca9a3807a2aaa933a4"
CROSSED_INDEX = "4767ecaa968e980c548e8c1c23362e179eac472e676dc900d34681b9047f9cf6"
STAGES = {"direct": "z2", "report": "zb2"}
READERS = ("centroid", "ridge", "rbf")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_index(root, expected):
    raw = (root / "index.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "index hash mismatch")
    return json.loads(raw)


def unpack(root, row, stage):
    """Decode from archived integer BF16s while independently checking raw-state identity."""
    path = root / "states" / Path(row[stage]).name
    shape_tag = f"(torch.bfloat16, {KV_SHAPE})".encode()
    names = [f"{kind}{layer}" for layer in range(LAYERS) for kind in ("k", "v")]
    count = math.prod(KV_SHAPE)
    state = np.empty((len(names), count), dtype=np.float64)
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == set(names) | {"pos"}, f"unexpected members: {path}")
        digest = hashlib.sha256(str(int(archive["pos"].item())).encode())
        for i, name in enumerate(names):
            bits = archive[name]
            require(bits.shape == KV_SHAPE and bits.dtype == "<u2", f"bad BF16: {path}/{name}")
            digest.update(shape_tag)
            digest.update(bits.tobytes(order="C"))
            state[i] = (bits.astype(np.uint32) << 16).view(np.float32).reshape(-1)
    require(digest.hexdigest() == row[stage + "_sha"], f"cache identity mismatch: {path}")
    require(np.isfinite(state).all(), f"nonfinite cache: {path}")
    return state.reshape(-1)


def fit(support, signs):
    """Center explicitly in coordinates; use Euclidean norms for the RBF kernel."""
    center = support.mean(axis=0)
    centered = support - center
    gram = centered @ centered.T
    regularizer = np.eye(len(signs)) * (.1 * np.trace(gram) / len(signs))
    ridge_direction = np.linalg.solve(gram + regularizer, signs) @ centered
    centroid_direction = support[signs == 1].mean(axis=0) - support[signs == -1].mean(axis=0)
    distances = np.empty_like(gram)
    for i in range(len(signs)):
        differences = support - support[i]
        distances[i] = np.einsum("ij,ij->i", differences, differences)
    upper = distances[np.triu_indices(len(signs), k=1)]
    sigma_squared = float(np.median(upper[upper > 0]))
    require(np.isfinite(sigma_squared) and sigma_squared > 0, "vanished RBF bandwidth")
    kernel = np.exp(-distances / sigma_squared)
    projector = np.eye(len(signs)) - 1 / len(signs)
    centered_kernel = projector @ kernel @ projector
    alpha = .1 * float(np.trace(centered_kernel)) / len(signs)
    coefficients = np.linalg.solve(centered_kernel + np.eye(len(signs)) * alpha, signs)
    column_means = kernel.mean(axis=0)

    def predict(point):
        difference = point - center
        support_distances = support - point
        squared = np.einsum("ij,ij->i", support_distances, support_distances)
        similarities = np.exp(-squared / sigma_squared)
        centered_similarities = similarities - similarities.mean() - column_means + kernel.mean()
        return {
            "centroid": float(difference @ centroid_direction),
            "ridge": float(difference @ ridge_direction),
            "rbf": float(centered_similarities @ coefficients),
        }

    return predict


def table_key(row):
    return int(row["menu"]), tuple(row["rows"])


def prediction_key(panel, row, route, reader):
    return (panel, row["table_id"], int(row["menu"]), int(row["donor"]),
            row.get("order", "default_last"), route, reader)


def verify(result_path, old_bank, crossed_bank):
    bank = read_index(old_bank, SUPPORT_INDEX)
    crossed = read_index(crossed_bank, CROSSED_INDEX)
    support = bank["support"]
    fresh = bank["fresh"]
    require((len(support), len(fresh), len(crossed)) == (32, 32, 56), "panel size mismatch")
    sets = [{table_key(row) for row in records} for records in (support, fresh, crossed)]
    require([len(s) for s in sets] == [16, 16, 14], "assignment count mismatch")
    require(all(sets[i].isdisjoint(sets[j]) for i,j in ((0,1),(0,2),(1,2))), "assignment leakage")
    expected = [Counter((r["menu"], tuple(r["rows"]), r["donor"], r.get("order", "default_last"))
                        for r in rows) for rows in (support, fresh, crossed)]
    require(all(set(c.values()) == {1} for c in expected), "duplicate presentation")
    result_bytes = result_path.read_bytes()
    result = json.loads(result_bytes)
    stored = {}
    for row in result["predictions"]:
        key = prediction_key(row["panel"], row, row["route"], row["reader"])
        require(key not in stored, "duplicated result prediction")
        stored[key] = row
    require(len(stored) == 528, "incomplete prediction grid")
    totals = defaultdict(lambda: defaultdict(list))
    checked = set()
    for menu in range(MENU_COUNT):
        training = [r for r in support if r["menu"] == menu]
        signs = np.array([1 if r["donor"] == 1 else -1 for r in training], dtype=float)
        require(len(training) == 8 and signs.sum() == 0, "unbalanced support")
        train_vectors = np.stack([unpack(old_bank,r,"z2") for r in training])
        predict = fit(train_vectors,signs)
        for panel, group, directory in (("last", fresh, old_bank), ("crossed", crossed, crossed_bank)):
            for row in group:
                if row["menu"] != menu:
                    continue
                for route, stage in STAGES.items():
                    margins = predict(unpack(directory, row, stage))
                    for reader, margin in margins.items():
                        prediction = int(margin > 0) if margin else None
                        key = prediction_key(panel,row,route,reader)
                        observed = stored[key]
                        require(np.isclose(margin, observed["margin"], atol=1e-8, rtol=1e-9),
                                f"margin disagreement at {key}: {margin}, {observed['margin']}")
                        require(prediction == observed["pred"], f"decision disagreement at {key}")
                        checked.add(key)
                        totals[panel,route,reader][key[1]].append(prediction == row["donor"])
        del predict, train_vectors
    require(checked == stored.keys(), "missing or extra predictions")
    scores = []
    for (panel,route,reader), tables in sorted(totals.items()):
        group_size = 2 if panel == "last" else 4
        require(len(tables) == (16 if panel == "last" else 14)
                and all(len(group) == group_size for group in tables.values()), "bad table cells")
        scores.append(dict(panel=panel,route=route,reader=reader,
                           singles=sum(sum(v) for v in tables.values()),
                           strict=sum(all(v) for v in tables.values()),tables=len(tables)))
    return dict(verified=True, predictions=len(checked), scores=scores,
                result_sha256=hashlib.sha256(result_bytes).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--old-bank", required=True, type=Path,
                        help="Archived historical roles directory with index.json and states/")
    parser.add_argument("--crossed-bank", required=True, type=Path,
                        help="Archived clause-order run directory with index.json and states/")
    args = parser.parse_args()
    print(json.dumps(verify(args.result, args.old_bank, args.crossed_bank), indent=2, sort_keys=True))
