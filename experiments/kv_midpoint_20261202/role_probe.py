"""Within-menu linear readout of the stored default from a single raw cache.

fit_score is called independently for the pre-edit and post-edit stage. Carries
only a labelled, same-menu centroid difference and its training-set midpoint.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np


def _state(path):
    with np.load(path, allow_pickle=False) as bank:
        names = set(bank.files) - {"pos"}
        if len(names) % 2 or not names:
            raise ValueError(f"Missing key/value layers in {path}")
        keys = [f"{kind}{idx}" for idx in range(len(names) // 2) for kind in ("k", "v")]
        if set(keys) != names:
            raise ValueError(f"Noncontiguous key/value layers in {path}")
        values = []
        for key in keys:
            a = bank[key]
            if a.dtype != np.dtype("<u2") or a.ndim != 4:
                raise ValueError(f"Expected native BF16 bit storage for {key} in {path}")
            bits = a.astype(np.uint32) << 16
            values.append(bits.view(np.float32).ravel())
        return np.concatenate(values).astype(np.float64)


def _group(entries):
    by_menu = defaultdict(dict)
    paths = set()
    for menu, table, donor, path in entries:
        menu = tuple(menu) if isinstance(menu, list) else menu
        table_group = by_menu[menu].setdefault(table, {})
        path = Path(path).resolve()
        if donor not in (0, 1) or donor in table_group or path in paths:
            raise ValueError("Duplicate path, donor, or invalid label in panel")
        paths.add(path)
        table_group[donor] = path
    if not by_menu or any(set(table) != {0, 1} for tables in by_menu.values() for table in tables.values()):
        raise ValueError("Every table must have two opposed donors")
    return by_menu, paths


def _predict(margin):
    if not np.isfinite(margin):
        raise ValueError("Non-finite readout margin")
    if margin == 0:
        return None
    return int(margin > 0)


def _centroids(tables):
    sums = {}
    for donors in tables.values():
        for donor, path in donors.items():
            state = _state(path)
            if donor not in sums:
                sums[donor] = state
            else:
                sums[donor] += state
    mu0, mu1 = (sums[d] / len(tables) for d in (0, 1))
    return (mu0 + mu1) * .5, mu1 - mu0


def fit_score(support, queries):
    """Read (menu, physical_table, donor_id, NPZ) records; positive score means donor 1.

    No normalization or model selection. Score decisions independently with the
    entire unweighted, concatenated float64 K/V vector and a known menu key.
    Only the secondary collapse intervention uses two query vectors at once.
    """
    train, support_paths = _group(support)
    test, query_paths = _group(queries)
    if set(train) != set(test) or support_paths & query_paths:
        raise ValueError("Test menus must be known; the files must be disjoint")
    result = dict(singles=0, correct=0, ties=0, pairs=0, complete_pairs=0,
                  collapse_correct=0, collapse_ties=0, collapse_complete_pairs=0,
                  detail=[])
    for menu, tests in test.items():
        if set(train[menu]) & set(tests):
            raise ValueError("An inferred table also appears in support")
        center, direction = _centroids(train[menu])
        for table_id, records in tests.items():
            states = []
            margins, predictions = [], []
            for donor in (0, 1):
                x = _state(records[donor])
                margin = float(np.dot(x-center, direction))
                label = _predict(margin)
                states.append(x)
                margins.append(margin)
                predictions.append(label)
                result["singles"] += 1
                result["correct"] += int(label == donor)
                result["ties"] += int(label is None)
            mean_state = (states[0] + states[1]) * .5
            collapse_margin = float(np.dot(mean_state-center, direction))
            collapse_label = _predict(collapse_margin)
            collapse_predictions = [collapse_label, collapse_label]
            result["pairs"] += 1
            result["complete_pairs"] += int(predictions == [0, 1])
            result["collapse_correct"] += sum(int(label == donor) for donor, label in enumerate(collapse_predictions))
            result["collapse_ties"] += 2 * int(collapse_label is None)
            result["collapse_complete_pairs"] += int(collapse_predictions == [0, 1])
            result["detail"].append(dict(menu=menu, table_id=table_id, margins=margins,
                                         predictions=predictions, collapse_margin=collapse_margin,
                                         collapse_predictions=collapse_predictions))
    return result
