from itertools import product

import numpy as np

from experiments.relay_distillation.factor_default_probe import (
    fit_fold,
    training_targets,
)
from experiments.relay_distillation.paired_boundary_probe import DISPLAYS, OPS


def test_training_target_names_and_roles_for_all_four_donor_clause_combinations():
    records = [dict(donor=d, clause=c) for d, c in product(range(2), repeat=2)]
    result = training_targets(records, list(range(4)))
    np.testing.assert_array_equal(result["last_name"], [+1, -1, -1, +1])
    np.testing.assert_array_equal(result["last_default"], [-1, +1, -1, +1])
    np.testing.assert_array_equal(result["direct"], [-1, -1, +1, +1])


def test_two_readouts_recover_default_without_test_labels_on_xor_features():
    grid = product(
        ("left", "right"), DISPLAYS, ("source", "faithful"), (0, 1), (0, 1), OPS
    )
    rows = [
        dict(
            index=i,
            state_sha256=str(i),
            table=t,
            menu=0,
            display=d,
            form=f,
            donor=b,
            clause=c,
            op=op,
        )
        for i, (t, d, f, b, c, op) in enumerate(grid)
    ]
    targets = training_targets(rows, list(range(len(rows))))
    x = np.column_stack([targets["last_name"], targets["last_default"]])
    grams = [(x @ x.T, 2)]
    result, fits = fit_fold(rows, grams, "right")
    assert [f["n_train"] for f in fits] == [8, 8, 32]
    assert len(result) == 96
    for r in result:
        assert r["table"] == r["held_table"] == "right"
        for name, role in (
            ("last_name", "last_default"),
            ("cross_clause_last_name", "last_default"),
            ("capture_last_name", "capture_last_default"),
        ):
            assert r[name] * r[role] * (2 * r["donor"] - 1) > 0
        assert abs(r["direct"]) < 1e-12
    # Falsifying test labels cannot change a stage-specific head's predictions.
    relabel = [
        r | {"donor": 1 - r["donor"], "clause": 1 - r["clause"]}
        if r["table"] == "right"
        else r
        for r in rows
    ]
    flipped, _ = fit_fold(relabel, grams, "right")
    for a, b in zip(result, flipped, strict=True):
        assert [a[k] for k in ("last_name", "last_default", "direct")] == [
            b[k] for k in ("last_name", "last_default", "direct")
        ]
