import numpy as np

from experiments.relay_distillation.paired_boundary_probe import (
    DISPLAYS,
    OPS,
    REGULARIZATION,
    RMS_FLOOR,
    aggregate,
    controls,
    fold_scores,
    ridge_scores,
)


def test_gram_score_matches_primal_absolute_ridge_with_training_only_statistics():
    rng = np.random.default_rng(71)
    raw = [rng.normal(size=(14, 7)) + 21, rng.normal(size=(14, 3)) / 7 - 3]
    train = [0, 2, 3, 5, 7, 8, 9]
    labels = np.array([-1, 1, -1, -1, 1, -1, 1])
    centered = []
    for x in raw:
        z = x - x[train].mean(axis=0)
        rms = max(np.sqrt(np.mean(z[train] ** 2)), RMS_FLOOR)
        centered.append(z / rms)
    inputs = np.hstack(centered)
    fitted = inputs[train]
    lam = REGULARIZATION * np.sum(fitted**2) / len(train)
    w = np.linalg.solve(
        fitted.T @ fitted + lam * np.eye(inputs.shape[1]),
        fitted.T @ (labels - labels.mean()),
    )
    expected = inputs @ w + labels.mean()
    actual = ridge_scores([(x @ x.T, x.shape[1]) for x in raw], train, labels)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    # A large value in another held-out state cannot alter test row 1.
    for x in raw:
        x[-1] *= 2500
    after = ridge_scores([(x @ x.T, x.shape[1]) for x in raw], train, labels)
    np.testing.assert_allclose(actual[1], after[1], rtol=1e-10, atol=1e-10)


def test_end_to_end_synthetic_menu_table_split_strict_scores_and_erasure():
    rows = [
        dict(table=t, menu=0, display=d, form=f, donor=b, clause=c, op=o)
        for t in ("left", "right")
        for d in DISPLAYS
        for f in ("source_train1", "faithful_train1")
        for b in (0, 1)
        for c in (0, 1)
        for o in OPS
    ]
    x = np.array([[r["donor"] * 2 - 1, r["clause"] * 2 - 1] for r in rows], dtype=float)
    predictions = []
    for held in ("left", "right"):
        fold = fold_scores(rows, [(x @ x.T, x.shape[1])], held)
        for r in fold:
            assert (r["table"] == held) == (r["split"] == "test")
            assert r["split"] == "test" or r["display"] == "fitted"
        predictions.extend(fold)
    predictions.extend(list(controls(predictions)))
    result = aggregate(predictions)
    for d in DISPLAYS:
        for method in ("stage", "capture_reader", "cross_clause", "clause_order"):
            panel = result["panels"][method]["test"][d]["set"]["overall"]
            assert panel["strict"] == panel["units"] == 16
            assert panel["correct"] == panel["states"] == 64
        for method in ("last_mention", "erased_pair"):
            panel = result["panels"][method]["test"][d]["set"]["overall"]
            assert panel["strict"] == 0
        assert (
            result["panels"]["last_mention"]["test"][d]["pre"]["by_clause"]["0"][
                "correct"
            ]
            == 0
        )
        assert (
            result["panels"]["last_mention"]["test"][d]["pre"]["by_clause"]["1"][
                "correct"
            ]
            == 8
        )


def test_zero_variation_thresholds_are_genuine_ties():
    gram = np.ones((8, 8))
    np.testing.assert_array_equal(ridge_scores([(gram, 1)], [0, 1], [-1, 1]), 0)


def test_screen_requires_all_three_predeclared_conditions():
    from experiments.relay_distillation.paired_boundary_probe import screen

    def unit(count, total):
        return {"strict": count, "units": total}

    panel = dict(
        overall=unit(24, 32),
        by_menu={str(i): unit(2 if i < 6 else 1, 4) for i in range(8)},
        by_form={"source": unit(10, 16), "faithful": unit(14, 16)},
    )
    assert screen(panel)["passes"]
    panel["overall"] = unit(23, 32)
    assert not screen(panel)["passes"]
    panel["overall"] = unit(24, 32)
    panel["by_form"]["source"] = unit(9, 16)
    assert not screen(panel)["passes"]
    panel["by_form"]["source"] = unit(10, 16)
    panel["by_menu"]["0"] = unit(1, 4)
    assert not screen(panel)["passes"]
