from experiments.relay_distillation import paired_endpoint_score as score
from experiments.relay_distillation.pilot_panel import gold, tables


def unit():
    table = tables("train")[0]
    rows = []
    for d in (0, 1):
        for r in range(4):
            for order in (0, 1):
                correct = gold(table, d, "set1", r, order)
                rows.append(
                    dict(
                        table=table["id"],
                        form="source_train1",
                        clause=0,
                        op="set1",
                        donor=d,
                        row=r,
                        order=order,
                        gold=correct,
                        margin=1 if correct == "A" else -1,
                    )
                )
    return rows


def test_joint_preservation_needs_both_donors_and_all_other_rows():
    rows = unit()
    metric = lambda: next(iter(score.edited_units(rows).values()))
    assert metric()["reversal"] and metric()["preserved"] and metric()["joint"]
    rows[0]["margin"] = 0
    assert metric()["reversal"] and not metric()["preserved"] and not metric()["joint"]
    rows = unit()
    rows[3]["margin"] *= -1
    assert metric()["preserved"] and not metric()["reversal"] and not metric()["joint"]


def test_gains_and_losses_preserve_physical_identity():
    assert score.paired_changes(
        {1: True, 2: False, 3: False, 4: True}, {1: False, 2: True, 3: False, 4: True}
    ) == {"count": 4, "both": 1, "gained": 1, "lost": 1, "neither": 1}


def test_development_screen_requires_preservation_and_independent_controls_on_both_displays():
    def route(joint, preserved, rank):
        return dict(
            joint_edits=joint,
            preserved_edits=preserved,
            joint_menu_ids=list(range(4)),
            joint_forms=["faithful", "source"],
            donors={"expected_in_both_orders": rank},
        )

    arms = dict(
        paired=route(16, 5, 20), independent=route(8, 5, 4), trained=route(0, 5, 4)
    )
    displays = dict(fitted=arms, reversed=arms)
    assert score.screening(displays)["development_pass"]
    displays["reversed"] = dict(arms, paired=route(16, 4, 20))
    assert score.screening(displays)["rank_signal_only"]
    displays["reversed"] = dict(arms, paired=route(16, 4, 19))
    assert not score.screening(displays)["rank_signal_only"]
