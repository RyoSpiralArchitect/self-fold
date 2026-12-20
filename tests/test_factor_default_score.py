from experiments.relay_distillation.factor_default_score import (
    MODES,
    gate,
    outcome,
    totals,
)


def test_ties_and_two_wrong_components_are_distinct():
    def observed(name, role, clause=1, donor=0):
        return outcome(
            dict(
                last_name=name, last_default=role, direct=-1, clause=clause, donor=donor
            ),
            MODES["stage"],
        )

    assert observed(-1, 1)["error"] == "both_correct"
    assert observed(1, -1)["error"] == "both_wrong_cancel"
    assert observed(1, -1)["composed"]
    assert observed(1, 1)["error"] == "name_wrong"
    assert observed(-1, -1)["error"] == "role_wrong"
    assert not observed(0, -1)["composed"]
    assert observed(0, -1)["error"] == "tie"
    assert observed(1, -1, clause=0)["components"]


def test_strict_unit_uses_all_states_and_reports_matched_switches():
    rows = [
        dict(table=i, direct=d or j > 0, composed=c or j > 0)
        for i, (d, c) in enumerate(
            ((True, True), (False, True), (True, False), (False, False))
        )
        for j in range(4)
    ]
    assert totals(rows, ("table",), 4) == dict(
        units=4, direct=2, composed=2, both=1, gained=1, lost=1, neither=1
    )


def test_relative_and_absolute_conditions_can_diverge_on_one_display():
    def panel(comp):
        return {
            "overall": dict(units=32, direct=20, composed=comp),
            "by_family": {i: dict(units=16, direct=10, composed=12) for i in range(2)},
            "by_menu": {i: dict(units=4, direct=2, composed=3) for i in range(8)},
        }

    ok = gate({"fitted": panel(24), "reversed": panel(24)})
    assert ok["both_displays"] == dict(
        direct_absolute=False, composed_absolute=True, composed_gain_eighth=True
    )
    assert not gate({"fitted": panel(24), "reversed": panel(23)})["both_displays"][
        "composed_gain_eighth"
    ]
