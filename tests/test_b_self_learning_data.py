"""The paired self-label filter must never inspect the table's gold answers."""

from experiments.b_self_learning.data import _table_feedback, build_acquisition
from selffold.structured_report import report_text


def test_agreement_includes_stable_role_errors_and_rejects_ambiguous_or_conflicting_views():
    # Exchanging the orientation for both views still qualifies: orientation is never supplied.
    x = (0, 1, 0, 1)
    opposite = [(*x, 1), (*x, 0)]
    agreement = _table_feedback([opposite, opposite])
    assert agreement["eligible"] and agreement["targets"] == tuple(opposite)
    assert agreement["score"] == 0
    conflict = _table_feedback([opposite, opposite[::-1]])
    assert conflict["reason"] == "conflicting_admissible_views"
    assert conflict["score"] == 2 and conflict["targets"] is None
    absent = [(*x, None), (*x, None)]
    assert _table_feedback([absent, absent])["reason"] == "no_admissible_view"
    assert _table_feedback([opposite, absent])["targets"] == tuple(opposite)


def test_selection_is_blind_to_gold_and_does_not_copy_prompt_fields_into_self_targets():
    qs, reports = [], {}
    for menu in range(8):
        for table in range(6):
            for view in (0, 1):
                for donor in (0, 1):
                    tid = f"{menu}/{table}"
                    key = f"pool/{tid}/{view}/{donor}"
                    options = ["left road", "right road"]
                    values = [options[i] for i in (0, 1, 0, 1, 1-donor)]
                    qs.append(dict(id=key, table_id=tid, rotation=view, menu=menu,
                                   options=options, prompt="visible table"))
                    reports[key] = report_text(values)
    expected = build_acquisition(qs, reports)
    contaminated = [dict(q, values=["WRONG"]*5, rows=[None]*4, default="WRONG", bit="WRONG")
                    for q in qs]
    assert build_acquisition(contaminated[::-1], reports) == expected
    selected, audit = expected
    assert audit["choices"]["active"] == audit["choices"]["random"]
    for arm in selected.values():
        for wave, samples in arm.items():
            assert len(samples) == 16
            assert {r["menu"] // 4 + 1 for r in samples} == {wave}
            for a, b in zip(samples[::2], samples[1::2], strict=True):
                assert a["table_id"] == b["table_id"] and a["rotation"] == b["rotation"]
                assert a["values"][:4] == b["values"][:4]
                assert a["values"][4] != b["values"][4]
