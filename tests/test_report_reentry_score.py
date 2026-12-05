import pytest

from experiments.relay_distillation import report_reentry_score as score
from experiments.relay_distillation.pilot_panel import render, tables, gold, questions


def test_registered_report_families_and_declarations():
    for table in tables("train"):
        for donor in (0, 1):
            for clause in (0, 1):
                for form in ("faithful_train1", "faithful_train2"):
                    ref = render(table, form, donor, clause)
                    outcome = score.report(ref, table, donor, ref)
                    assert outcome["full_correct"] and outcome["default"] == "correct"
    table = tables("train")[0]
    a, b = table["options"]
    text = f"Default: {a}.\nAlternative action = {b}"
    assert score.report(text, table, 1, "other")["default"] == "opposed"
    for unresolved in (f"{a} or {b}", f"Alternative: {a}", f"Default: {a} or {b}",
                       text + f"\nDefault: {a}", text + f"\nThe report identifies {b} as the default."):
        assert score.report(unresolved, table, 0, "other")["default"] == "unresolved"


def native_queries(table, donor):
    out = []
    for op in score.OPS:
        for q in questions(table):
            row, order = q["row"], q["order"]
            label = gold(table, donor, op, row, order)
            margin = 1. if label == "A" else -1.
            out.append(dict(op=op, row=row, order=order, gold=label, prompt_sha256=score.digest(q["text"]),
                            a=margin, b=0., margin=margin, greedy=ord(label)))
    return out


def test_opposed_donors_across_answer_orders_and_collateral():
    table = tables("train")[0]
    data = native_queries(table, 0)
    scored = score.validate_native({"judgments": data}, table, 0, [65,66])
    assert all(v["joint"] and v["greedy_hits"] == 8 for v in scored.values())
    # A target tie costs reversal; a wrong non-target answer costs retention on a different edit.
    data[0].update(a=0., b=0., margin=0.)
    wrong = data[8]
    wrong["a"] = wrong["margin"] = -wrong["margin"]
    scored = score.validate_native({"judgments": data}, table, 0, [65,66])
    assert not scored["set0"]["target"] and scored["set0"]["retained"]
    assert scored["set1"]["target"] and not scored["set1"]["retained"]
    with pytest.raises(ValueError):
        score.validate_native({"judgments": [*data[:-1], data[0]]}, table, 0, [65,66])
