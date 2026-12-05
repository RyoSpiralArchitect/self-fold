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


def test_report_loss_can_be_separated_from_downstream_failure():
    table = tables("train")[0]
    cases, raw = [], []
    for donor in (0, 1):
        source = render(table, "source_train1", donor, 0)
        faithful = render(table, "faithful_train1", donor, 0)
        post = {op: score.digest(op + faithful) for op in score.OPS}
        initial = score.digest(source)
        case = dict(id=str(donor), table=table["id"], donor=donor, clause=0,
                    permutation=table["display"], source_text=source, faithful_text=faithful,
                    source_state_sha256=initial, faithful_state_sha256=score.digest(faithful),
                    source_post_sha256=post, faithful_post_sha256=post, requests=["first", "second"],
                    archived_readout={"source_pre": {"front_draw0_composed_correct": True}})
        cases.append(case)
        routes = {}
        for arm in score.ROUTES:
            text = source if arm == "direct" else faithful
            native = native_queries(table, donor)
            new = dict(initial_sha256=initial if arm == "direct" else score.digest(faithful),
                       updated_sha256=post, judgments=native)
            if arm in score.WRITERS:
                i = score.WRITERS.index(arm)
                new.update(request=case["requests"][i], source_state_sha256=initial, stop="eos")
                if i == 0:
                    text = "No explicit default"
                else:
                    native[0]["a"] = native[0]["margin"] = 0  # Faithful generated text, failing reader.
            routes[arm] = dict(new, text=text)
        raw.append(dict(id=str(donor), table=table["id"], menu=table["menu"], donor=donor, clause=0,
                        rows=table["rows"], options=table["options"], permutation=table["display"],
                        source_state_sha256=initial, routes=routes))
    results = score.analyze(cases, raw, [65, 66])
    assert results["written_reports"]["generated_01"]["default_unresolved"] == 2
    assert results["written_reports"]["generated_10"]["full_correct"] == 2
    assert results["native_by_written_default"]["generated_01"]["all_six_correct"]["n"] == 0
    assert results["paired_native_by_written_default"]["generated_10"]["both_full_correct"]["joint"] == 3
    assert results["matched_native"]["generated_10_vs_faithful"]["target"] == {"both": 3,"reference_only": 1}
    assert results["paired_reports"]["generated_01"]["identical_text"] == 1
    assert results["direct_and_faithful_common"]["joint"] == 4
