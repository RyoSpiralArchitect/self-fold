from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
exact_format = runpy.run_path(str(ROOT / "experiments/b_self_learning/scale_format.py"))["exact_format"]


def test_literal_audit_distinguishes_complete_fields_from_correctly_ordered_output():
    names = ("green tea", "black tea")
    rows = ["OFF/OFF = green tea", "OFF/ON = black tea", "ON/OFF = green tea",
            "ON/ON = black tea","default = black tea"]
    report = "\n".join(rows)
    assert exact_format(report, names)
    assert exact_format(report.upper().strip(), names)
    for extra in ("Here is the table:\n" + report, report + "\n" + rows[-1],
                  report.replace("black tea","black tea or green tea"), "```\n" + report + "\n```",
                  "\n".join(rows[:1]+rows[2:3]+rows[1:2]+rows[3:])):
        assert not exact_format(extra, names)


def test_receiver_reads_only_supplied_text_and_grades_edited_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments/b_self_learning"))
    receiver = runpy.run_path(str(ROOT / "experiments/b_self_learning/scale_receiver.py"))
    views = [{"id":str(d), "prompt":"SECRET SOURCE", "table_id":"0/5", "rotation":0,
              "default":d, "options":["ruby","opal"], "values":["ruby","opal","opal","ruby",("ruby","opal")[d]]} for d in (0,1)]
    raw = {"0":"emitted X", "1":"emitted Y"}
    examples = list(receiver["cases"](views, raw))
    assert len(examples) == 32
    for prompt, row in examples:
        assert "SECRET SOURCE" not in prompt
        if row["route"] == "generated":
            assert raw[row["id"]] in prompt
            assert "OFF/OFF = " not in prompt
        else:
            assert "OFF/OFF = ruby" in prompt
            assert f"default = {views[row['donor']]['values'][-1]}" in prompt
        target = row["donor"] if row["row"] == 3 else (0,1,1)[row["row"]]
        assert row["gold"] == (target ^ row["order"])
