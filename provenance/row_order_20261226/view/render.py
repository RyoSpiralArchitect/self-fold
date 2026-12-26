"""Build a single offline Japanese inspection tool from verified local study records."""
import argparse
import csv
import json
from pathlib import Path

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v, row_order_panel as q
from experiments.relay_distillation import row_order_crossing as x, row_order_fresh as f
from experiments.relay_distillation.active_edit_panel import read, require

HERE = Path(__file__).resolve().parent


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")


def writer():
    banks = r.banks()
    reports = q.writers(banks, r.written(banks))
    panel, options = {}, {}
    for bank in banks.values():
        for case in bank["cases"]:
            options[case["menu"]] = case["options"]
            identity = ".".join(str(case[k]) for k in ("menu", "mask", "clause"))
            owner = panel.setdefault(identity, {})
            owner[case["donor"]] = {a: record["text"] for a, record in reports[case["id"]].items()}
    require(len(panel) == 192 and all(len(entry) == 2 for entry in panel.values()), "Missing writer examples")
    return dict(cases=panel, options=options, arms=q.ARMS, scores=read(q.HERE/"writer.json"),
                lines=read(q.HERE/"first_line.json"), history=read(q.HERE/"history.json")["groups"])


def reader():
    return dict(scores=read(q.HERE/"reader.json"), intersection=read(q.HERE/"intersection.json"),
                position=read(q.HERE/"read_first_name.json"), witness=read(q.HERE/"read_witness.json"),
                ceilings=read(q.HERE/"read_compatibility.json"))


def fresh():
    banks = f.panels()
    written = f.written(banks)
    reads = x.verified(banks, written)
    picks = read(q.HERE/"fresh_choices.json")["predictions"]
    detail = {}
    for bank in banks.values():
        for case in bank["cases"]:
            record = written[case["id"]]["reports"]
            answers = []
            for op in p.OPS:
                items = reads[case["id"]][op]
                answers.append({name: "".join("?" if a is None else str(a)
                                              for a in v.answers(cell["votes"]))
                                for name, cell in items.items()})
            detail[case["id"]] = dict(choice=picks[case["id"]]["cue"], reasons=picks[case["id"]]["reasons"],
                                      texts={a: record[a]["text"] for a in f.PRIMARY}, answers=answers)
    with (q.HERE/"fresh_pairs.csv").open(newline="") as stream:
        flags = list(csv.DictReader(stream))
    keys = [(s["noun"], s["adjectives"], int(s["mask"]), int(s["clause"]), int(s["j"])) for s in flags]
    grid = {".".join(map(str, key)): {name: s[name] == "True" for name in x.FORMATS}
            for key, s in zip(keys, flags, strict=True)}
    with (q.HERE/"selected_pairs.csv").open(newline="") as stream:
        for line in csv.DictReader(stream):
            key = ".".join(line[k] for k in ("noun", "adjectives", "mask", "clause", "j"))
            grid[key]["cue"] = line["cue"] == "True"
    require(len(grid) == 1152 and all("cue" in row for row in grid.values()), "Incomplete panel")
    with (q.HERE/"stability_units.csv").open(newline="") as stream:
        units = {s["unit"]: s for s in csv.DictReader(stream) if s["route"] == "reset"}
    with (q.HERE/"stability_screens.csv").open(newline="") as stream:
        screens = {s["subset"]: s for s in csv.DictReader(stream)
                   if s["route"] == "reset" and s["check"] == "consistent"}
    with (q.HERE/"stability.csv").open(newline="") as stream:
        example = next(s for s in csv.DictReader(stream)
                       if s["route"] == "reset" and s["j"] == "2" and s["exact"] == "1"
                       and s["kept"] == "48" and s["choices"][::2] == "00110011" and s["target"] == "0")
    label = example["table"]+"-c"+example["clause"]+"-d0"
    key = next(s for panel in banks.values() for s in panel["cases"] if s["id"] == label)
    switched = ".".join([key["menu"], key["pair"], example["mask"], example["clause"], example["j"]])
    require(switched in grid and len(units) == 4 and len(screens) == 7, "Missing comparison")
    return dict(nouns=[w for block in f.NOUNS.values() for w in block], adjectives=f.PAIR_NAMES,
                motion=read(q.HERE/"stability_motion.json"), units=units, screens=screens, switched=switched,
                writer=read(q.HERE/"fresh_writer.json"), result=read(q.HERE/"fresh_reader.json"),
                selected=read(q.HERE/"selected_reading.json"), choices=read(q.HERE/"fresh_selected_writing.json"),
                disagreement=read(q.HERE/"disagreement.json"), trade=read(q.HERE/"tradeoff.json"),
                cost=read(q.HERE/"fresh_request_cost.json"), ceilings=read(q.HERE/"evaluate_compatibility.json"),
                grid=grid, cases=detail)


def render(stage, out):
    payload = dict(writer=writer())
    if stage != "write":
        payload["reader"] = reader()
    if stage == "all":
        payload["fresh"] = fresh()
    page = (HERE/"page.html").read_text()
    script = (HERE/"page.js").read_text()
    require("</script" not in script and page.count("/*SOURCE*/") == page.count("/*PAYLOAD*/") == 1,
            "Unexpected script marker")
    final = page.replace("/*SOURCE*/", script).replace("/*PAYLOAD*/", compact(payload))
    if out.exists():
        require(out.read_text() == final, "Choose a new export path")
    else:
        out.write_text(final)
    print(out.name, r.sha(final.encode()), len(final.encode()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("write", "read", "all"))
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    render(args.stage, args.out)
