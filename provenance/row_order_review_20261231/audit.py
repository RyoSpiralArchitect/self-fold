"""Check literal report equality and count physical reads before alias expansion."""

from collections import Counter
import csv
import json

from experiments.relay_distillation import role_sources_panel as sources
from experiments.relay_distillation import role_sources_receipts as receipts
from experiments.relay_distillation import row_order_crossing as crossing
from experiments.relay_distillation import row_order_fresh as fresh
from experiments.relay_distillation import row_order_panel as panel
from experiments.relay_distillation.active_edit_panel import require


def exact(text, expected):
    """Include every character, including a final LF or CRLF."""
    return text == expected


def development():
    banks = receipts.banks()
    writer = panel.writers(banks, receipts.written(banks))
    with (panel.HERE / "writer.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    saved = {(row["id"], row["arm"]): int(row["exact"]) for row in rows}
    require(len(rows) == len(saved) == 4224, "Missing or duplicate development report")
    hits = 0
    for bank in banks.values():
        for case in bank["cases"]:
            rid = case["id"]
            for name, (_, shift, _) in panel.ARMS.items():
                target = panel.visible(case, case["mask"], shift)
                passed = exact(writer[rid][name]["text"], target)
                require(saved.pop((rid, name)) == passed, f"Literal match differs for {rid}, {name}")
                hits += passed
    require(not saved, "Development support")
    return hits


def evaluate():
    banks = fresh.panels()
    writer = fresh.written(banks)
    misses = Counter()
    measured = scheduled = generations = 0
    for bank, panel_data in banks.items():
        records = receipts.records(panel.HERE / "evaluate", bank)
        for case, record in zip(panel_data["cases"], records, strict=True):
            rid = case["id"]
            reports = writer[rid]["reports"]
            generations += len(reports)
            target = panel.visible(case, case["mask"], fresh.PRIMARY["next"][1])
            text = reports["next"]["text"]
            if not exact(text, target):
                misses[case["pair"], case["mask"], text.split(" ", 1)[0]] += 1
            aliases = crossing.representatives(crossing.materials(case, writer))
            require(record["id"] == rid and record["aliases"] == aliases, "Read alias changed")
            require(set(record["edits"]) == set(sources.OPS), "Missing command")
            for edit in record["edits"].values():
                cells = edit["cells"]
                require(set(cells) == set(aliases.values()), "Missing representative")
                require(all(len(cell["votes"]) == 8 for cell in cells.values()), "Missing judgment")
                measured += sum(len(cell["votes"]) for cell in cells.values())
                scheduled += sum(len(cells[key]["votes"]) for key in aliases.values())
    cost = dict(native_judgments=measured, nominal_judgments=scheduled,
                reused=scheduled - measured, generations=generations)
    expected = json.loads((panel.HERE / "fresh_writer.json").read_bytes())["cost"]
    require(cost == expected, "Physical and scheduled costs do not reconcile")
    return cost, misses


if __name__ == "__main__":
    print("Literal development matches", development(), "of 4224")
    counts, failures = evaluate()
    print(counts)
    print("Next-line misses by action pair, assignment and first word", failures)
