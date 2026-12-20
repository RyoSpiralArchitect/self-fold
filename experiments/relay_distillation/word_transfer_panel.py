"""Build the fixed development tables for the instruction-word transfer test."""

from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

from experiments.relay_distillation.pilot_panel import MENUS, WORLDS
from provenance.report_boundary_20261205.prefix.audit_semantics import read_literal


ROOT = Path(__file__).resolve().parents[2]
PRIOR_PANEL = ROOT / "provenance/address_token_20261208/panel.json"
PRIOR_SHA = "6227cb5a48d29ffaadb0d187e4199cab4f7d584ce61d02626a32054bfd3c1205"
FRESH_OPTIONS = (
    ("brass keys", "steel keys"),
    ("red flags", "blue flags"),
    ("black pens", "white pens"),
    ("glass jars", "clay jars"),
)
DISPLAY = (2, 0, 1, 3)
DESTINATIONS = ("set0", "set2", "set3")


def render(rows, options, donor, clause):
    lines = [f"{options[rows[row]]} applies at {WORLDS[row]}." for row in DISPLAY]
    roles = [f"{options[donor]} is the default.", f"{options[1 - donor]} is the alternative."]
    return "\n".join([*lines, *(reversed(roles) if clause else roles)])


def build(menus=FRESH_OPTIONS, destinations=DESTINATIONS):
    archive = PRIOR_PANEL.read_bytes()
    if sha256(archive).hexdigest() != PRIOR_SHA:
        raise ValueError("Changed comparison panel")
    prior = json.loads(archive)["cases"]
    example = next(case for case in prior if case["id"] == "train-3-03-p0-c1-d0")
    if render(example["rows"], example["options"], example["donor"], example["clause"]) != example["text"]:
        raise ValueError("Archived ribbon report does not match the selected layout")

    names = {name for pair in menus for name in pair}
    archive_names = {name for case in prior for name in case["options"]}
    if len(names) != 8 or names.intersection(archive_names.union(*MENUS)):
        raise ValueError("Action-name overlap with an earlier menu")
    prior_ids = {case["table"] for case in prior}
    cases = []
    for options, positions in product(menus, combinations(range(4), 2)):
        mask = sum(1 << i for i in positions)
        rows = [(mask >> i) & 1 for i in range(4)]
        menu = options[0].split()[-1]
        table = f"word-transfer-{menu}-{mask:02d}"
        if table in prior_ids:
            raise ValueError("Table ID reused")
        for clause, donor in product(range(2), repeat=2):
            prefix = f"{table}-c{clause}"
            text = render(rows, options, donor, clause)
            case = dict(
                id=f"{prefix}-d{donor}", partner_id=f"{prefix}-d{1 - donor}",
                table=table, menu=menu, menu_order=0, display=list(DISPLAY),
                mask=mask, rows=rows, worlds=list(WORLDS), options=list(options),
                clause=clause, donor=donor, text=text, text_sha256=sha256(text.encode()).hexdigest(),
            )
            actual, framing = read_literal(case, text)
            target = dict(zip(WORLDS, rows, strict=True), default=donor, alternative=1 - donor)
            if actual != target or framing or len(text.splitlines()) != 6:
                raise ValueError(f"Incorrect constructed report: {case['id']}")
            cases.append(case)

    unique_reports = {case["text_sha256"] for case in cases}
    if (len(cases) != 96 or len(unique_reports) != len(cases)
            or unique_reports.intersection(case["text_sha256"] for case in prior)):
        raise ValueError("Duplicate or missing report")
    return dict(
        cases=cases, menus=menus, row_display=DISPLAY, destination_operations=destinations,
        source_operations=[f"set{i}" for i in range(4)], prior_panel_sha256=PRIOR_SHA,
        clause_orders=["default then alternative", "alternative then default"],
        report_origin="Constructed six-line reports in the archived ribbon report layout",
    )


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, indent=2))
