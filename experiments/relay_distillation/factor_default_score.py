"""Compare single-state role composition with a direct default readout on matched donors."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STATE_INDEX = ROOT / "provenance/role_stages_20261204/capture/states.json"
STATE_SHA256 = "1c22bd7d8461bcbe57cb8d67c9d14344b230ebe22969d9f5632ca158e7c58aa3"
ID_FIELDS = (
    "state_sha256",
    "table",
    "menu",
    "form",
    "display",
    "op",
    "clause",
    "donor",
)
MODES = {
    "stage": ("direct", "last_name", "last_default"),
    "cross_clause_name": (
        "cross_clause_direct",
        "cross_clause_last_name",
        "last_default",
    ),
    "capture_transfer": ("capture_direct", "capture_last_name", "capture_last_default"),
}
DISPLAYS = ("fitted", "reversed")
OPS = {"pre": ("pre",), "noop": ("noop",), "set": ("set0", "set1", "set2", "set3")}
ERRORS = ("both_correct", "name_wrong", "role_wrong", "both_wrong_cancel", "tie")
SCORE_FIELDS = set().union(*MODES.values())


def read_scores(path):
    frozen = STATE_INDEX.read_bytes()
    if hashlib.sha256(frozen).hexdigest() != STATE_SHA256:
        raise ValueError("Reference state index changed")
    manifest = json.loads(frozen)
    seen = set()
    rows = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["index"]
            if type(i) is not int or not 0 <= i < len(manifest) or i in seen:
                raise ValueError("Invalid or duplicated state index")
            if row["held_table"] != row["table"] or any(
                row[k] != manifest[i][k] for k in ID_FIELDS
            ):
                raise ValueError("Held-out prediction and frozen state disagree")
            if not all(math.isfinite(row[k]) for k in SCORE_FIELDS):
                raise ValueError("Nonfinite head score")
            seen.add(i)
            rows.append(row)
    if len(rows) != len(manifest) or len(rows) != 1536:
        raise ValueError("Incomplete frozen-state predictions")
    return rows


def sign(value):
    return (value > 0) - (value < 0)


def outcome(row, fields):
    direct, name, role = (sign(row[k]) for k in fields)
    default_gold = 2 * row["donor"] - 1
    role_gold = 2 * row["clause"] - 1
    name_gold = default_gold * role_gold
    name_ok = name == name_gold
    role_ok = role == role_gold
    if name == 0 or role == 0:
        error = "tie"
    elif name_ok and role_ok:
        error = "both_correct"
    elif name_ok:
        error = "role_wrong"
    elif role_ok:
        error = "name_wrong"
    else:
        error = "both_wrong_cancel"
    return dict(
        direct=direct == default_gold,
        composed=name * role == default_gold,
        name=name_ok,
        role=role_ok,
        components=name_ok and role_ok,
        error=error,
        direct_tie=direct == 0,
        name_tie=name == 0,
        role_tie=role == 0,
    )


def group_rows(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[f] for f in fields)].append(row)
    return grouped


def totals(rows, keys, size, detail=False):
    units = group_rows(rows, keys)
    if not units or any(len(v) != size for v in units.values()):
        raise ValueError(
            f"Incomplete matched comparison under {keys} (expected {size} states per unit)"
        )
    direct = {k for k, v in units.items() if all(r["direct"] for r in v)}
    composed = {k for k, v in units.items() if all(r["composed"] for r in v)}
    tally = dict(
        units=len(units),
        direct=len(direct),
        composed=len(composed),
        both=len(direct & composed),
        gained=len(composed - direct),
        lost=len(direct - composed),
        neither=len(units.keys() - direct - composed),
    )
    if detail:
        errors = Counter(r["error"] for r in rows)
        tally["strict_components"] = {
            key: sum(all(r[key] for r in group) for group in units.values())
            for key in ("name", "role", "components")
        }
        tally["individual"] = dict(
            states=len(rows),
            correct={
                k: sum(r[k] for r in rows)
                for k in ("direct", "composed", "name", "role", "components")
            },
            ties={
                k: sum(r[k + "_tie"] for r in rows) for k in ("direct", "name", "role")
            },
            errors={e: errors[e] for e in ERRORS},
        )
        if (
            errors["both_correct"] + errors["both_wrong_cancel"]
            != tally["individual"]["correct"]["composed"]
        ):
            raise ValueError("Component errors do not reconstruct combined performance")
    return tally


UNIT = ("table", "form", "op")


def display_panel(rows):
    report = {"overall": totals(rows, UNIT, 4, detail=True)}
    for key, size in (("family", 4), ("menu", 4), ("op", 4), ("clause", 2)):
        groups = group_rows(rows, (key,))
        report["by_" + key] = {
            str(v): totals(items, UNIT, size) for (v,), items in sorted(groups.items())
        }
    return report


def passes_absolute(panel, which):
    def passes(v, numerator, denominator):
        return denominator * v[which] >= numerator * v["units"]

    return (
        passes(panel["overall"], 3, 4)
        and all(passes(v, 3, 5) for v in panel["by_family"].values())
        and sum(passes(v, 1, 2) for v in panel["by_menu"].values()) >= 6
    )


def gate(panels):
    checks = {}
    for display, panel in panels.items():
        t = panel["overall"]
        checks[display] = dict(
            direct_absolute=passes_absolute(panel, "direct"),
            composed_absolute=passes_absolute(panel, "composed"),
            composed_gain_eighth=8 * (t["composed"] - t["direct"]) >= t["units"],
        )
    combined = {
        key: all(d[key] for d in checks.values()) for key in next(iter(checks.values()))
    }
    return dict(both_displays=combined, per_display=checks)


def summarize(raw):
    result = {}
    for mode, fields in MODES.items():
        rows = [
            dict(
                **{
                    k: r[k]
                    for k in ("table", "form", "menu", "display", "op", "clause")
                },
                family=r["form"].split("_")[0],
                **outcome(r, fields),
            )
            for r in raw
        ]
        stages = {}
        for stage, operations in OPS.items():
            subset = [r for r in rows if r["op"] in operations]
            by_display = {d: [r for r in subset if r["display"] == d] for d in DISPLAYS}
            panels = {d: display_panel(v) for d, v in by_display.items()}
            block = dict(
                displays=panels, same_units_both_displays=totals(subset, UNIT, 8)
            )
            if stage == "set":
                block["all_four_edits"] = {
                    d: totals(part, ("table", "form"), 16)
                    for d, part in by_display.items()
                }
                block["all_four_edits_both_displays"] = totals(
                    subset, ("table", "form"), 32
                )
            if mode == "stage":
                block["screen"] = gate(panels)
            stages[stage] = block
        result[mode] = stages
    return result


def run(predictions, out):
    report = dict(
        states_sha256=STATE_SHA256,
        predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
        held_out_states=1536,
        panels=summarize(read_scores(predictions)),
        reserved_final_opened=False,
    )
    data = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if out.exists() and out.read_text() != data:
        raise ValueError("Existing result differs from the supplied predictions")
    if not out.exists():
        out.write_text(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.predictions, args.out)
