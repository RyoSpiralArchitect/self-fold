"""Paired, answer-order-corrected donor contrasts from closed inference observations."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

try:
    from .pilot_panel import tables
except ImportError:  # Also usable directly with the standard library.
    from pilot_panel import tables

ROUTES = ("teacher", "zero", "trained")
DISPLAYS = ("fitted", "reversed")


def summarize(units):
    """A unit is one table, input form, clause order and addressed row."""
    diffs = [delta for unit in units for delta in unit["target"]]
    selectivity = [unit["selectivity"] for unit in units]
    return dict(
        units=len(units),
        paired_queries=len(diffs),
        target_in_expected_direction=sum(x > 0 for x in diffs),
        target_equal=sum(x == 0 for x in diffs),
        target_in_opposite_direction=sum(x < 0 for x in diffs),
        mean_target_contrast=mean(diffs),
        median_target_contrast=median(diffs),
        expected_in_both_orders=sum(all(d > 0 for d in u["target"]) for u in units),
        correct_reversal_in_both_orders=sum(u["reversal"] for u in units),
        expected_in_both_without_correct_reversal=sum(
            all(d > 0 for d in u["target"]) and not u["reversal"] for u in units
        ),
        target_more_sensitive_than_untouched=sum(x > 0 for x in selectivity),
        target_equal_to_untouched=sum(x == 0 for x in selectivity),
        target_less_sensitive_than_untouched=sum(x < 0 for x in selectivity),
        mean_target_minus_untouched=mean(selectivity),
        median_target_minus_untouched=median(selectivity),
    )


def contrast(pairs, target):
    # For option order 1 the first physical action corresponds to the B label.
    row_diffs = []
    for row in range(4):
        row_diffs.append(
            [
                (pairs[0, row, o] - pairs[1, row, o]) * (1 if o == 0 else -1)
                for o in (0, 1)
            ]
        )
    at_target = row_diffs[target]
    preserved = [
        delta for row, diffs in enumerate(row_diffs) if row != target for delta in diffs
    ]
    reversal = all(
        (pairs[donor, target, o] > 0 if donor == o else pairs[donor, target, o] < 0)
        for donor in (0, 1)
        for o in (0, 1)
    )
    return dict(
        target=at_target,
        selectivity=mean(at_target) - mean(preserved),
        reversal=reversal,
    )


def read_closed_route(root, route):
    directory = root / route
    closure = json.loads((directory / "closed.json").read_text())
    if closure["route"] != route or closure["count"] != 12288:
        raise ValueError(f"Unexpected closed route {route}")
    manifest = closure["files"]
    expected = {str(p.relative_to(directory)) for p in directory.glob("*/*.jsonl")}
    if len(expected) != 256 or expected != set(manifest):
        raise ValueError(f"Incomplete observations for {route}")
    lookup = {}
    for name, digest in manifest.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Hash mismatch {name}")
        rows = [json.loads(line) for line in data.splitlines()]
        if len(rows) != 48:
            raise ValueError(f"Expected 48 observations in {name}")
        for r in rows:
            if r["op"] in ("pre", "noop"):
                continue
            if r["display"] != Path(name).parent.name or r["route"] != route:
                raise ValueError(f"Mismatched identity {name}")
            key = (
                r["table"],
                r["display"],
                r["form"],
                r["clause"],
                r["op"],
                r["donor"],
                r["row"],
                r["order"],
            )
            if key in lookup or r["margin"] != r["a"] - r["b"]:
                raise ValueError(f"Invalid margin or duplicate {key}")
            lookup[key] = r["margin"]
    if len(lookup) != 8192:
        raise ValueError(
            f"Expected 8,192 individual edited-state reads per route, got {len(lookup)}"
        )
    return lookup


def analyze(root):
    bank = tables("train")
    results = {}
    for route in ROUTES:
        lookup = read_closed_route(root, route)
        per_display = {}
        for display in DISPLAYS:
            units = []
            for t in bank:
                for kind in ("source", "faithful"):
                    family = f"{kind}_train{1 + t['menu'] % 2}"
                    for clause in (0, 1):
                        for target in range(4):
                            state = (t["id"], display, family, clause, f"set{target}")
                            pairs = {
                                (d, r, o): lookup[(*state, d, r, o)]
                                for d in (0, 1)
                                for r in range(4)
                                for o in (0, 1)
                            }
                            units.append(
                                dict(
                                    form=kind, menu=t["menu"], **contrast(pairs, target)
                                )
                            )
            subsets = {
                "all16": units,
                "additional12": [u for u in units if u["menu"] >= 2],
                "original4": [u for u in units if u["menu"] < 2],
            }
            per_display[display] = {
                name: dict(
                    all=summarize(us),
                    by_form={
                        f: summarize([u for u in us if u["form"] == f])
                        for f in ("source", "faithful")
                    },
                )
                for name, us in subsets.items()
            }
            per_display[display]["menus"] = {
                str(i): summarize([u for u in units if u["menu"] == i])
                for i in range(8)
            }
        results[route] = per_display
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = (
        json.dumps(analyze(args.evaluation), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    if args.output.exists():
        if args.output.read_text() != data:
            raise ValueError("Output differs from archived diagnostic")
    else:
        args.output.write_text(data)
