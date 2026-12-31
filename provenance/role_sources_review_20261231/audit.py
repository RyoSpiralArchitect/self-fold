"""Recount all supplier switches by noun and disambiguate signed crossings."""

import csv
from io import StringIO
from pathlib import Path

from experiments.relay_distillation import role_sources_cross as cross
from experiments.relay_distillation import role_sources_panel as p
from experiments.relay_distillation import role_sources_receipts as receipts
from experiments.relay_distillation import role_sources_routes as routes
from experiments.relay_distillation import role_sources_score_b as scoring
from experiments.relay_distillation import role_sources_units as u
from provenance.role_sources_20261226 import reversal

HERE = Path(__file__).resolve().parent


def metrics(counts):
    """Flatten the two arms and their paired gains and losses into one CSV row."""
    groups = {arm: counts[arm] for arm in p.GAINS}
    groups.update(counts["paired"])
    return {f"{group}_{key}": value
            for group, values in groups.items() for key, value in values.items()}


def noun_counts(units, original):
    """Emit every cell, including nouns with zero passes, in the frozen panel order."""
    keys = set(units["rows"]["copy"])
    p.require(units.keys() == original.keys() and len(keys) == 2304, "Missing switch cells")
    subsets = {name: subset for name, subset in u.strata(keys) if name in u.NOUNS}
    p.require(len(subsets) == 16 and all(len(s) == 144 for s in subsets.values()), "Unbalanced noun panel")
    for label, arms in units.items():
        p.require(all(set(arm) == keys for arm in arms.values()), "Unmatched switches")
        rows = {}
        for noun, subset in subsets.items():
            counts = {arm: reversal.count(arms[arm], subset) for arm in p.GAINS}
            counts["paired"] = u.compare(arms["copy"], arms["four"], subset)
            if noun in original[label]:
                p.require(counts == original[label][noun], f"Original count changed for {noun}")
            rows[noun] = metrics(counts)
        for name in ("all", "half1", "half2"):
            expected = metrics(original[label][name])
            group = [row for noun, row in rows.items()
                     if name == "all" or name == f"half{u.HALF[noun]}"]
            p.require({k: sum(row[k] for row in group) for k in group[0]} == expected,
                      f"Noun totals differ for {label} {name}")
        for noun, row in rows.items():
            yield {"condition": label, "noun": noun, **row}


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def strict_ids(crossed, hidden_visible, twins):
    """Reject either direction passing on the state-only control under the swapped scoring key."""
    return [list(k) for k in map(tuple, crossed)
            if not hidden_visible[k].complete and not hidden_visible[twins[k]].complete]


def signed_ids(scores, twins):
    archive = p.read(p.HERE / "crossed_reports.json")
    controls = p.read(p.HERE / "readout.json")["cooperation"]
    hidden = scores["P.none.visible"]
    result = {}
    for mode in routes.FOUR:
        witness = controls[mode + ".late"]["witness"]
        crossed = witness["crossed_ids"]
        p.require(crossed == archive[mode]["signed_strict_ids"], "Legacy crossing IDs differ")
        strict = strict_ids(crossed, hidden, twins)
        p.require(len(strict) == witness["crossed_strict"]["total"], "Strict control mismatch")
        result[mode] = dict(signed_crossed_ids=crossed, signed_strict_ids=strict)
    return dict(hidden_visible_passes=sum(x.complete for x in hidden.values()), n=len(hidden), modes=result)


def main():
    panels = receipts.banks()
    values = reversal.units(cross.verified(panels))
    rows = list(noun_counts(values, p.read(p.HERE / "reversal.json")))
    path = HERE / "nouns.csv"
    data = render(rows).encode("utf-8")
    p.require(path.read_bytes() == data, "Saved noun counts differ")
    written = receipts.written(panels)
    raw = routes.verified(panels, written)
    scores, twins, _ = scoring.outcomes(panels, written, raw)
    p.require(p.read(HERE / "signed.json") == signed_ids(scores, twins), "Saved crossing IDs differ")
    print(len(rows), "noun cells checked against both halves and the full panel")
    for row in rows:
        if row["condition"] == "both_tables":
            print(row["noun"], row["four_complete"], row["four_matched_orders"])


if __name__ == "__main__":
    main()
