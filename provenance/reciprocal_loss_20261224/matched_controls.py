"""Post-review feasibility audit on training reports only. No assignment or fitting."""

from itertools import permutations
from math import comb

from experiments.relay_distillation import reciprocal_loss_panel as panel

from .tables import export, require


def controls():
    units, cases, _ = panel.collect(panel.ACQUISITION)
    allowed = {panel.identify(unit) for unit in units}
    for fit, ids in sorted(panel.specifications()["fits"].items()):
        reports = {uid.rsplit(":", 2)[0] for uid in ids}
        require(len(reports) == 6 and set(ids) <= allowed, fit)
        if any(f"{context}:set1:set3" not in ids for context in reports):
            continue
        counts = {3: 0, 12: 0}
        for context in reports:
            rid, display = context.rsplit(":", 1)
            case = cases[rid, int(display)]
            rows = case["rows"]
            require(rows[1] != rows[2] == rows[3] and case["mask"] in counts, context)
            require(f"{context}:set3:set1" in ids, context)
            if all(f"{context}:set{i}:set{j}" in allowed for i, j in permutations((1, 2, 3), 2)):
                counts[case["mask"]] += 1
        n = sum(counts.values())
        yield dict(fit=fit, eligible_reports=n, mask3=counts[3], mask12=counts[12],
                   two_report_choices=comb(n, 2), one_per_mask=counts[3] * counts[12])


if __name__ == "__main__":
    export("matched_controls.csv", list(controls()))
