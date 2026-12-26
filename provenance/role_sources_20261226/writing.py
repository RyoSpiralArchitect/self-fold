"""Descriptive limits set by the reports, independent of any post-edit read."""

from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_reports as reports, role_sources_routes as routes
from experiments.relay_distillation import role_sources_units as u


def transition(values):
    counts = Counter(values)
    return dict(both=counts[True, True], rows_only_request=counts[True, False],
                six_line_request=counts[False, True], neither=counts[False, False])


def describe(panels, written):
    grids = {t: grid for panel in panels.values() for t, grid in p.tables(panel).items()}
    keys = list(product(grids, p.ORDERS))
    facts = {m: {k: reports.pair_flags(grids[k[0]], k[1], m, written) for k in keys}
             for m in r.FORMATS}
    result = {}
    for start in ("P", "Z"):
        short, long = start+"4", start+"6"
        usable = {k for k in keys if facts[short][k]["identical_four"]}
        both = {(t, c) for t, c in usable if grids[t][c, 0]["mask"] < 8
                and (routes.complementary(grids[t][c, 0]), c) in usable}
        ceilings = dict(exact_pairs=len(usable), local_commands=4 * len(usable),
                        complementary_pairs=len(both), paired_commands=4 * len(both),
                        at_both_orders=4 * sum(c == 0 and (t, 1) in both for t, c in both))
        changes = {}
        for stratum, sub in u.strata(keys):
            subcases = [grids[t][c, d] for t, c in sub for d in p.ORDERS]
            changes[stratum] = dict(
                both_owners=transition((facts[short][k]["both_four"], facts[long][k]["both_four"]) for k in sub),
                individual=transition(tuple(reports.written_flags(written[case["id"]], case, mode)["four"]
                                            for mode in (short, long)) for case in subcases))
        result[start] = dict(ceilings=ceilings, correct_rows=changes)
    return result


if __name__ == "__main__":
    panels = r.banks()
    result = describe(panels, r.written(panels))
    p.save_once(p.HERE / "writing.json", result)
    for start in ("P", "Z"):
        print(start, result[start]["ceilings"], result[start]["correct_rows"]["all"])
