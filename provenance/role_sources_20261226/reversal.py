"""Descriptive intersections of frozen supplier switches and visible-row changes."""

from dataclasses import dataclass
from itertools import product

from experiments.relay_distillation import role_sources_cross as cross, role_sources_factors as f
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require

ROUTES = {"rows": ("rows/", ""), "complement": ("opposite_rows/", ""),
          "own_report": ("", "000"), "opposed_report": ("", "010")}
TOGETHER = {"both_tables": ("rows", "complement"), "both_reports": ("own_report", "opposed_report")}


@dataclass(frozen=True, slots=True)
class Switch:
    target: bool
    protected: bool
    top: bool
    greedy_other: bool
    tie: bool

    @property
    def complete(self):
        return self.target and self.protected


def conjunction(parts):
    require(len(parts) == 2, "Expected two readings")
    return Switch(all(x.target for x in parts), all(x.protected for x in parts),
                  all(x.top for x in parts), any(x.greedy_other for x in parts), any(x.tie for x in parts))


def switch(row, arm, c, initial, condition):
    prefix, suffix = ROUTES[condition]
    target_rows = [a ^ int(condition == "complement") for a in initial]
    parts = []
    for flip in p.ORDERS:
        route = f"{prefix}{flip}{suffix}"
        # Index the pair by the *supplier* for this estimand, irrespective of editor.
        votes = [f.answers(row, arm, c, d ^ flip, route) for d in p.ORDERS]
        outcome = u.score(votes, target_rows, row["j"], row["i"])
        parts.append(Switch(outcome.target, outcome.protected, outcome.greedy_hits == 16,
                            outcome.greedy_other > 0, outcome.ties > 0))
    return conjunction(parts)


def units(rows):
    results = {label: {arm: {} for arm in p.GAINS} for label in (*ROUTES, *TOGETHER)}
    for row, grid in rows:
        for c, arm in product(p.ORDERS, p.GAINS):
            key = row["table"], c, row["i"], row["j"]
            for name in ROUTES:
                require(key not in results[name][arm], "Repeated role switch")
                results[name][arm][key] = switch(row, arm, c, grid[c, 0]["rows"], name)
            for name, labels in TOGETHER.items():
                results[name][arm][key] = conjunction([results[x][arm][key] for x in labels])
    return results


def count(arm, keys):
    both = f.both_orders(keys)
    passed = {k for k in keys if arm[k].complete}
    return dict(n=len(keys), complete=len(passed), target=sum(arm[k].target for k in keys),
                protected=sum(arm[k].protected for k in keys), tied=sum(arm[k].tie for k in keys),
                top=sum(arm[k].top for k in keys), also_top=sum(arm[k].top for k in passed),
                outside=sum(arm[k].greedy_other for k in keys),
                matched_order_denominator=len(both), matched_orders=len(f.both_orders(passed)),
                top_matched_orders=len(f.both_orders({k for k in keys if arm[k].top})))


def summarize(results, eligible):
    keys = set(results["rows"]["copy"])
    summary = {}
    for label, arms in results.items():
        by_group = {}
        for group, subset in [*u.strata(keys, omissions=label == "rows"), ("qualified", eligible)]:
            if label != "rows" and group in u.NOUNS:
                continue
            subset = set(subset)
            by_group[group] = dict(copy=count(arms["copy"], subset), four=count(arms["four"], subset),
                                   paired=u.compare(arms["copy"], arms["four"], subset))
        summary[label] = by_group
    return summary


def verify(result, previous, attribution):
    require(result["rows"]["all"]["copy"]["n"] == 2304, "Expected all matched inputs")
    for g, n in zip(p.GAINS, (27, 500), strict=True):
        require(result["rows"]["half1"][g]["complete"] == n, "Preliminary half count changed")
        for stage in ("all", "qualified"):
            independent = attribution[stage]["no_visible_roles"][g]
            for label, source in (("rows", "rows_supplier"), ("complement", "opposite_rows_supplier")):
                measured = result[label][stage][g]
                require(measured["complete"] == independent[source]["protected"].get("follows", 0)
                        and measured["target"] == independent[source]["patterns"].get("follows", 0),
                        "Donor indexing disagrees with direct paired switches")
            aligned = previous[stage][g]["patterns"]["aligned"]
            require(result["both_reports"][stage][g]["complete"] == aligned["protected"].get("supplier", 0),
                    "Pattern and reversal checks disagree on the supplier")


if __name__ == "__main__":
    panels = r.banks()
    _, selected = u.qualification(panels)
    stats = summarize(units(cross.verified(panels)), selected)
    verify(stats, p.read(p.HERE / "exchange.json"), p.read(p.HERE / "attribution.json"))
    p.save_once(p.HERE / "reversal.json", stats)
    for name in stats:
        print(name, [(g, stats[name][g]["copy"]["complete"], stats[name][g]["four"]["complete"])
                     for g in ("half1", "half2", "all")], stats[name]["all"]["four"]["matched_orders"])
