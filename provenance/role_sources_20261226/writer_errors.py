"""An explicitly post-result comparison using existing owner-0 report reads."""

from collections import Counter

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_reports as reports, role_sources_routes as routes
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require


def emitted(case, written, mode):
    text = written[case["id"]]["reports"][mode]["text"]
    parsed = reports.fields(text, case["options"])
    actual = [parsed.get(w) for w in p.WORLDS]
    require(None not in actual, "Unparseable report")
    if mode == "P4":
        require(text == p.rows_only(dict(case, rows=actual)), "Unexpected format in a four-row table")
    return actual


def scores(panels, written, raw):
    counts, weight, lead = Counter(), Counter(), Counter()
    changed = {}
    data = {"correct": {}, "emitted": {}, "complement": {}}
    for panel in panels.values():
        for table, grid in p.tables(panel).items():
            for (c, d), case in grid.items():
                for mode in ("P4", "P6"):
                    actual = emitted(case, written, mode)
                    diff = tuple(j for j in range(4) if actual[j] != case["rows"][j])
                    name = ",".join(map(str, diff)) if diff else "exact"
                    counts[f"{mode}.d{d}.{name}"] += 1
                first = p.DISPLAY[0]
                lead[f"d{d}.{case['rows'][first]}_to_{emitted(case, written, 'P4')[first]}"] += 1
                if d == 1:
                    continue
                actual = emitted(case, written, "P4")
                diff = tuple(j for j in range(4) if actual[j] != case["rows"][j])
                require(not diff or 2 in diff, "Previously observed ON/OFF error changed")
                require(not diff or (len(diff) == 1 and sum(actual) == 1)
                        or (len(diff) == 2 and sum(actual) == 2), "Unexpected change")
                weight[len(diff)] += 1
                for j, op in enumerate(p.OPS):
                    key = table, c, j
                    changed[key] = diff
                    cells = [raw[grid[c, owner]["id"]]["edits"][op]["cells"] for owner in p.ORDERS]
                    if not diff:
                        require(all(side["S4.late"] == side["P4.yoke"] for side in cells),
                                "Unchanged table acquired different native judgments")
                    for label, route, rows in (("correct", "S4.late", case["rows"]),
                                               ("emitted", "P4.yoke", actual),
                                               ("complement", "S4.cross", [1-a for a in case["rows"]])):
                        data[label][key] = u.score([side[route]["votes"] for side in cells], rows, j)
    require(weight == {0: 139, 1: 10, 2: 43}, "Different exposure support")
    return data, changed, counts, lead


def group(data, keys):
    return dict(n=len(keys), nouns=len({u.noun(k) for k in keys}),
                read={label: u.total(cells[k] for k in keys) for label, cells in data.items()},
                correct_to_emitted=u.compare(data["correct"], data["emitted"], keys),
                emitted_to_complement=u.compare(data["emitted"], data["complement"], keys))


def compare(data, changed):
    result = {}
    for size in (0, 1, 2):
        subset = [k for k in changed if len(changed[k]) == size]
        by_target = {}
        for label, rows in (("all", range(4)), ("other_than_first_displayed", (0, 1, 3)),
                            *((f"row{j}", (j,)) for j in range(4))):
            by_target[label] = {state: group(data, [k for k in subset
                                if k[2] in rows and (k[2] in changed[k]) == match])
                                for state, match in (("changed", True), ("unchanged", False))}
        result[str(size)] = by_target
    return result


def summarize(panels, written, raw):
    data, changed, fields, first = scores(panels, written, raw)
    all_commands = {name: {str(j): u.total(x for key, x in data[name].items() if key[2] == j)
                          for j in range(4)} for name in ("correct", "complement")}
    return dict(error_fields=dict(sorted(fields.items())), first_row=dict(sorted(first.items())),
                supplied_controls=all_commands, changed_row_count=compare(data, changed))


if __name__ == "__main__":
    panels = r.banks()
    writer = r.written(panels)
    result = summarize(panels, writer, routes.verified(panels, writer))
    p.save_once(p.HERE / "writer_errors.json", result)
    print(result["error_fields"])
    for n, subsets in result["changed_row_count"].items():
        for label, groups in subsets.items():
            for status, values in groups.items():
                if values["n"] and (label == "all" or n == "2"):
                    print(n, label, status, values["n"],
                          *[tuple(stats[k] for k in ("target", "protected", "complete"))
                            for stats in values["read"].values()],
                          values["correct_to_emitted"]["target"])
