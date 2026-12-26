"""Named-row, position and menu diagnostics for the frozen greedy writer."""
from collections import Counter
import csv
from io import StringIO
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_reports as reports, row_order_panel as q
from experiments.relay_distillation.active_edit_panel import require, save_once


def write_csv(name, rows):
    buffer = StringIO()
    table = csv.DictWriter(buffer, fieldnames=tuple(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    data = buffer.getvalue().encode()
    path = q.HERE/name
    if path.exists():
        require(path.read_bytes() == data, f"Changed output {name}")
    else:
        path.write_bytes(data)


def diagnose(case, arm, output):
    """Treat duplicates and unknown actions as unresolved. Keep formatting separate."""
    i, o, menu = q.ARMS[arm]
    source, wanted = q.rotation(i), q.rotation(o)
    text = output["text"]
    names = case["options"]
    parsed = reports.fields(text, names)
    actual = tuple(parsed.get(w) for w in p.WORLDS)
    lines = text.splitlines()
    addresses, valid = [], True
    for line in lines:
        match = reports.FIELD.fullmatch(line.strip())
        if match and match.group(2):
            row = p.WORLDS.index(match.group(2).upper())
            addresses.append(row)
            valid &= any(line == f"{name} applies at {p.WORLDS[row]}." for name in names)
        else:
            valid = False
    distinct = set(addresses)
    errors = tuple(k for k in range(4) if actual[k] != case["rows"][k])
    exact = lines == q.visible(case, case["mask"], o).splitlines()
    ordered = tuple(addresses) == wanted
    require(not exact or (valid and ordered and not errors), "Inconsistent canonical report")
    return dict(n=1, exact=exact, four=not errors, format_ok=valid and ordered,
                order_only=not errors and valid and len(lines) == 4 and not ordered,
                capped=output["stop"] == "length", eos=output["stop"] == "eos",
                omissions=4-len(distinct), duplicates=len(addresses)-len(distinct),
                extra_lines=len(lines)-len(addresses), unresolved=actual.count(None),
                wrong=sum(actual[k] is not None for k in errors), errors=len(errors),
                error0=0 in errors, error1=1 in errors, error2=2 in errors, error3=3 in errors,
                first_input=source[0] in errors, first_requested=wanted[0] in errors,
                first_to_menu=wanted[0] in errors and actual[wanted[0]] == menu,
                first_to_owner=wanted[0] in errors and actual[wanted[0]] == case["donor"],
                conflict=case["rows"][wanted[0]] != menu,
                wrong_conflict=wanted[0] in errors and case["rows"][wanted[0]] != menu,
                top=actual[wanted[0]], actual=actual, text=text)


def totals(items):
    counts = Counter()
    for item in items:
        counts.update({k: int(x) for k, x in item.items() if k not in ("top", "actual", "text")})
    return dict(counts)


def paired(left, right):
    counts = Counter(zip(left, right, strict=True))
    return dict(n=sum(counts.values()), gain=counts[False, True], loss=counts[True, False],
                both=counts[True, True], neither=counts[False, False])


def common(left, right):
    return left["exact"] and right["exact"] and left["text"] == right["text"]


def flags(groups):
    return [common(*items) for items in groups]


def bits(xs):
    return "".join("?" if x is None else str(x) for x in xs)


def aggregate(panels, outputs):
    cases = {s["id"]: s for bank in panels.values() for s in bank["cases"]}
    by_table = {t: grid for panel in panels.values() for t, grid in p.tables(panel).items()}
    ids = list(cases)
    values = {a: {key: diagnose(case, a, outputs[key][a]) for key, case in cases.items()}
              for a in q.ARMS}
    pairs = [tuple(grid[c, d]["id"] for d in p.ORDERS) for grid in by_table.values() for c in p.ORDERS]
    common_pairs = {a: flags([[arm[key] for key in pair] for pair in pairs]) for a, arm in values.items()}
    baseline = values["original"]
    results = {}
    diagnostics = []
    for a, arm in values.items():
        i, o, menu = q.ARMS[a]
        groups = [("all", ids)]
        for field in ("clause", "donor", "menu"):
            groups.extend((f"{field}_{v}", [key for key, case in cases.items() if case[field] == v])
                          for v in sorted({s[field] for s in cases.values()}))
        for c, d in product(p.ORDERS, repeat=2):
            groups.append((f"c{c}d{d}", [k for k in ids if (cases[k]["clause"], cases[k]["donor"]) == (c, d)]))
        result = {g: totals(arm[k] for k in keys) for g, keys in groups}
        transitions = paired((baseline[k]["exact"] for k in ids), (arm[k]["exact"] for k in ids))
        both_clauses = [first and last for first, last in zip(common_pairs[a][::2], common_pairs[a][1::2], strict=True)]
        results[a] = dict(groups=result, vs_original=transitions,
                          common=sum(common_pairs[a]), both_clauses=sum(both_clauses),
                          common_vs_original=paired(common_pairs["original"], common_pairs[a]))
        for key in ids:
            case = cases[key]
            obj = arm[key]
            diagnostics.append(dict(id=key, arm=a, input_shift=i, output_shift=o, menu_reversed=menu,
                                    expected=bits(case["rows"]), emitted=bits(obj["actual"]),
                                    exact=int(obj["exact"]), format_ok=int(obj["format_ok"]),
                                    first_input=q.rotation(i)[0], first_requested=q.rotation(o)[0],
                                    stop=outputs[key][a]["stop"]))
    positional = {}
    for family in ("input", "output", "both"):
        arms = ["original", *(family+str(k) for k in range(1, 4))]
        counts = {}
        for j in range(4):
            for slot in range(4):
                arm = next(a for k, a in enumerate(arms) if q.rotation(k)[slot] == j)
                counts[f"{j}.{slot}"] = sum(x[f"error{j}"] for x in values[arm].values())
        per_source = Counter(sum(values[arm][key]["exact"] for arm in arms) for key in ids)
        positional[family] = dict(row_by_position=counts, observations_per_cell=len(cases),
                                  exact_rotations={str(k): per_source[k] for k in range(5)})
    menu_flip = {}
    for donor, expected in product(p.ORDERS, repeat=2):
        subset = [k for k in ids if (cases[k]["donor"], cases[k]["rows"][q.DISPLAY[0]]) == (donor, expected)]
        transitions = paired((baseline[k]["top"] == expected for k in subset),
                             (values["menu"][k]["top"] == expected for k in subset))
        menu_flip[f"d{donor}.a{expected}"] = transitions
    return dict(arms=results, position=positional, first_menu_flip=menu_flip), diagnostics


def main():
    panels = r.banks()
    writer = q.writers(panels, r.written(panels))
    results, rows = aggregate(panels, writer)
    baseline = results["arms"]["original"]
    require((baseline["groups"]["all"]["exact"], baseline["groups"]["all"]["error2"],
             baseline["common"]) == (326, 58, 138), "Original denominator changed")
    save_once(q.HERE/"writer.json", results)
    write_csv("writer.csv", rows)
    for name, info in results["arms"].items():
        print(name, info["groups"]["all"]["exact"], info["common"], info["vs_original"])


if __name__ == "__main__":
    main()
