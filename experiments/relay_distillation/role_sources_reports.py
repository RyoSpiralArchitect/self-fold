"""Audit what was written, independently of any edit or downstream choices."""

from collections import Counter
import re

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r

# Diagnostics accept case and surrounding whitespace. The strict check below does not.
FIELD = re.compile(r"(.+?) (?:applies at ((?:ON|OFF)/(?:ON|OFF))|is the (default|alternative))\.?", re.I)


def fields(text, options):
    names = [name.casefold() for name in options]
    parsed = {}
    for line in text.splitlines():
        match = FIELD.fullmatch(line.strip())
        if match:
            name, world, role = match.groups()
            key = world.upper() if world else role.lower()
            value = name.strip().casefold()
            parsed[key] = names.index(value) if key not in parsed and value in names else None
    return parsed


def exact_rows(text, case):
    return text.splitlines() == p.rows_only(case).splitlines()


def written_flags(record, case, mode):
    output = record["reports"][mode]
    text, d = output["text"], case["donor"]
    parsed = fields(text, case["options"])
    hits = sum(parsed.get(world) == case["rows"][j] for j, world in enumerate(p.WORLDS))
    default = parsed.get("default")
    roles = default == d and parsed.get("alternative") == 1-d
    canonical = p.rows_only(case).splitlines()
    if mode.endswith("6"):
        canonical += [f"{case['options'][d]} is the default.", f"{case['options'][1-d]} is the alternative."]
    return dict(n=1, eos=output["stop"] == "eos", capped=output["stop"] == "length",
                empty=not text, tokens=len(output["token_ids"]), row_hits=hits, four=hits == 4,
                default=default == d, inverse_default=default == 1-d,
                mentions_role=bool(re.search(r"\b(default|alternative)\b", text, re.I)),
                both_roles=roles, all_six=hits == 4 and roles, requested=text.splitlines() == canonical)


def pair_flags(grid, c, mode, written):
    if mode == "S4":
        return dict(n=1, identical=True, exact=True, identical_four=True, both_four=True)
    records = [written[grid[c, d]["id"]] for d in p.ORDERS]
    texts = [rec["reports"][mode]["text"] for rec in records]
    flags = [written_flags(records[d], grid[c, d], mode) for d in p.ORDERS]
    same = texts[0] == texts[1]
    return dict(n=1, identical=same, exact=all(f["requested"] for f in flags),
                identical_four=same and exact_rows(texts[0], grid[c, 0]),
                both_four=all(f["four"] for f in flags), both_roles=all(f["both_roles"] for f in flags),
                both_six=all(f["all_six"] for f in flags))


def audit(panels, written):
    result = {}
    for mode in r.FORMATS:
        groups = {}
        for label, orders in (("all", p.ORDERS), ("clause0", (0,)), ("clause1", (1,))):
            individual, pairs = Counter(), Counter()
            for panel in panels.values():
                for grid in p.tables(panel).values():
                    for c in orders:
                        pairs.update(pair_flags(grid, c, mode, written))
                        for d in p.ORDERS:
                            case = grid[c, d]
                            individual.update(written_flags(written[case["id"]], case, mode))
            groups[label] = dict(individual=dict(individual), pairs=dict(pairs))
        result[mode] = groups
    return result


if __name__ == "__main__":
    banks = r.banks()
    findings = audit(banks, r.written(banks))
    p.save_once(p.HERE / "reports.json", findings)
    for name, groups in findings.items():
        print(name, groups["all"])
