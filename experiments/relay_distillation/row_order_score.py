"""Within-table last-row transpositions and their fixed-reference comparisons."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import permutations, product
import json
from math import isfinite
from pathlib import Path

from experiments.relay_distillation.pilot_panel import render, tables

ORDERS = tuple(permutations(range(4)))
CELLS = tuple(product(range(2), repeat=2))  # (clause order, opposed donor)
EDITS = tuple(f"set{i}" for i in range(4))
OPS = ("pre", "noop", *EDITS)


def sign(value):
    if not isfinite(value):
        raise ValueError("Expected a finite head margin")
    return (value > 0) - (value < 0)


@dataclass(frozen=True)
class Outcome:
    name: int
    name_ok: bool
    role_ok: bool
    direct_ok: bool
    composed_ok: bool
    cancelled: bool


def outcome(row):
    name, role, direct = (sign(row[k]) for k in ("last_name", "last_default", "direct"))
    default = 2 * row["donor"] - 1
    role_ok = role == 2 * row["clause"] - 1
    name_ok = name == default * (2 * row["clause"] - 1)
    composed_ok = name * role == default
    return Outcome(name, name_ok, role_ok, direct == default, composed_ok,
                   composed_ok and not name_ok and not role_ok)


def read_panel(path, bank):
    slots = defaultdict(dict)
    source_hashes = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            table = bank[row["table"]]
            order = tuple(row["permutation"])
            form, op = row["form"], row["op"]
            cell = (row["clause"], row["donor"])
            if row["menu"] != table["menu"] or form not in forms(table) or op not in OPS or order not in ORDERS or cell not in CELLS:
                raise ValueError("Unexpected state identity")
            source = (table["id"], form, order, cell)
            if source not in source_hashes:
                text = render(table, form, row["donor"], row["clause"], order)
                source_hashes[source] = sha256(text.encode()).hexdigest()
            if source_hashes[source] != row["text_sha256"]:
                raise ValueError("Rendered source does not match the actual capture")
            cells = slots[table["id"], form, op, order]
            if cell in cells:
                raise ValueError("Duplicate state at this order")
            cells[cell] = outcome(row)
    if len(source_hashes) != 3072 or len(slots) != 4608 or any(set(c) != set(CELLS) for c in slots.values()):
        raise ValueError("Expected all 18,432 single states on the 16 physical development tables")
    return {k: tuple(cs[c] for c in CELLS) for k, cs in slots.items()}


def forms(table):
    return tuple(f"{root}_train{1 + table['menu'] % 2}" for root in ("source", "faithful"))


def swap_last(order, i):
    result = list(order)
    result[-1], result[i] = result[i], result[-1]
    return tuple(result)


def condition(actions, first, second):
    return "keep" if actions[first[-1]] == actions[second[-1]] else "switch"


def primary_edges(actions):
    """Represent a symmetric comparison once; each edge admits two orientations."""
    if sorted(actions) != [0, 0, 1, 1]:
        raise ValueError("Both action names must occur on exactly two rows")
    for i in range(3):
        for order in ORDERS:
            other = swap_last(order, i)
            if order < other:
                yield order, other, condition(actions, order, other), i


def fixed_edges(table, last_swap_only=False):
    first = tuple(table["display"])
    partners = [(swap_last(first, i), i) for i in range(3)] if last_swap_only else [
        (p, None) for p in ORDERS if p != first
    ]
    for second, slot in partners:
        yield first, second, condition(table["rows"], first, second), slot


def count_edge(left, right, symmetric):
    """The denominator for strict outcomes counts each paired order only once."""
    if len(left) != len(right):
        raise ValueError("Missing matched single-state endpoint")
    summary = Counter(edge_units=1, name_instances=len(left))
    for a, b in zip(left, right, strict=True):
        if a.name != b.name:
            summary["name_changed"] += 1
        if a.name == 0 or b.name == 0:
            summary["name_tie_either_end"] += 1
        if a.name_ok and b.name_ok:
            summary["name_correct_both"] += 1
        if not a.name_ok and not b.name_ok:
            summary["name_wrong_both"] += 1
        orientations = ((a, b), (b, a)) if symmetric else ((a, b),)
        for origin, target in orientations:
            summary["oriented_states"] += 1
            summary["reference_name_correct"] += origin.name_ok
            summary["target_name_wrong"] += not target.name_ok
            summary["correct_to_wrong"] += origin.name_ok and not target.name_ok
            summary["wrong_to_correct"] += not origin.name_ok and target.name_ok
    for method in ("direct", "composed"):
        attr = method + "_ok"
        origin = all(getattr(a, attr) for a in left)
        destination = all(getattr(b, attr) for b in right)
        orientations = ((origin, destination), (destination, origin)) if symmetric else ((origin, destination),)
        for start, end in orientations:
            summary["strict_" + method + "_origin"] += start
            summary["strict_" + method + "_destination"] += end
            summary["strict_" + method + "_lost"] += start and not end
            summary["strict_" + method + "_gained"] += end and not start
    summary["oriented_units"] = 2 if symmetric else 1
    direct = all(a.direct_ok and b.direct_ok for a, b in zip(left, right, strict=True))
    composed = all(a.composed_ok and b.composed_ok for a, b in zip(left, right, strict=True))
    summary.update(strict_direct=direct, strict_composed=composed, strict_both=direct and composed,
                   strict_composed_only=composed and not direct, strict_direct_only=direct and not composed)
    summary.update(strict_role=all(a.role_ok and b.role_ok for a, b in zip(left, right, strict=True)),
                   strict_name=all(a.name_ok and b.name_ok for a, b in zip(left, right, strict=True)))
    return summary


def percent(n, d):
    return 100 * n / d if d else None


def format_tally(c):
    keys = ("name_changed", "name_tie_either_end", "name_correct_both", "name_wrong_both")
    row = dict(c)
    for key in keys:
        row.setdefault(key, 0)
    row["name_changed_pct"] = percent(c["name_changed"], c["name_instances"])
    row["target_name_wrong_pct"] = percent(c["target_name_wrong"], c["oriented_states"])
    row["wrong_given_reference_correct_pct"] = percent(c["correct_to_wrong"], c["reference_name_correct"])
    row["strict_direct_pct"] = percent(c["strict_direct"], c["edge_units"])
    row["strict_composed_pct"] = percent(c["strict_composed"], c["edge_units"])
    return row


def analyze_edges(data, bank, mode):
    tallies = defaultdict(Counter)
    symmetric = mode == "primary"
    for tid, table in bank.items():
        edges = list(primary_edges(table["rows"]) if symmetric else fixed_edges(table, mode == "fitted_last_swap"))
        groups = Counter(edge[2] for edge in edges)
        expected = {"primary": (12, 24), "fitted_last_swap": (1, 2), "fitted_all": (11, 12)}
        if (groups["keep"], groups["switch"]) != expected[mode]:
            raise ValueError("Wrong preserve/switch mix")
        for a, b, arm, position in edges:
            for form in forms(table):
                for op in OPS:
                    tally = count_edge(data[tid, form, op, a], data[tid, form, op, b], symmetric)
                    st = "set" if op in EDITS else op
                    keys = [("overall", "all"), ("by_table", tid), ("by_menu", str(table["menu"])),
                            ("by_family", form.split("_")[0]), ("by_op", op)]
                    if position is not None:
                        keys.append(("by_swap_position", str(position)))
                    for group, label in keys:
                        tallies[st, group, label, arm].update(tally)
                # Each complete context must preserve both donors, both clauses, and all four edit addresses.
                va = tuple(v for op in EDITS for v in data[tid, form, op, a])
                vb = tuple(v for op in EDITS for v in data[tid, form, op, b])
                tallies["set", "all_four_edits", "all", arm].update(count_edge(va, vb, symmetric))
    output = {}
    for (stage, group, label, arm), c in sorted(tallies.items()):
        output.setdefault(stage, {}).setdefault(group, {}).setdefault(label, {})[arm] = format_tally(c)
    if symmetric:
        for block in output.values():
            overall = block["overall"]["all"]
            k, s = overall["keep"], overall["switch"]
            if (k["oriented_states"] * 2 != s["oriented_states"]
                    or k["target_name_wrong"] * 2 != s["target_name_wrong"]
                    or k["correct_to_wrong"] != k["wrong_to_correct"]
                    or s["correct_to_wrong"] != s["wrong_to_correct"]):
                raise ValueError("Symmetric regular-graph endpoint accounting failed")
            for arm in ("keep", "switch"):
                slot_counts = [v[arm]["edge_units"] for v in block["by_swap_position"].values()]
                if len(slot_counts) != 3 or len(set(slot_counts)) != 1:
                    raise ValueError("Swap distances are not balanced within arm")
    return output


def single_and_all_orders(data, bank):
    counts = defaultdict(Counter)
    for table in bank.values():
        for form in forms(table):
            for op in OPS:
                st = "set" if op in EDITS else op
                values = [data[table["id"], form, op, p] for p in ORDERS]
                c = counts[st]
                c["all_order_units"] += 1
                for k in ("direct_ok", "composed_ok", "name_ok", "role_ok"):
                    c["all24_strict_" + k] += all(getattr(x, k) for order in values for x in order)
                    c["single_" + k] += sum(getattr(x, k) for order in values for x in order)
                c["single_states"] += sum(map(len, values))
                c["both_wrong_cancelled"] += sum(x.cancelled for order in values for x in order)
                c["name_only_wrong"] += sum(not x.name_ok and x.role_ok for order in values for x in order)
                c["role_only_wrong"] += sum(x.name_ok and not x.role_ok for order in values for x in order)
                c["both_components_wrong"] += sum(not x.name_ok and not x.role_ok for order in values for x in order)
            all_edits = [x for op in EDITS for p in ORDERS for x in data[table["id"], form, op, p]]
            full = counts["set"]
            full["all_edits_all_orders_units"] += 1
            full["all_edits_all_orders_direct"] += all(x.direct_ok for x in all_edits)
            full["all_edits_all_orders_composed"] += all(x.composed_ok for x in all_edits)
    return dict(sorted(counts.items()))


def analyze(path):
    bank = {t["id"]: t for t in tables("train")}
    data = read_panel(path, bank)
    return dict(predictions_sha256=sha256(path.read_bytes()).hexdigest(), physical_tables=len(bank),
                unique_orders_per_table=24, total_states=18432,
                single_and_all_orders=single_and_all_orders(data, bank),
                comparisons={mode: analyze_edges(data, bank, mode)
                             for mode in ("primary", "fitted_last_swap", "fitted_all")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(analyze(args.predictions), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output.exists() and args.output.read_text() != payload:
        raise ValueError("Different existing score")
    if not args.output.exists():
        args.output.write_text(payload)
