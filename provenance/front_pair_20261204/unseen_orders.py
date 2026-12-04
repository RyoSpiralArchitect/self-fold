"""Count held-table edges whose exact row orders were absent from both support arms."""

import argparse
import gzip
from itertools import permutations
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import tables

ORDERS = tuple(permutations(range(4)))
ARMS = ("front", "random")


def sign(x):
    if not math.isfinite(x):
        raise ValueError("Nonfinite margin")
    return (x > 0) - (x < 0)


def load_predictions(old_path, new_path):
    rows = {}
    count = 0
    with gzip.open(old_path, "rt") as old, gzip.open(new_path, "rt") as new:
        for original, current in zip(old, new, strict=True):
            r, n = json.loads(original), json.loads(current)
            if any(r[k] != n[k] for k in ("menu", "index", "state_sha256")):
                raise ValueError("State identity mismatch")
            count += 1
            if not r["op"].startswith("set"):
                continue
            key = (r["table"], r["form"], r["op"], tuple(r["permutation"]), r["clause"], r["donor"])
            if key in rows or any(len(n[arm]) != 8 for arm in ARMS):
                raise ValueError("Duplicate state or missing draw")
            rows[key] = (sign(r["last_default"]), {arm: tuple(map(sign, n[arm])) for arm in ARMS})
    if count != 18432 or len(rows) != 12288:
        raise ValueError("Incomplete original or addressed-edit panel")
    return rows


def eligible(table, assignment):
    used = {tuple(order) for arm in ARMS for pair in assignment[arm] for order in pair}
    result = []
    for order in ORDERS:
        a, b, c, d = order
        other = (b, a, c, d)
        if a >= b or table["rows"][a] == table["rows"][b]:
            continue
        if order not in used and other not in used:
            result.append((order, other))
    return result


def score(rows, schedule):
    bank = {t["id"]: t for t in tables("train")}
    forms = {t: sorted({key[1] for key in rows if key[0] == t}) for t in bank}
    if any(len(x) != 2 for x in forms.values()):
        raise ValueError("Missing source or faithful-report form")
    totals = []
    seen = set()
    for draw in range(8):
        result = dict(draw=draw, available_edges=128, retained_edges=0, name_pairs=0, strict_units=0,
                      per_table_edges={}, front=dict(flips=0, strict=0), random=dict(flips=0, strict=0))
        for cell in (s for s in schedule if s["draw"] == draw):
            table = cell["held_table"]
            if (draw, table) in seen:
                raise ValueError("Duplicate fold")
            seen.add((draw, table))
            edges = eligible(bank[table], cell)
            result["per_table_edges"][table] = len(edges)
            result["retained_edges"] += len(edges)
            for left, right in edges:
                for form in forms[table]:
                    for op in ("set0", "set1", "set2", "set3"):
                        ok = dict.fromkeys(ARMS, True)
                        for clause in (0, 1):
                            for donor in (0, 1):
                                role_l, preds_l = rows[table, form, op, left, clause, donor]
                                role_r, preds_r = rows[table, form, op, right, clause, donor]
                                target = 2 * donor - 1
                                for arm in ARMS:
                                    l, r = preds_l[arm][draw], preds_r[arm][draw]
                                    result[arm]["flips"] += l != r
                                    ok[arm] &= (l * role_l == target and r * role_r == target)
                                result["name_pairs"] += 1
                        result["strict_units"] += 1
                        for arm in ARMS:
                            result[arm]["strict"] += ok[arm]
        totals.append(result)
    if len(seen) != 128:
        raise ValueError("Missing draw or physical table")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("margins", type=Path)
    parser.add_argument("--baseline", type=Path, default=ROOT / "provenance/row_order_20261204/predictions.jsonl.gz")
    parser.add_argument("--schedule", type=Path, default=Path(__file__).with_name("assignments.json"))
    args = parser.parse_args()
    rows = load_predictions(args.baseline, args.margins)
    schedule = json.loads(args.schedule.read_text())["assignments"]
    print(json.dumps(score(rows, schedule), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
