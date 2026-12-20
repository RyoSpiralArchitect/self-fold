"""Fix paired row-order augmentation examples using only table contents and a seed."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path
import random

from experiments.relay_distillation.pilot_panel import tables

SEED = 2026120401
DRAWS = 8
ORDERS = tuple(permutations(range(4)))


def swap_front(order):
    a, b, c, d = order
    return b, a, c, d


def choose_pairs(actions, rng):
    eligible = [o for o in ORDERS if actions[o[0]] != actions[o[1]]]
    first = rng.choice([o for o in eligible if actions[o[0]] == 0])
    second = rng.choice([o for o in eligible if actions[o[0]] == 1 and o != swap_front(first)])
    anchors = [first, second]
    controls = rng.sample([o for o in ORDERS if o not in anchors], 2)
    return (
        [[list(anchor), list(swap_front(anchor))] for anchor in anchors],
        [[list(anchor), list(partner)] for anchor, partner in zip(anchors, controls, strict=True)],
    )


def make_schedule():
    bank = sorted(tables("train"), key=lambda t: (t["menu"], t["id"]))
    assignments = []
    for draw in range(DRAWS):
        rng = random.Random(SEED + draw)
        for t in bank:
            held, = [v for v in bank if v["menu"] == t["menu"] and v["id"] != t["id"]]
            front, control = choose_pairs(t["rows"], rng)
            assignments.append(dict(draw=draw, menu=t["menu"], fit_table=t["id"], held_table=held["id"],
                                    front=front, random=control))
    return dict(base_seed=SEED, draws=DRAWS, generator="Python random.Random(base_seed + draw)",
                table_order="menu ascending, then fit table ID ascending", assignments=assignments)


def validate(schedule):
    bank = {t["id"]: t for t in tables("train")}
    seen = set()
    counts = defaultdict(Counter)
    for cell in schedule["assignments"]:
        draw, fit, held = cell["draw"], bank[cell["fit_table"]], bank[cell["held_table"]]
        if (draw, held["id"]) in seen or fit["menu"] != held["menu"] or cell["menu"] != fit["menu"]:
            raise ValueError("Duplicated or crossed table fold")
        if fit["mask"] ^ held["mask"] != 15 or fit["options"] != held["options"]:
            raise ValueError("Expected complementary physical tables in one menu")
        seen.add((draw, held["id"]))
        anchors = [tuple(a) for a, _ in cell["front"]]
        actions = fit["rows"]
        if [actions[o[0]] for o in anchors] != [0, 1] or any(actions[o[0]] == actions[o[1]] for o in anchors):
            raise ValueError("Unbalanced or ineligible anchors")
        for arm in ("front", "random"):
            pairs = [(tuple(a), tuple(b)) for a, b in cell[arm]]
            if [a for a, _ in pairs] != anchors or len({o for pair in pairs for o in pair}) != 4:
                raise ValueError("Both arms need the same anchors and four distinct orders")
            for a, b in pairs:
                if a not in ORDERS or b not in ORDERS or (arm == "front" and b != swap_front(a)):
                    raise ValueError("Invalid pair of row orders")
                group = counts[arm]
                group["pairs"] += 1
                group["first_action_switched"] += actions[a[0]] != actions[b[0]]
                group["last_row_unchanged"] += a[-1] == b[-1]
                group["exact_front_exchange"] += b == swap_front(a)
                group["last_action_unchanged"] += actions[a[-1]] == actions[b[-1]]
    if seen != {(d, t) for d in range(DRAWS) for t in bank}:
        raise ValueError("Incomplete fold/draw coverage")
    return dict(draws=DRAWS, physical_tables=len(bank), assignments=len(seen), pair_counts=dict(counts))


def write(path, value):
    encoded = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"Conflicting immutable schedule output {path}")
    if not path.exists():
        path.write_text(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = make_schedule()
    audit = validate(result)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "assignments.json", result)
    write(args.out / "schedule-controls.json", audit)
