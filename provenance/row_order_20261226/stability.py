"""Retrospective checks on physical choices. No model calls or refitting."""

from collections import Counter
import csv
from itertools import product
from math import isfinite

from experiments.relay_distillation.active_edit_panel import save_once
from experiments.relay_distillation.row_order_writer_scores import write_csv
from .audit import HERE, OLD, R, STEMS, TWO, check, coordinates, load, read_bank

NEW = ("original", "next", "reset", "supplied", "supplied_next")
DEV = tuple(f"dev{k}" for k in R)
# Coordinates below are (origin, person, option order). Each holds a pair
# of answers, first to the original report, then to the complementary one.
ALL = tuple(product(TWO, repeat=3))
SCREENS = {
    **{f"origin{s}.order{o}": tuple(k for k in ALL if k[0] == s and k[2] == o)
       for s, o in product(TWO, repeat=2)},
    **{f"both.order{o}": tuple(k for k in ALL if k[2] == o) for o in TWO},
    "all": ALL,
}


def physical(votes, i, order):
    a, b, _ = votes[2*i+order]
    check(isfinite(a) and isfinite(b), "Nonfinite choice")
    return "x" if a == b else str(int(b > a) ^ order)


def screen(answers, keys):
    """Uses the person partition, never the default or the intended table."""
    names = {}
    for key in keys:
        left, right = answers[key]
        if left == "x" or left != right:
            return False, False
        names.setdefault(key[1], set()).add(left)
    # A single person's stronger check just adds consistency across orders.
    consistent = all(len(group) == 1 for group in names.values())
    different = len(set.union(*names.values())) == len(names)
    return True, consistent and different


def target_ok(answers, keys):
    return all(answers[k] == (str(k[1]), str(k[1])) for k in keys)


def votes_for(data, prior, rid, j, route, mask, flipped):
    row = data[rid]
    op = f"set{j}"
    cells = row["edits"][op]["cells"]
    if route in NEW:
        name = route + (".opposite" if flipped else ".own")
        return cells[row["aliases"][name]]["votes"]
    if route == "dev0":
        key = "S4.cross" if flipped else "S4.late"
        return prior[rid]["edits"][op]["cells"][key]["votes"]
    return cells[f"{mask:02}.{route[-1]}"]["votes"]


def read_route(case, j, route, data, prior):
    base = case["mask"]
    prefix, clause = case["table"].rsplit("-", 1)[0], case["clause"]
    protected = 0
    answers = {}
    for s, person in product(TWO, repeat=2):
        origin = 15-base if s else base
        rid = coordinates(f"{prefix}-{origin:02}", clause, person)
        for flip in TWO:
            mask = 15-origin if flip else origin
            votes = votes_for(data, prior, rid, j, route, mask, flip)
            for i, order in product(R, TWO):
                choice = physical(votes, i, order)
                if i == j:
                    answers.setdefault((s, person, order), []).append(choice)
                else:
                    protected += choice == str((mask >> i) & 1)
    return {k: tuple(v) for k, v in answers.items()}, protected


def records(fresh):
    file = "fresh_pairs.csv" if fresh else "order_pairs.csv"
    with (HERE/file).open(newline="") as stream:
        index = {}
        for row in csv.DictReader(stream):
            key = ((row["noun"], row["adjectives"], int(row["mask"])) if fresh
                   else (row["table"], int(row["shift"])))
            key += (int(row["clause"]), int(row["j"]))
            check(key not in index, key)
            index[key] = row
    for stem in STEMS:
        data = read_bank(HERE/("evaluate" if fresh else "read"), stem)
        prior = {} if fresh else read_bank(OLD/"read", stem)
        inputs = HERE/"fresh"/f"{stem}.json" if fresh else OLD/stem/"candidates.json"
        for case in load(inputs)["cases"]:
            if case["donor"] or case["mask"] > 7:
                continue
            c = case["clause"]
            for j in R:
                if fresh:
                    saved = index.pop((case["menu"], case["pair"], case["mask"], c, j))
                for route in NEW if fresh else DEV:
                    if not fresh:
                        saved = index.pop((case["table"], int(route[-1]), c, j))
                    answers, kept = read_route(case, j, route, data, prior)
                    target = target_ok(answers, ALL)
                    exact = controls = True
                    if fresh:
                        if not route.startswith("supplied"):
                            exact = saved["original_exact" if route == "original" else "next_exact"] == "True"
                        controls = saved[route+"_controls"] == "True"
                        registered = saved[route] == "True"
                    else:
                        controls = saved["eligible"] == "1"
                        registered = saved["supplied"] == "1"
                    check(registered == (target and kept == 48 and exact and controls), (case["id"], j, route))
                    yield dict(route=route, table=case["table"], clause=c, j=j, mask=case["mask"],
                               choices="".join("".join(answers[k]) for k in ALL), kept=kept,
                               target=int(target), exact=int(exact), controls=int(controls),
                               endpoint=int(registered)), answers
    check(not index, file)


def motion(row, answers, counts):
    """Relate both choices to the intended visible name on exact Reset reports only."""
    relation = Counter()
    for (s, person, _), (x, y) in answers.items():
        old = str(((row["mask"] >> row["j"]) & 1) ^ s)
        if "x" in (x, y):
            relation["tie"] += 1
        elif x != y:
            relation["follows" if x == old else "opposes"] += 1
        else:
            relation["correct" if x == str(person) else "wrong"] += 1
    for group in ("all", str(row["j"])):
        entry = counts[group]
        entry.update(relation)
        entry["pairs"] += 1
        entry["target"] += row["target"]
        entry["any_follow"] += bool(relation["follows"])
        entry["all_follow"] += relation["follows"] == 8
        entry["only_follow_errors"] += bool(relation["follows"]) and set(relation) <= {"follows", "correct"}
        entry["aligned_target"] += all(x == str(k[1]) for k, (x, y) in answers.items())
        entry["crossed_target"] += all(y == str(k[1]) for k, (x, y) in answers.items())


def units():
    for k in ALL:
        yield "one_order_one_person", (k,)
    for s, d in product(TWO, repeat=2):
        yield "both_orders_one_person", tuple(k for k in ALL if k[:2] == (s, d))
    for s in TWO:
        yield "one_origin", tuple(k for k in ALL if k[0] == s)
    yield "both_origins", ALL


def recount():
    examples, by_unit, partial = [], [], []
    moves = {k: Counter() for k in ("all", "0", "1", "2", "3")}
    groups = {r: [] for r in NEW+DEV}
    for fresh in (True, False):
        for row, answers in records(fresh):
            examples.append(row)
            groups[row["route"]].append((row, answers))
            if row["route"] == "reset" and row["kept"] == 48 and row["exact"]:
                motion(row, answers, moves)
    for route, group in groups.items():
        check(len(group) == (1152 if route in NEW else 384), route)
        counts = {}
        for label, keys in units():
            totals = counts.setdefault(label, Counter())
            for row, answers in group:
                stable, strong = screen(answers, keys)
                ok = target_ok(answers, keys)
                check(not ok or strong, "A correct choice cannot fail the check")
                totals.update(n=1, correct=int(ok), stable=int(stable), consistent=int(strong))
        for label, counts_for_unit in counts.items():
            by_unit.append(dict(route=route, unit=label, **counts_for_unit))
        for label, keys in SCREENS.items():
            for kind in ("stable", "consistent"):
                totals = Counter()
                for row, answers in group:
                    passes = screen(answers, keys)[int(kind == "consistent")]
                    check(not row["target"] or passes, "A correct destination cannot fail a subset")
                    if passes:
                        totals.update(pass_count=1, destination_miss=1-row["target"],
                                      protection_miss=int(row["kept"] < 48), endpoint_miss=1-row["endpoint"])
                partial.append(dict(route=route, subset=label, check=kind, choices=2*len(keys), n=len(group),
                                    **{k: totals[k] for k in ("pass_count", "destination_miss",
                                                             "protection_miss", "endpoint_miss")}))
    return examples, by_unit, partial, moves


if __name__ == "__main__":
    examples, by_unit, partial, moves = recount()
    write_csv("stability.csv", examples)
    write_csv("stability_units.csv", by_unit)
    write_csv("stability_screens.csv", partial)
    save_once(HERE/"stability_motion.json", moves)
    print("Paired results by route", [r for r in by_unit if r["unit"] == "both_origins"])
