"""Replay a reading order chosen from answers to a different role clause order."""

from collections import Counter
from itertools import product

from experiments.relay_distillation import stored_start_panel as plan, stored_start_summary as summary
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_score import relation
from experiments.relay_distillation.stored_start_writing import export


def choose(s, inspect):
    """No label, test answers or row assignment in this interface."""
    require(s in plan.STARTS, "Unknown start")
    for n, delta in enumerate((0, -1, 1, 2), 1):
        r = (s + delta) % 4
        answers = inspect(r)
        require(len(answers) == 16 and set(answers) <= set("01?"), "Bad choice string")
        if relation(answers)[1]:
            return r, n, True
    return s, 4, False


def other_key(key, c, j):
    stem, suffix = key.rsplit("-c", 1)
    require(suffix == f"{c}-j{j}" and c in (0, 1), "Crossing ID changed")
    return f"{stem}-c{1-c}-j{j}"


def pick_orders(grid, s):
    """Take a decision for every key, before looking up its held-clause scores."""
    result = []
    for key, row in grid["written", s, s].items():
        other = other_key(key, row["clause"], row["j"])
        inspection = []
        def answers(r):
            trial = grid["written", s, r][other]
            require(trial["clause"] == 1-row["clause"] and other != key and
                    all(trial[h] == row[h] for h in ("mask", "names", "noun", "j", "s")),
                    "Mismatched inspection")
            inspection.append(r)
            return trial["choices"]

        r, tries, found = choose(s, answers)
        require(len(set(inspection)) == tries, "Repeated query")
        result.append(dict(key=key, inspect=other, s=s, r=r, clause=row["clause"], found=int(found),
                           changed=int(s != r), queries=tries*16))
    return result


def compare(grid, picks):
    match = [grid["written", p["s"], p["s"]][p["key"]] for p in picks]
    chosen = [grid["written", p["s"], p["r"]][p["key"]] for p in picks]
    expect = [grid["written", p["s"], r][p["key"]] for p, r in product(picks, plan.STARTS)]
    expectation = {k: sum(x[k] for x in expect)/4 for k in ("target", "kept", "passed", "coherent", "exact")}
    agree = sum(x["coherent"] and p["found"] for p, x in zip(picks, chosen, strict=True))
    return dict(n=len(picks), found=sum(x["found"] for x in picks), also_coherent=agree,
                changed=sum(x["changed"] for x in picks),
                cost=sum(x["queries"] for x in picks), attempts=dict(Counter(str(x["queries"]) for x in picks)),
                match_to_choice=summary.compare(zip(match, chosen, strict=True)), expected_uniform=expectation)


def main():
    grid = summary.from_disk()
    picks = [p for s in plan.STARTS for p in pick_orders(grid, s)]
    require(len(picks) == len({(p["s"], p["key"]) for p in picks}) == 4608, "Missing picks")
    out = {}
    for s in (*plan.STARTS, "all"):
        for clause in (0, 1, "all"):
            subgroup = [p for p in picks if s in (p["s"], "all") and clause in (p["clause"], "all")]
            out[f"{s}.{clause}"] = compare(grid, subgroup)
    export("reuse.csv", picks)
    save_once(plan.HERE/"reuse.json", out)
    for k in ("all.all", "all.0", "all.1"):
        print(k, out[k]["cost"], out[k]["match_to_choice"]["passed"], out[k]["match_to_choice"]["kept"])


if __name__ == "__main__":
    main()
