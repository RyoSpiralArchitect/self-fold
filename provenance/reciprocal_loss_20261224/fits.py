"""Exploratory training diagnostics, using only forward passes already needed by the optimizer."""

from collections import Counter

from .tables import export, groups, read_csv, require


def correct_sides(row):
    return {k for k in ("f", "r") if int(row["errors_"+k]) == 0}


def hardest(rows):
    return Counter(r["harder"] for r in rows)


def run():
    data = read_csv("per_pair_training.csv")
    index = {(r["fit"], r["pair_index"], r["arm"], int(r["trained_steps"])): r for r in data}
    require(len(data) == len(index) == 144*14, "Training keys")
    start = [r for r in data if r["trained_steps"] == "2" and r["arm"] == "uniform"]
    require(len(start) == 144, "Common prefix")
    rows = []
    for arm in ("uniform", "paired"):
        for n in range(2, 8):
            for pair in ("all", "1-3", "2-3"):
                batch = [r for r in start if pair in ("all", r["pair"])]
                current = [index[r["fit"], r["pair_index"], arm, n] for r in batch]
                one, ending = Counter(), Counter()
                for before, after in zip(batch, current, strict=True):
                    require(before["uid"] == after["uid"], "Pair identity")
                    a, b = correct_sides(before), correct_sides(after)
                    ending["both"] += len(b) == 2
                    ending["previously_both_lost"] += len(a) == 2 and len(b) < 2
                    ending["change_from_step2"] += after["harder"] != before["harder"]
                    ending["directions"] += len(b)
                    if len(a) == 1:
                        one["start_one"] += 1
                        one["harder_missing_at2"] += before["harder"] != "=" and before["harder"] not in a
                        one["opposed_gradients_at2"] += before["grad_cos"] != "" and float(before["grad_cos"]) < 0
                        one["both"] += len(b) == 2
                        one["original_only"] += a == b
                        one["reverse_only"] += a != b and len(b) == 1
                        one["neither"] += not b
                hard = hardest(current)
                require(sum(hard.values()) == len(batch), "All training pairs")
                rows.append(dict(arm=arm, steps=n, pair=pair, pairs=len(batch), both=ending["both"],
                    directions=ending["directions"], harder_f=hard["f"], harder_r=hard["r"], tied=hard["="],
                    harder_changed=ending["change_from_step2"], lost_from_both=ending["previously_both_lost"],
                    start_one=one["start_one"], harder_missing_at2=one["harder_missing_at2"],
                    opposed_gradients_at2=one["opposed_gradients_at2"], one_both=one["both"],
                    one_original_only=one["original_only"], one_reverse_only=one["reverse_only"],
                    one_neither=one["neither"]))
    export("training_paths.csv", rows)
    show = [r for r in rows if r["steps"] == 2 and r["arm"] == "uniform"]
    for r in show:
        print(r["pair"], r["pairs"], "forward harder", r["harder_f"], "reverse harder", r["harder_r"],
              "of the", r["start_one"], "one-way pairs, missing side harder in", r["harder_missing_at2"])
    for (arm, step), aligned in groups(rows, lambda r: (r["arm"], r["steps"])):
        r = next(x for x in aligned if x["pair"] == "all")
        if step in (3, 6, 7):
            print(arm, step, r["one_both"], "learned and kept", r["one_reverse_only"],
                  "reverse only", r["harder_changed"], "different harder side")


if __name__ == "__main__":
    run()
