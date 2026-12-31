"""Identify switched-display defects from recorded reports and choices before grading."""
from collections import Counter
import csv

from experiments.relay_distillation import stored_start_panel as plan
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_writing import export
from . import followup, reach


def read(name):
    with (plan.HERE/name).open(newline="") as stream:
        yield from csv.DictReader(stream)


def candidate(agree, answers, j):
    """No expected label, assignment, name identity, margin or outcome."""
    if not agree or not reach.consistent(answers, j)[1] or not followup.both_names(answers, j):
        return False
    own = [32*origin+8*person+2*j+order for person in range(2)
           for origin in range(2) for order in range(2)]
    person0, person1 = [{answers[i] for i in items} for items in (own[:4], own[4:])]
    if not (len(person0) == len(person1) == 1 and person0 | person1 == {"0", "1"}):
        return False
    return any(answers[i+16] != answers[i] for i in own)


def select():
    # The flag is computed solely from raw texts and the two public names in copy_reports.act.
    reports = {(t["key"], t["s"]): t["flagged"] == "0" for t in read("copy_reports.csv")}
    require(len(reports) == 1152, "Incomplete report checks")
    picked = {}
    for x in read("pairs.csv"):
        if x["kind"] == "written":
            key = x["key"], x["s"], x["r"]
            agree = reports[x["key"].rsplit("-j", 1)[0], x["s"]]
            require(key not in picked, "Duplicate pairing")
            picked[key] = candidate(agree, x["answers"], int(x["j"]))
    require(len(picked) == 18432, "Panel incomplete")
    return picked


def score(picked):
    groups, trace = {}, []
    for x in read("pairs.csv"):
        if x["kind"] != "written":
            continue
        key, s, r = x["key"], x["s"], x["r"]
        selected = picked[key, s, r]
        gold = x["exact"] == x["kept"] == x["target_own"] == "1" and x["target_opposite"] == "0"
        tags = ["all", s+"."+r]
        if x["j"] == "2":
            tags.append(s+"."+r+".on_off")
        for group in tags:
            groups.setdefault(group, Counter()).update(
                dict(n=1, selected=selected, eligible=gold, hit=selected and gold,
                     false_alarm=selected and not gold, missed=gold and not selected))
        if selected or gold:
            trace.append(dict(key=key, s=s, r=r, selected=int(selected), eligible=int(gold)))
    require(groups["0.0.on_off"]["eligible"] == 42 and groups["all"]["n"] == len(picked), "Wrong support")
    return {k: dict(v) for k, v in groups.items()}, trace


def main():
    picked = select()
    totals, trace = score(picked)
    export("candidates.csv", trace)
    save_once(plan.HERE/"candidates.json", totals)
    for k in ("0.0.on_off", "0.0", "all"):
        print(k, totals[k])


if __name__ == "__main__":
    main()
