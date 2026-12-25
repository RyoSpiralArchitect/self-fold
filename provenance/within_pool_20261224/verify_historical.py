"""Second path to the retrospective comparison using physical donor answers and report text."""

from collections import Counter, defaultdict
from csv import DictReader
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from provenance.inspection_timing_20261222 import audit as past

HERE = Path(__file__).resolve().parent


def verify():
    past.screen()
    for stage in ("look1", "look2"):
        past.choices(stage)
    decisions = [past.read(past.HERE / f"look{step}/decision.json")["choices"] for step in (1, 2)]
    scores = defaultdict(dict)
    names = ["copy"] + [f"{k}_s{t}" for k in past.FITS for t in (1, 2, 6, 8)]
    for key, pair, _ in past.paired("evaluate", names):
        j = key[3]
        for model in names:
            if model.endswith(("_s1", "_s8")):
                continue
            hits = []
            for case, record in pair:
                initial, default = past.policy(case)
                answer = past.actions(case, record["cells"][model])
                hits.extend(pair_answer == [default if r == j else initial[r]]*2
                            for r, pair_answer in enumerate(answer))
            scores[model][key] = all(hits), all(x for k, x in enumerate(hits) if k % 4 != j)
    cases = past.bank("intake")[0]
    plan = past.read(past.HERE / "selection.json")["fits"]
    layouts, moves, nouns = {}, {}, {}
    for model in past.FITS:
        rows = [uid.split(":") for uid in plan[model]]
        nouns[model] = {cases[c]["menu"] for c, *_ in rows}
        layouts[model] = Counter((tuple(cases[c]["rows"]), cases[c]["clause"], i, j) for c, _, i, j in rows)
        moves[model] = Counter((cases[c]["clause"], i, j) for c, _, i, j in rows)
    with (HERE / "historical_pairs.csv").open(newline="") as stream:
        data = list(DictReader(stream))
    actual = {(v["fit_a"], v["fit_b"], int(v["step"])): v for v in data}
    expected = {(a, b, step) for a, b in combinations(past.FITS, 2)
                if a.split("_")[0] == b.split("_")[0] for step in (1, 2)}
    past.check(actual.keys() == expected and len(data) == 264, "exhaustive pair set")
    summary = past.read(HERE / "historical.json")
    past.check(summary["records"] == past.hashed(past.HERE / "evaluate/records.jsonl.gz"), "wrong source")
    for (a, b, step), r in actual.items():
        def alerts(model):
            pool, seed, _ = model.split("_")
            return decisions[step-1][seed]["alerts"][pool]
        ordered = sorted((a, b), key=alerts)
        tied = alerts(a) == alerts(b)
        x, y = ordered
        row = Counter()
        for key, (_, base) in scores["copy"].items():
            (x0, u0), (y0, v0), (x1, u1), (y1, v1) = [scores[f"{fit}_s{k}"][key]
                                                       for k in (2, 6) for fit in ordered]
            old = (x0-y0)*int(not tied)
            end = (x1-y1)*int(not tied)
            diff = (v1-u1)*int(not tied)
            row.update(start=old, end=end, gain=end-old, common_fail=int(not x0 and not y0),
                       common_pass=x0*y0, separate=int(x0 != y0), protected=int(base and u0 and v0),
                       repair=(not x0 and not y0)*end, spoil=-x0*y0*end, split=(x0 != y0)*end,
                       fresh=int(base and u0 and v0)*diff)
        for k, n in dict(row, flags_a=alerts(a), flags_b=alerts(b), flag_tie=int(tied),
                         gap=abs(alerts(a)-alerts(b)), shared=len(nouns[a] & nouns[b]),
                         same_move=int(moves[a] == moves[b]), same_joint=int(layouts[a] == layouts[b])).items():
            past.check(int(r[k]) == n, (k, r, n))
        past.check(r["pool"] == a.split("_")[0], "wrong pool")

    for label, totals in summary["panels"].items():
        pool, step, match = label.split("_", 2)
        rows = [r for r in data if r["step"] == step and pool in ("all", r["pool"]) and
                (match == "within" or (match == "moves" and int(r["same_move"])) or
                 (match in ("joint", "disjoint_joint") and int(r["same_joint"]) and
                  (match == "joint" or not int(r["shared"]))))]
        past.check(len(rows) == totals["pairs"], label)
        if rows:
            distinct = [r for r in rows if r["flags_a"] != r["flags_b"]]
            past.check(len(rows)-len(distinct) == totals["ties"], label)
            for k in ("gain", "repair", "spoil", "fresh", "start", "end"):
                values = [int(r[k]) for r in distinct]
                past.check(Fraction(sum(values), len(rows)*2) == Fraction(totals[k+"_vs_uniform"]) and
                           [sum(f(v) for v in values) for f in (lambda v: v > 0, lambda v: v == 0, lambda v: v < 0)]
                           == [totals[k+"_"+i] for i in ("greater", "same", "less")], (k, label))
    print("Verified 264 pair-by-time rows and 24 summaries from December 22. No new fits.")


if __name__ == "__main__":
    verify()
