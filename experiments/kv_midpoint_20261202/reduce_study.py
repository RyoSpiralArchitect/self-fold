"""Table-level paired scoring, including the intact-context and zero controls."""
import json
from math import comb
from pathlib import Path
import sys
from panel import pairs

ROUTES = ("L", "B", "zero", "source_text", "report_text")
def load(path):
    return json.loads(path.read_text())

def assess(item, r, route):
    if item["id"] != r["id"] or [d["id"] for d in item["donors"]] != [d["id"] for d in r["donors"]]:
        raise ValueError("Mismatched table")
    groups = {key: [] for key in ("rows", "edit", "unchanged")}
    native = []
    for phase, queries in [("pre", [q for q in item["queries"] if q["kind"] == "row"]),
                           ("post", item["post_queries"])]:
        for i, donor in enumerate(r["donors"]):
            outputs = donor["routes"][route][phase]
            if set(outputs) != {q["id"] for q in queries}:
                raise ValueError("Incomplete evaluation")
            for q in queries:
                o = outputs[q["id"]]
                gold = q["gold"][i]
                group = "rows" if phase == "pre" else "edit" if q["changed_address"] else "unchanged"
                groups[group].append(o["label"] == gold)
                native.append(o["raw_greedy"] == gold)
    if [len(v) for v in groups.values()] != [16, 4, 12]:
        raise ValueError("Invalid denominators")
    return dict(strict=all(all(v) for v in groups.values()), native_strict=all(native),
                native_correct=sum(native), correct=sum(sum(v) for v in groups.values()),
                **{group + "_strict": all(v) for group, v in groups.items()},
                **{group + "_correct": sum(v) for group, v in groups.items()})

def rank(results):
    return tuple(sum(r[k] for r in results) for k in ("strict", "edit_strict", "correct"))

def summarize(out):
    def read(split, prefix=""):
        return [(p, load(out / (prefix + p["id"] + ".json"))) for p in pairs(split)]
    ranks = {k: rank([assess(p, r, "L") for p, r in read("dev", k + "-")])
             for k in ("zero_step", "active_one")}
    winner = max(ranks, key=lambda k: (ranks[k], k == "zero_step"))
    lock = load(out / "selected.json")
    if lock != {"selected": winner, "ranking": {k:list(v) for k,v in ranks.items()}}:
        raise ValueError("Invalid selection")
    records = read("final")
    each = {arm: [assess(p, r, arm) for p, r in records] for arm in ROUTES}
    totals = {arm: {k: sum(v[k] for v in items) for k in items[0]} for arm, items in each.items()}
    discord = {"both":0, "L_only":0, "B_only":0, "neither":0}
    for l, b in zip(each["L"], each["B"], strict=True):
        key = ("both" if b["strict"] else "L_only") if l["strict"] else ("B_only" if b["strict"] else "neither")
        discord[key] += 1
    a,b=discord["L_only"],discord["B_only"]
    n=a+b
    pval = min(1., 2*sum(comb(n,k) for k in range(min(a,b)+1))/2**n)
    candidate = (all(totals[x]["strict"] >= 12 and totals[x]["edit_strict"] >= 14
                     for x in ("source_text", "L")) and totals["L"]["strict"]-totals["zero"]["strict"] >= 4)
    reports = [d["report"] for _, r in records for d in r["donors"]]
    return dict(selection=lock, final=totals, discord=discord, sign_p=pval, candidate=candidate,
                cost_supported=candidate and a>b and pval<.05,
                reports=dict(total=len(reports), unique=len({r["text"] for r in reports}),
                             eos=sum(r["stop"]=="eos" for r in reports),
                             donor_identical=sum(r["donors"][0]["report"]["text"]==r["donors"][1]["report"]["text"] for _,r in records)))

if __name__=="__main__":
    out=Path(sys.argv[1])
    with (out/"summary.json").open("x") as f:
        json.dump(summarize(out),f,indent=2,sort_keys=True)
        f.write("\n")
