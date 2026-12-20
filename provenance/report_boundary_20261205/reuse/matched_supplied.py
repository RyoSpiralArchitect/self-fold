"""Check genuine and supplied reports at identical tables, donors, edit and cue."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def raw_hits(record, op):
    rows = record["judgments"]
    choices = [(q["row"] == int(op[3:]), q["a"] > q["b"] if q["gold"] == "A" else q["b"] > q["a"])
               for q in rows if q["op"] == op]
    if len(choices) != 8 or sum(x for x, _ in choices) != 2:
        raise ValueError("Wrong set of row queries")
    return dict(target=all(v for target,v in choices if target),
                retained=all(v for target,v in choices if not target), joint=all(v for _,v in choices))


def counts():
    primary = {r["id"]:r for r in load(HERE.parent / "native/records.jsonl.gz")}
    pairs = defaultdict(dict)
    for r in load(HERE / "records.jsonl.gz"):
        p = primary[r["id"]]
        for op in ("set0","set1","set2","set3"):
            key = p["table"],tuple(p["permutation"]),p["clause"],r["menu_order"],op
            if p["donor"] in pairs[key]:
                raise ValueError("Repeated donor")
            pairs[key][p["donor"]] = {
                name:raw_hits(route, op) for name,route in (("written_full",r["routes"]["full"]),
                ("written_compact",r["routes"]["compact"]),("supplied_full",p["routes"]["full_faithful"]),
                ("supplied_compact",p["routes"]["faithful"]))}
    score = defaultdict(Counter)
    for ds in pairs.values():
        if set(ds) != {0,1}:
            raise ValueError("Incomplete donor pair")
        for model in ("full","compact"):
            for k in ("target","retained","joint"):
                written = all(v["written_" + model][k] for v in ds.values())
                supplied = all(v["supplied_" + model][k] for v in ds.values())
                score[model+"/"+k].update(n=1, written=written,supplied=supplied, both=written and supplied,
                                          written_only=written and not supplied,supplied_only=supplied and not written,
                                          neither=not supplied and not written)
    check = json.loads((HERE / "result.json").read_text())
    for model in ("full","compact"):
        for k in ("target","retained","joint"):
            if score[model+"/"+k]["written"] != check["paired_edits"]["all/"+model][k] or score[model+"/"+k]["n"]!=128:
                raise ValueError("Independent aggregation differs")
    return score


if __name__ == "__main__":
    print(json.dumps(counts(),sort_keys=True,indent=2))
