"""Replay matched source-oriented A/B margins on the choices separating the two target rows."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(pairs):
    changes = [after - before for before, after in pairs]
    return dict(n=len(pairs), larger=sum(x > 0 for x in changes), smaller=sum(x < 0 for x in changes),
                equal=changes.count(0), median_change=median(changes),
                source_before=sum(x > 0 for x, _ in pairs), source_after=sum(y > 0 for _, y in pairs),
                gain=sum(x <= 0 < y for x, y in pairs), loss=sum(y <= 0 < x for x, y in pairs),
                ties_after=sum(y == 0 for _, y in pairs))


def replay(study):
    raw = study / "native/records.jsonl.gz"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != json.loads((study / "native/closed.json").read_bytes())["records_sha256"]:
        raise ValueError("Native closure and observations disagree")
    panel = json.loads((study.parent / "edit_tail_20261208/panel.json").read_bytes())
    cases = {(r["id"], r["menu_order"]): r for r in panel["cases"]}
    qualified = {(rid, u["menu_order"], u["recipient_op"], u["source_op"])
                 for u in panel["units"] if u["recipient_qualified"] and u["source_qualified"]
                 for rid in u["donor_ids"]}
    comparisons = (("sham", "tail8"), ("sham", "address2"), ("tail8", "address2_tail8"),
                   ("address2", "address2_tail8"))
    obs = defaultdict(lambda: defaultdict(list))
    with gzip.open(raw, "rt") as stream:
        for r in map(json.loads, stream):
            rid, cue, i, j = r["id"], r["menu_order"], r["recipient_op"], r["source_op"]
            qualified.remove((rid, cue, i, j))
            c = cases[rid, cue]
            for x, y in comparisons:
                a = {(q["row"], q["order"]): q for q in r["cells"][x]["judgments"]}
                for b in r["cells"][y]["judgments"]:
                    row, order = b["row"], b["order"]
                    old = a[row, order]
                    if b["prompt_sha256"] != old["prompt_sha256"]:
                        raise ValueError("Matched branches received different questions")
                    prior = c["donor"] if f"set{row}" == i else c["rows"][row]
                    desired = c["donor"] if f"set{row}" == j else c["rows"][row]
                    if desired != prior:
                        sign = 1 if desired == order else -1
                        pair = sign * (old["a"] - old["b"]), sign * (b["a"] - b["b"])
                        obs[f"{x}_to_{y}"]["new_row" if f"set{row}" == j else "old_row"].append(pair)
    if qualified or len(obs) != len(comparisons):
        raise ValueError("Incomplete paired panel")
    out = {}
    for comparison, groups in obs.items():
        if any(len(groups[name]) != 32 for name in ("new_row", "old_row")):
            raise ValueError("Missing or extra discriminating observations")
        out[comparison] = {name: summarize(pairs) for name, pairs in groups.items()}
    return out


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).resolve().parent), sort_keys=True, indent=2))
