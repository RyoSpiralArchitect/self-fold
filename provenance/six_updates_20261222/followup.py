"""Post-scoring arithmetic from the candidate CSV. Does the eight-update clue survive ties?"""

from collections import Counter
import csv
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
KEYS = ("full", "table", "target", "losses")
SEEDS = tuple(str(i) for i in range(121711, 121719))
POOLS = ("cedar", "birch", "pine")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def vector(row):
    return tuple(Q(row[k]) for k in KEYS)


def avg(rows):
    return tuple(map(mean, zip(*rows, strict=True)))


def record(values):
    return dict(zip(KEYS, values, strict=True))


def favorable(x, y):
    return x[0] > y[0] and x[1] > y[1] and x[2] >= y[2] and x[3] <= y[3]


def calculate():
    result = json.loads((HERE / "result.json").read_bytes())
    bounds = json.loads((HERE / "bounds.json").read_bytes())
    with (HERE / "candidate_outcomes.csv").open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    data = {(r["seed"], r["pool"], int(r["step"])): r for r in raw}
    require(len(raw) == 48 and set(data) == set(product(SEEDS, POOLS, (4, 6))), "incomplete grid")
    pool_order = []
    tied_sets = []
    ceilings = {}
    for seed in SEEDS:
        for p in POOLS:
            require(all(data[seed, p, 4][k] == data[seed, p, 6][k]
                        for k in ("flags", "selected", "minimum")), "different choices across depths")
        chosen, = [p for p in POOLS if int(data[seed, p, 4]["selected"])]
        tied = tuple(p for p in POOLS if int(data[seed, p, 4]["minimum"]))
        require(chosen in tied, "winner outside tie")
        pool_order.append(chosen)
        tied_sets.append(tied)
        ceilings[seed] = {k: max(int(data[seed, p, 4][k]) for p in POOLS) for k in ("full", "target")}

    def value(picks, step):
        return avg(vector(data[s, p, step]) for s, p in zip(SEEDS, picks, strict=True))

    focus = avg(vector(data[s, p, 6]) for s, p in product(SEEDS, POOLS))
    require(focus == vector(result["means"]["blind6"]), "focus mismatch")
    upper = {k: Q(sum(r[k] for r in ceilings.values()), len(SEEDS)) for k in ("full", "target")}
    require(upper["full"] == Q(bounds["unrestricted"]["full_max"]), "full ceiling")
    if upper["target"] < focus[2]:
        require(bounds["unrestricted"]["nonworse_focus_target"] == 0, "enumeration versus separable bound")
    require(value(pool_order, 6) == vector(result["means"]["selected6"]), "chosen continuation")
    combos = []
    for picks in product(*tied_sets):
        s4, s6 = value(picks, 4), value(picks, 6)
        mix = avg(vector(data[s, p, 6]) for s, p in product(SEEDS, picks))
        combos.append(dict(picks=list(picks), fixed=list(picks) == pool_order, at_four=record(s4),
                           at_six=record(s6), mix_at_six=record(mix),
                           favorable_vs_uniform6=favorable(s6, focus), favorable_vs_mix6=favorable(s6, mix)))
    tie = avg(vector(r["at_six"]) for r in combos)
    tie_mix = avg(vector(r["mix_at_six"]) for r in combos)
    require(avg(vector(r["at_four"]) for r in combos) == vector(result["means"]["tie4"]), "tied winners")
    require(sum(r["fixed"] for r in combos) == 1, "original picks")
    # Retention is counted against the copy at both endpoints. Count repeated failures separately.
    events = result["events"]
    origins = Counter(e["direction"].split(":")[-2] for e in events)
    targets = Counter(e["direction"].split(":")[-1] for e in events)
    broken = sum(int(e["direction"].split(":")[-2][-1]) in e["failed"] for e in events)
    return dict(step4_maxima=ceilings, mean_upper_bound=upper, focused6=record(focus),
                tie_assignments=combos, tie_continued6=record(tie), tie_mix6=record(tie_mix),
                tie_favorable_vs_uniform6=favorable(tie, focus), tie_favorable_vs_mix6=favorable(tie, tie_mix),
                retention_events=dict(n=len(events), origins=origins, destinations=targets, old_row_failed=broken,
                                      destination_correct=sum(e["destination"] for e in events)))


if __name__ == "__main__":
    raw = (json.dumps(calculate(), default=str, sort_keys=True, indent=2) + "\n").encode()
    file = HERE / "followup.json"
    if file.exists():
        require(file.read_bytes() == raw, "post-scoring checks changed")
    else:
        file.write_bytes(raw)
    print(raw.decode().strip())
