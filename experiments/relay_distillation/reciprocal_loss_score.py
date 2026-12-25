"""Score the two continuations from the same step-two state. No fitting or model calls."""

import argparse
from collections import Counter
import csv
import gzip
from io import StringIO
import json
from typing import NamedTuple

from experiments.relay_distillation import reciprocal_loss_evidence as evidence
from experiments.relay_distillation.reciprocal_loss_panel import (
    HERE, OPS, TRAIN, legacy_cases, matched, require, save_once,
)

PANELS = ("cove", "reef")
ENDPOINTS = ("uniform6", "paired6", "uniform8", "paired8")
FULL = "4444"


class Move(NamedTuple):
    panel: str
    fit: str
    uid: str
    table: str
    clause: int
    i: int
    j: int
    copy: str
    start: str
    uniform6: str
    paired6: str
    uniform8: str
    paired8: str

    @property
    def row_pair(self):
        return f"{min(self.i, self.j)}-{max(self.i, self.j)}"

    def protects(self, label):
        hits = getattr(self, label)
        return hits[:self.j] + hits[self.j+1:] == "444"


def make_pairs(panel, units):
    """Validate and join reverses on the full ID, including the same clause and display."""
    by_id = {u["id"]: u for u in units}
    require(len(by_id) == len(units), "Repeated native direction")
    fits = evidence.selection()
    cohort = {(x["model"], x["before"]) for x in legacy_cases()["pairs"]} if panel == "legacy" else None
    seen, pairs = set(), []
    for uid, u in sorted(by_id.items()):
        prefix, a, b = uid.rsplit(":", 2)
        reverse = f"{prefix}:{b}:{a}"
        v = by_id.get(reverse)
        require(a != b and v is not None and
                (a, b) == (u["recipient_op"], u["source_op"]) == (v["source_op"], v["recipient_op"]) and
                all(u[k] == v[k] for k in ("table", "clause", "block", "options")), "Unmatched reverse")
        if OPS.index(a) > OPS.index(b):
            continue
        for name in sorted(fits):
            if cohort is not None and (name, reverse) not in cohort:
                continue
            labels = ["copy", evidence.label(name, "uniform", 2)]
            labels += [evidence.label(name, arm, step) for step in (6, 8) for arm in TRAIN]
            moves = []
            for trial in (u, v):
                counts = ["".join(map(str, trial["row_hits"][k])) for k in labels]
                require(all(len(s) == 4 and set(s) <= set("01234") for s in counts), "Invalid hits")
                moves.append(Move(panel, name, trial["id"], trial["table"], trial["clause"],
                                  OPS.index(trial["recipient_op"]), OPS.index(trial["source_op"]), *counts))
            pairs.append(tuple(moves))
            seen.add((name, reverse))
    if cohort is not None:
        require(seen == cohort and all(bits(p, "start") == "01" and bits(p, "uniform6") == "10"
                                       for p in pairs), "Legacy stratum or transition changed")
        require(Counter(bits(p, "uniform8") for p in pairs) == {"11": 42, "10": 65}, "Legacy endpoint")
    else:
        require(len(pairs)*2 == len(units)*len(fits), "Lost pairs")
    return pairs


def bits(pair, label):
    """First bit denotes smaller-index origin, second denotes larger-index origin."""
    return "".join("1" if getattr(m, label) == FULL else "0" for m in pair)


def outcome(start, end):
    require(start in ("10", "01") and end in ("00", "10", "01", "11"), "Expected single success")
    if end == start:
        return "original_only"
    return {"11": "both", "00": "neither"}.get(end, "reverse_only")


def tally(pairs, label):
    """Preserve the entire 4 x 4 transition matrix even if one stratum is empty."""
    stages = ("00", "10", "01", "11")
    matrix = {a: dict.fromkeys(stages, 0) for a in stages}
    one = dict.fromkeys(("both", "original_only", "reverse_only", "neither"), 0)
    copy_ok = lost = correct = perfect = 0
    for p in pairs:
        a, b = bits(p, "start"), bits(p, label)
        matrix[a][b] += 1
        if a in ("01", "10"):
            one[outcome(a, b)] += 1
        for m in p:
            row = getattr(m, label)
            correct += sum(map(int, row))
            perfect += row[m.j] == "4"
            if m.protects("copy"):
                copy_ok += 1
                lost += not m.protects(label)
    ends = {b: sum(matrix[a][b] for a in stages) for b in stages}
    return dict(pairs=len(pairs), start_one=sum(one.values()), start_both=sum(matrix["11"].values()),
                one=one, repairs=one["both"]+one["reverse_only"],
                original_lost=one["reverse_only"]+one["neither"],
                both=ends["11"], directions=2*ends["11"]+ends["10"]+ends["01"],
                both_lost=sum(matrix["11"].values())-matrix["11"]["11"],
                copy_protected=copy_ok, new_losses=lost, destinations=perfect,
                correct=correct, judgments=len(pairs)*32, transitions=matrix)


def gates(a, b):
    """Compare a to b. An empty denominator makes its comparison unavailable."""
    require(all(a[k] == b[k] for k in ("pairs", "start_one", "start_both", "copy_protected")),
            "Unmatched cohorts")
    learn = preserve = None
    if a["start_one"]:
        learn = (a["one"]["both"] > b["one"]["both"] and
                 a["one"]["reverse_only"] < b["one"]["reverse_only"] and
                 a["repairs"] >= b["repairs"] and a["original_lost"] <= b["original_lost"])
    if a["pairs"] and a["start_both"] and a["copy_protected"]:
        preserve = (a["both"] > b["both"] and a["directions"] >= b["directions"] and
                    a["both_lost"] <= b["both_lost"] and a["new_losses"] <= b["new_losses"] and
                    a["destinations"] >= b["destinations"])
    return dict(learn_keep=learn, preserve=preserve,
                joint=None if learn is None or preserve is None else learn and preserve)


def compare(pairs):
    summaries = {k: tally(pairs, k) for k in ("copy", "start", *ENDPOINTS)}
    return dict(counts=summaries, step8={
        a: gates(summaries[a+"8"], summaries[b+"8"]) for a, b in (TRAIN, TRAIN[::-1])})


def primary(groups):
    require(set(groups) == set(PANELS) and all(m.panel == name for name, values in groups.items()
                                                for p in values for m in p), "Two fresh panels required")
    pairs = groups["cove"] + groups["reef"]
    focus = compare([p for p in pairs if p[0].row_pair == "1-3"])
    rest = compare([p for p in pairs if p[0].row_pair != "1-3"])
    all_pairs = compare(pairs)
    verdict = {}
    for a, b in (TRAIN, TRAIN[::-1]):
        v = all_pairs["step8"][a].copy()
        yes, no = (rest["counts"][t+"8"] for t in (a, b))
        v["focus_learn_keep"] = focus["step8"][a]["learn_keep"]
        v["elsewhere"] = (yes["both"] >= no["both"] and yes["new_losses"] <= no["new_losses"]
                          if yes["copy_protected"] else None)
        if not all(groups.values()):
            v = dict.fromkeys(v)
        verdict[a] = v
    return dict(pooled=all_pairs, off_on_to_on_on_and_back=focus, other_pairs=rest, verdict=verdict)


def archive_parity():
    """Compare raw logits and state hashes for all 73 shared checkpoints on the old tables."""
    def index(path, wanted=None):
        records = {}
        with gzip.open(path / "records.jsonl.gz", "rt") as f:
            for line in f:
                record = json.loads(line)
                key = tuple(record[k] for k in ("bank", "id", "menu_order", "recipient_op", "source_op"))
                if wanted is None or key in wanted:
                    require(key not in records, "Duplicate donor")
                    cells = record.pop("cells")
                    records[key] = (record, {k: c for k, c in cells.items()
                                             if k == "copy" or ("_uniform_s" in k and not k.endswith("s1"))})
        return records

    new = index(HERE / "legacy")
    old = index(matched.HERE / "evaluate", new)
    require(len(new) == 64 and all(len(c) == 73 for _, c in new.values()) and new == old,
            "Historical answer or cache differs")
    return dict(donor_records=len(new), states_per_donor=73, judgments=len(new)*73*8)


def write_moves(path, pairs):
    s = StringIO()
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(Move._fields)
    writer.writerows(m for p in pairs for m in p)
    data = s.getvalue().encode("ascii")
    if path.exists():
        require(data == path.read_bytes(), f"Unexpected change to {path.name}")
    else:
        with path.open("xb") as f:
            f.write(data)


def run(legacy=False):
    groups = {}
    for panel in PANELS:
        pairs = make_pairs(panel, evidence.measurements(panel))
        groups[panel] = pairs
        write_moves(HERE / f"{panel}_moves.csv", pairs)
        save_once(HERE / f"{panel}_results.json", compare(pairs))
    result = primary(groups)
    save_once(HERE / "primary.json", result)
    for k, v in result["pooled"]["counts"].items():
        print(k, v["one"], "total round trips", v["both"], "copy losses", v["new_losses"])
    print("step eight", result["verdict"])
    if legacy:
        pairs = make_pairs("legacy", evidence.measurements("legacy"))
        known = dict(archive_parity=archive_parity(), counts=compare(pairs)["counts"])
        write_moves(HERE / "legacy_moves.csv", pairs)
        save_once(HERE / "legacy_results.json", known)
        print("historical cases only", {k: v["one"] for k, v in known["counts"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy", action="store_true")
    run(cli.parse_args().legacy)
