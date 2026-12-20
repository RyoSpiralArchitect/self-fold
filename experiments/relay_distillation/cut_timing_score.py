"""Score matched cache cuts on every donor, edit, clause order and native answer order."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

from experiments.relay_distillation.report_reentry_score import OPS, report, validate_native


SETTINGS = ("learned", "zero")
ROUTES = ("early8", "late8", "early_suffix", "late_suffix", "restored", "full")
OUTCOMES = ("target", "retained", "joint")
CONTRASTS = (
    ("early8", "late8"),
    ("early_suffix", "late_suffix"),
    ("late8", "late_suffix"),
    ("early8", "early_suffix"),
    ("late_suffix", "full"),
    ("restored", "full"),
    ("early_suffix", "restored"),
    ("late8", "full"),
    ("early8", "full"),
)
WRITER_SHA = "8aff2a5a2dd05c95b0a439689de7eea41c1c07f465fc2c6ca15917231d61281d"
OLD_READER_SHA = "dfd5036fca8be86fe7a164a0f3b912b8d43cf1861f0069007219bc84c0e8e757"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target_margins(route):
    # Positive means the answer favours donor 1's physical action, independent of A/B order.
    return {(r["op"], r["order"]): r["margin"] * (1 if r["order"] else -1)
            for r in route["judgments"] if r["op"] == f"set{r['row']}"}


@dataclass(frozen=True)
class Unit:
    table: str
    clause: int
    cue: int
    op: str
    registered: bool
    readings: dict


def donor_pair(first, second, op):
    left, gaps_left = first
    right, gaps_right = second
    a, b = left[op], right[op]
    selected = (*a["selected"], *b["selected"])
    gaps = [gaps_right[op, order] - gaps_left[op, order] for order in (0, 1)]
    return dict(target=a["target"] and b["target"], retained=a["retained"] and b["retained"],
                joint=a["joint"] and b["joint"], addressed_hits=a["addressed_hits"]+b["addressed_hits"],
                untouched_hits=a["other_hits"]+b["other_hits"], greedy_hits=a["greedy_hits"]+b["greedy_hits"],
                single_donor_target=a["target"]+b["target"], target_ties=selected.count(None),
                any_target_tie=None in selected, all_target_ties=selected.count(None)==4,
                donor_gaps=gaps, positive_shift_both=all(x>0 for x in gaps))


def summarize(values):
    counts = Counter(dict.fromkeys(("n", *OUTCOMES, "addressed_hits", "untouched_hits", "greedy_hits",
                                   "single_donor_target", "target_ties", "any_target_tie", "all_target_ties",
                                   "positive_shift_both"), 0))
    gaps = []
    for value in values:
        counts["n"] += 1
        counts.update({k:v for k,v in value.items() if k != "donor_gaps"})
        gaps.extend(value["donor_gaps"])
    counts["target_choices"] = 4*counts["n"]
    counts["untouched_choices"] = 12*counts["n"]
    counts["all_choices"] = 16*counts["n"]
    counts["donor_margin_comparisons"] = len(gaps)
    counts["positive_donor_margin_changes"] = sum(x>0 for x in gaps)
    counts["median_donor_margin_change"] = median(gaps) if gaps else None
    return dict(counts)


def transition(left, right, outcome):
    if len(left) != len(right):
        raise ValueError("Unpaired route decisions")
    cells = {"both":0, "gain":0, "loss":0, "neither":0}
    ta = tb = 0
    for a,b in zip(left, right, strict=True):
        before, after = a[outcome], b[outcome]
        if before and after:
            cells["both"] += 1
        elif after:
            cells["gain"] += 1
            ta += a["any_target_tie"]
        elif before:
            cells["loss"] += 1
            tb += b["any_target_tie"]
        else:
            cells["neither"] += 1
    return dict(cells, n=len(left), net=cells["gain"]-cells["loss"],
                gain_with_target_tie_before=ta, loss_with_target_tie_after=tb)


def collapse(units, route, shared_dims):
    groups = defaultdict(list)
    for u in units:
        groups[tuple(getattr(u,k) for k in shared_dims)].append(u.readings[route])
    expect_dims = {"table":8, "clause":2, "cue":2, "op":4}
    expected = 1
    for name in set(expect_dims)-set(shared_dims):
        expected *= expect_dims[name]
    if any(len(group) != expected for group in groups.values()):
        raise ValueError("Incomplete collapsed group")
    return dict(n=len(groups), **{outcome:sum(all(v[outcome] for v in group) for group in groups.values())
                                  for outcome in OUTCOMES})


def factorial(units):
    # Cell order is (edit prefix, query prefix) = (0,0), (1,0), (0,1), (1,1).
    routes = ("early_suffix", "late_suffix", "restored", "full")
    result = {}
    for outcome in OUTCOMES:
        counts = Counter({"".join(bits):0 for bits in itertools.product("01", repeat=4)})
        interaction = 0
        for unit in units:
            none, edit, query, both = [int(unit.readings[r][outcome]) for r in routes]
            counts[f"{none}{edit}{query}{both}"] += 1
            interaction += both - edit - query + none
        result[outcome] = dict(patterns=counts, difference_in_differences_count=interaction,
                               n=len(units))
    return dict(order=routes, metrics=result)


def analyze_setting(units):
    if len(units) != 128 or sum(u.registered for u in units) != 96:
        raise ValueError("Missing or repeated preregistered units")
    strata = dict(all=units, registered=[u for u in units if u.registered])
    for dim in ("table","clause","cue","op"):
        for value in sorted({getattr(u, dim) for u in units}):
            strata[f"{dim}={value}"] = [u for u in units if getattr(u,dim)==value]
    for outcome in OUTCOMES:
        strata[f"full_{outcome}_correct"] = [u for u in units if u.readings["full"][outcome]]
    for clause, cue in itertools.product((0,1), repeat=2):
        strata[f"clause={clause}/cue={cue}"] = [u for u in units if (u.clause,u.cue)==(clause,cue)]
    summaries = {key:{r:summarize(u.readings[r] for u in subset) for r in ROUTES}
                 for key,subset in strata.items()}
    paired = {}
    for key,subset in strata.items():
        changes = {}
        for a,b in CONTRASTS:
            left = [u.readings[a] for u in subset]
            right = [u.readings[b] for u in subset]
            changes[f"{b}-vs-{a}"] = {m:transition(left,right,m) for m in OUTCOMES}
        paired[key] = changes
    collapsed = {}
    for label, dimensions in (("both_cues",("table","clause","op")), ("both_clauses",("table","cue","op")),
                              ("both_clauses_and_cues", ("table","op")), ("whole_table",("table",))):
        collapsed[label] = {r:collapse(units,r,dimensions) for r in ROUTES}
    return dict(strata=summaries, paired_changes=paired, collapsed=collapsed,
                factorial={k:factorial(strata[k]) for k in ("all","registered","full_target_correct","full_joint_correct")})


def score_files(root):
    directory = root / "provenance/cut_timing_20261205/native"
    previous = root / "provenance/report_boundary_20261205"
    prefix_path = previous / "prefix/prefix-reports.jsonl.gz"
    archived_path = previous / "reuse/records.jsonl.gz"
    raw = directory / "records.jsonl.gz"
    runtime = read(directory / "runtime.json")
    closure = read(directory / "closed.json")
    if (file_hash(prefix_path) != WRITER_SHA or file_hash(archived_path) != OLD_READER_SHA
            or file_hash(raw) != closure["records_sha256"] or file_hash(directory/"runtime.json") != closure["runtime_sha256"]):
        raise ValueError("Changed native or historical record")
    label_ids = read(previous/"reuse/runtime.json")["runtime"]["label_ids"]
    panel = previous / "panel.json"
    if (runtime["writer_sha256"] != WRITER_SHA or runtime["reference_sha256"] != OLD_READER_SHA
            or file_hash(panel) != runtime["panel_sha256"] or runtime["label_ids"] != label_ids
            or (closure["reports"], closure["native_judgments"], closure["exact_historical_queries"]) != (64,24576,4096)):
        raise ValueError("Wrong pinned reports, answer vocabulary, or evaluation budget")
    cases = {c["id"]:c for c in read(panel)["cases"]}
    model_reports = {(r["id"],cue):g["text"] for r in rows(prefix_path) for cue,g in enumerate(r["generations"])}
    old = {(r["id"],r["menu_order"]):r["routes"] for r in rows(archived_path)}
    if len(model_reports) != 64 or set(model_reports) != set(old):
        raise ValueError("Historical report panel differs")
    pairings = defaultdict(dict)
    eligibility = {}
    matched_choices = Counter()
    seen = set()
    for r in rows(raw):
        key = r["id"],r["menu_order"]
        case = cases[key[0]]
        text = model_reports[key]
        if (key in seen or r["text"] != text or r["text_sha256"] != hashlib.sha256(text.encode()).hexdigest()
                or r["runtime_sha256"] != closure["runtime_sha256"] or set(r["settings"]) != set(SETTINGS)):
            raise ValueError("Unknown, duplicated or changed generated report")
        seen.add(key)
        group = (case["table"],case["clause"],key[1])
        donor = case["donor"]
        eligibility[group,donor] = report(text,case,donor,case["faithful_text"])["full_correct"]
        for setting,routes in r["settings"].items():
            if set(routes) != set(ROUTES):
                raise ValueError("Incomplete native routes")
            for name,route in routes.items():
                sample = pairings[setting,group,name]
                if donor in sample:
                    raise ValueError("Duplicate donor in scoring cell")
                sample[donor] = (validate_native(route,case,donor,label_ids), target_margins(route))
                anchor = {("learned","early8"):"compact",("zero","full"):"full"}.get((setting,name))
                if anchor:
                    expected = old[key][anchor]
                    if route["judgments"] != expected["judgments"] or route["updated_sha256"] != expected["updated_sha256"]:
                        raise ValueError(f"{setting}/{name} differs from archived decisions or state")
                    matched_choices[f"{setting}/{name}"] += len(route["judgments"])
    if seen != set(model_reports) or any(set(pair) != {0,1} for pair in pairings.values()):
        raise ValueError("Incomplete matched panel")
    all_settings = {}
    points = {}
    for setting in SETTINGS:
        units = []
        for table,clause,cue in sorted({g for s,g,_ in pairings if s==setting}):
            g = (table,clause,cue)
            ok = all(eligibility[g,d] for d in (0,1))
            for op in OPS:
                readings = {name:donor_pair(pairings[setting,g,name][0],pairings[setting,g,name][1],op) for name in ROUTES}
                units.append(Unit(table,clause,cue,op,ok,readings))
        points[setting] = units
        all_settings[setting] = analyze_setting(units)
    offset_contrasts = {}
    if [(u.table,u.clause,u.cue,u.op) for u in points["zero"]] != [(u.table,u.clause,u.cue,u.op) for u in points["learned"]]:
        raise ValueError("Unmatched offset panels")
    for route in ROUTES:
        before = [u.readings[route] for u in points["zero"]]
        after = [u.readings[route] for u in points["learned"]]
        offset_contrasts[route] = {m:transition(before,after,m) for m in OUTCOMES}
    return dict(settings=all_settings, offset_changes=offset_contrasts, matched_historical_decisions=matched_choices,
                raw_sha256=file_hash(raw), reports_sha256=WRITER_SHA, prior_receiver_sha256=OLD_READER_SHA)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = cli.parse_args()
    print(json.dumps(score_files(args.root), indent=2, sort_keys=True, allow_nan=False))
