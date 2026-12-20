"""Compare both native receivers on identical model-written report bytes."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.relay_distillation.report_reentry_score import OPS, digest, flags, report, validate_native


def read(p):
    return json.loads(p.read_bytes())


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_rows(p):
    with gzip.open(p, "rt") as stream:
        return [json.loads(line) for line in stream]


def literal_audit(text, options):
    # Additional literal sentence found in the intact writer's outputs after the primary grammar was fixed.
    names = "|".join(re.escape(x) for x in options)
    pattern = re.compile(rf"({names}) is the (default|alternative)\.?", re.I)
    lines = []
    changes = Counter()
    for line in text.splitlines():
        m = pattern.fullmatch(line.strip())
        if m:
            lines.append(f"{m[2]} = {m[1]}")
            changes[m[2].lower()] += 1
        else:
            lines.append(line)
    return "\n".join(lines), changes


def main():
    parent = HERE / "prefix"
    reuse = HERE / "reuse"
    inputs = parent / "prefix-reports.jsonl.gz"
    raw = reuse / "records.jsonl.gz"
    runtime = read(reuse / "runtime.json")
    parent_closure = read(parent / "closed.json")
    closed = read(reuse / "closed.json")
    if (file_hash(inputs) != parent_closure["reports_sha256"] or file_hash(raw) != closed["records_sha256"]
            or file_hash(reuse / "runtime.json") != closed["runtime_sha256"] or closed["records"] != 64
            or closed["native_judgments"] != 4096):
        raise ValueError("Incomplete or changed input/output closure")
    cases = {c["id"]:c for c in read(HERE / "panel.json")["cases"]}
    reports = {(r["id"],i): g["text"] for r in read_rows(inputs) for i,g in enumerate(r["generations"])}
    label_ids = runtime["runtime"]["label_ids"]
    pairs = defaultdict(dict)
    seen = set()
    singles, writing, pair_counts, comparison = defaultdict(Counter), Counter(), defaultdict(Counter), defaultdict(Counter)
    for r in read_rows(raw):
        key = r["id"], r["menu_order"]
        c = cases[key[0]]
        txt = reports[key]
        if (key in seen or r["text"] != txt or r["text_sha256"] != digest(txt)
                or r["source_runtime_sha256"] != parent_closure["runtime_sha256"] or set(r["routes"]) != {"compact","full"}):
            raise ValueError("Wrong or repeated generated report")
        seen.add(key)
        measured = report(txt,c,c["donor"],c["faithful_text"])
        normalized, changed = literal_audit(txt,c["options"])
        semantic = report(normalized,c,c["donor"],c["faithful_text"])
        writing.update(changed)
        flags(writing, registered_default=measured["default"]=="correct", registered_full=measured["full_correct"],
              literal_default=semantic["default"]=="correct", literal_full=semantic["full_correct"],
              verbatim=measured["exact_text"])
        group = c["table"], tuple(c["permutation"]), c["clause"], key[1]
        if c["donor"] in pairs[group]:
            raise ValueError("Duplicated donor")
        rec = pairs[group][c["donor"]] = dict(registered=measured["full_correct"], literal=semantic["full_correct"])
        for name, route in r["routes"].items():
            if (route["text"] != txt or route["text_sha256"] != digest(txt)
                    or (name == "compact" and route["physical"] != 8) or (name == "full" and route["physical"] <= 8)):
                raise ValueError("Receiver saw different text or interface")
            edits = rec[name] = validate_native(route,c,c["donor"],label_ids)
            for v in edits.values():
                for group_name, eligible in (("all",True),("registered_full",rec["registered"]),("literal_full",rec["literal"])):
                    if eligible:
                        flags(singles[f"{group_name}/{name}"],target=v["target"],retained=v["retained"],joint=v["joint"],
                              addressed_hits=v["addressed_hits"],untouched_hits=v["other_hits"],
                              tied_target_choices=v["selected"].count(None),greedy_hits=v["greedy_hits"])
    if seen != set(reports) or len(seen) != 64 or len(pairs) != 32:
        raise ValueError("Wrong donor panel")
    both_cues = defaultdict(dict)
    for (tid, display, clause, cue), group in pairs.items():
        if set(group) != {0,1}:
            raise ValueError("Missing donor")
        for op in OPS:
            scores = {}
            for name in ("compact","full"):
                values = [x[name][op] for x in group.values()]
                status = scores[name] = {k:all(v[k] for v in values) for k in ("target","retained","joint")}
                ties = sum(v["selected"].count(None) for v in values)
                for g, include in (("all",True),("registered_full",all(x["registered"] for x in group.values())),
                                   ("literal_full",all(x["literal"] for x in group.values()))):
                    if include:
                        flags(pair_counts[f"{g}/{name}"],**status, tied_target_choices=ties,
                              units_with_target_tie=ties>0,all_four_target_choices_tied=ties==4)
                        both_cues[g,name,tid,display,clause,op][cue] = status
            for g, eligible in (("all",True),("registered_full",all(x["registered"] for x in group.values())),
                                ("literal_full",all(x["literal"] for x in group.values()))):
                if eligible:
                    for k in ("target","retained","joint"):
                        a, b = scores["compact"][k], scores["full"][k]
                        flags(comparison[f"{g}/{k}"],both=a and b,compact_only=a and not b,
                              full_only=b and not a,neither=not a and not b)
    shared = defaultdict(Counter)
    for (g,name,_,_,_,_), cues in both_cues.items():
        if len(cues) == 2:
            flags(shared[f"{g}/{name}"],**{k:all(v[k] for v in cues.values()) for k in ("target","retained","joint")})
    return dict(panel_sha256=file_hash(HERE / "panel.json"), written_sha256=file_hash(inputs), raw_sha256=file_hash(raw),
                routes=["compact","full"], writing=writing, single_donor_edits=singles, paired_edits=pair_counts,
                matched_receivers=comparison,pairs_across_both_cues=shared)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
