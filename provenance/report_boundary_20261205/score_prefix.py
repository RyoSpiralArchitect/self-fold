"""Pair the intact-source diagnostic emissions with precisely the matched primary reports."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.report_reentry_score import report

def read(path):
    return json.loads(path.read_text())

def read_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(s) for s in f]

def summarize():
    full = HERE / "prefix"
    path = full / "prefix-reports.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != read(full/"closed.json")["reports_sha256"]:
        raise ValueError("New writer file differs from closure")
    native = HERE / "native/records.jsonl.gz"
    if hashlib.sha256(native.read_bytes()).hexdigest() != read(HERE/"native/closed.json")["records_sha256"]:
        raise ValueError("Primary writer file differs from closure")
    cases = read(HERE/"panel.json")["cases"]
    first = {m:min(c["table"] for c in cases if c["menu"] == m) for m in range(8)}
    xs = {c["id"]:c for c in cases if c["display"] == 0 and c["table"] == first[c["menu"]]}
    primary = {r["id"]:r for r in read_rows(native)}
    new = read_rows(path)
    if len(new) != 32 or set(xs) != {r["id"] for r in new}:
        raise ValueError("Wrong full-source matched subset")
    stats = defaultdict(Counter)
    pairs = defaultdict(dict)
    for r in new:
        row = xs[r["id"]]
        if (r["compact_state_sha256"] != row["source_state_sha256"]
                or r["request_sha256"] != row["request_sha256"] or r["full_physical"] <= 8
                or r["rotary_next"] != row["source_pre_next_position"]):
            raise ValueError("Source prefix or prompt mismatch")
        for cue, arm in enumerate(("generated_01", "generated_10")):
            short = primary[r["id"]]["routes"][arm]
            if short["request"] != row["requests"][cue] or short["source_state_sha256"] != r["compact_state_sha256"]:
                raise ValueError("Primary cue does not match")
            for label, emission in (("compact",short),("full",r["generations"][cue])):
                txt = emission["text"]
                value = report(txt, row, row["donor"], row["faithful_text"])
                group = stats[label]
                group.update(reports=1, nonempty=bool(txt.strip()), eos=emission["stop"]=="eos",
                             zero_tokens=not emission["token_ids"], capped=emission["stop"]=="length",
                             explicit_default=value["default"]=="correct", full_fields=value["full_correct"],
                             perfect_four_rows=value["rows_correct"]==4, mentions_both=value["both_names"])
                pairs[label,row["menu"],row["clause"],cue][row["donor"]] = value["default"] == "correct"
    for label in ("compact","full"):
        successful = {}
        for (arm,m,c,q),v in pairs.items():
            if arm == label:
                if set(v) != {0,1}:
                    raise ValueError("Missing donor")
                successful[m,c,q] = all(v.values())
        stats[label].update(donor_pairs=len(successful), both_donors=sum(successful.values()),
                            pairs_both_cues=16, both_donors_and_cues=sum(successful[m,c,0] and successful[m,c,1]
                                                                        for m in range(8) for c in (0,1)))
    return stats

if __name__=="__main__":
    print(json.dumps(summarize(), sort_keys=True, indent=2))
