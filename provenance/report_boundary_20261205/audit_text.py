"""Replay the independent inspection of every complete generated report body."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.relay_distillation.report_reentry_score import parsed_fields


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    panel = (HERE / "panel.json").read_bytes()
    raw = HERE / "native/records.jsonl.gz"
    cases = {c["id"]: c for c in json.loads(panel)["cases"]}
    counts, token_counts, stop_ids = Counter(), Counter(), Counter()
    by_cue = defaultdict(Counter)
    by_family_clause = defaultdict(Counter)
    seen, patterns = set(), {}
    with gzip.open(raw, "rt") as f:
        for row in map(json.loads, f):
            c = cases[row["id"]]
            gold_roles = parsed_fields(c["faithful_text"], c["options"])
            assert [gold_roles[k] for k in (*c["worlds"], "default", "alternative")] == [*c["rows"], c["donor"], 1-c["donor"]]
            for cue in ("generated_01", "generated_10"):
                context = (c["id"], cue)
                assert context not in seen
                seen.add(context)
                r = row["routes"][cue]
                text, ids = r["text"], r["token_ids"]
                h = digest(text.encode())
                assert h == r["text_sha256"]
                # These two classes exhaust the observed corpus. Any genuinely different
                # string must be read before extending the audit to another run.
                if text == "" and len(ids) == 0:
                    kind = "immediate_stop"
                elif text == c["skeleton"] and text.count("[NAME]") == 6:
                    kind = "exact_copy_of_blank_layout"
                else:
                    raise ValueError(f"Unreviewed body for {context}")
                assert not any(name.casefold() in text.casefold() for name in c["options"])
                assert all(v is None for v in parsed_fields(text,c["options"]).values())
                counts[kind] += 1
                by_cue[cue][kind] += 1
                by_family_clause[f'{c["faithful_form"]}/clause-{c["clause"]}'][kind] += 1
                token_counts[len(ids)] += 1
                stop_ids[f'{r["stop"]}/{r["stop_token_id"]}'] += 1
                sample = patterns.setdefault(h, dict(count=0, example_case=c["id"], cue=cue, kind=kind, body=text))
                sample["count"] += 1
    assert len(seen) == 256 and {i for i,_ in seen} == cases.keys()
    return dict(panel_sha256=digest(panel), archive_sha256=digest(raw.read_bytes()),
                generated_reports=len(seen), distinct_full_bodies=len(patterns), outcomes=counts,
                stop_counts=stop_ids, generated_content_token_counts=token_counts,
                correct_supplied_report_fields=6*len(cases), unresolved_generated_fields=6*len(seen),
                cue_order=by_cue, source_family_by_clause=by_family_clause,
                bodies=sorted(patterns.values(),key=lambda row:(-row["count"],row["body"])))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
