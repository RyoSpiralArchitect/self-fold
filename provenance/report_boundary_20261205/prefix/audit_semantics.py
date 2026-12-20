"""Independently read each complete intact-prefix report and check against its physical table."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.relay_distillation.report_reentry_score import parsed_fields

# Both lines occur in one report as framing and contain no policy assertions.
FRAMING = {"Here are the seven completed lines based on your provided information:",
           "Let me know if you have any other scenarios you'd like to test!"}


def read_literal(case, text):
    allowed = {}
    for index, name in enumerate(case["options"]):
        for field in (*case["worlds"], "default", "alternative"):
            lines = ([f"{field} = {name}", f"{name} applies at {field}."]
                     if field in case["worlds"] else
                     [f"{field} = {name}", f"{name} is the {field}.",
                      (f"The report identifies {name} as the default." if field == "default"
                       else f"The alternative is {name}.")])
            for v in lines:
                allowed[v.casefold()] = (field, index)
    claims = {}
    framing = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line in FRAMING:
            framing.append(line)
            continue
        if line.casefold() not in allowed:
            raise ValueError(f"Unreviewed sentence in {case['id']}: {line}")
        field, option = allowed[line.casefold()]
        if field in claims:
            raise ValueError(f"Repeated or contradictory assignment in {case['id']}: {line}")
        claims[field] = option
    return claims, framing


def run():
    raw = HERE / "prefix-reports.jsonl.gz"
    raw_sha = sha256(raw.read_bytes()).hexdigest()
    assert raw_sha == json.loads((HERE / "closed.json").read_bytes())["reports_sha256"]
    bank = json.loads((HERE.parent / "panel.json").read_bytes())["cases"]
    included = [c for c in bank if c["display"] == 0 and c["table"] == min(r["table"] for r in bank if r["menu"] == c["menu"])]
    panel = {c["id"]:c for c in included}
    pair_flags = defaultdict(dict)
    counts = Counter()
    differences = []
    with gzip.open(raw, "rt") as stream:
        for row in map(json.loads,stream):
            c = panel.pop(row["id"])
            target = dict(zip(c["worlds"], c["rows"], strict=True), default=c["donor"], alternative=1-c["donor"])
            for cue, g in enumerate(row["generations"]):
                text = g["text"]
                fields, framing = read_literal(c,text)
                counts["reports"] += 1
                counts["correct_fields"] += sum(fields.get(k) == v for k,v in target.items())
                counts["correct_default"] += fields.get("default") == c["donor"]
                counts["correct_six"] += fields == target
                counts["reports_with_extra_framing"] += bool(framing)
                counts["exact_match_to_supplied"] += text == c["faithful_text"]
                counts["correct_four_rows"] += all(fields.get(k) == v for k,v in zip(c["worlds"],c["rows"],strict=True))
                pair_flags[c["table"],c["clause"],cue][c["donor"]] = fields == target
                registered = parsed_fields(text,c["options"])
                counts["registered_six"] += registered == target
                if fields != registered:
                    missing = [k for k in target if fields.get(k) != registered.get(k)]
                    role_lines = [l.strip() for l in text.splitlines() if "default" in l.lower() or "alternative" in l.lower()]
                    differences.append(dict(case=c["id"],candidate_order=cue, fields=missing,role_lines=role_lines,
                                            text_sha256=sha256(text.encode()).hexdigest()))
    assert not panel and len(pair_flags) == 32 and all(set(v) == {0,1} for v in pair_flags.values())
    across = {(t,c): all(all(pair_flags[t,c,q].values()) for q in (0,1)) for t,c,_ in pair_flags}
    return dict(archive_sha256=raw_sha, counts=counts, disagreements=differences,
                six_fields_correct_for_both_donors=sum(all(x.values()) for x in pair_flags.values()),
                donor_pairs=len(pair_flags), six_fields_correct_for_both_donors_and_cues=sum(across.values()),
                both_donor_and_cue_units=len(across))


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
