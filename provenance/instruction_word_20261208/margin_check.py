"""Compare the added instruction positions on the same choices that distinguish the old and new rows."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from provenance.address_token_20261208.margin_contrasts import summarize


def replay(study):
    native = study / "native"
    raw = native / "records.jsonl.gz"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != json.loads((native / "closed.json").read_bytes())["records_sha256"]:
        raise ValueError("Native closure mismatch")
    panel = json.loads((study.parent / "address_token_20261208/panel.json").read_bytes())
    cases = {(c["id"], c["menu_order"]): c for c in panel["cases"]}
    expected = {(rid, u["menu_order"], u["recipient_op"], u["source_op"])
                for u in panel["units"] for rid in u["donor_ids"]}
    contrasts = (("address2", "address_row"), ("address2", "address_default"), ("address_row", "address_default"))
    samples = defaultdict(lambda: defaultdict(list))
    with gzip.open(raw, "rt") as stream:
        for r in map(json.loads, stream):
            rid, cue, i, j = r["id"], r["menu_order"], r["recipient_op"], r["source_op"]
            expected.remove((rid, cue, i, j))
            c = cases[rid, cue]
            for before, after in contrasts:
                base = {(q["row"], q["order"]): q for q in r["cells"][before]["judgments"]}
                for q in r["cells"][after]["judgments"]:
                    row, order = q["row"], q["order"]
                    a = base[row, order]
                    if a["prompt_sha256"] != q["prompt_sha256"]:
                        raise ValueError("Question mismatch")
                    op = f"set{row}"
                    if op not in (i, j) or c["rows"][row] == c["donor"]:
                        continue
                    desired = c["donor"] if op == j else c["rows"][row]
                    sign = 1 if order == desired else -1
                    samples[before + "_to_" + after]["new_row" if op == j else "old_row"].append(
                        (sign * (a["a"] - a["b"]), sign * (q["a"] - q["b"])))
    if expected or len(samples) != len(contrasts):
        raise ValueError("Incomplete native comparison")
    out = {}
    for label, groups in samples.items():
        if any(len(groups[k]) != 32 for k in ("new_row", "old_row")):
            raise ValueError("Expected 32 discriminating choices on each row")
        out[label] = {k: summarize(v) for k, v in groups.items()}
    return out


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).resolve().parent), indent=2, sort_keys=True))
