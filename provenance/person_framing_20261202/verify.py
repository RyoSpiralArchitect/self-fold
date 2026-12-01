"""Verify the matched person-framing evidence without loading Gemma."""

import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from measure_person_framing import FORMS, reduce_literal, reduce_probe
from selffold.records import digest, file_sha


def verify(study):
    records = study / "produce"
    manifest = json.loads((records / "SHA256SUMS.json").read_text())
    for name, sha in manifest.items():
        if file_sha(records / name) != sha:
            raise ValueError(f"Changed receipt: {name}")
    with gzip.open(records / "probe.jsonl.gz", "rt") as stream:
        probe = [json.loads(line) for line in stream]
    with gzip.open(records / "literal.jsonl.gz", "rt") as stream:
        literal = [json.loads(line) for line in stream]
    assert len(probe) == 6144 and len(literal) == 7680
    assert len({(r["key"], r["form"]) for r in probe}) == 6144
    index = {
        (r["panel"], r["key"], r["world"], r["label_order"], r["form"]): r
        for r in literal
    }
    assert len(index) == 7680
    for key, row in index.items():
        original = index[(*key[:-1], "first")]
        assert (row["question"], row["gold"]) == (
            original["question"],
            original["gold"],
        )
        assert row["question_sha256"] == digest(row["question"])
    for row in probe:
        assert row["source_sha256"] == digest(row["source"])
        score = row["weighted"]
        topic = score["topic"]
        margin = score["role"] * score["actions"][topic] if topic is not None else 0
        expected = None if not margin else 2 * topic + int(margin < 0)
        assert row["policy"] == expected
        assert row["policy_ok"] == (expected == 2 * row["topic"] + row["pole"])
        assert row["role_ok"] == (score["role"] * (1 - 2 * row["order"]) > 0)
    summary = json.loads((records / "summary.json").read_text())
    assert reduce_probe(probe) == summary["probe"]
    assert reduce_literal(literal) == summary["literal"]
    assert {r["form"] for r in probe} == set(FORMS)
    print(
        "Verified all archived rows and reproduced the matched summaries; no model calls."
    )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
