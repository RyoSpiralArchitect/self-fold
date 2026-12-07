"""Rebuild the prospective donor-swap panel from the closed December 5 records."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from experiments.relay_distillation.cut_timing_score import file_hash, rows
from experiments.relay_distillation.report_reentry_score import OPS, digest, validate_native
from provenance.report_boundary_20261205.prefix.audit_semantics import read_literal

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "provenance/report_boundary_20261205/panel.json":
        "ff4c8662e36d9446080257f6c6cd0c7bc945557df047355b617bfc8cb48eafee",
    "provenance/cut_timing_20261205/native/records.jsonl.gz":
        "3b758280710255e8989bffe1b142a587921f06aa798dddefa8c35cc4a4c91f33",
    "provenance/cut_timing_20261205/native/runtime.json":
        "6cfb7ae6baedf698d98d154cef7ebe344da9d88bebd6e5662c1b417f62ff0f03",
}


def role_spans(text, options):
    """Mask only the two role-line name spans; preserve case, punctuation and line endings elsewhere."""
    pattern = re.compile("|".join(map(re.escape, options)), re.I)
    masked = []
    names = {}
    for line in text.splitlines(keepends=True):
        label = re.search(r"\b(default|alternative)\b", line, re.I)
        if label:
            matches = list(pattern.finditer(line))
            if len(matches) != 1 or label[1].lower() in names:
                raise ValueError("Ambiguous role line in the archived reports")
            match = matches[0]
            names[label[1].lower()] = match[0]
            line = line[:match.start()] + "<action>" + line[match.end():]
        masked.append(line)
    if set(names) != {"default", "alternative"}:
        raise ValueError("Missing role lines")
    return "".join(masked), names


def build(root):
    for path, expected in INPUTS.items():
        if file_hash(root / path) != expected:
            raise ValueError(f"Changed input: {path}")
    source_path, raw_path, runtime_path = (root / p for p in INPUTS)
    source = {c["id"]: c for c in json.loads(source_path.read_bytes())["cases"]}
    label_ids = json.loads(runtime_path.read_bytes())["label_ids"]
    groups = defaultdict(dict)
    for row in rows(raw_path):
        c = source[row["id"]]
        group = groups[c["table"], c["clause"], row["menu_order"]]
        if c["donor"] in group or digest(row["text"]) != row["text_sha256"]:
            raise ValueError("Repeated donor or changed output text")
        expected = dict(zip(c["worlds"], c["rows"], strict=True), default=c["donor"], alternative=1-c["donor"])
        fields, _ = read_literal(c, row["text"])
        if fields != expected:
            raise ValueError("Archived model report has an incorrect field")
        group[c["donor"]] = (c, row)
    if len(groups) != 32:
        raise ValueError("Expected two report requests and two clause orders for each of eight tables")
    cases, units, excluded = [], [], []
    for (table, clause, menu_order), group in sorted(groups.items()):
        (c0, r0), (c1, r1) = (group[d] for d in (0, 1))
        if any(c0[k] != c1[k] for k in ("rows", "options", "permutation", "display")):
            raise ValueError("Donors do not share the same table or display")
        route0, route1 = (r["settings"]["zero"]["full"] for r in (r0, r1))
        sk0, names0 = role_spans(r0["text"], c0["options"])
        sk1, names1 = role_spans(r1["text"], c1["options"])
        reasons = []
        if sk0 != sk1:
            reasons.append("different_text_outside_role_names")
        if names0["default"] != names1["alternative"] or names0["alternative"] != names1["default"]:
            reasons.append("role_names_not_exact_case_sensitive_swaps")
        if any(route0[k] != route1[k] for k in ("initial_physical", "initial_next_position")):
            reasons.append("unequal_cache_geometry")
        pair = dict(table=table, clause=clause, menu_order=menu_order, donor_ids=[c0["id"], c1["id"]])
        if reasons:
            excluded.append(dict(**pair, reasons=reasons))
            continue
        scores = []
        for donor, (c, r, route) in enumerate(((c0, r0, route0), (c1, r1, route1))):
            cases.append(dict(id=c["id"], menu_order=menu_order, partner_id=pair["donor_ids"][1-donor],
                              table=table, clause=clause, donor=donor, options=c["options"], rows=c["rows"],
                              text=r["text"], text_sha256=r["text_sha256"], expected_ab=c["expected_ab"],
                              initial_physical=route["initial_physical"], initial_next_position=route["initial_next_position"]))
            scores.append(validate_native(route, c, donor, label_ids))
        for op in OPS:
            flags = {"baseline_" + key: all(score[op][key] for score in scores)
                     for key in ("target", "retained", "joint")}
            units.append(dict(**pair, op=op, **flags))
    if (len(cases), len(units), sum(u["baseline_target"] for u in units),
            sum(u["baseline_joint"] for u in units)) != (54, 108, 79, 75):
        raise ValueError("Panel or archived qualification differs from the agreed comparison")
    return dict(inputs_sha256=INPUTS, cases=cases, units=units, excluded_report_pairs=excluded)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(build(cli.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
