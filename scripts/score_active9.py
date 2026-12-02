"""Score both acquisition policies against the shared starting writer on physical tables."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from active9_tables import MASKS, actor, dataset, load_bank, score
from active9_retention import items
from selffold.records import digest, file_sha
from selffold.structured_report import Midpoint, final_choices, report_text


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def target_metrics(records):
    return dict(
        rows=all(all(r["rows_correct"]) for r in records),
        defaults=all(r["role"] for r in records),
        next=all(r["complete"] for r in records),
        joint=all(
            all(r["rows_correct"]) and r["role"] and r["complete"] for r in records
        ),
    )


def measures(queries, reports, bank):
    result = defaultdict(lambda: defaultdict(dict))
    if {q["id"] for q in queries} != reports.keys():
        raise ValueError("Report coverage differs from the panel")
    for q in queries:
        row = reports[q["id"]]
        if row["prompt_sha256"] != digest(q["prompt"]):
            raise ValueError("Writer prompt differs")
        outcome = score(q, row["text"], bank)
        result[q["panel"]][q["table_id"]][q["default"]] = outcome
    tables = {}
    for panel, pairs in result.items():
        if len(pairs) != 32 or any(group.keys() != {0, 1} for group in pairs.values()):
            raise ValueError("Incomplete table/donor panel")
        tables[panel] = {
            key: target_metrics(group.values()) for key, group in pairs.items()
        }
    return tables


def anchors(queries, bank):
    bits = defaultdict(list)
    for q in queries:
        if q["panel"] == "target":
            state = Midpoint(tuple(q["rows"]), q["bit"])
            direct = final_choices(actor(), state, q["menu"], q["default"], MASKS, bank)
            oracle = score(q, report_text(q["values"]), bank)
            bits[q["table_id"]].append(
                (direct["complete"], target_metrics([oracle])["joint"])
            )
    if len(bits) != 32 or any(len(v) != 2 for v in bits.values()):
        raise ValueError("Anchor coverage differs")
    return {
        k: sum(all(x[i] for x in v) for v in bits.values())
        for i, k in enumerate(("direct", "oracle"))
    }


def retention(split, rows):
    expected = {r["id"]: r for r in items(split)}
    if len(rows) != len(expected) or {r["id"] for r in rows} != expected.keys():
        raise ValueError("Retention item coverage differs")
    paired = defaultdict(lambda: defaultdict(list))
    for row in rows:
        truth = expected[row["id"]]
        if any(
            row[k] != truth[k]
            for k in ("expected", "prompt_sha256", "item_id", "family")
        ):
            raise ValueError("Retention probe differs")
        paired[row["family"]][row["item_id"]].append(bool(row["correct"]))
    if any(len(v) != 2 for cases in paired.values() for v in cases.values()):
        raise ValueError("Missing swapped retention order")
    return {
        family: {k: all(v) for k, v in cases.items()}
        for family, cases in paired.items()
    }


def change(base, current):
    if base.keys() != current.keys():
        raise ValueError("Comparison units differ")
    return dict(
        total=len(base),
        start=sum(base.values()),
        now=sum(current.values()),
        gained=sum(not base[k] and current[k] for k in base),
        lost=sum(base[k] and not current[k] for k in base),
    )


def summarize(run, split, steps, bank):
    queries = dataset()[split]
    raw, probes = lines(run / "reports.jsonl"), lines(run / "retention.jsonl")
    endpoint_keys = [
        ("baseline", 0),
        *[(a, k) for a in ("active", "random") for k in steps],
    ]
    for rows in (raw, probes):
        if {(x["arm"], x["step"]) for x in rows} != set(endpoint_keys):
            raise ValueError("Checkpoint coverage differs")
    result = dict(anchors=anchors(queries, bank), endpoints={})
    jtable = {}
    for arm, step in endpoint_keys:
        block = [r for r in raw if (r["arm"], r["step"]) == (arm, step)]
        if len(block) != len(queries):
            raise ValueError("Duplicate or missing reports")
        table = measures(queries, {r["id"]: r for r in block}, bank)
        probe = retention(
            split, [r for r in probes if (r["arm"], r["step"]) == (arm, step)]
        )
        joint = {
            panel: {k: v["joint"] for k, v in group.items()}
            for panel, group in table.items()
        }
        jtable[arm, step] = joint["target"]
        if step == 0:
            base_joint, base_probe = joint, probe
        family = {k: change(base_probe[k], v) for k, v in probe.items()}
        contrasts = {k: change(base_joint[k], v) for k, v in joint.items()}
        anchor_ok = min(result["anchors"].values()) >= 29
        keep = all(
            d["lost"] == 0 and d["start"] > 0
            for d in (contrasts["neighbor"], *family.values())
        )
        gain = contrasts["target"]["now"] - contrasts["target"]["start"]
        result["endpoints"][f"{arm}/{step}"] = dict(
            target={
                m: sum(x[m] for x in table["target"].values())
                for m in ("rows", "defaults", "next", "joint")
            },
            comparisons=contrasts,
            retention=family,
            retained=keep,
            eligible=bool(step and anchor_ok and keep and gain >= 2),
        )
    result["matched_active_vs_random"] = {}
    for k in steps:
        d = change(jtable["random", k], jtable["active", k])
        result["matched_active_vs_random"][str(k)] = d
        result["endpoints"][f"active/{k}"]["advantage"] = (
            result["endpoints"][f"active/{k}"]["eligible"] and d["now"] > d["start"]
        )
    return result


def choose(summary):
    endpoints = summary["endpoints"]
    first = {
        arm: next((k for k in (1, 4, 16) if endpoints[f"{arm}/{k}"]["eligible"]), None)
        for arm in ("active", "random")
    }
    first["active_advantage"] = next(
        (k for k in (1, 4, 16) if endpoints[f"active/{k}"]["advantage"]), None
    )
    selected = sorted(set(x for x in first.values() if x))
    return dict(first=first, steps=selected or [16], diagnostic_only=not selected)


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--split", choices=("validation", "final"), required=True)
    args = p.parse_args()
    from fit_active9 import manifest
    if manifest(args.run) != json.loads((args.run / "closed.json").read_text()):
        raise ValueError("Run files differ from the generation receipt")
    closure = file_sha(args.run / "closed.json")
    steps = (
        [1, 4, 16]
        if args.split == "validation"
        else json.loads(args.lock.read_text())["steps"]
    )
    summary = summarize(args.run, args.split, steps, load_bank(args.bank))
    summary["run_sha256"] = closure
    write(args.out, summary)
    if args.split == "validation":
        decision = choose(summary)
        write(
            args.lock,
            dict(
                **decision,
                development_sha256=closure,
                validation_sha256=file_sha(args.out),
            ),
        )
