"""Verify and contrast the two scale runs from archived receipts."""

import argparse
from pathlib import Path

import fit_paired_role_writer as paired
import json
import run_gemma_scale as study
from selffold.records import file_sha
from selffold.structured_report import Midpoint, final_choices, read_fields, reencode


def verify_fitting(folder):
    groups, fixture, train, schedule, _, _ = study.raw_panels()
    expected = {}
    for key in schedule[:24]:
        for pole in (0, 1):
            paired_key = (*key[:3], pole, *key[4:])
            case = train[paired_key]
            for task in study.raw.questions(case, groups, fixture):
                index = (case["key"], key[4], task["world"], task["label_order"])
                if index in expected:
                    raise ValueError("Repeated planned fitting diagnostic")
                expected[index] = task["gold"]
    counts = {stage: [0, 0] for stage in study.raw.STAGES}
    for row in paired.read_lines(folder / "raw/fitting_check.jsonl"):
        index = (row["case"], row["stage"], row["world"], row["order"])
        if expected.pop(index, None) != row["gold"]:
            raise ValueError("Fitting decision differs from its planned case")
        correct_and_total = counts[row["stage"]]
        correct_and_total[0] += row["greedy_label"] == row["gold"]
        correct_and_total[1] += 1
    if expected or any(total != 128 for _, total in counts.values()):
        raise ValueError("Incomplete planned fitting diagnostic")
    return counts


def verify(folder):
    closed = paired.read(folder / "closed.json")
    actual = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    if actual != set(closed) | {"closed.json"}:
        raise ValueError("Receipt inventory differs")
    for path, sha in closed.items():
        if file_sha(folder / path) != sha:
            raise ValueError(f"Receipt differs: {path}")
    summary = paired.read(folder / "summary.json")
    raw_rows = paired.read_lines(folder / "raw/decisions.jsonl")
    if study.raw.summarize(raw_rows) != summary["raw"] or len(raw_rows) != 10240:
        raise ValueError("Raw result differs")
    fitting = verify_fitting(folder)
    if fitting != summary["fitting"] or fitting != paired.read(folder / "raw/fitting_summary.json"):
        raise ValueError("Fitting diagnostic differs")
    records = paired.read_lines(folder / "writer/reports.jsonl")
    writer = json.loads(json.dumps(study.report_summary(records)))
    if writer != summary["writer"]:
        raise ValueError("Writer result differs")
    config, actor, names, _, test, _ = study.row_study.checked_inputs()
    queries = {q["id"]: q for q in test if q["menu"] in config["fresh"]}
    bank = paired.banks_from(study.row_study.ARCHIVE, config)["fresh"]
    expected = {(arm, uid) for arm in ("base", "trained") for uid in queries}
    if (
        len(records) != len(expected)
        or {(r["arm"], r["id"]) for r in records} != expected
    ):
        raise ValueError("Writer report inventory differs")
    for r in records:
        query = queries[r["id"]]
        state = Midpoint(tuple(query["rows"]), query["bit"])
        if r["gold"] != list(state.fields()) or r["fields"] != read_fields(
            r["text"], names
        ):
            raise ValueError("Writer parser or gold result differs")
        if r["four_rows"] != (r["fields"][:4] == r["gold"][:4]) or r["role"] != (
            r["fields"][4] == r["gold"][4]
        ):
            raise ValueError("Writer field score differs")
        outcome = final_choices(
            actor,
            reencode(r["fields"]),
            query["menu"],
            query["default"],
            config["next_masks"],
            bank,
        )
        if any(r[k] != v for k, v in outcome.items()):
            raise ValueError("Writer downstream result differs")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    paths = parser.parse_args().paths
    result = {r["size"]: r for r in map(verify, paths)}
    if len(result) != len(paths):
        raise ValueError("Repeated size")
    if set(result) == {"2b", "9b"}:
        for name in ("raw/panel.json", "raw/schedule.json", "writer/panel.json"):
            if len({file_sha(p / name) for p in paths}) != 1:
                raise ValueError(f"Size arms differ in {name}")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
