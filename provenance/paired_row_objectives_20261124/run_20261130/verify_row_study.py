"""Replay the registered row-objective study from free text, without refitting Gemma."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import runpy

import fit_paired_row_objectives as run
from audit_paired_writer_rows import NEXT_ARMS, audit
from selffold.records import digest, file_sha


SEAL = "2df358113b60c5fc638124f7c1043237a7a76220"
COMPARISONS = (
    ("combined", "mean"),
    ("row_ce", "mean"),
    ("agreement", "mean"),
    ("combined", "row_ce"),
    ("combined", "agreement"),
)


def require(ok, description):
    if not ok:
        raise ValueError(description)


def check_emitted_decisions(records, outcomes, cfg, names, banks):
    """Rebuild native counts using the earlier independent parser and edit truth table."""
    parse = runpy.run_path(str(run.prior.PARENT.parent / "verify.py"))["reports_fields"]
    vocabulary = [name.casefold() for name in names]
    for result in outcomes:
        key = result["arm"], result["id"]
        if key not in records:  # The two reference routes have no generated report.
            continue
        values = parse(records[key]["text"], vocabulary)
        require(values == result["fields"], f"Independent parser differs on {key}")
        hits = 0
        if None not in values and len({value // 2 for value in values}) == 1:
            menu = result["menu"]
            bank = banks[result["split"]]
            for mask in cfg["next_masks"]:
                for world in range(4):
                    active = (mask >> world) & 1
                    action = (
                        values[0] if len(set(values[:4])) == 1 else values[-1] ^ active
                    )
                    for order in (0, 1):
                        expected = result["default"] ^ active ^ order
                        scores = bank["ab"][menu, action, order]
                        hits += int(
                            bank["top"][menu, action, order] == bank["labels"][expected]
                            and scores[expected] > scores[1 - expected]
                        )
        require(
            hits == result["correct"], f"Independent decision count differs on {key}"
        )


def verify(folder):
    read = run.prior.read
    lines = run.prior.read_lines
    cfg, actor, names, train, test, schedules = run.checked_inputs()
    closed = read(folder / "closed.json")
    seeds = [str(s) for s in run.SEEDS]
    arms = list(run.ARMS)
    files = {"binding.json", "host.json", "fits_closed.json", "decisions.json"}
    for seed in seeds:
        seed_files = {"reports.jsonl", "outcomes.json", "audit.json", "stops.json"}
        for arm in arms:
            seed_files.update({arm + ".npz", arm + "_training.jsonl"})
        files.update(f"{seed}/{name}" for name in seed_files)
    require(set(closed) == files, "Incomplete sealed inventory")
    for file, expected in closed.items():
        require(file_sha(folder / file) == expected, f"Changed file {file}")
    binding = read(folder / "binding.json")
    require(
        binding
        == dict(
            source=SEAL,
            plan=file_sha(run.STUDY / "PLAN.md"),
            archive=run.CLOSED_SHA,
            controller_inputs=run.CONTROLLER_INPUTS_SHA,
            parent=file_sha(run.PARENT),
            train=digest(train),
            test=digest(test),
            coefficients={a: list(v) for a, v in run.ARMS.items()},
            schedules={s: digest(schedules[int(s)]) for s in seeds},
        ),
        "Source, panel or schedule binding differs",
    )
    host = read(folder / "host.json")
    old_host = read(run.ARCHIVE / "host.json")
    require(
        all(host[k] == old_host[k] for k in ("base_sha256", "identity")), "Host differs"
    )
    require(host["parity"]["exact"], "Native parity failure")
    endpoints = read(folder / "fits_closed.json")
    banks = run.prior.banks_from(run.ARCHIVE, cfg)
    require(set(endpoints) == set(seeds), "Missing seed")
    by_seed, summary, stops = {}, {}, {}
    previous_reports = run.ARCHIVE / "reports.jsonl"
    require(
        file_sha(previous_reports)
        == read(run.ARCHIVE / "closed.json")["files"]["reports.jsonl"],
        "Prior report stream changed",
    )
    original = {(r["arm"], r["id"]): r for r in lines(previous_reports)}
    matched_replay = {}
    parent = None
    for seed in seeds:
        dest = folder / seed
        require(set(endpoints[seed]) == set(arms), "Missing arm")
        for arm in arms:
            require(
                file_sha(dest / (arm + ".npz")) == endpoints[seed][arm],
                "Endpoint mismatch",
            )
            trace = lines(dest / (arm + "_training.jsonl"))
            require(
                [r["step"] for r in trace] == list(range(1, 257)),
                "Incorrect step count",
            )
            require(
                [r["indices"] for r in trace] == schedules[int(seed)],
                "Schedule mismatch",
            )
            require(
                all(
                    math.isfinite(r[k])
                    for r in trace
                    for k in (
                        "loss",
                        "token_ce",
                        "lexical",
                        "role",
                        "row_ce",
                        "row_js",
                        "auxiliary",
                    )
                ),
                "Training trace contains nonfinite values",
            )
        reports = lines(dest / "reports.jsonl")
        records = {(r["arm"], r["id"]): r for r in reports}
        require(len(reports) == len(records) == 5 * len(test), "Report count differs")
        if seed == "257":
            for arm, old in (("parent", "parent"), ("mean", "individual")):
                matched_replay[arm] = sum(
                    records[arm, q["id"]]["token_ids"]
                    == original[old, q["id"]]["token_ids"]
                    for q in test
                )
        repeated = {key: r for key, r in records.items() if key[0] == "parent"}
        if parent is None:
            parent = repeated
        require(parent == repeated, "Frozen parent reports differ between schedules")
        stops[seed] = dict(Counter(r["stop"] for r in reports))
        require(stops[seed] == read(dest / "stops.json"), "Stop counts differ")
        outcomes = run.evaluate(cfg, actor, names, test, records, banks)
        require(outcomes == read(dest / "outcomes.json"), "Free-text replay differs")
        check_emitted_decisions(records, outcomes, cfg, names, banks)
        panels = audit(outcomes, NEXT_ARMS, details=True)
        require(
            json.loads(json.dumps(panels)) == read(dest / "audit.json"), "Audit differs"
        )
        by_seed[seed] = {
            new + "_vs_" + old: run.contrast(panels["fresh"], new, old)
            for new, old in COMPARISONS
        }
        summary[seed] = {}
        for panel_name, panel in panels.items():
            summary[seed][panel_name] = {}
            for arm, a in panel.items():
                short = {
                    k: a[k]
                    for k in (
                        "four_row_reports",
                        "rows",
                        "role",
                        "final",
                        "joint",
                        "final_with_row_error",
                        "any_shared_wrong",
                    )
                }
                short["all_orders"] = a["rotation_histogram"]["joint"][4]
                short["by_order"] = {
                    metric: [a["by_rotation"][i][metric] for i in range(4)]
                    for metric in ("rows", "role", "final", "joint")
                }
                summary[seed][panel_name][arm] = short
    verdict = dict(
        by_seed=by_seed,
        combined_passes_all_seeds=all(
            d["combined_vs_mean"]["passed"] for d in by_seed.values()
        ),
    )
    require(verdict == read(folder / "decisions.json"), "Registered decisions differ")
    return dict(
        source=SEAL,
        replay_exact=True,
        independent_native_counts_exact=True,
        seed257_exact_token_replays=dict(total_per_arm=len(test), **matched_replay),
        fits=len(seeds) * len(arms),
        training_updates=len(seeds) * len(arms) * 256,
        free_reports=len(seeds) * len(test) * 5,
        decisions_per_report=len(cfg["next_masks"]) * 8,
        stops=stops,
        metrics=summary,
        decisions=verdict,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), sort_keys=True, indent=2))
