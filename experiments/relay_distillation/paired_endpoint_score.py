"""Replay native donor reversals and row preservation for both step-64 arms."""

import argparse
from collections import defaultdict
from pathlib import Path

from experiments.relay_distillation import expanded_analysis as earlier
from experiments.relay_distillation import expanded_inference as expansion
from experiments.relay_distillation import fit_evaluate as base
from experiments.relay_distillation.expanded_donor_contrast import contrast, summarize
from experiments.relay_distillation.paired_endpoint_eval import (
    ARMS,
    REFERENCE,
    reference_identity,
)
from experiments.relay_distillation.pilot_panel import tables


def load_current(directory, reference, training):
    closure = earlier.read(directory / "closed.json")
    protocol = earlier.read(directory / "protocol.json")
    earlier.require(
        closure["protocol_sha256"] == earlier.digest(directory / "protocol.json")
        and closure["anchors_sha256"] == earlier.digest(directory / "anchors.json")
        and closure["final_opened"] is False
        and closure["count"] == 24576
        and protocol["reference_closed_sha256"] == REFERENCE
        and protocol["training_closed_sha256"]
        == earlier.digest(training / "closed.json"),
        "Invalid paired run",
    )
    earlier.require(
        earlier.read(directory / "anchors.json")
        == {route: {"forks": 2, "decisions": 96} for route in ("teacher", "zero")},
        "Incomplete anchors",
    )
    raw = {}
    for arm in ARMS:
        route_dir = directory / arm
        sealed = earlier.read(route_dir / "closed.json")
        train = earlier.read(training / arm / "closed.json")
        training_closure = earlier.read(training / "closed.json")
        earlier.require(
            training_closure["arms"][arm]
            == earlier.digest(training / arm / "closed.json")
            and training_closure["lock_sha256"]
            == earlier.digest(training / "lock.json")
            and training_closure["final_opened"] is False
            and training_closure["updates_per_arm"] == 64,
            "Training provenance differs",
        )
        earlier.require(
            closure["routes"][arm] == earlier.digest(route_dir / "closed.json")
            and sealed["route"] == arm
            and sealed["count"] == 12288
            and sealed["forks"] == 256
            and sealed["protocol_sha256"] == closure["protocol_sha256"]
            and sealed["final_opened"] is False
            and train == protocol["training"][arm]
            and train["updates"] == 64
            and train["arm"] == arm
            and train["offsets_sha256"] == earlier.digest(training / arm / "offsets.pt")
            and sealed["offset_tensor_sha256"] == train["offset_tensor_sha256"],
            "Conflicting arm or endpoint",
        )
        per_query = {}
        expected_files = set()
        for table, display, form, donor, clause in expansion.forks():
            relative = f"{display}/{base.name_of(table, form, donor, clause)}"
            expected_files.add(relative)
            path = route_dir / relative
            earlier.require(
                sealed["files"][relative] == earlier.digest(path),
                "Raw observation hash differs",
            )
            rows = base.verified_rows(path, arm, table, form, donor, clause)
            earlier.verify_fork(rows, arm, display)
            for row in rows:
                key = (display, *(row[f] for f in earlier.KEY_FIELDS))
                other = reference["zero"][key]
                earlier.require(
                    row["display"] == display
                    and all(
                        row[f] == other[f]
                        for f in (
                            "text_sha256",
                            "prompt_sha256",
                            "physical",
                            "next_position",
                            "gold",
                        )
                    ),
                    "Different source or edit",
                )
                per_query[key] = row
        earlier.require(
            set(sealed["files"])
            == expected_files
            == {p.relative_to(route_dir).as_posix() for p in route_dir.rglob("*.jsonl")}
            and set(per_query) == set(reference["zero"]),
            "Incomplete arm panel",
        )
        raw[arm] = per_query
    return raw


def edited_units(rows):
    """Each unit pairs donors and both answer orders under one addressed edit."""
    units = defaultdict(dict)
    for r in rows:
        if r["op"].startswith("set"):
            key = (r["table"], r["form"], r["clause"], int(r["op"][3:]))
            units[key][r["donor"], r["row"], r["order"]] = r
    result = {}
    for key, block in units.items():
        target = key[-1]
        earlier.require(
            len(block) == 16, "An edited table is missing a donor, row or answer order"
        )
        delta = contrast({k: r["margin"] for k, r in block.items()}, target)
        retained = all(
            base.correct(r) for (_, row, _), r in block.items() if row != target
        )
        # In oriented physical-action coordinates a reversal needs d > |b| in each A/B order.
        signs = []
        for order in (0, 1):
            pair = [
                block[donor, target, order]["margin"] * (1 if order == 0 else -1)
                for donor in (0, 1)
            ]
            b = (pair[0] + pair[1]) / 2
            d = (pair[0] - pair[1]) / 2
            signs.append(d > abs(b))
        earlier.require(
            all(signs) == delta["reversal"],
            "Canonical margins disagree with formal target signs",
        )
        result[key] = dict(
            delta,
            preserved=retained,
            reversal_by_order=signs,
            rank_direction=all(v > 0 for v in delta["target"]),
            joint=retained and delta["reversal"],
        )
    return result


def paired_changes(first, second):
    earlier.require(
        first.keys() == second.keys(), "Paired outcomes do not cover the same units"
    )
    return dict(
        count=len(first),
        both=sum(first[k] and second[k] for k in first),
        gained=sum(not first[k] and second[k] for k in first),
        lost=sum(first[k] and not second[k] for k in first),
        neither=sum(not first[k] and not second[k] for k in first),
    )


def edit_breakdown(units):
    return dict(
        units=len(units),
        joint=sum(u["joint"] for u in units),
        preserved=sum(u["preserved"] for u in units),
        reversal=sum(u["reversal"] for u in units),
        rank_direction=sum(u["rank_direction"] for u in units),
        by_answer_order={
            str(order): dict(
                reversal=sum(u["reversal_by_order"][order] for u in units),
                rank_direction=sum(u["target"][order] > 0 for u in units),
            )
            for order in (0, 1)
        },
    )


def group_results(observations, selection, expected, eligible_fitted, menus):
    result = {}
    grouped = {}
    for arm, raw in observations.items():
        rows = [raw[k] for k in selection]
        unit = edited_units(rows)
        earlier.require(len(unit) == expected, "Incorrect number of edit units")
        grouped[arm] = unit
        result[arm] = dict(
            scores=earlier.score_route(rows),
            by_fitting_teacher={
                label: edit_breakdown(
                    [u for k, u in unit.items() if (k in eligible_fitted) == included]
                )
                for label, included in (("eligible", True), ("other", False))
            },
            by_clause_order={
                str(clause): edit_breakdown(
                    [u for k, u in unit.items() if k[2] == clause]
                )
                for clause in (0, 1)
            },
            donors=summarize(list(unit.values())),
            preserved_edits=sum(u["preserved"] for u in unit.values()),
            joint_edits=sum(u["joint"] for u in unit.values()),
            joint_menu_ids=sorted({menus[k[0]] for k, u in unit.items() if u["joint"]}),
            joint_forms=sorted(
                {k[1].split("_")[0] for k, u in unit.items() if u["joint"]}
            ),
        )
    teacher_eligible = eligible_fitted.intersection(grouped["teacher"])
    comparisons = {}
    for first, second in (
        ("independent", "paired"),
        ("zero", "paired"),
        ("trained", "paired"),
    ):
        a, b = grouped[first], grouped[second]
        by_unit = {
            key: paired_changes(
                {k: u[key] for k, u in a.items()}, {k: u[key] for k, u in b.items()}
            )
            for key in ("rank_direction", "reversal", "preserved", "joint")
        }
        by_unit["teacher_eligible"] = {
            key: paired_changes(
                {k: a[k][key] for k in teacher_eligible},
                {k: b[k][key] for k in teacher_eligible},
            )
            for key in ("reversal", "joint")
        }
        ids = {k[0] for k in a}
        strict = lambda arm: {
            i: i in result[arm]["scores"]["binding"]["strict_tables"] for i in ids
        }
        by_unit["strict_tables"] = paired_changes(strict(first), strict(second))
        comparisons[f"{first}_to_{second}"] = by_unit
    return dict(
        routes=result,
        comparisons=comparisons,
        fitted_teacher_reversal_eligible=len(teacher_eligible),
    )


def screening(displays):
    tests = {}
    for display, arms in displays.items():
        paired = arms["paired"]
        controls = [arms["independent"], arms["trained"]]
        checks = dict(
            joint_floor=paired["joint_edits"] >= 16,
            joint_net_gain=all(
                paired["joint_edits"] - control["joint_edits"] >= 8
                for control in controls
            ),
            preservation_floor=all(
                paired["preserved_edits"] >= control["preserved_edits"]
                for control in controls
            ),
            four_menus=len(paired["joint_menu_ids"]) >= 4,
            both_forms=paired["joint_forms"] == ["faithful", "source"],
        )
        rank_gain = all(
            paired["donors"]["expected_in_both_orders"]
            - control["donors"]["expected_in_both_orders"]
            >= 16
            for control in controls
        )
        tests[display] = dict(
            checks=checks, passes=all(checks.values()), rank_gain=rank_gain
        )
    earlier.require(set(tests) == set(earlier.DISPLAYS), "Expected both row displays")
    passed = all(t["passes"] for t in tests.values())
    rank = all(t["rank_gain"] for t in tests.values())
    return dict(
        by_display=tests,
        development_pass=passed,
        rank_gain_on_both=rank,
        rank_signal_only=rank and not passed,
        final_opened=False,
    )


def assess(directory, reference_dir, training):
    reference_identity(reference_dir)
    source = earlier.load_routes(reference_dir)
    source.update(load_current(directory, source, training))
    result = dict(
        endpoints=list(ARMS),
        reference_closed_sha256=REFERENCE,
        evaluation_closed_sha256=earlier.digest(directory / "closed.json"),
        final_opened=False,
        count_new=24576,
        counts_from_earlier=36864,
    )
    panels = {}
    menu = {t["id"]: t["menu"] for t in tables("train")}
    prior = edited_units(r for k, r in source["teacher"].items() if k[0] == "fitted")
    eligible = {k for k, u in prior.items() if u["reversal"]}
    earlier.require(
        len(eligible) == 136, "Fitting-time eligibility differs from the teacher audit"
    )
    for display in earlier.DISPLAYS:
        here = [k for k in source["zero"] if k[0] == display]
        for scope, subset in (
            ("all16", here),
            ("original4", [k for k in here if menu[k[1]] < 2]),
            ("additional12", [k for k in here if menu[k[1]] >= 2]),
        ):
            name = f"{display}_{scope}"
            panels[name] = {}
            for form in ("both", "source", "faithful"):
                keys = [
                    k for k in subset if form == "both" or k[2].startswith(form + "_")
                ]
                panels[name][form] = group_results(
                    source, keys, len(keys) // 24, eligible, menu
                )
        panels[f"{display}_menus"] = {
            str(m): group_results(
                source, [k for k in here if menu[k[1]] == m], 32, eligible, menu
            )
            for m in range(8)
        }
    result["screen"] = screening(
        {d: panels[f"{d}_all16"]["both"]["routes"] for d in earlier.DISPLAYS}
    )
    result["panels"] = panels
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("evaluation", "reference", "training", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    arg = p.parse_args()
    summary = assess(arg.evaluation, arg.reference, arg.training)
    base.check_manifest(arg.out, summary)
