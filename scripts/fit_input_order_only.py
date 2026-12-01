"""Fit matched 9B writers with cyclic or more varied displays and canonical targets."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

import fit_paired_role_writer as prior
import fit_writer_order_tags as order
from fit_paired_row_objectives import ARCHIVE, fit_arm
from run_gemma_scale import STUDY as SCALE_STUDY, host_for
from selffold.records import RunStore, digest, file_sha
from selffold.structured_report_writer import attach_writer, detach_writer, free_reports

STUDY = prior.ROOT / "provenance/input_order_only_20261202"
PANELS = order.PANELS[:2]
CONTROL = "cyclic_plain"
CANDIDATE = "input_only"
ARMS = {CONTROL: (False, False), CANDIDATE: (True, False)}
CONTRASTS = ((CONTROL, CANDIDATE),)
PARAMETERS = 425_984


def json_data(obj):
    return json.loads(json.dumps(obj))


def inputs():
    cfg, actor, names, train, mixed, steps, all_panels = order.prepare()
    panels = {k: all_panels[k] for k in PANELS}
    variants = {arm: [] for arm in ARMS}
    for i, (display, _) in enumerate(mixed):
        q = train[i % len(train)]
        control = order.variant(
            q, order.CYCLIC[q["rotation"]], order.CANONICAL, False, names
        )
        candidate = order.variant(q, display, order.CANONICAL, False, names)
        a, b = (v["prompt"].splitlines() for v in (control, candidate))
        if (
            a[:1] != b[:1]
            or a[5:] != b[5:]
            or sorted(a[1:5]) != sorted(b[1:5])
            or control["values"] != candidate["values"]
        ):
            raise ValueError("Variant changes a factor other than the four input lines")
        variants[CONTROL].append(control)
        variants[CANDIDATE].append(candidate)
    if len(steps) != 256 or sorted(i for batch in steps for i in batch) != list(
        range(2048)
    ):
        raise ValueError("Unexpected update or exposure budget")
    if {q["display"] for q in variants[CANDIDATE]} != set(order.TRAIN_ORDERS):
        raise ValueError("Unexpected candidate display coverage")
    return cfg, actor, names, variants, steps, panels


def prompts_by_panel(panels):
    return {
        name: sorted(
            (q for (tag, _), q in panel.items() if not tag),
            key=lambda q: digest(["paired-role-v1", q["id"]]),
        )
        for name, panel in panels.items()
    }


def generate(host, panels, store, arm):
    result = {}
    for panel, queries in prompts_by_panel(panels).items():
        for start in range(0, len(queries), 8):
            batch = queries[start : start + 8]
            for q, report in zip(
                batch,
                free_reports(host, [q["prompt"] for q in batch], 160),
                strict=True,
            ):
                row = dict(
                    arm=arm,
                    panel=panel,
                    id=q["id"],
                    prompt_sha256=digest(q["prompt"]),
                    **report,
                )
                store.append("reports.jsonl", row)
                result[arm, panel, q["id"]] = row
        print(arm, panel, len(queries), flush=True)
    return result


def evaluate(prepared, records):
    cfg, actor, names, _, _, panels = prepared
    outcomes = order.score(
        cfg, actor, names, panels, records, prior.banks_from(ARCHIVE, cfg), arms=ARMS
    )
    entries = order.summarize_routes(
        outcomes, PANELS, (*ARMS, "L", "oracle"), CONTRASTS
    )
    result = dict(
        panels=entries,
        primary=order.primary_gate(entries, CANDIDATE),
        stops={
            a: dict(Counter(r["stop"] for k, r in records.items() if k[0] == a))
            for a in ARMS
        },
    )
    return outcomes, result


def binding(prepared, seal):
    _, _, _, variants, steps, panels = prepared
    return dict(
        source=seal,
        plan=file_sha(STUDY / "PLAN.md"),
        variants=digest(variants),
        schedule=digest(steps),
        prompts=digest(prompts_by_panel(panels)),
    )


def exposure_manifest(variants, lengths):
    return {
        arm: [
            dict(
                id=q["id"],
                display=q["display"],
                output=q["output"],
                prompt_sha256=digest(q["prompt"]),
                response=q["values"],
                tokens=n,
            )
            for q, n in zip(queries, lengths[arm], strict=True)
        ]
        for arm, queries in variants.items()
    }


def run(folder, checkpoint, seal):
    if folder.resolve().is_relative_to(prior.ROOT):
        raise ValueError("Use an output directory outside the source checkout")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(prior.ROOT), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != seal or git("status", "--porcelain"):
        raise ValueError("Need exact clean source")
    prepared = inputs()
    cfg, _, names, variants, steps, panels = prepared
    store = RunStore(folder)
    store.write("binding.json", binding(prepared, seal))
    host, identity = host_for("9b", checkpoint)
    backbone = prior.parameter_sha(host.model)
    if (
        backbone
        != prior.read(SCALE_STUDY / "verified-summary.json")["9b"]["base_sha256"]
    ):
        raise ValueError("Backbone differs from the previous 9B study")
    turn = host.tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if turn not in host.tokenizer.all_special_ids:
        raise ValueError("Expected the native special turn terminator")
    host.eos_ids.add(turn)
    store.write(
        "host.json",
        dict(identity=identity, base=backbone, stop_ids=sorted(host.eos_ids)),
    )
    samples = {
        arm: [order.encode(host, q, names) for q in queries]
        for arm, queries in variants.items()
    }
    for a, b in zip(samples[CONTROL], samples[CANDIDATE], strict=True):
        if a[1:] != b[1:] or a[0][a[1] :] != b[0][b[1] :] or len(a[0]) != len(b[0]):
            raise ValueError(
                "Matched exposures differ in target, branch positions or length"
            )
    lengths = {arm: [len(s[0]) for s in values] for arm, values in samples.items()}
    store.write("exposures.json", exposure_manifest(variants, lengths))
    store.write(
        "compute.json",
        dict(
            steps=len(steps),
            exposures=len(samples[CONTROL]),
            total_tokens=sum(lengths[CONTROL]),
            supervised_tokens=sum(len(s[0]) - s[1] for s in samples[CONTROL]),
            padded_tokens=sum(
                len(batch) * max(lengths[CONTROL][i] for i in batch) for batch in steps
            ),
        ),
    )
    adapters = attach_writer(host, cfg)
    endpoints = {}
    try:
        weights = prior.weights(adapters)
        if any(torch.count_nonzero(p) for k, p in weights.items() if k.endswith("_up")):
            raise ValueError("Initial residual must be zero")
        initial = folder / "initial.npz"
        np.savez_compressed(
            initial, **{k: p.detach().cpu().numpy() for k, p in weights.items()}
        )
        for arm in ARMS:
            print(arm, "fit", len(steps), flush=True)
            endpoints[arm] = fit_arm(
                host,
                adapters,
                samples[arm],
                steps,
                cfg,
                "mean",
                RunStore(folder / arm),
                initial=initial,
                expected_parameters=PARAMETERS,
            )
        store.write(
            "fits_closed.json", dict(initial=file_sha(initial), endpoints=endpoints)
        )
        records = {}
        for arm in ARMS:
            endpoint = folder / arm / "mean.npz"
            if file_sha(endpoint) != endpoints[arm]:
                raise ValueError("Candidate endpoint changed")
            prior.restore(adapters, endpoint)
            records.update(generate(host, panels, store, arm))
    finally:
        detach_writer(host, adapters)
    if prior.parameter_sha(host.model) != backbone:
        raise ValueError("Frozen backbone changed")
    rows, summary = evaluate(prepared, records)
    store.write("outcomes.json", rows)
    store.write("summary.json", summary)
    store.write(
        "closed.json",
        {
            str(p.relative_to(folder)): file_sha(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        },
    )


def replay(folder):
    manifest = prior.read(folder / "closed.json")
    if manifest != {
        str(p.relative_to(folder)): file_sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p.name != "closed.json"
    }:
        raise ValueError("Archive changed")
    prepared = inputs()
    declared = prior.read(folder / "binding.json")
    if binding(prepared, declared["source"]) != declared:
        raise ValueError("Bound study inputs changed")
    endpoints = prior.read(folder / "fits_closed.json")
    if file_sha(folder / "initial.npz") != endpoints["initial"]:
        raise ValueError("Initialization differs")
    for arm in ARMS:
        trace = prior.read_lines(folder / arm / "mean_training.jsonl")
        if [r["indices"] for r in trace] != prepared[4] or endpoints["endpoints"][
            arm
        ] != file_sha(folder / arm / "mean.npz"):
            raise ValueError("Exposure schedule or endpoint differs")
    exposures = prior.read(folder / "exposures.json")
    lengths = {arm: [r["tokens"] for r in rows] for arm, rows in exposures.items()}
    if (
        lengths[CONTROL] != lengths[CANDIDATE]
        or json_data(exposure_manifest(prepared[3], lengths)) != exposures
    ):
        raise ValueError("Exposure manifest differs")
    reports = prior.read_lines(folder / "reports.jsonl")
    records = {(r["arm"], r["panel"], r["id"]): r for r in reports}
    if len(records) != len(reports):
        raise ValueError("Duplicate report")
    rows, result = evaluate(prepared, records)
    if json_data(rows) != prior.read(folder / "outcomes.json") or json_data(
        result
    ) != prior.read(folder / "summary.json"):
        raise ValueError("Outcome replay differs")
    return dict(
        replay_exact=True, current_reports=len(reports), route_presentations=len(rows)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", type=Path)
    mode.add_argument("--reduce", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if args.check:
        _, _, _, cases, steps, panels = inputs()
        print(
            json.dumps(
                dict(
                    exposures=len(cases[CONTROL]),
                    updates=len(steps),
                    panels=list(panels),
                )
            )
        )
    elif args.reduce:
        print(json.dumps(replay(args.reduce)))
    else:
        if not args.checkpoint or not args.seal:
            parser.error("--run requires --checkpoint and --seal")
        run(args.run, args.checkpoint, args.seal)
