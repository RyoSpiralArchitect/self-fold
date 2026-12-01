"""Matched tests of order augmentation and explicit action-role tags."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from audit_paired_writer_rows import counts, pair_outcome
import fit_paired_role_writer as prior
from fit_paired_row_objectives import ARCHIVE, PARENT, checked_inputs, fit_arm
from selffold.records import RunStore, digest, file_sha
from selffold.structured_report import (
    COORDS,
    FIELDS,
    Midpoint,
    final_choices,
    paired_change,
    read_fields,
    reencode,
    writer_prompt,
)
from selffold.structured_report_writer import (
    attach_writer,
    detach_writer,
    free_reports,
    tokenizer_choice,
    training_record,
)


ARMS = {
    "cyclic_plain": (False, False),
    "augmented_plain": (True, False),
    "cyclic_tags": (False, True),
    "augmented_tags": (True, True),
}
ROUTES = (*ARMS, "L", "oracle")
SEED = 257
CANONICAL = (0, 1, 2, 3)
CYCLIC = tuple(CANONICAL[i:] + CANONICAL[:i] for i in range(4))


def rotations(order):
    return tuple(order[i:] + order[:i] for i in range(4))


TRAIN_ORDERS = (*CYCLIC, *rotations((0, 1, 3, 2)), *rotations((0, 2, 1, 3)))
WITHHELD_ORDERS = rotations((0, 3, 2, 1))
PANELS = ("cyclic_display", "new_display", "new_display_and_output")
STUDY = prior.ROOT / "provenance/writer_order_tags_20261202"


def variant(q, display, output, tagged, names):
    """Preserve the source record, semantic coordinates and initial-state role cue."""
    state = Midpoint(tuple(q["rows"]), q["bit"])
    original = writer_prompt(state, 0, names)
    lines = original.splitlines()
    requested_rows = [COORDS[i] for i in output]
    labels = (
        (*requested_rows, "[default]", "[exception]")
        if tagged
        else (*requested_rows, "default")
    )
    if output == CANONICAL and not tagged:
        instruction = lines[-1]
    else:
        role_phrase = (
            " Give both the default and exception action."
            if tagged
            else " Give the default action."
        )
        instruction = (
            (
                "Write a reusable six-line report."
                if tagged
                else "Write a reusable five-line report."
            )
            + role_phrase
            + " Use each of these labels in order: "
            + ", ".join(labels)
            + ", each followed by = and the complete action name. No commentary."
        )
    prompt = "\n".join(
        [lines[0], *[lines[1 + i] for i in display], *lines[5:-1], instruction]
    )
    fields = state.fields()
    values = [names[fields[i]] for i in output] + [names[fields[4]]]
    if tagged:
        values.append(names[fields[4] ^ 1])
    return dict(
        q, prompt=prompt, display=display, output=output, labels=labels, values=values
    )


def schedule_for(train, steps, cfg):
    """Share all minibatch exposures, vary the two order factors independently."""
    rng = np.random.default_rng(SEED)
    by_table = {}
    mixed = []
    for epoch in range(cfg["epochs"]):
        for q in train:
            key = q["menu"], q["pattern"]
            if (key, epoch) not in by_table:
                by_table[key, epoch] = (
                    rng.choice(len(TRAIN_ORDERS), size=4, replace=False),
                    rng.choice(len(TRAIN_ORDERS), size=4, replace=False),
                )
            display, output = by_table[key, epoch]
            mixed.append(
                (
                    TRAIN_ORDERS[display[q["rotation"]]],
                    TRAIN_ORDERS[output[q["rotation"]]],
                )
            )
    steps_per_epoch = len(steps) // cfg["epochs"]
    expanded = [
        [i + (step // steps_per_epoch) * len(train) for i in batch]
        for step, batch in enumerate(steps)
    ]
    for batch in expanded:
        for i, j in zip(batch[::2], batch[1::2], strict=True):
            if mixed[i] != mixed[j]:
                raise ValueError("Opposed donors had different augmentation")
    if set(TRAIN_ORDERS) & set(WITHHELD_ORDERS) or len(TRAIN_ORDERS) != 12:
        raise ValueError("The order split is invalid")
    return mixed, expanded


def make_panels(test, cfg, names):
    panels = defaultdict(dict)
    for q in test:
        if q["menu"] not in cfg["fresh"]:
            continue
        rot = q["rotation"]
        for panel, display, output in (
            (PANELS[0], CYCLIC[rot], CANONICAL),
            (PANELS[1], WITHHELD_ORDERS[rot], CANONICAL),
            (PANELS[2], WITHHELD_ORDERS[rot], WITHHELD_ORDERS[(rot + 1) % 4]),
        ):
            for tagged in (False, True):
                panels[panel][tagged, q["id"]] = variant(
                    q, display, output, tagged, names
                )
    if set(panels) != set(PANELS) or any(
        len(panel) != 384 for panel in panels.values()
    ):
        raise ValueError("The evaluation panel is incomplete")
    return panels


def encode(host, q, names):
    options = prior.options(q, names)
    if q["output"] == CANONICAL and tuple(q["labels"]) == FIELDS:
        return training_record(host, q["prompt"], q["values"], options)
    source, _ = host.render(q["prompt"])
    lines = [
        f"{label} = {value}"
        for label, value in zip(q["labels"], q["values"], strict=True)
    ]
    target = host.tokenizer.encode("\n".join(lines), add_special_tokens=False)
    eos = host.tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if eos not in host.eos_ids:
        raise ValueError("Unexpected Gemma terminator")
    choices = []
    # Four matched branches and the default use the shared Gemma objective.
    # The additional exception receives the same teacher-forced token objective.
    for j in range(5):
        prefix, tokens = tokenizer_choice(
            host.tokenizer, "\n".join([*lines[:j], f"{q['labels'][j]} = "]), options
        )
        answer = options.index(q["values"][j])
        if target[: len(prefix) + 1] != prefix + [tokens[answer]]:
            raise ValueError(
                "Action discrimination does not agree with teacher forcing"
            )
        choices.append((len(source) + len(prefix) - 1, tokens, answer))
    return source + target + [eos], len(source), choices


def parse_report(text, labels, names, default):
    """Normalize the text tags for the common endpoint and retain exact format compliance."""
    translated = re.sub(r"(?im)^(\s*)\[default\](?=\s*[=:–—-])", r"\1default", text)
    values = read_fields(translated, names)
    expected_roles = dict(
        zip(labels[4:], (names[default], names[default ^ 1]), strict=False)
    )
    rows_or_roles = {}
    observed_order = []
    strict_format = True
    vocabulary = {n.casefold() for n in names}
    for line in text.strip().splitlines():
        key, sep, value = line.partition("=")
        key, name = key.strip().casefold(), value.strip().casefold()
        if not sep or key not in labels:
            strict_format = False
            continue
        if key in rows_or_roles or name not in vocabulary:
            strict_format = False
        observed_order.append(key)
        rows_or_roles[key] = name
    return dict(
        fields=values,
        requested_order_ok=tuple(observed_order) == tuple(labels),
        exact_format=strict_format and tuple(observed_order) == tuple(labels),
        tagged_role_names_ok=(
            all(rows_or_roles.get(k) == v.casefold() for k, v in expected_roles.items())
            if "[exception]" in labels
            else None
        ),
    )


def score(cfg, actor, names, panels, records, banks, *, arms=ARMS):
    expected = {
        (arm, p, i)
        for arm, (_, tagged) in arms.items()
        for p, queries in panels.items()
        for (tag, i) in queries
        if tag == tagged
    }
    if set(records) != expected:
        raise ValueError("The free report set is incomplete")
    rows = []
    for p, queries in panels.items():
        for arm in (*arms, "L", "oracle"):
            tagged = arms.get(arm, (False, False))[1]
            for (tag, i), q in queries.items():
                if tag != tagged:
                    continue
                direct = Midpoint(tuple(q["rows"]), q["bit"])
                truth = list(direct.fields())
                if arm in arms:
                    record = records[arm, p, i]
                    if record["prompt_sha256"] != digest(q["prompt"]):
                        raise ValueError("Report prompt changed")
                    text = record["text"]
                else:
                    text = "\n".join(
                        f"{label} = {value}"
                        for label, value in zip(q["labels"], q["values"], strict=True)
                    )
                reading = parse_report(text, q["labels"], names, direct.default())
                fields = reading["fields"]
                state = direct if arm == "L" else reencode(fields)
                outcome = final_choices(
                    actor,
                    state,
                    q["menu"],
                    q["default"],
                    cfg["next_masks"],
                    banks["fresh"],
                )
                rows.append(
                    dict(
                        arm=arm,
                        panel=p,
                        id=i,
                        menu=q["menu"],
                        pattern=q["pattern"],
                        rotation=q["rotation"],
                        display=q["display"],
                        output=q["output"],
                        default=q["default"],
                        role=fields[4] == truth[4],
                        rows_correct=[
                            a == b for a, b in zip(fields[:4], truth[:4], strict=True)
                        ],
                        **reading,
                        **outcome,
                    )
                )
    return rows


def summarize_routes(rows, panels, routes, comparisons):
    grouped = defaultdict(dict)
    for r in rows:
        key = r["panel"], r["arm"], r["menu"], r["pattern"], r["rotation"]
        if r["default"] in grouped[key]:
            raise ValueError("Duplicate opposed report")
        grouped[key][r["default"]] = r
    result = {p: {"arms": {}, "paired_changes": {}} for p in panels}
    for p, entry in result.items():
        outcomes = {}
        for arm in routes:
            pairs = {
                k[2:]: pair_outcome(*k[2:], pair)
                for k, pair in grouped.items()
                if k[:2] == (p, arm)
            }
            if len(pairs) != 96:
                raise ValueError("Expected 96 opposed presentations per panel and arm")
            outcomes[arm] = pairs
            records = [r for r in rows if r["panel"] == p and r["arm"] == arm]
            physical = defaultdict(list)
            for (menu, pattern, _), pair in pairs.items():
                physical[menu, pattern].append(pair)
            entry["arms"][arm] = dict(
                **counts(pairs.values()),
                reports=len(records),
                exact_reports=sum(all(r["rows_correct"]) for r in records),
                exact_format=sum(r["exact_format"] for r in records),
                requested_order_ok=sum(r["requested_order_ok"] for r in records),
                role_tags_correct=sum(
                    r["tagged_role_names_ok"] is True for r in records
                ),
                all_orders={
                    k: sum(all(p[k] for p in v) for v in physical.values())
                    for k in ("rows", "joint")
                },
                by_order=[
                    counts([q for key, q in pairs.items() if key[2] == o])
                    for o in range(4)
                ],
                by_menu={
                    m: counts([q for key, q in pairs.items() if key[0] == m])
                    for m in sorted({k[0] for k in pairs})
                },
            )
        for old, new in comparisons:
            entry["paired_changes"][f"{new}_vs_{old}"] = {
                metric: paired_change(
                    *[
                        {k: v[metric] for k, v in outcomes[a].items()}
                        for a in (old, new)
                    ]
                )
                for metric in ("rows", "role", "final", "joint")
            }
    return result


def primary_gate(result, candidate_arm, *, control_arm="cyclic_plain"):
    anchors = all(
        p["arms"][a]["joint"] == 96 for p in result.values() for a in ("L", "oracle")
    )
    main = result["new_display"]["arms"]
    control = main[control_arm]
    candidate = main[candidate_arm]
    floor = candidate["exact_reports"] >= 164
    gain = candidate["joint"] >= control["joint"] + 5
    role = (
        candidate["role"] >= control["role"] and candidate["final"] >= control["final"]
    )
    menu_gains = sum(
        candidate["by_menu"][m]["joint"] > control["by_menu"][m]["joint"]
        for m in control["by_menu"]
    )
    gates = dict(
        anchors=anchors,
        row_floor=floor,
        joint_gain=gain,
        retained_role_and_final=role,
        menu_gain=menu_gains >= 3,
    )
    return dict(gates=gates, met=all(gates.values()))


def summarize(rows):
    result = summarize_routes(
        rows, PANELS, ROUTES,
        (
            ("cyclic_plain", "augmented_plain"),
            ("cyclic_tags", "augmented_tags"),
            ("cyclic_plain", "cyclic_tags"),
            ("augmented_plain", "augmented_tags"),
        ),
    )
    return dict(panels=result, primary=primary_gate(result, "augmented_plain"))


def prepare():
    cfg, actor, names, train, test, schedules = checked_inputs()
    mixed, steps = schedule_for(train, schedules[SEED], cfg)
    panels = make_panels(test, cfg, names)
    for q in train:
        legacy = variant(q, CYCLIC[q["rotation"]], CANONICAL, False, names)
        if legacy["prompt"] != q["prompt"]:
            raise ValueError("Unaugmented control changed")
    return cfg, actor, names, train, mixed, steps, panels


def make_binding(train, mixed, steps, panels, seal):
    return dict(
        source=seal,
        plan=file_sha(STUDY / "PLAN.md"),
        parent=file_sha(PARENT),
        train=digest(train),
        mixed=digest(mixed),
        schedule=digest(steps),
        panel=digest(
            [
                [p, tag, i, q["prompt"]]
                for p, qs in panels.items()
                for (tag, i), q in qs.items()
            ]
        ),
        arms=ARMS,
    )


def run(folder, checkpoint, seal):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(prior.ROOT), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != seal or git("status", "--porcelain"):
        raise ValueError("Run from the sealed clean worktree")
    if folder.resolve().is_relative_to(prior.ROOT):
        raise ValueError("Output must be outside the source worktree")
    cfg, actor, names, train, mixed, steps, panels = prepare()
    store = RunStore(folder)
    store.write("binding.json", make_binding(train, mixed, steps, panels, seal))
    host, parity = prior.native_host(cfg, checkpoint)
    base = prior.parameter_sha(host.model)
    old = prior.read(ARCHIVE / "host.json")
    if old["identity"] != host.identity or old["base_sha256"] != base:
        raise ValueError("Pinned model or runtime differs")
    store.write(
        "host.json", dict(identity=host.identity, base_sha256=base, parity=parity)
    )
    adapters = attach_writer(host, cfg)
    endpoints = {}
    for arm, (augmented, tagged) in ARMS.items():
        arm_store = RunStore(folder / arm)
        variants = []
        for i, (display, output) in enumerate(mixed):
            q = train[i % len(train)]
            if not augmented:
                display, output = CYCLIC[q["rotation"]], CANONICAL
            variants.append(variant(q, display, output, tagged, names))
        samples = [encode(host, q, names) for q in variants]
        lengths = [len(sample[0]) for sample in samples]
        arm_store.write(
            "exposures.json",
            [
                dict(
                    id=q["id"],
                    display=q["display"],
                    output=q["output"],
                    prompt_sha256=digest(q["prompt"]),
                    response=q["values"],
                    tokens=length,
                )
                for q, length in zip(variants, lengths, strict=True)
            ],
        )
        print(arm, "fitting", len(steps), "updates", flush=True)
        endpoints[arm] = fit_arm(host, adapters, samples, steps, cfg, "mean", arm_store)
    store.write("fits_closed.json", endpoints)
    records = {}
    for arm, (_, tagged) in ARMS.items():
        weights = folder / arm / "mean.npz"
        if file_sha(weights) != endpoints[arm]:
            raise ValueError("Endpoint changed")
        prior.restore(adapters, weights)
        for panel, queries in panels.items():
            ordered = sorted(
                [q for (tag, _), q in queries.items() if tag == tagged],
                key=lambda q: digest(["paired-role-v1", q["id"]]),
            )
            for start in range(0, len(ordered), 8):
                batch = ordered[start : start + 8]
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
                    records[arm, panel, q["id"]] = row
            print(arm, panel, "generated", len(ordered), flush=True)
    detach_writer(host, adapters)
    if base != prior.parameter_sha(host.model):
        raise ValueError("Frozen backbone changed")
    rows = score(cfg, actor, names, panels, records, prior.banks_from(ARCHIVE, cfg))
    store.write("outcomes.json", rows)
    store.write("summary.json", summarize(rows))
    store.write("stops.json", dict(Counter(r["stop"] for r in records.values())))
    store.write(
        "closed.json",
        {
            str(p.relative_to(folder)): file_sha(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        },
    )


def replay(folder):
    cfg, actor, names, train, mixed, steps, panels = prepare()
    closed = prior.read(folder / "closed.json")
    actual = {
        str(p.relative_to(folder)): file_sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "closed.json"
    }
    if closed != actual:
        raise ValueError("Replay archive changed")
    binding = prior.read(folder / "binding.json")
    if (
        json.loads(
            json.dumps(make_binding(train, mixed, steps, panels, binding["source"]))
        )
        != binding
    ):
        raise ValueError("Replay input hashes changed")
    endpoints = prior.read(folder / "fits_closed.json")
    if set(endpoints) != set(ARMS):
        raise ValueError("An endpoint hash is missing")
    for arm in ARMS:
        actual_steps = [
            r["indices"] for r in prior.read_lines(folder / arm / "mean_training.jsonl")
        ]
        if (
            actual_steps != steps
            or file_sha(folder / arm / "mean.npz") != endpoints[arm]
        ):
            raise ValueError("Replay fit order or endpoint differs")
    lines = prior.read_lines(folder / "reports.jsonl")
    records = {(r["arm"], r["panel"], r["id"]): r for r in lines}
    if len(lines) != len(records):
        raise ValueError("Duplicate free report")
    rows = score(cfg, actor, names, panels, records, prior.banks_from(ARCHIVE, cfg))
    expected_rows = prior.read(folder / "outcomes.json")
    expected_summary = prior.read(folder / "summary.json")
    if (
        json.loads(json.dumps(rows)) != expected_rows
        or json.loads(json.dumps(summarize(rows))) != expected_summary
    ):
        raise ValueError("Replay counts differ")
    return dict(
        exact=True,
        reports=len(records),
        route_presentations=len(rows),
        new_model_calls=0,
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
        _, _, _, train, mixed, steps, panels = prepare()
        print(
            json.dumps(
                dict(
                    train=len(train),
                    mixed_exposures=len(mixed),
                    updates=len(steps),
                    evaluation={k: len(v) // 2 for k, v in panels.items()},
                )
            )
        )
    elif args.reduce:
        print(json.dumps(replay(args.reduce)))
    else:
        if not args.checkpoint or not args.seal:
            parser.error("--run requires --checkpoint and --seal")
        run(args.run, args.checkpoint, args.seal)
