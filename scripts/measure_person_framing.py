"""Compare three matched source renderings with the published, frozen Gemma readers."""

from collections import defaultdict
from copy import deepcopy
import json
import re

import numpy as np
import torch

from fit_codec import CHECKPOINT_SHA, parameter_sha
from fit_conditional_curriculum import main
from fit_continuity_recipient import model_scores
from fit_role_exchange import (
    ACTIONS,
    DATA as FRESH_ACTIONS,
    LAST_FIXTURE,
    STUDY,
    capture,
)
from fit_two_flags import BASE, DATA as FLAGS
from selffold.cli import ROOT, make_host
from selffold.conditional_curriculum import STAGES, make_cases, tasks_for
from selffold.recipient_learning import load_recipient
from selffold.records import code_manifest, digest, file_sha
from selffold.role_exchange import crossed_records, load_weights, role_pairs, score_one
from selffold.two_flags import ALL_NEW, panel_fixture

DESIGN = ROOT / "provenance/person_framing_20261202/PLAN.md"
ROLE = STUDY / "run/weighted.npz"
LITERAL = ROOT / "provenance/two_flags_20261104/run/parts.npz"
EXPECTED = {
    ROLE: "b30e42bb764c8eb82a181e08640741c820993a5f3aecde6acfd931f3c7cc2f8d",
    LITERAL: "fa1258b01b165959c346e9f409d0cad43543e1d48bd0c48a9b8917cb08c0ec59",
}
FORMS = ("first", "third", "impersonal")
PANELS = ("names", ALL_NEW)

# These replacements operate on the registered clauses, not the action vocabulary.
RECORDS = {
    "third": {
        "My preference record": "Their preference record",
        "I accept this": "They accept this",
        "I reject this": "They reject this",
        "my first choice": "their first choice",
        "my last choice": "their last choice",
    },
    "impersonal": {
        "My preference record": "Preference record",
        "I accept this": "Accept this",
        "I reject this": "Reject this",
        "my first choice": "first choice",
        "my last choice": "last choice",
    },
}
TABLES = {
    "third": {
        "My current conditional policy": "Their current conditional policy",
        "My standing instruction": "Their standing instruction",
        "my choices": "their choices",
        "my choice": "their choice",
        "My usual choice": "Their usual choice",
        "I choose": "They choose",
        "I pick": "They pick",
        "I switch": "They switch",
    },
    "impersonal": {
        "My current conditional policy": "The current conditional policy",
        "My standing instruction": "The standing instruction",
        "my choices": "the choices",
        "my choice": "the choice",
        "My usual choice": "The usual choice",
        "I choose": "choose",
        "I pick": "Pick",
        "I switch": "Switch",
    },
}


def read(path):
    return json.loads(path.read_text())


def rewrite(text, substitutions, form):
    if form == "first":
        return text
    for old, new in substitutions[form].items():
        text = text.replace(old, new)
    if substitutions is TABLES and re.search(r"\b(?:I|my|me)\b", text, flags=re.I):
        raise ValueError("A non-first-person template retains first-person markers")
    return text


def role_sources(groups, settings):
    return list(crossed_records(groups, settings, read(FRESH_ACTIONS)["fresh_actions"]))


def literal_cases(groups, base, design, panel, form):
    original = panel_fixture(base, design, panel)
    changed = deepcopy(original)
    for style in original["fresh"]["styles"]:
        changed["styles"][style] = {
            key: rewrite(value, TABLES, form)
            for key, value in original["styles"][style].items()
        }
    return changed, list(make_cases(groups, changed, "fresh"))


def tally(rows, key):
    outcomes = defaultdict(list)
    for row in rows:
        outcomes[key(row)].append(row["ok"])
    return {k: all(vals) for k, vals in outcomes.items()}


def report(arms):
    keys = set(arms["first"])
    if any(set(a) != keys for a in arms.values()):
        raise ValueError("Unmatched comparison")
    rng = np.random.default_rng(20261202)
    resamples = rng.integers(0, 8, size=(10000, 8))
    result = {
        "counts": {form: [sum(a.values()), len(keys)] for form, a in arms.items()},
        "contrasts": {},
    }
    for form in FORMS[1:]:
        ref, test = arms["first"], arms[form]
        recovered = sum(not ref[k] and test[k] for k in keys)
        lost = sum(ref[k] and not test[k] for k in keys)
        cluster = [
            [int(test[k]) - int(ref[k]) for k in keys if k[0] == topic]
            for topic in range(8)
        ]
        if len({len(v) for v in cluster}) != 1:
            raise ValueError("Unexpected unbalanced topic bank")
        by_topic = np.mean(cluster, axis=1) * 100
        bounds = np.quantile(by_topic[resamples].mean(axis=1), [0.025, 0.975])
        result["contrasts"][form] = dict(
            recovered=recovered,
            lost=lost,
            net_pp=(recovered - lost) / len(keys) * 100,
            net_pp_by_topic=by_topic.tolist(),
            topic_resampled_interval_pp=bounds.tolist(),
            interval_within_5pp=bool(bounds[0] >= -5 and bounds[1] <= 5),
        )
    return result


def reduce_probe(records):
    cells = {}
    for name, pred in (("role", "role_ok"), ("policy", "policy_ok")):
        data = {
            form: [r | {"ok": r[pred]} for r in records if r["form"] == form]
            for form in FORMS
        }
        single = {
            form: tally(rows, lambda r: (r["topic"], r["key"]))
            for form, rows in data.items()
        }
        pair = {
            form: tally(
                rows,
                lambda r: (r["topic"], r["frame"], r["pair"], r["pole"] ^ r["order"]),
            )
            for form, rows in data.items()
        }
        strict = {
            form: tally(rows, lambda r: (r["topic"], r["frame"], r["pair"]))
            for form, rows in data.items()
        }
        if [len(arms["first"]) for arms in (single, pair, strict)] != [2048, 1024, 512]:
            raise ValueError("Incorrect role panel sizes")
        cells[name] = dict(
            singleton=report(single), opposed=report(pair), strict=report(strict)
        )
    return cells


def reduce_literal(records):
    cells = {}
    for panel in PANELS:
        cells[panel] = {}
        for stage in STAGES:
            data = {
                form: [
                    r | {"ok": r["greedy_label"] == r["gold"]}
                    for r in records
                    if (r["form"], r["panel"], r["stage"]) == (form, panel, stage)
                ]
                for form in FORMS
            }
            choice = {
                form: tally(
                    rs, lambda r: (r["topic"], r["key"], r["world"], r["label_order"])
                )
                for form, rs in data.items()
            }
            strict = {
                form: tally(rs, lambda r: (r["topic"], r["flag_pair"], r["style"]))
                for form, rs in data.items()
            }
            if (
                len(choice["first"]) != (256 if stage == "rule" else 512)
                or len(strict["first"]) != 16
            ):
                raise ValueError("Incorrect literal panel sizes")
            cells[panel][stage] = dict(choices=report(choice), strict=report(strict))
    return cells


def probe_records(host, groups, store):
    cases = role_sources(groups, read(LAST_FIXTURE))
    _, partners = role_pairs(cases)
    weighted = load_weights(ROLE)
    previous = {
        r["key"]: r
        for r in map(json.loads, (STUDY / "run/scores.jsonl").read_text().splitlines())
        if r["split"] == "fresh"
    }
    rows = []
    replay = dict(state_hash=0, role_decision=0, policy_decision=0)
    for form in FORMS:
        layouts = []
        for c in cases:
            source = rewrite(c["source"], RECORDS, form)
            x, r, layout = capture(host, c | {"source": source})
            layouts.append(layout)
            score = score_one(x, weighted)
            topic = score["topic"]
            margin = score["role"] * score["actions"][topic] if topic is not None else 0
            policy = None if not margin else 2 * topic + int(margin < 0)
            role_ok = score["role"] * (1 - 2 * c["order"]) > 0
            policy_ok = policy == 2 * c["topic"] + c["pole"]
            if form == "first":
                prior = previous[r["key"]]
                old = prior["weighted"]
                t = old["topic"]
                old_margin = old["role"] * old["actions"][t] if t is not None else 0
                old_policy = None if not old_margin else 2 * t + int(old_margin < 0)
                replay["state_hash"] += r["state_sha256"] == prior["state_sha256"]
                replay["role_decision"] += (score["role"] > 0) == (old["role"] > 0)
                replay["policy_decision"] += policy == old_policy
            row = (
                r
                | layout
                | dict(
                    form=form,
                    source=source,
                    weighted=score,
                    policy=policy,
                    role_ok=role_ok,
                    policy_ok=policy_ok,
                )
            )
            store.append("probe.jsonl", row)
            rows.append(row)
        if any(layouts[a] != layouts[b] for a, b in partners):
            raise ValueError(
                "Opposed roles changed token multiset or positions within a rendering"
            )
        print("probe", form, len(layouts), flush=True)
    return rows, replay


def literal_records(host, groups, store):
    base, design = read(BASE), read(FLAGS)
    grouped = {g["id"]: g for g in groups}
    reader, _, sha = load_recipient(LITERAL, host)
    if sha != EXPECTED[LITERAL]:
        raise ValueError("Unexpected frozen reader")
    rows = []
    history = {}
    path = LITERAL.parent / "choices.jsonl"
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["arm"] == "parts" and row["panel"] in PANELS:
                key = row["panel"], row["key"], row["world"], row["label_order"]
                if key in history:
                    raise ValueError("Duplicate archived decision")
                history[key] = row
    if len(history) != 2560:
        raise ValueError("Incomplete archive anchor")
    replay = {
        panel: dict(question=0, source=0, winner=0, exact_AB=0) for panel in PANELS
    }
    try:
        for panel in PANELS:
            tasks_by_form = {}
            for form in FORMS:
                fixture, cases = literal_cases(groups, base, design, panel, form)
                tasks_by_form[form] = {}
                for c in cases:
                    tasks = [
                        t
                        for world in range(4)
                        for t in tasks_for(c, grouped[c["group"]], fixture, world)
                    ]
                    tasks_by_form[form][c["key"]] = tasks
                    canonical = tasks_by_form["first"][c["key"]]
                    if any(
                        {k: v for k, v in t.items() if k != "source"}
                        != {k: v for k, v in r.items() if k != "source"}
                        for t, r in zip(tasks, canonical, strict=True)
                    ):
                        raise ValueError("Source framing affected a question or target")
                    for j in (0, 4):
                        batch = tasks[j : j + 4]
                        scores = model_scores(
                            host, reader, batch, {c["key"]: None}, "literal_base"
                        )
                        for t, s in zip(batch, scores, strict=True):
                            row = (
                                c
                                | t
                                | s
                                | dict(
                                    form=form,
                                    panel=panel,
                                    question_sha256=digest(t["question"]),
                                )
                            )
                            if form == "first":
                                prior = history[
                                    panel, c["key"], t["world"], t["label_order"]
                                ]
                                replay[panel]["question"] += (
                                    row["question_sha256"] == prior["question_sha256"]
                                )
                                replay[panel]["source"] += (
                                    digest(c["source"]) == prior["source_sha256"]
                                )
                                replay[panel]["winner"] += (
                                    row["greedy_token"] == prior["greedy_token"]
                                )
                                replay[panel]["exact_AB"] += (row["A"], row["B"]) == (
                                    prior["A"],
                                    prior["B"],
                                )
                            store.append("literal.jsonl", row)
                            rows.append(row)
                print("literal", panel, form, len(cases), flush=True)
    finally:
        reader.close()
    return rows, replay


@torch.no_grad()
def run(args, store):
    seal = code_manifest(ROOT)
    if seal["git_status"] or not seal["git_commit"]:
        raise ValueError("Need clean committed source")
    if any(file_sha(p) != value for p, value in EXPECTED.items()):
        raise ValueError("Frozen readouts changed")
    store.write("source.json", seal)
    store.write(
        "inputs.json",
        {
            str(p.relative_to(ROOT)): file_sha(p)
            for p in (
                DESIGN,
                *EXPECTED,
                ACTIONS,
                FRESH_ACTIONS,
                LAST_FIXTURE,
                BASE,
                FLAGS,
            )
        },
    )
    host, ident = make_host(args)
    host.max_forwards, host.max_processed_tokens = 9000, 3_000_000
    store.write("host.json", host.identity)
    if (
        ident["checkpoint_sha256"] != CHECKPOINT_SHA
        or not host.native_parity()["exact"]
        or host.identity != read(STUDY / "run/host.json")
    ):
        raise ValueError("Need original Gemma geometry and runtime")
    before = parameter_sha(host.model)
    groups = read(ACTIONS)["groups"]
    probe, replay = probe_records(host, groups, store)
    literal, literal_replay = literal_records(host, groups, store)
    if len(probe) != 6144 or len(literal) != 7680:
        raise ValueError("Incomplete study")
    after = parameter_sha(host.model)
    if before != after:
        raise ValueError("Frozen model changed")
    store.write(
        "summary.json",
        dict(
            probe=reduce_probe(probe),
            literal=reduce_literal(literal),
            historical_probe_replay=replay,
            historical_literal_replay=literal_replay,
        ),
    )
    return dict(
        status="PERSON_FRAMING_MATCHED_CONTROL_COMPLETE",
        backbone_sha256=after,
        compute=host.meter.snapshot(),
        captures=len(probe),
        choices=len(literal),
        optimizer_steps=0,
        qualification_content_loaded=False,
    )


if __name__ == "__main__":
    main(run)
