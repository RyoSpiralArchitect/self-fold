"""Matched Gemma 2 scale screen for raw teacher transfer and structured reports."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import torch

import fit_paired_role_writer as paired
import fit_paired_row_objectives as row_study
import fit_preprint_reader as raw
from fit_continuity_recipient import batch_inputs, model_scores
from selffold.cli import ROOT, make_host
from selffold.recipient_learning import (
    RecipientAdapter,
    batched_recipient_logits,
    save_recipient,
)
from selffold.records import RunStore, code_manifest, digest, file_sha
from selffold.structured_report import Midpoint, final_choices, read_fields, reencode
from selffold.structured_report_writer import (
    attach_writer,
    detach_writer,
    free_reports,
    training_record,
)

STUDY = ROOT / "provenance/gemma_scale_20261202"
REVISIONS = {
    "2b": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",
    "9b": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
}


def host_for(size, checkpoint):
    if checkpoint.name != REVISIONS[size]:
        raise ValueError("Unexpected snapshot revision")
    profile = ROOT / "configs/models" / f"gemma{size}.yaml"
    if size == "9b":
        profile = STUDY / "gemma9b.yaml"
    host, identity = make_host(
        SimpleNamespace(
            backend="hf",
            profile=str(profile),
            checkpoint=str(checkpoint),
            device="cuda",
            dtype="bfloat16",
            cpu_threads=1,
            reviewed_local_code=None,
            transport=None,
            slots=8,
            cut=None,
            writer=None,
            max_context=1024,
            max_new_tokens=None,
            wall_seconds=2700,
        )
    )
    parity = host.native_parity()
    if not parity["exact"]:
        raise ValueError("Native forward parity failed")
    if size == "2b" and identity["checkpoint_sha256"] != raw.CHECKPOINT_SHA:
        raise ValueError("Wrong 2B checkpoint")
    return host, dict(id=host.identity, parity=parity, files=identity["files"])


def raw_panels():
    base, old, design, actions, cfg = map(
        raw.read, (raw.BASE, raw.PREVIOUS, raw.DESIGN, raw.ACTIONS, raw.CONFIG)
    )
    groups = actions["groups"]
    fitting = raw.fixture(base, old, design, "train")
    candidates = raw.records(groups, fitting, "fit")
    schedule = raw.schedule(candidates)
    train = {
        (*k[:3], p, *k[4:]): candidates[(*k[:3], p, *k[4:])]
        for k, p in product(schedule, (0, 1))
    }
    fresh = raw.fixture(base, old, design, "names")
    fresh["styles"]["dispatch"] = cfg["raw_style"]
    fresh["fresh"].update(flag_pairs=cfg["raw_flags"], styles=["dispatch"])
    test = raw.records(groups, fresh, "fresh")
    if len(schedule) != 192 or len(train) != 384 or len(test) != 160:
        raise ValueError("Unexpected raw panel size")
    if {c["source"] for c in train.values()} & {c["source"] for c in test.values()}:
        raise ValueError("Raw source wording leaked")
    return groups, fitting, train, schedule, fresh, test


def score_teachers(host, adapter, cases, states, groups, fixture, arm, store):
    for key, case in cases.items():
        z = states[key].to(host.device)
        opposite = (*key[:3], key[3] ^ 1, *key[4:])
        tasks = raw.questions(case, groups, fixture)
        for route, state in (
            ("matched", z),
            ("opposed", states[opposite].to(host.device)),
            ("zero", torch.zeros_like(z)),
            ("literal", None),
        ):
            scores = model_scores(
                host,
                adapter,
                tasks,
                {case["key"]: state},
                "literal_base" if route == "literal" else "matched",
            )
            for task, score in zip(tasks, scores, strict=True):
                row = dict(
                    arm=arm,
                    route=route,
                    key=case["key"],
                    stage=key[4],
                    topic=key[0],
                    pair=key[1],
                    world=task["world"],
                    order=task["label_order"],
                    gold=task["gold"],
                    question=digest(task["question"]),
                    **score,
                )
                store.append("decisions.jsonl", row)
                yield row


def fit_teachers(host, adapter, groups, fixture, train, schedule, states, store):
    labels = [host.tokenizer.encode(s, add_special_tokens=False)[0] for s in ("A", "B")]
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.0002, weight_decay=0)
    for step, key in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        loss_total = 0.0
        for pole in (0, 1):
            paired_key = (*key[:3], pole, *key[4:])
            case = train[paired_key]
            tasks = raw.questions(case, groups, fixture)
            state = {case["key"]: states[paired_key].to(host.device)}
            for start in (0, 4):
                batch = tasks[start : start + 4]
                scores = batched_recipient_logits(
                    host, adapter, *batch_inputs(host, batch, state, "matched")
                )
                expected = torch.tensor(
                    [labels[t["gold"] == "B"] for t in batch], device=host.device
                )
                loss = 2 * raw.weighted_native_loss(
                    scores,
                    expected,
                    [t["world"] for t in batch],
                    margin=2.0,
                    label_ids=labels,
                )
                loss.backward()
                loss_total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(
            adapter.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        store.append(
            "training.jsonl", dict(step=step, loss=loss_total, grad_norm=float(norm))
        )
        if step % 64 == 0:
            print("raw teacher updates", step, flush=True)


def fitting_check(host, adapter, groups, fixture, train, schedule, states, store):
    # The first 24 scheduled pairs provide eight known pairs at each stage.
    selected = {(*k[:3], pole, *k[4:]) for k, pole in product(schedule[:24], (0, 1))}
    counts = defaultdict(lambda: [0, 0])
    for k in sorted(selected):
        case = train[k]
        tasks = raw.questions(case, groups, fixture)
        mapped = {case["key"]: states[k].to(host.device)}
        scores = model_scores(host, adapter, tasks, mapped, "matched")
        for task, score in zip(tasks, scores, strict=True):
            counts[k[4]][0] += score["greedy_label"] == task["gold"]
            counts[k[4]][1] += 1
            store.append(
                "fitting_check.jsonl",
                dict(
                    case=case["key"],
                    stage=k[4],
                    world=task["world"],
                    order=task["label_order"],
                    gold=task["gold"],
                    **score,
                ),
            )
    if sorted(counts.values(), key=lambda x: x[1])[0][1] != 128 or len(counts) != 3:
        raise ValueError("Incomplete fixed fitting diagnostic")
    return dict(counts)


def raw_study(host, store, seal):
    groups, fitting, train, schedule, fresh, test = raw_panels()
    store.write("schedule.json", schedule)
    store.write("panel.json", {c["key"]: c for c in [*train.values(), *test.values()]})
    states = raw.bank(host, train, store, "fit")
    adapter = RecipientAdapter(host, rank=16, last_layers=4, seed=1481, scale=1.0)
    try:
        # Close the fit before running either arm on the held-out source texts.
        fit_teachers(host, adapter, groups, fitting, train, schedule, states, store)
        fitted = save_recipient(
            store.path / "reader.npz",
            adapter,
            host.identity,
            dataset_sha256=file_sha(raw.CONFIG),
            source_sha256=seal["source_sha256"],
            training=dict(initialization="zero_residual", updates=192),
        )
        store.write("fit_closed.json", dict(sha256=fitted, updates=192, labels=3072))
        with torch.no_grad():
            fitting_result = fitting_check(
                host, adapter, groups, fitting, train, schedule, states, store
            )
        bank = raw.bank(host, test, store, "test")
        with torch.no_grad():
            trained = list(
                score_teachers(
                    host, adapter, test, bank, groups, fresh, "trained", store
                )
            )
    finally:
        adapter.close()
    adapter = RecipientAdapter(host, rank=16, last_layers=4, seed=1481, scale=1.0)
    try:
        with torch.no_grad():
            parent = list(
                score_teachers(
                    host, adapter, test, bank, groups, fresh, "parent", store
                )
            )
    finally:
        adapter.close()
    result = raw.summarize(parent + trained)
    store.write("fitting_summary.json", fitting_result)
    store.write("summary.json", result)
    return result


def report_summary(records):
    result = {}
    for arm in ("base", "trained"):
        panel = [r for r in records if r["arm"] == arm]
        pods = defaultdict(list)
        for r in panel:
            pods[r["rotation"]].append(r)
        if set(pods) != set(range(4)) or any(len(rows) != 48 for rows in pods.values()):
            raise ValueError("Incomplete scale writer panel")
        by_rotation = {}
        for rotation, rows in pods.items():
            pairs = defaultdict(list)
            for r in rows:
                pairs[r["menu"], r["pattern"]].append(r)
            if len(pairs) != 24 or any(
                sorted(x["default"] for x in pair) != [0, 1] for pair in pairs.values()
            ):
                raise ValueError("Incorrect opposed donor grouping")
            by_rotation[rotation] = dict(
                exact_reports=sum(r["four_rows"] for r in rows),
                both_rows=sum(
                    all(r["four_rows"] for r in pair) for pair in pairs.values()
                ),
                both_defaults=sum(
                    all(r["role"] for r in pair) for pair in pairs.values()
                ),
                both_final=sum(
                    all(r["complete"] for r in pair) for pair in pairs.values()
                ),
                joint=sum(
                    all(r["four_rows"] and r["role"] and r["complete"] for r in pair)
                    for pair in pairs.values()
                ),
            )
        result[arm] = dict(
            by_rotation=by_rotation, stops=dict(Counter(r["stop"] for r in panel))
        )
    return result


def evaluate_writer(host, actor, names, test, banks, cfg, arm, store):
    for start in range(0, len(test), 8):
        batch = test[start : start + 8]
        outputs = free_reports(host, [q["prompt"] for q in batch], 160)
        for q, generated in zip(batch, outputs, strict=True):
            target = list(Midpoint(tuple(q["rows"]), q["bit"]).fields())
            values = read_fields(generated["text"], names)
            judgment = final_choices(
                actor,
                reencode(values),
                q["menu"],
                q["default"],
                cfg["next_masks"],
                banks["fresh"],
            )
            row = dict(
                arm=arm,
                id=q["id"],
                menu=q["menu"],
                pattern=q["pattern"],
                rotation=q["rotation"],
                default=q["default"],
                prompt_sha256=digest(q["prompt"]),
                gold=target,
                fields=values,
                four_rows=values[:4] == target[:4],
                role=values[4] == target[4],
                **generated,
                **judgment,
            )
            store.append("reports.jsonl", row)
            yield row


def writer_study(host, store):
    cfg, actor, names, train, test, _ = row_study.checked_inputs()
    cfg = dict(cfg, epochs=2)
    tied = paired.twin_indices(train)
    test = sorted(
        [q for q in test if q["menu"] in cfg["fresh"]],
        key=lambda q: digest(["gemma-scale", q["id"]]),
    )
    store.write("panel.json", dict(train=train, test=test, objective="mean", epochs=2))
    banks = paired.banks_from(row_study.ARCHIVE, cfg)
    # The reader remains the same for both writer sizes.
    for q in test:
        state = Midpoint(tuple(q["rows"]), q["bit"])
        parsed = reencode(
            read_fields(paired.report_text([names[x] for x in state.fields()]), names)
        )
        if (
            parsed != state
            or not final_choices(
                actor, state, q["menu"], q["default"], cfg["next_masks"], banks["fresh"]
            )["complete"]
        ):
            raise ValueError("Direct and exact-text anchors failed")
    samples = [
        training_record(
            host,
            q["prompt"],
            [names[i] for i in Midpoint(tuple(q["rows"]), q["bit"]).fields()],
            paired.options(q, names),
        )
        for q in train
    ]
    adapters = attach_writer(host, cfg)
    try:
        paired.fit(host, adapters, samples, tied, cfg, "individual", store)
        trained = store.path / "individual.npz"
        store.write(
            "fit_closed.json",
            dict(
                sha256=file_sha(trained),
                updates=len(tied) // 4 * 2,
                trainable=sum(p.numel() for p in paired.weights(adapters).values()),
            ),
        )
        records = list(
            evaluate_writer(host, actor, names, test, banks, cfg, "trained", store)
        )
    finally:
        detach_writer(host, adapters)
    records.extend(evaluate_writer(host, actor, names, test, banks, cfg, "base", store))
    result = report_summary(records)
    store.write("summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=REVISIONS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--resume-raw",
        type=Path,
        help="Reuse a completed raw reader from a stopped run",
    )
    args = parser.parse_args()
    if args.check:
        _, _, train, schedule, _, test = raw_panels()
        _, _, _, writer_train, writer_test, _ = row_study.checked_inputs()
        print(len(train), len(schedule), len(test), len(writer_train), len(writer_test))
        return
    if not all((args.size, args.checkpoint, args.out)):
        parser.error("A run requires --size, --checkpoint, and --out")
    seal = code_manifest(ROOT)
    if seal["git_status"]:
        raise ValueError("Run from a clean source commit")
    store = RunStore(args.out)
    store.write("source.json", seal)
    store.write(
        "plan.json",
        dict(sha256=file_sha(STUDY / "PLAN.md"), snapshot=REVISIONS[args.size]),
    )
    host, identity = host_for(args.size, args.checkpoint)
    store.write("host.json", identity)
    before = paired.parameter_sha(host.model)
    if args.resume_raw is None:
        raw_result = raw_study(host, RunStore(args.out / "raw"), seal)
    else:
        prior = args.resume_raw
        if paired.read(prior / "host.json") != identity:
            raise ValueError("Archived raw phase belongs to a different host")
        if paired.read(prior / "plan.json") != paired.read(args.out / "plan.json"):
            raise ValueError("Archived raw phase has a different plan")
        raw_dir = prior / "raw"
        raw_result = paired.read(raw_dir / "summary.json")
        raw_rows = paired.read_lines(raw_dir / "decisions.jsonl")
        trace = paired.read_lines(raw_dir / "training.jsonl")
        endpoint = paired.read(raw_dir / "fit_closed.json")
        if (
            len(raw_rows) != 10240
            or raw.summarize(raw_rows) != raw_result
            or [step["step"] for step in trace] != list(range(1, 193))
            or file_sha(raw_dir / "reader.npz") != endpoint["sha256"]
        ):
            raise ValueError("Archived raw run is incomplete")
        copytree(raw_dir, args.out / "raw")
        store.write(
            "reused_raw.json",
            dict(
                source=paired.read(prior / "source.json"),
                files={p.name: file_sha(p) for p in sorted(raw_dir.iterdir())},
            ),
        )
    torch.cuda.empty_cache()
    # Both native chat templates use this registered special token at turn end.
    # The 9B generation config lists only the generic EOS.
    turn = host.tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if turn not in host.tokenizer.all_special_ids:
        raise ValueError("Chat turn terminator is not a special token")
    store.write(
        "writer_stops.json", dict(end_ids=sorted(host.eos_ids | {turn}), cap=160)
    )
    host.eos_ids.add(turn)
    writer_result = writer_study(host, RunStore(args.out / "writer"))
    if before != paired.parameter_sha(host.model):
        raise ValueError("Frozen backbone changed")
    store.write(
        "summary.json",
        dict(
            size=args.size,
            raw=raw_result,
            writer=writer_result,
            fitting=paired.read(args.out / "raw/fitting_summary.json"),
            base_sha256=before,
            qualification_opened=False,
        ),
    )
    store.write(
        "closed.json",
        {
            str(p.relative_to(args.out)): file_sha(p)
            for p in sorted(args.out.rglob("*"))
            if p.is_file()
        },
    )


if __name__ == "__main__":
    main()
