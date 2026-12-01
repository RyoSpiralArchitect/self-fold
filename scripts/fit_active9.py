"""Matched active and random acquisition with the frozen-base, paired 9B writer."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

import active9_retention
import active9_tables
import fit_paired_role_writer as prior
from fit_input_order_only import PARAMETERS
from run_gemma_scale import host_for
from selffold.paired_row_objectives import batch_objective
from selffold.records import RunStore, digest, file_sha
from selffold.structured_report import read_fields
from selffold.structured_report_writer import (
    attach_writer,
    detach_writer,
    free_reports,
    pad_batch,
    training_record,
)

PARENT = prior.ROOT / "provenance/paired_default_9b_20261202/run.tgz"
PARENT_SHA = "10acf54e0ec769251396097247e4595c274a656474c44db170aec83673881a7a"
ENDPOINT_SHA = "e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534"
ARMS = ("active", "random")
STEPS = (1, 4, 16)
SEED = 1202257


def manifest(folder):
    return {
        str(p.relative_to(folder)): file_sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "closed.json"
    }


def generate(host, queries, split, arm, step, store):
    ids = [q["id"] for q in queries]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated query ID")
    ordered = sorted(queries, key=lambda q: digest([SEED, "generate", q["id"]]))
    filename = "pool.jsonl" if split == "pool" else "reports.jsonl"
    reports = {}
    for i in range(0, len(ordered), 8):
        batch = ordered[i : i + 8]
        outputs = free_reports(host, [q["prompt"] for q in batch], 160)
        for q, output in zip(batch, outputs, strict=True):
            row = dict(
                arm=arm,
                step=step,
                split=split,
                id=q["id"],
                panel=q["panel"],
                prompt_sha256=digest(q["prompt"]),
                **output,
            )
            store.append(filename, row)
            reports[q["id"]] = row["text"]
    print(split, arm, step, len(ordered), flush=True)
    return reports


def acquisition(pool, reports):
    tables = defaultdict(dict)
    menus = defaultdict(set)
    for q in pool:
        tid = q["table_id"]
        fields = read_fields(reports[q["id"]], q["options"])
        presentation = q["rotation"], q["default"]
        if presentation in tables[tid]:
            raise ValueError("Repeated pool presentation")
        tables[tid][presentation] = fields[:4]
        menus[q["menu"]].add(tid)
    if (
        len(menus) != 8
        or any(len(ids) != 6 for ids in menus.values())
        or len(tables) != 48
    ):
        raise ValueError("Unexpected acquisition set")

    # Count changed coordinate predictions between the two views of the same donor.
    # A persistently blank coordinate contributes zero to the instability score.
    scores = {
        t: sum(
            x != y
            for donor in (0, 1)
            for x, y in zip(v[0, donor], v[1, donor], strict=True)
        )
        for t, v in tables.items()
    }
    selected = {arm: {} for arm in ARMS}
    exploration = set(sorted(menus, key=lambda m: digest([SEED, "explore", m]))[:4])
    for menu, tids in sorted(menus.items()):
        lottery = sorted(tids, key=lambda t: digest([SEED, "draw", t]))
        explore = lottery[:1] if menu in exploration else []
        ranked = sorted(
            (t for t in lottery if t not in explore), key=lambda t: -scores[t]
        )
        active = explore + ranked[: 2 - len(explore)]
        # Training slot assignment is independent of acquisition rank.
        for arm, ids in (("active", active), ("random", lottery[:2])):
            selected[arm][menu] = sorted(ids, key=lambda t: digest([SEED, "slot", t]))
    return selected, dict(
        scores=scores, exploration_menus=sorted(exploration), selected=selected
    )


def training_batches(host, pool, chosen):
    lookup = {(q["table_id"], q["rotation"], q["default"]): q for q in pool}
    logical = [
        (m, slot, view) for m in sorted(chosen) for slot in (0, 1) for view in (0, 1)
    ]
    batches = []
    for epoch in range(2):
        ordered = sorted(logical, key=lambda item: digest([SEED, "batch", epoch, item]))
        for i in range(0, len(ordered), 4):
            ids, samples = [], []
            for menu, slot, view in ordered[i : i + 4]:
                table = chosen[menu][slot]
                for donor in (0, 1):
                    q = lookup[table, view, donor]
                    ids.append(q["id"])
                    samples.append(
                        training_record(host, q["prompt"], q["values"], q["options"])
                    )
            lengths = [len(s[0]) for s in samples]
            budget = dict(
                examples=len(samples),
                nonpad=sum(lengths),
                supervised=sum(len(s[0]) - s[1] for s in samples),
                padded=len(samples) * max(lengths),
            )
            batches.append((ids, samples, budget))
    if len(batches) != 16:
        raise ValueError("Unexpected schedule")
    return batches


def eval_endpoint(host, queries, arm, step, split, store):
    generate(host, queries, split, arm, step, store)
    for record in active9_retention.evaluate(host, split):
        store.append("retention.jsonl", dict(record, split=split, arm=arm, step=step))


def train(host, adapters, parent, cfg, schedule, arm, store):
    prior.restore(adapters, parent)
    params = list(prior.weights(adapters).values())
    if sum(p.numel() for p in params) != PARAMETERS or set(map(id, params)) != {
        id(p) for p in host.model.parameters() if p.requires_grad
    }:
        raise ValueError("Unexpected trainable writer parameters")
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
    snapshots = {}
    for n, (query_ids, samples, budget) in enumerate(schedule, start=1):
        tokens, mask = pad_batch(
            [s[0] for s in samples],
            host.tokenizer.pad_token_id,
            host.device,
            left=False,
        )
        logits = host.model(
            input_ids=tokens, attention_mask=mask, use_cache=False
        ).logits
        loss, parts = batch_objective(
            logits, tokens, samples, "combined", cfg["margin"]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        store.append(
            "training.jsonl",
            dict(
                step=n,
                arm=arm,
                ids=query_ids,
                budget=budget,
                loss=loss.item(),
                **{k: v.item() for k, v in parts.items()},
            ),
        )
        del logits, loss, parts
        if n in STEPS:
            path = store.path / f"{arm}_{n}.npz"
            np.savez_compressed(
                path,
                **{
                    key: p.detach().cpu().numpy()
                    for key, p in prior.weights(adapters).items()
                },
            )
            snapshots[str(n)] = file_sha(path)
    return snapshots


def develop(host, adapters, parent, cfg, data, store):
    report = generate(host, data["pool"], "pool", "baseline", 0, store)
    selected, audit = acquisition(data["pool"], report)
    store.write("acquisition.json", audit)
    schedules = {
        arm: training_batches(host, data["pool"], selected[arm]) for arm in ARMS
    }
    budgets = {arm: [b for _, _, b in batches] for arm, batches in schedules.items()}
    store.write("budget.json", budgets)
    if budgets["active"] != budgets["random"]:
        raise ValueError("Per-update token or example budgets differ")
    snapshots = {
        arm: train(host, adapters, parent, cfg, schedules[arm], arm, store)
        for arm in ARMS
    }
    fit = dict(parent=file_sha(parent), endpoints=snapshots)
    store.write("fit.json", fit)
    prior.restore(adapters, parent)
    eval_endpoint(host, data["validation"], "baseline", 0, "validation", store)
    for arm in ARMS:
        for n in STEPS:
            path = store.path / f"{arm}_{n}.npz"
            if file_sha(path) != snapshots[arm][str(n)]:
                raise ValueError("Validation checkpoint differs")
            prior.restore(adapters, path)
            eval_endpoint(host, data["validation"], arm, n, "validation", store)


def final(host, adapters, data, store, dev, selection):
    decision = prior.read(selection)
    if manifest(dev) != prior.read(dev / "closed.json") or (
        decision["development_sha256"] != file_sha(dev / "closed.json")
    ):
        raise ValueError("Final selection not bound to closed development run")
    steps = decision.get("steps")
    if steps is None:
        steps = [decision["step"]]
    if (
        not steps
        or any(type(n) is not int or n not in STEPS for n in steps)
        or steps != sorted(set(steps))
    ):
        raise ValueError("Invalid locked final checkpoints")
    store.write("selection.json", decision)
    eval_endpoint(host, data["final"], "baseline", 0, "final", store)
    for arm in ARMS:
        for n in steps:
            path = dev / f"{arm}_{n}.npz"
            if file_sha(path) != prior.read(dev / "fit.json")["endpoints"][arm][str(n)]:
                raise ValueError("Selected endpoint differs")
            prior.restore(adapters, path)
            eval_endpoint(host, data["final"], arm, n, "final", store)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("develop", "final"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.phase == "final" and not (args.development and args.selection):
        parser.error("final requires --development and --selection")
    git = ["git", "-C", str(prior.ROOT)]
    if (
        subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        != args.seal
        or (subprocess.check_output([*git, "status", "--porcelain"]))
        or args.out.resolve().is_relative_to(prior.ROOT)
    ):
        raise ValueError("Use sealed clean code and a new external run folder")
    if file_sha(PARENT) != PARENT_SHA:
        raise ValueError("Wrong historical archive")
    store = RunStore(args.out)
    data = active9_tables.dataset()
    store.write(
        "binding.json",
        dict(
            source=args.seal,
            parent=PARENT_SHA,
            seed=SEED,
            data={k: digest(v) for k, v in data.items()},
            phase=args.phase,
        ),
    )
    if args.phase == "final":
        bound = prior.read(args.development / "binding.json")
        if {k: v for k, v in bound.items() if k != "phase"} != {
            k: v
            for k, v in prior.read(store.path / "binding.json").items()
            if k != "phase"
        } or bound["phase"] != "develop":
            raise ValueError("Data or code changed since development")
    with TemporaryDirectory(prefix="acquire-writer-") as tmp:
        with tarfile.open(PARENT) as archive:
            archive.extractall(tmp, filter="data")
        raw = Path(tmp) / "run"
        parent = raw / "paired_rows" / "combined.npz"
        if file_sha(parent) != ENDPOINT_SHA:
            raise ValueError("Wrong historical writer endpoint")
        cfg = prior.read(prior.CFG)
        host, identity = host_for("9b", args.checkpoint)
        turn = host.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if turn not in host.tokenizer.all_special_ids:
            raise ValueError("Expected the native special turn terminator")
        host.eos_ids.add(turn)
        backbone = prior.parameter_sha(host.model)
        host_receipt = dict(
            identity=identity, base=backbone, stop_ids=sorted(host.eos_ids)
        )
        if digest(host_receipt) != digest(prior.read(raw / "host.json")):
            raise ValueError("Host differs from the parent run")
        store.write("host.json", host_receipt)
        adapters = attach_writer(host, cfg)
        try:
            prior.restore(adapters, parent)
            if args.phase == "develop":
                develop(host, adapters, parent, cfg, data, store)
            else:
                final(host, adapters, data, store, args.development, args.selection)
        finally:
            detach_writer(host, adapters)
        after = prior.parameter_sha(host.model)
        if after != backbone:
            raise ValueError("Frozen backbone changed")
        store.write("backbone.json", dict(before=backbone, after=after))
        store.write("closed.json", manifest(store.path))


if __name__ == "__main__":
    main()
