"""Learn sparse cache transfer from a frozen 9B model's paired intact choices."""

import argparse
import gzip
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from experiments.kv_midpoint_20261202.kv_host import FullSnapshot
from experiments.relay_distillation.address_token_native import exchange, token_positions
from experiments.relay_distillation.edit_learning_panel import (
    ARMS, CHECKPOINTS, HERE, POSITIONS, ROOT, STEPS, file_hash, grouped, read, require, split,
)
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha, write_atomic
from experiments.relay_distillation.pilot_panel import questions
from experiments.relay_distillation.report_cut_timing import measure, physical
from experiments.relay_distillation.report_reentry_native import open_endpoint
from experiments.relay_distillation.word_transfer_native import (
    PRIOR_RUNTIME, PRIOR_RUNTIME_SHA, archive_control, capture_pair, intact_cell, intact_state,
)


def patch(recipient, selected, gain, indices):
    """Only selected K/V slices from the source are accessible to this operation."""
    weights = gain.expand(len(recipient.layers), 2, len(POSITIONS))
    layers = []
    for layer, (original, incoming) in enumerate(zip(recipient.layers, selected, strict=True)):
        pair = []
        for kind, (old, new) in enumerate(zip(original, incoming, strict=True)):
            scale = weights[layer, kind].view(1, 1, -1, 1)
            difference = new.float() - old.index_select(-2, indices).float()
            # Start exactly at a byte-for-byte splice even in reduced precision.
            moved = new.float() + (scale - 1) * difference
            pair.append(old.index_copy(-2, indices, moved.to(old.dtype)))
        layers.append(tuple(pair))
    return FullSnapshot(tuple(layers), recipient.next_pos)


def inputs(initial, target, device):
    width = physical(initial)
    require(width == physical(target) and initial.next_pos == target.next_pos == 414,
            "Incompatible edited states")
    positions = torch.tensor([width - 414 + p for p in POSITIONS], dtype=torch.long)
    state = FullSnapshot(tuple(tuple(t.to(device) for t in layer) for layer in initial.layers), 414)
    selected = tuple(tuple(t.index_select(-2, positions).to(device) for t in layer)
                     for layer in target.layers)
    return state, selected, positions.to(device)


def as_cpu(state):
    return FullSnapshot(tuple(tuple(t.detach().cpu().contiguous() for t in pair)
                              for pair in state.layers), state.next_pos)


@torch.no_grad()
def replay_pair(host, ids, cases, ref, group, directions, replay):
    donor_ids, cue = group
    pair = [cases[rid, cue] for rid in donor_ids]
    reports = capture_pair(host, pair)
    needed = sorted({op for direction in directions for op in direction})
    states = {}
    for donor, case in enumerate(pair):
        require(case["donor"] == donor, "Donor order differs")
        for op in needed:
            state = intact_state(host, reports[donor], reports[1 - donor], ids[op])
            cell = intact_cell(host, case, state, op)
            require(cell == ref[(case["id"], cue), op], "Intact replay or teacher target changed")
            replay.append(dict(id=case["id"], menu_order=cue, op=op, cell_sha256=sha(encoded(cell))))
            states[donor, op] = state
    return pair, states


def training_examples(host, ids, replay, bank=None):
    units, cases, ref = split("fit") if bank is None else bank
    examples = []
    device = host.reference.device
    for group, directions in grouped(units).items():
        pair, states = replay_pair(host, ids, cases, ref, group, directions, replay)
        for i, j in directions:
            for donor, case in enumerate(pair):
                target = ref[(case["id"], case["menu_order"]), j]["judgments"]
                prompts = questions(case)
                require([(q["row"], q["order"]) for q in target] ==
                        [(q["row"], q["order"]) for q in prompts], "Teacher and student order differ")
                signs = torch.tensor([1.0 if q["a"] > q["b"] else -1.0 for q in target], device=device)
                require(all(q["a"] != q["b"] for q in target), "Teacher tie")
                initial, selected, idx = inputs(states[donor, i], states[donor, j], device)
                control, _ = exchange(states[donor, i], states[donor, j], POSITIONS)
                copied = patch(initial, selected, torch.ones(1, device=device), idx)
                require(as_cpu(copied).sha256() == control.sha256(), "Initial state differs from direct copy")
                examples.append((initial, selected, idx, prompts, signs))
    require(len(examples) == 2 * len(units) and (bank is not None or len(units) == 12),
            "Expected both donors for every selected exchange")
    return examples


def answer_logits(host, state, prompts):
    """Match native readout batches while keeping the gradient to the selected K/Vs."""
    ref = host.reference
    groups = {}
    for index, q in enumerate(prompts):
        ids = ref._query(q["text"])
        groups.setdefault(len(ids), []).append((index, ids))
    logits = [None] * len(prompts)
    for subset in groups.values():
        scores, _ = host._forward(state, [ids for _, ids in subset], state.next_pos, False)
        for (index, _), row in zip(subset, scores[:, ref.label_ids].float(), strict=True):
            logits[index] = row
    return torch.stack(logits)


def train(host, examples, arm, updates=STEPS[-1]):
    size = (1,) if arm == "shared" else (host.reference.depth, 2, len(POSITIONS))
    gain = torch.nn.Parameter(torch.ones(size, dtype=torch.float32, device=host.reference.device))
    optimizer = torch.optim.Adam([gain], lr=0.1, foreach=False)
    history = []
    for step in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for initial, selected, idx, prompts, target in examples:
            state = patch(initial, selected, gain, idx)
            logits = answer_logits(host, state, prompts)
            if step == 1:
                with torch.no_grad():
                    ref, _ = host.read(as_cpu(state), [q["text"] for q in prompts])
                require(torch.equal(logits.detach(), ref), "Differentiable and native copy logits differ")
            signed = target * (logits[:, 0] - logits[:, 1])
            loss = F.softplus(1 - signed).mean() / len(examples)
            loss.backward()
            losses.append(loss.detach())
        require(gain.grad is not None and torch.isfinite(gain.grad).all().item(), "Invalid gain gradient")
        norm = gain.grad.norm().item()
        if step == 1:
            require(norm > 0, "Zero initial gradient")
        optimizer.step()
        with torch.no_grad():
            gain.clamp_(0, 3)
        history.append(dict(step=step, loss_before=torch.stack(losses).sum().item(),
                            grad_norm=norm, gain=gain.detach().cpu().tolist()))
        if step in STEPS:
            print(arm, "update", step, "loss before", history[-1]["loss_before"], flush=True)
    return history


def fit(host, ids, out):
    replay = []
    examples = training_examples(host, ids, replay)
    check_manifest(out / "replay.json", replay)
    traces = {arm: train(host, examples, arm) for arm in ARMS}
    check_manifest(out / "traces.json", traces)
    return dict(traces_sha256=file_hash(out / "traces.json"), training_choices_per_arm=16 * 16 * 12,
                updates_per_arm=16, replay_judgments=len(replay) * 8,
                copy_parity_choices_per_arm=16 * 12)


def checkpoints(fit_dir, device):
    receipt = read(fit_dir / "closed.json")
    require(receipt["stage"] == "fit" and receipt["traces_sha256"] == file_hash(fit_dir / "traces.json")
            and receipt["runtime_sha256"] == file_hash(fit_dir / "runtime.json")
            and read(fit_dir / "runtime.json")["protocol_sha256"] == file_hash(HERE / "PROTOCOL.md"),
            "Different teacher fit")
    traces = read(fit_dir / "traces.json")
    gains = {"copy": torch.ones(1, device=device)}
    for arm in ARMS:
        for step in STEPS[1:]:
            gains[f"{arm}_{step}"] = torch.tensor(traces[arm][step - 1]["gain"], device=device)
    require(tuple(gains) == CHECKPOINTS, "Checkpoint inventory differs")
    return gains


@torch.no_grad()
def measure_banks(host, ids, out, gains, banks, *, journal=False):
    """Replay intact endpoints before each bank of frozen, paired transfer measurements."""
    results, replays = [], {}
    for name, (units, cases, ref) in banks:
        replays[name] = []
        for group, directions in grouped(units).items():
            start = len(results)
            pair, states = replay_pair(host, ids, cases, ref, group, directions, replays[name])
            for i, j in directions:
                for donor, case in enumerate(pair):
                    initial, selected, idx = inputs(states[donor, i], states[donor, j], host.reference.device)
                    direct, positions = exchange(states[donor, i], states[donor, j], POSITIONS)
                    cells = {}
                    for label, gain in gains.items():
                        state = as_cpu(patch(initial, selected, gain, idx))
                        if label == "copy":
                            require(state.sha256() == direct.sha256(), "Copy parity failed")
                        cells[label] = dict(state_sha256=state.sha256(), physical=physical(state),
                                            next_position=state.next_pos,
                                            judgments=measure(host, state, case, i, questions(case)))
                    results.append(dict(bank=name, id=case["id"], menu_order=case["menu_order"],
                                        text_sha256=case["text_sha256"], recipient_op=i, source_op=j,
                                        positions=positions, cells=cells))
            if journal:
                # A long multi-arm run can fail before the aggregate file is published.
                # Preserve the measurements from each completed donor pair in scratch.
                check_manifest(out / f"pair-{start:06d}.json", results[start:])
            print(name, pair[0]["table"], len(results), "donor records", flush=True)
    check_manifest(out / "replay.json", replays)
    data = gzip.compress(b"".join(encoded(r) for r in results), mtime=0)
    path = out / "records.jsonl.gz"
    if path.exists():
        require(data == path.read_bytes(), "Refusing to change completed records")
    else:
        write_atomic(path, data)
    return dict(records_sha256=file_hash(path), replay_judgments=sum(map(len, replays.values())) * 8,
                donor_records=len(results), judgments=len(results) * 8 * len(gains))


def evaluate(host, ids, out, fit_dir):
    gains = checkpoints(fit_dir, host.reference.device)
    banks = ((name, split(name)) for name in ("fit", "dev", "fresh"))
    return dict(**measure_banks(host, ids, out, gains, banks),
                fit_closed_sha256=file_hash(fit_dir / "closed.json"),
                fresh_panel_sha256=file_hash(HERE / "qualified.json"))


def run(args):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(revision == args.seal and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "Use the sealed source tree")
    require(not args.out.resolve().is_relative_to(ROOT) and file_hash(PRIOR_RUNTIME) == PRIOR_RUNTIME_SHA,
            "External output and archived native host required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "run"):
        with torch.no_grad():
            host, native = open_endpoint(args)
            host.offsets.zero_()
            prior = read(PRIOR_RUNTIME)
            require(native == prior["native"], "Frozen host differs from archive")
            ids, _ = token_positions(host.reference, prior)
            calibration = archive_control(host, ids)
        check_manifest(args.out / "runtime.json", dict(
            model=native, stage=args.stage, seal=revision, positions=POSITIONS, relay_offsets="zero",
            protocol_sha256=file_hash(HERE / "PROTOCOL.md"), archive_control_sha256=sha(encoded(calibration)),
            initial_report_panel_sha256=file_hash(ROOT / "provenance/address_token_20261208/panel.json"),
        ))
        result = fit(host, ids, args.out) if args.stage == "fit" else evaluate(host, ids, args.out, args.fit_dir)
        require(not torch.count_nonzero(host.offsets) and all(
            not p.requires_grad and p.grad is None for p in host.reference.model.parameters()),
            "Unexpected backbone or offset update")
        check_manifest(args.out / "closed.json", dict(
            stage=args.stage, runtime_sha256=file_hash(args.out / "runtime.json"), model_updates=0,
            generations=0, calibration_judgments=8, final_opened=False,
            replay_sha256=file_hash(args.out / "replay.json"), **result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    for key in ("checkpoint", "training", "evaluation", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fit-dir", type=Path)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    if args.stage == "evaluate" and not args.fit_dir:
        parser.error("Evaluation requires --fit-dir")
    run(args)
