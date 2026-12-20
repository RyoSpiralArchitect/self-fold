"""Fit the same eight shared offsets under matched single-donor and opposed-pair losses."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from experiments.relay_distillation.expanded_inference import (
    OFFSET_SHA,
    open_cuda_host,
    tensor_sha,
    utc_now,
)
from experiments.relay_distillation.fit_evaluate import locked, name_of, verified_rows
from experiments.relay_distillation.pilot_panel import (
    OPERATIONS,
    questions,
    render,
    tables,
)
from experiments.relay_distillation.train import (
    ROOT,
    SEED,
    UPDATES,
    atomic_checkpoint,
    freeze_inputs,
    groups,
    identity,
    old,
    schedule,
)
from experiments.relay_distillation.train_host import binary_kl
from selffold.records import file_sha

LEARNING_RATE = 0.01
SUPPORTED_TARGETS = 136
TARGET_SCALE = 4.0
TEACHER_MARGIN_CAP = 8.0
ARMS = ("independent", "paired")
OPS = ("pre", *OPERATIONS)
REFERENCE_CLOSURE = "bcb9f8b03c4ab287206799bec613debeee25554f29f3e829053feff24611a1c5"


def read(path):
    return json.loads(path.read_bytes())


def read_teacher(directory, entries, bank):
    closure = read(directory / "closed.json")
    if file_sha(directory / "closed.json") != REFERENCE_CLOSURE:
        raise ValueError("Archived expansion changed")
    path = directory / "teacher"
    if file_sha(path / "closed.json") != closure["routes"]["teacher"]:
        raise ValueError("Teacher route differs from closed inference run")
    manifest = read(path / "closed.json")["files"]
    by_step = []
    for entry in entries:
        table = bank[entry["table"]]
        donors = []
        for donor in (0, 1):
            relative = "fitted/" + name_of(
                table, entry["family"], donor, entry["clause"]
            )
            if file_sha(path / relative) != manifest[relative]:
                raise ValueError(f"Fitting teacher observations changed: {relative}")
            rows = verified_rows(
                path / relative,
                "teacher",
                table,
                entry["family"],
                donor,
                entry["clause"],
            )
            by_key = {(r["op"], r["row"], r["order"]): r for r in rows}
            donors.append([[by_key[op, q // 2, q % 2] for q in range(8)] for op in OPS])
        by_step.append(donors)
    return by_step


def trace_states(host, source):
    initial = host.capture(source)
    for op in OPS:
        state = initial if op == "pre" else host.update(initial, OPERATIONS[op])
        if any(k.shape[-2] != 8 or v.shape[-2] != 8 for k, v in state.layers):
            raise ValueError("A relay cut retained the wrong number of positions")
        yield op, state
        del state


def prompts_and_sources(table, entry):
    return (
        [q["text"] for q in questions(table)],
        [render(table, entry["family"], d, entry["clause"]) for d in (0, 1)],
    )


@torch.no_grad()
def detached_scores(host, qs, sources):
    # Preserve the archived eight-question, equal-length grouping on every read.
    donors = []
    for source in sources:
        donors.append(
            torch.stack(
                [host.read(state, qs)[0] for _, state in trace_states(host, source)]
            )
        )
    return torch.stack(donors)


def propagate(host, qs, sources, expected, upstream):
    """Apply the vector-Jacobian product while keeping only one donor/branch graph."""
    for d, source in enumerate(sources):
        for k, (_op, state) in enumerate(trace_states(host, source)):
            ab, _ = host.read(state, qs)
            if not torch.equal(ab.detach(), expected[d, k]):
                raise ValueError("Gradient replay changed the native A/B logits")
            ab.backward(upstream[d, k], retain_graph=(k + 1 < len(OPS)))
            del ab, state


@torch.no_grad()
def teacher_parity(host, qs, sources, teacher):
    observations = 0
    for d, source in enumerate(sources):
        initial = host.full(source)
        for op_index, op in enumerate(OPS):
            state = initial if op == "pre" else host.update(initial, OPERATIONS[op])
            ab, greedy = host.read(state, qs)
            archive = teacher[d][op_index]
            expected = ab.new_tensor([[r["a"], r["b"]] for r in archive])
            if (
                not torch.equal(ab, expected)
                or greedy.tolist() != [r["greedy"] for r in archive]
                or {state.sha256()} != {r["state_sha256"] for r in archive}
            ):
                raise ValueError(
                    f"Live full teacher differs from the pinned CUDA reference for {d}/{op}"
                )
            observations += len(qs)
    return observations


def teacher_arrays(record, device):
    ab = torch.tensor(
        [[[[r["a"], r["b"]] for r in op] for op in donor] for donor in record],
        device=device,
        dtype=torch.float32,
    )
    sign = torch.tensor(
        [
            [[1.0 if r["gold"] == "A" else -1.0 for r in op] for op in donor]
            for donor in record
        ],
        device=device,
    )
    return ab, sign


def teacher_supported(teacher, sign):
    support = []
    for address in range(4):
        choice = teacher[:, address + 2, 2 * address : 2 * address + 2]
        correct_margin = (choice[..., 0] - choice[..., 1]) * sign[
            :, address + 2, 2 * address : 2 * address + 2
        ]
        support.append(bool((correct_margin > 0).all()))
    return support


def objective(ab, teacher, sign, entry, arm):
    """Registered common preservation and paired or individual target losses."""
    if arm not in ARMS or ab.shape != (2, 6, 8, 2) or teacher.shape != ab.shape:
        raise ValueError("Expected donor/operation/question/native-choice logits")
    pre_row, noop_row = entry["pre"], entry["noop"]

    def distillation(op_index, row):
        selected = slice(2 * row, 2 * row + 2)
        return binary_kl(
            ab[:, op_index, selected].reshape(-1, 2),
            teacher[:, op_index, selected].reshape(-1, 2),
        )

    initial = distillation(0, pre_row)
    noop = distillation(1, noop_row)
    preserved = torch.stack(
        [distillation(i + 2, (i + entry["keep_shift"]) % 4) for i in range(4)]
    ).mean()
    conservation = (initial + noop + preserved) / 6.0
    support = teacher_supported(teacher, sign)
    target = ab.new_zeros(())
    contrasts = []
    for i, eligible in enumerate(support):
        if not eligible:
            continue
        choice = ab[:, i + 2, 2 * i : 2 * i + 2]
        native = choice[..., 0] - choice[..., 1]
        direction = native.new_tensor([1.0, -1.0])
        a, b = native[0] * direction, -native[1] * direction
        anchor = (F.softplus(1.0 - a) + F.softplus(1.0 - b)) / 2.0
        labels = teacher[:, i + 2, 2 * i : 2 * i + 2]
        absolute = labels[..., 0] - labels[..., 1]
        u = (absolute[0] * direction).clamp(max=TEACHER_MARGIN_CAP)
        v = (-absolute[1] * direction).clamp(max=TEACHER_MARGIN_CAP)
        if arm == "independent":
            imitation = ((a - u).square() + (b - v).square()) / (4 * TARGET_SCALE)
        else:
            gap_error = (a + b - u - v) / 2.0
            imitation = gap_error.square() / (2 * TARGET_SCALE)
        selected = (anchor + imitation) / 2.0
        target = target + selected.mean()
        contrasts.append(
            dict(
                address=i,
                teacher0_correct_margins=small_numbers(u),
                teacher1_correct_margins=small_numbers(v),
                donor0_correct_margins=small_numbers(a),
                donor1_correct_margins=small_numbers(b),
            )
        )
    target = target * (0.5 * UPDATES / SUPPORTED_TARGETS)
    return conservation + target, dict(
        eligible=support,
        preservation_loss=float(conservation.detach()),
        target_loss=float(target.detach()),
        target_margins=contrasts,
    )


def small_numbers(tensor):
    return tensor.detach().cpu().tolist()


def sample_trace(scores, entry):
    return {
        op: small_numbers(scores[:, i, [2 * r + o for r in rows for o in (0, 1)], :])
        for i, (op, rows, _) in enumerate(groups(entry))
    }


def train_arm(host, arm, directory, bank, entries, teachers, lock_hash, start_offsets):
    directory.mkdir(exist_ok=True)
    with torch.no_grad():
        host.offsets.copy_(start_offsets)
    optimizer = torch.optim.Adam([host.offsets], lr=LEARNING_RATE)
    history = []
    progress = directory / "progress.pt"
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["lock_sha256"] != lock_hash or saved["arm"] != arm:
            raise ValueError("Checkpoint is from another arm or protocol")
        with torch.no_grad():
            host.offsets.copy_(saved["offsets"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for index in range(len(history), UPDATES):
        entry = entries[index]
        qs, sources = prompts_and_sources(bank[entry["table"]], entry)
        optimizer.zero_grad(set_to_none=True)
        ab = detached_scores(host, qs, sources).requires_grad_(True)
        teacher, sign = teacher_arrays(teachers[index], ab.device)
        loss, parts = objective(ab, teacher, sign, entry, arm)
        (derivative,) = torch.autograd.grad(loss, ab)
        if not torch.isfinite(loss) or not torch.isfinite(derivative).all():
            raise FloatingPointError("Nonfinite detached objective")
        propagate(host, qs, sources, ab.detach(), derivative.detach())
        norm = torch.nn.utils.clip_grad_norm_(
            [host.offsets], 1.0, error_if_nonfinite=True
        )
        if index == 0 and norm.item() == 0:
            raise ValueError("Initial paired readout gradient vanished")
        optimizer.step()
        if not torch.isfinite(host.offsets).all() or any(
            p.requires_grad or p.grad is not None
            for p in host.reference.model.parameters()
        ):
            raise ValueError(
                "Nonfinite endpoint or gradient on a frozen model parameter"
            )
        record = dict(
            step=index + 1,
            **entry,
            loss=float(loss.detach()),
            **parts,
            sampled_logits=sample_trace(ab, entry),
            gradient_norm=float(norm),
            offset_norm=float(host.offsets.detach().norm()),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        history.append(record)
        atomic_checkpoint(
            progress,
            dict(
                arm=arm,
                lock_sha256=lock_hash,
                offsets=host.offsets.detach().cpu(),
                optimizer=optimizer.state_dict(),
                history=history,
            ),
        )
        print(
            utc_now(),
            arm,
            index + 1,
            record["loss"],
            record["gradient_norm"],
            flush=True,
        )
    history_sha = identity(directory / "steps.json", history)
    endpoint = directory / "offsets.pt"
    saved_offsets = host.offsets.detach().cpu()
    if not endpoint.exists():
        atomic_checkpoint(endpoint, saved_offsets)
    if not torch.equal(
        torch.load(endpoint, map_location="cpu", weights_only=True), saved_offsets
    ):
        raise ValueError("Final tensor differs from endpoint file")
    identity(
        directory / "closed.json",
        dict(
            arm=arm,
            updates=len(history),
            offsets_sha256=file_sha(endpoint),
            offset_tensor_sha256=tensor_sha(saved_offsets),
            history_sha256=history_sha,
            lock_sha256=lock_hash,
            final_opened=False,
        ),
    )


def run(args):
    seal = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if seal != args.seal or subprocess.check_output(
        ["git", "status", "--porcelain", "-uno"], cwd=ROOT
    ):
        raise ValueError("Expected clean sealed checkout")
    if args.out.resolve().is_relative_to(ROOT) or file_sha(args.offsets) != OFFSET_SHA:
        raise ValueError("Invalid output or starting tensor file")
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "experiment"):
        start_path = args.out / "start.json"
        if not start_path.exists():
            identity(start_path, dict(utc=utc_now(), seal=seal))
        host, identity_info = open_cuda_host(args.checkpoint)
        host.offsets.requires_grad_(True)
        start_offsets = torch.load(args.offsets, map_location="cpu", weights_only=True)
        if start_offsets.shape != (8, 3584) or start_offsets.dtype != torch.float32:
            raise ValueError("Unexpected starting tensor type/shape")
        entries = schedule()
        bank = {t["id"]: t for t in tables("train")}
        teachers = read_teacher(args.reference, entries, bank)
        supported = [teacher_supported(*teacher_arrays(x, "cpu")) for x in teachers]
        if (
            sum(map(sum, supported)) != SUPPORTED_TARGETS
            or sum(not any(x) for x in supported) != 12
        ):
            raise ValueError("Teacher target-support set differs from historical audit")
        reference_meta = read(args.reference / "protocol.json")
        if (
            json.loads(json.dumps(identity_info)) != reference_meta["archived_base"]
            or old.ENDPOINT_SHA != reference_meta["paired_writer_sha256"]
        ):
            raise ValueError("Frozen native weights differ from reference")
        device = host.reference.device
        identity(
            args.out / "identity.json",
            dict(
                checkpoint=identity_info,
                writer=old.ENDPOINT_SHA,
                labels=host.reference.label_ids,
                gpu=torch.cuda.get_device_name(device),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                device=str(device),
                offset_start_file_sha256=OFFSET_SHA,
                offset_start_tensor_sha256=tensor_sha(start_offsets),
            ),
        )
        inputs_sha = identity(
            args.out / "inputs.json", freeze_inputs(host.reference, bank, entries)
        )
        if (
            inputs_sha
            != "6998e0ea54e6aed8591b68e345632cbb8e76283180363c890f7aee73bd613cdd"
        ):
            raise ValueError(
                "Tokenized fitting schedule differs from original 64 updates"
            )
        eligible_sha = identity(args.out / "support.json", supported)
        lock = identity(
            args.out / "lock.json",
            dict(
                seal=seal,
                protocol_sha256=file_sha(
                    ROOT / "provenance/paired_relay_20261204/PROTOCOL.md"
                ),
                inputs_sha256=inputs_sha,
                support_sha256=eligible_sha,
                reference_sha256=REFERENCE_CLOSURE,
                identity_sha256=file_sha(args.out / "identity.json"),
                arms=ARMS,
                seed=SEED,
                parameter_count=host.offsets.numel(),
                lr=LEARNING_RATE,
                optimizer="Adam",
                target_scale=TARGET_SCALE,
                teacher_margin_cap=TEACHER_MARGIN_CAP,
                objective="anchored_individual_margins_vs_opposed_teacher_gap",
                clip=1.0,
                updates_per_arm=UPDATES,
                supported_targets=SUPPORTED_TARGETS,
                empty_target_updates=12,
                active_cells_per_arm=2080,
                scheduled_cells_per_arm=2560,
                starting_tensor_sha256=tensor_sha(start_offsets),
                starting_file_sha256=OFFSET_SHA,
                final_opened=False,
            ),
        )
        entry = entries[0]
        table = bank[entry["table"]]
        qs, sources = prompts_and_sources(table, entry)
        # The historical replay implementation at zero offsets is separate from the
        # archived warm-start writer, so verify both independently before fitting.
        zero_byte = host.parity(sources[0], OPERATIONS["set0"], qs)
        if not zero_byte["exact"]:
            raise ValueError("Zero-offset native replay differs")
        with torch.no_grad():
            host.offsets.copy_(start_offsets)
        intact = teacher_parity(host, qs, sources, teachers[0])
        warm = warm_start_parity(host, qs, sources, table, entry, args.reference)
        identity(
            args.out / "parity.json",
            dict(
                zero_native=zero_byte,
                teacher_decisions=intact,
                starting_relay_decisions=warm,
                starting_tensor_sha256=tensor_sha(host.offsets),
            ),
        )
        for arm in ARMS:
            print(utc_now(), "starting", arm, flush=True)
            train_arm(
                host, arm, args.out / arm, bank, entries, teachers, lock, start_offsets
            )
        identity(
            args.out / "closed.json",
            dict(
                seal=seal,
                lock_sha256=lock,
                parity_sha256=file_sha(args.out / "parity.json"),
                arms={arm: file_sha(args.out / arm / "closed.json") for arm in ARMS},
                updates_per_arm=UPDATES,
                final_opened=False,
            ),
        )
        print(utc_now(), "closed both training arms", flush=True)


@torch.no_grad()
def warm_start_parity(host, qs, sources, table, entry, reference):
    path = reference / "trained"
    closure = read(reference / "closed.json")
    if file_sha(path / "closed.json") != closure["routes"]["trained"]:
        raise ValueError("Warm-start inference run changed")
    manifest = read(path / "closed.json")["files"]
    count = 0
    for donor, source in enumerate(sources):
        name = "fitted/" + name_of(table, entry["family"], donor, entry["clause"])
        if file_sha(path / name) != manifest[name]:
            raise ValueError("Warm-start observation changed")
        records = verified_rows(
            path / name, "trained", table, entry["family"], donor, entry["clause"]
        )
        rows = {(r["op"], r["row"], r["order"]): r for r in records}
        for op, state in trace_states(host, source):
            ab, greedy = host.read(state, qs)
            expected = [rows[op, j // 2, j % 2] for j in range(8)]
            if (
                not torch.equal(ab, ab.new_tensor([[r["a"], r["b"]] for r in expected]))
                or greedy.tolist() != [r["greedy"] for r in expected]
                or {state.sha256()} != {r["state_sha256"] for r in expected}
            ):
                raise ValueError(
                    f"Starting relay differs from archived native output at {donor}/{op}"
                )
            count += 8
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "reference", "offsets", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    run(parser.parse_args())
