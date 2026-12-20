"""Check both closed training traces against the separately archived native teacher."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch


def require(ok, details):
    if not ok:
        raise ValueError(details)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def softplus(x):
    return max(x, 0) + math.log1p(math.exp(-abs(x)))


def kl(student, teacher):
    # KL between the binary distributions from their native, unrounded logits.
    s = student[0] - student[1]
    t = teacher["a"] - teacher["b"]
    p = math.exp(-softplus(-t))
    q = math.exp(-softplus(t))
    return p * (softplus(-s) - softplus(-t)) + q * (softplus(s) - softplus(t))


def observations(root, manifest, entry, donor):
    name = (
        f"fitted/{entry['table']}-{entry['family']}-d{donor}-c{entry['clause']}.jsonl"
    )
    require(digest(root / name) == manifest[name], name)
    rows = [json.loads(line) for line in (root / name).read_bytes().splitlines()]
    indexed = {(r["op"], r["row"], r["order"]): r for r in rows}
    require(len(indexed) == 48 and len(rows) == 48, name)
    return indexed


def rebuild(arm, entry, step, sources):
    preservation = []
    targets = []
    eligible = []
    cells = 0
    for group in entry["reads"]:
        op = group["operation"]
        batch = step["sampled_logits"][op]
        rows = group["rows"]
        require(len(batch) == 2 and all(len(b) == 2 * len(rows) for b in batch), op)
        for index, row in enumerate(rows):
            cells += 4
            sampled = [b[2 * index : 2 * index + 2] for b in batch]
            teachers = [[r[op, row, order] for order in (0, 1)] for r in sources]
            if op != f"set{row}":
                term = mean(
                    kl(s, t)
                    for donor in (0, 1)
                    for s, t in zip(sampled[donor], teachers[donor], strict=True)
                )
                preservation.append(term if op in ("pre", "noop") else term / 4)
                continue
            margins = []
            for order in (0, 1):
                desired = []
                observed = []
                for donor in (0, 1):
                    sign = 1 if donor == order else -1
                    teacher = teachers[donor][order]
                    require(teacher["gold"] == ("A" if sign > 0 else "B"), teacher)
                    desired.append(min(8, sign * (teacher["a"] - teacher["b"])))
                    pair = sampled[donor][order]
                    observed.append(sign * (pair[0] - pair[1]))
                margins.append((observed, desired))
            supported = all(v > 0 for _, values in margins for v in values)
            eligible.append(supported)
            if supported:
                losses = []
                for (a, b), (u, v) in margins:
                    anchor = (softplus(1 - a) + softplus(1 - b)) / 2
                    if arm == "independent":
                        imitation = ((a - u) ** 2 + (b - v) ** 2) / 16
                    else:
                        imitation = ((a + b - u - v) / 2) ** 2 / 8
                    losses.append((anchor + imitation) / 2)
                targets.append(mean(losses))
    require(len(preservation) == 6 and len(eligible) == 4, step["step"])
    require(eligible == step["eligible"], step["step"])
    return sum(preservation) / 6, sum(targets) * 32 / 136, eligible, cells


def verify(directory, reference):
    package = read(directory / "package/manifest.json")
    observed = {
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    }
    require(observed == set(package) | {"package/manifest.json"}, "package inventory")
    for name, expected in package.items():
        require(digest(directory / name) == expected, name)
    lock = read(directory / "lock.json")
    closed = read(directory / "closed.json")
    require(
        closed["seal"] == lock["seal"] == "c929927447708eb1b94c9e5aa962ca9e819a706c",
        "seal",
    )
    require(closed["lock_sha256"] == digest(directory / "lock.json"), "lock")
    for name in ("identity", "inputs", "support"):
        require(digest(directory / f"{name}.json") == lock[name + "_sha256"], name)
    require(digest(directory / "parity.json") == closed["parity_sha256"], "parity")
    parity = read(directory / "parity.json")
    require(
        all(parity["zero_native"].values())
        and parity["teacher_decisions"] == 96
        and parity["starting_relay_decisions"] == 96,
        "native parity",
    )
    teacher = reference / "teacher"
    require(digest(reference / "closed.json") == lock["reference_sha256"], "reference")
    require(
        digest(teacher / "closed.json")
        == read(reference / "closed.json")["routes"]["teacher"],
        "teacher",
    )
    manifest = read(teacher / "closed.json")["files"]
    entries = read(directory / "inputs.json")
    support = read(directory / "support.json")
    require(
        len(entries) == len(support) == 64 and not closed["final_opened"], "schedule"
    )
    summary = {}
    starting = None
    for arm in ("independent", "paired"):
        path = directory / arm
        require(digest(path / "closed.json") == closed["arms"][arm], arm)
        seal = read(path / "closed.json")
        require(
            seal["arm"] == arm and seal["lock_sha256"] == closed["lock_sha256"], arm
        )
        require(digest(path / "offsets.pt") == seal["offsets_sha256"], arm)
        require(digest(path / "steps.json") == seal["history_sha256"], arm)
        steps = read(path / "steps.json")
        snapshot = torch.load(
            path / "progress.pt", map_location="cpu", weights_only=True
        )
        tensor = torch.load(path / "offsets.pt", map_location="cpu", weights_only=True)
        tensor_digest = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        require(
            snapshot["history"] == steps
            and snapshot["arm"] == arm
            and snapshot["lock_sha256"] == closed["lock_sha256"],
            arm,
        )
        require(
            tensor.shape == (8, 3584)
            and tensor.dtype == torch.float32
            and torch.equal(tensor, snapshot["offsets"])
            and tensor_digest == seal["offset_tensor_sha256"],
            arm,
        )
        opt = snapshot["optimizer"]
        require(len(opt["state"]) == len(opt["param_groups"]) == 1, "optimizer")
        state = next(iter(opt["state"].values()))
        require(
            state["step"].item() == 64
            and opt["param_groups"][0]["lr"] == 0.01
            and all(
                state[k].shape == tensor.shape and torch.isfinite(state[k]).all()
                for k in ("exp_avg", "exp_avg_sq")
            ),
            "Adam endpoint",
        )
        require(len(steps) == seal["updates"] == 64 and not seal["final_opened"], arm)
        if starting is None:
            starting = steps[0]["sampled_logits"]
        else:
            require(starting == steps[0]["sampled_logits"], "unequal start")
        total = active = supported = empty = 0
        for i, (step, entry) in enumerate(zip(steps, entries, strict=True)):
            require(
                step["step"] == i + 1
                and all(
                    step[k] == entry[k]
                    for k in ("table", "family", "clause", "noop", "pre", "keep_shift")
                ),
                (arm, i),
            )
            teachers = [observations(teacher, manifest, entry, d) for d in (0, 1)]
            preserve, target, elig, cells = rebuild(arm, entry, step, teachers)
            require(support[i] == elig and cells == 40, (arm, i, "mask"))
            total += cells
            active += cells - 4 * (4 - sum(elig))
            supported += sum(elig)
            empty += not any(elig)
            for key, value in (
                ("preservation_loss", preserve),
                ("target_loss", target),
                ("loss", preserve + target),
            ):
                require(
                    math.isclose(step[key], value, rel_tol=1e-5, abs_tol=2e-6),
                    (arm, i, key, step[key], value),
                )
            require(
                math.isfinite(step["gradient_norm"])
                and step["gradient_norm"] > 0
                and math.isfinite(step["offset_norm"]),
                (arm, i, "nonfinite"),
            )
        require((total, active, supported, empty) == (2560, 2080, 136, 12), arm)
        summary[arm] = dict(
            updates=64,
            scheduled_cells=total,
            positive_weight_cells=active,
            eligible_targets=supported,
            target_empty_updates=empty,
            endpoint_tensor_sha256=tensor_digest,
            endpoint_file_sha256=seal["offsets_sha256"],
            final_offset_norm=steps[-1]["offset_norm"],
            peak_bytes=max(x["peak_bytes"] for x in steps),
            peak_preclip_gradient_norm=max(x["gradient_norm"] for x in steps),
            mean_loss_by_16_updates=[
                mean(x["loss"] for x in steps[i : i + 16]) for i in range(0, 64, 16)
            ],
        )
    return dict(
        training_seal=closed["seal"],
        starting_tensor_sha256=lock["starting_tensor_sha256"],
        parameter_count=lock["parameter_count"],
        final_opened=False,
        arms=summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.training, args.reference)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
