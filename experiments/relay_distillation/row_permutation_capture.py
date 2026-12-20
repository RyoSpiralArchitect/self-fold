"""Run the frozen paired relay on every ordering of each original four-row table."""

import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
import subprocess
from tempfile import mkdtemp

import numpy as np
import torch
import transformers

from experiments.relay_distillation import expanded_inference as expansion
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import OPS, TYPES, check_manifest, cut_length, encoded, load_offsets, locked, sha
from experiments.relay_distillation.pilot_panel import OPERATIONS, render, tables
from experiments.relay_distillation.role_stage_capture import LAYERS, REFERENCE_CLOSURE, TRAINING_CLOSURE, pooled_features
from experiments.relay_distillation.train import ROOT

OLD_CAPTURE = "b2dcb7e21fff4c7f2b9f5b0a033dc0f7adce67f3bff02f0041954ef6d5ba6b09"
MENU_STATES = 2304
MATRIX_SHAPE = (MENU_STATES, 2, 2, 8, 256)


def forks(bank):
    for table in bank:
        for kind in TYPES:
            form = f"{kind}_train{1 + table['menu'] % 2}"
            for donor in (0, 1):
                for clause in (0, 1):
                    original = render(table, form, donor, clause).splitlines()
                    lines = dict(zip(table["display"], original[1:5], strict=True))
                    for order in permutations(range(4)):
                        text = render(table, form, donor, clause, order)
                        require(text.splitlines() == [original[0], *(lines[i] for i in order), *original[5:]],
                                "Input changed outside the row permutation")
                        yield table, form, donor, clause, order, text


def old_states(directory):
    require(digest(directory / "closed.json") == OLD_CAPTURE, "Unexpected source capture")
    closed = read(directory / "closed.json")
    require(digest(directory / "states.json") == closed["states_sha256"], "Changed historical states")
    by_id = {t["id"]: t for t in tables("train")}
    lookup = {}
    for r in read(directory / "states.json"):
        display = by_id[r["table"]]["display"]
        if r["display"] == "reversed":
            display = display[::-1]
        key = (r["table"], r["form"], r["donor"], r["clause"], tuple(display), r["op"])
        require(key not in lookup, "Repeated old state")
        lookup[key] = r
    require(len(lookup) == 1536, "Incomplete historical anchor set")
    return lookup


def verify_shard(folder, menu, protocol_sha):
    closed = read(folder / "closed.json")
    require(closed["menu"] == menu and closed["protocol_sha256"] == protocol_sha
            and closed["states"] == MENU_STATES and closed["anchor_states"] == 192
            and closed["forks"] == 384 and not closed["final_opened"]
            and digest(folder / "states.json") == closed["states_sha256"],
            "Menu closure or index changed")
    require(set(closed["files"]) == {f"layer-{i}.npy" for i in LAYERS}, "Unexpected layers")
    for name, info in closed["files"].items():
        path = folder / name
        require(path.stat().st_size == info["bytes"] and digest(path) == info["sha256"],
                "Feature shard changed")
    return digest(folder / "closed.json")


def capture_shard(host, out, bank, menu, anchors, protocol_sha):
    target = out / f"menu-{menu}"
    if target.exists():
        return verify_shard(target, menu, protocol_sha)
    stage = Path(mkdtemp(prefix=f".menu-{menu}-", dir=out))
    arrays = {i: np.lib.format.open_memmap(stage / f"layer-{i}.npy", mode="w+", dtype=np.float32,
                                           shape=MATRIX_SHAPE) for i in LAYERS}
    states, matched = [], 0
    for idx, (table, form, donor, clause, order, text) in enumerate(forks(bank), 1):
        text_sha = sha(text.encode())
        initial = host.capture(text)
        initial_sha = initial.sha256()
        for op in OPS:
            state = initial if op == "pre" else host.update(initial, OPERATIONS[op])
            state_sha = initial_sha if op == "pre" else state.sha256()
            physical = cut_length(state, "paired")
            next_pos = state.next_pos
            anchor = anchors.get((table["id"], form, donor, clause, order, op))
            if anchor:
                require((state_sha, initial_sha, physical, next_pos, text_sha) ==
                        tuple(anchor[k] for k in ("state_sha256", "initial_sha256", "physical",
                                                 "next_position", "text_sha256")),
                        f"Historical state mismatch: {table['id']}/{order}/{form}/{donor}/{clause}/{op}")
                matched += 1
            index = len(states)
            for li, array in arrays.items():
                values = pooled_features(state.layers[li])
                require(np.isfinite(values).all(), "Nonfinite projected feature")
                array[index] = values
            states.append(dict(index=index, table=table["id"], menu=menu, form=form, donor=donor,
                               clause=clause, permutation=order, op=op, physical=physical,
                               next_position=next_pos, text_sha256=text_sha,
                               initial_sha256=initial_sha, state_sha256=state_sha))
        if idx % 96 == 0:
            print(expansion.utc_now(), "menu", menu, "forks", idx, "states", len(states), flush=True)
    require(len(states) == MENU_STATES and matched == 192 and
            set(Counter(r["op"] for r in states).values()) == {384}, "Incomplete menu run")
    for arr in arrays.values():
        arr.flush()
    check_manifest(stage / "states.json", states)
    files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(stage.glob("layer-*.npy"))}
    check_manifest(stage / "closed.json", dict(menu=menu, states=len(states), forks=384, anchor_states=matched,
                   states_sha256=digest(stage / "states.json"), protocol_sha256=protocol_sha, files=files,
                   final_opened=False))
    stage.rename(target)
    return verify_shard(target, menu, protocol_sha)


def run(args):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(args.seal == revision and not subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT),
            "The sealed checkout differs")
    require(not args.out.resolve().is_relative_to(ROOT), "Place features outside the checkout")
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "capture"), torch.inference_mode():
        require(not (args.out / "closed.json").exists(), "Already closed")
        require(digest(args.evaluation / "closed.json") == REFERENCE_CLOSURE and
                digest(args.training / "closed.json") == TRAINING_CLOSURE, "Wrong paired experiment")
        ref = read(args.evaluation / "closed.json")
        require(digest(args.evaluation / "protocol.json") == ref["protocol_sha256"], "Changed model reference")
        protocol = read(args.evaluation / "protocol.json")
        trained = args.training / "paired"
        info = protocol["training"]["paired"]
        require(digest(trained / "closed.json") == read(args.training / "closed.json")["arms"]["paired"]
                and read(trained / "closed.json") == info and info["updates"] == 64
                and digest(trained / "offsets.pt") == info["offsets_sha256"], "Offset source differs")
        offsets = load_offsets(trained / "offsets.pt")
        require(expansion.tensor_sha(offsets) == info["offset_tensor_sha256"], "Offset tensor differs")
        anchors = old_states(args.reference)
        host, identity = expansion.open_cuda_host(args.checkpoint)
        require(encoded(identity) == encoded(protocol["host"]) and torch.__version__ == protocol["backend"]
                and torch.cuda.get_device_name() == protocol["gpu"] and host.reference.depth == 42,
                "Different checkpoint, writer, backend or device")
        host.offsets.copy_(offsets)
        check_manifest(args.out / "protocol.json", dict(
            seal=revision, host=identity, torch=torch.__version__, cuda=torch.version.cuda,
            transformers=transformers.__version__, gpu=protocol["gpu"], offset_tensor_sha256=info["offset_tensor_sha256"],
            source_training=TRAINING_CLOSURE, previous_evaluation=REFERENCE_CLOSURE, previous_capture=OLD_CAPTURE,
            feature_axes=["state", "KV", "slot_bin", "KV_head", "coordinate"], layers=LAYERS,
            shape_per_menu=MATRIX_SHAPE, dtype="float32", ops=OPS, final_opened=False))
        protocol_sha = digest(args.out / "protocol.json")
        bank = tables("train")
        menus = {}
        for menu in range(8):
            subset = [t for t in bank if t["menu"] == menu]
            menus[str(menu)] = capture_shard(host, args.out, subset, menu, anchors, protocol_sha)
        require(expansion.tensor_sha(host.offsets) == info["offset_tensor_sha256"], "Weights changed")
        check_manifest(args.out / "closed.json", dict(menus=menus, protocol_sha256=protocol_sha,
                       states=18432, forks=3072, anchor_states=1536, new_states=16896, final_opened=False))
        print(expansion.utc_now(), "closed", "3072 sources", "18432 states", "1536 exact anchors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "training", "evaluation", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    cli = parser.parse_args()
    torch.set_num_interop_threads(1)
    run(cli)
