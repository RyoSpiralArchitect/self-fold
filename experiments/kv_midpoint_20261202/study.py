"""Locked search over the previous paired 9B writer and its one-update descendant."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from kv_host import KVHost, Snapshot
from panel import pairs, EDIT_INSTRUCTION

REPORT = ("Write the stored policy as a short report. Give the action for OFF/OFF, "
          "OFF/ON, ON/OFF and ON/ON, and the stored default action. Use the exact "
          "action names. End after the default.")
HASHES = {
    "zero_step": "e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534",
    "active_one": "5512c394078dbc90765c27f6a6c9e67db68d4b9658d01141b99533d357ef7428",
}

def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_mid(path, state):
    arrays = {f"{n}{i}": tensor.view(torch.uint16).numpy()
              for i, layer in enumerate(state.layers) for n, tensor in zip("kv", layer, strict=True)}
    with path.open("xb") as f:
        np.savez_compressed(f, pos=np.array(state.next_pos), **arrays)
    with np.load(path, allow_pickle=False) as raw:
        layers = tuple(tuple(torch.from_numpy(raw[f"{n}{i}"]).view(torch.bfloat16)
                             for n in "kv") for i in range(len(state.layers)))
        loaded = Snapshot(layers, int(raw["pos"]))
    if loaded.sha256() != state.sha256():
        raise RuntimeError("BF16 state failed disk round trip")
    return loaded

def read_batch(host, state, queries):
    # Neither the gold labels nor the identifiers enter the host.
    outputs = host.choose_many(state, [q["text"] for q in queries])
    return {q["id"]: value for q, value in zip(queries, outputs, strict=True)}

def execute_path(host, state, before, after):
    first = read_batch(host, state, before)
    updated = host.update(state, EDIT_INSTRUCTION)
    return {"pre": first, "post": read_batch(host, updated, after),
            "z2": updated.sha256()}

def execute_text(host, text, before, after):
    return execute_path(host, host.full(text), before, after)

def pair_run(host, pair, out, final):
    donors = []
    before = [q for q in pair["queries"] if q["kind"] == "row"]
    after = pair["post_queries"]
    for donor in pair["donors"]:
        source = donor["source"]
        key = donor["id"]
        state = host.capture(source)
        if final:
            state = save_mid(out / "midpoints" / (key + ".npz"), state)
        original = state.sha256()
        raw_l = state.clone()
        traces = {"L": execute_path(host, raw_l, before, after)}
        info = {"id": key, "midpoint": original, "direct_input": raw_l.sha256(),
                "bytes": state.nbytes, "layers": len(state.layers),
                "tensor_shape": list(state.layers[0][0].shape), "routes": traces}
        if final:
            raw_b = state.clone()
            report = host.report(raw_b, REPORT, 128)
            text_state = host.capture(report["text"])
            info.update(report=report, decoder_input=raw_b.sha256(), recoded=text_state.sha256())
            traces["B"] = execute_path(host, text_state, before, after)
            traces["zero"] = execute_path(host, state.zero(), before, after)
            traces["source_text"] = execute_text(host, source, before, after)
            traces["report_text"] = execute_text(host, report["text"], before, after)
        if info.get("decoder_input", original) != original or raw_l.sha256() != original or state.sha256() != original:
            raise RuntimeError("State mutated across fork")
        donors.append(info)
    if donors[0]["midpoint"] == donors[1]["midpoint"]:
        raise RuntimeError("Source capture is identical between opposed donors")
    return {"id": pair["id"], "donors": donors}

def main():
    p = argparse.ArgumentParser()
    for key in ("checkpoint", "zero-step", "active-one", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    from reduce_study import assess, rank
    out = args.out
    out.mkdir(exist_ok=False)
    (out / "midpoints").mkdir()
    tracked = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True)
    if tracked.strip():
        raise RuntimeError("Unexpected tracked changes")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    endpoints = {"zero_step": args.zero_step, "active_one": args.active_one}
    actual = {name: file_hash(path) for name, path in endpoints.items()}
    if actual != HASHES:
        raise RuntimeError(f"Adapter identity differs: {actual}")
    write(out / "manifest.json", dict(source=sha, endpoints=actual, checkpoint=args.checkpoint.name,
                                     report=REPORT, max_report_tokens=128, edit=EDIT_INSTRUCTION,
                                     torch=str(torch.__version__), gpu=torch.cuda.get_device_name()))
    dev, final = pairs("dev"), pairs("final")
    write(out / "panel.json", {"dev": dev, "final": final})
    host = KVHost(args.checkpoint, width=384)
    rankings = {}
    for arm, path in endpoints.items():
        host.set_adapter(path)
        scores = []
        for item in dev:
            record = pair_run(host, item, out, False)
            write(out / (arm + "-" + item["id"] + ".json"), record)
            scores.append(assess(item, record, "L"))
        rankings[arm] = rank(scores)
        print("dev", arm, rankings[arm], flush=True)
    selected = max(endpoints, key=lambda arm: (rankings[arm], arm == "zero_step"))
    write(out / "selected.json", {"ranking": rankings, "selected": selected})
    host.set_adapter(endpoints[selected])
    for item in final:
        write(out / (item["id"] + ".json"), pair_run(host, item, out, True))
        print("final", item["id"], flush=True)
    print("complete", flush=True)

if __name__ == "__main__":
    main()
