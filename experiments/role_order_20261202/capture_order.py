"""Record a direct and a generated-text continuation of each sealed 9B midpoint."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "kv_midpoint_20261202"
sys.path.insert(0, str(PRIOR))

import torch
from kv_host import KVHost, REVISION
from order_panel import panel
from panel import EDIT_INSTRUCTION
from study import HASHES, REPORT, file_hash, save_mid

WIDTH = 384
LIMIT = 128


def publish(path, value):
    """The destination appears atomically after its complete serialization."""
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temp, path)
    temp.unlink()


def sealed_source(expected):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(HERE), *args], text=True).strip()
    head = git("rev-parse", "HEAD")
    if head != git("rev-parse", "--verify", "--end-of-options", expected + "^{commit}"):
        raise ValueError("Supplied seal differs from current Git HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked files differ from the sealed tree")
    root = Path(git("rev-parse", "--show-toplevel"))
    for path in (HERE / "capture_order.py", HERE / "order_panel.py",
                 PRIOR / "kv_host.py", PRIOR / "panel.py", PRIOR / "study.py"):
        subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--",
                        str(path.relative_to(root))], check=True, stdout=subprocess.DEVNULL)
    return head


def validate(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty panel or repeated capture IDs")
    by_table = {}
    for r in rows:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", r["id"]):
            raise ValueError("Invalid record ID")
        by_table.setdefault(r["table_id"], Counter())[(r["donor"], r["order"])] += 1
    for counts in by_table.values():
        if (set(d for d, _ in counts) != {0, 1} or len({o for _, o in counts}) != 2
                or len(counts) != 4 or set(counts.values()) != {1}):
            raise ValueError("Expected the complete donor-by-order crossing on each table")


def capture(host, row, out):
    # Each model call receives only the string or state explicitly named here.
    artifacts = {key: Path("states") / (row["id"] + "-" + key + ".npz")
                 for key in ("z1", "z2", "zb2")}
    z1 = save_mid(out / artifacts["z1"], host.capture(row["source"]))
    origin = z1.sha256()
    direct, bridge = z1.clone(), z1.clone()
    left, right = direct.sha256(), bridge.sha256()
    if not left == origin == right:
        raise RuntimeError("Unequal fork inputs")
    z2 = save_mid(out / artifacts["z2"], host.update(direct, EDIT_INSTRUCTION))
    report = host.report(bridge, REPORT, LIMIT)
    encoded = host.capture(report["text"])
    zb2 = save_mid(out / artifacts["zb2"], host.update(encoded, EDIT_INSTRUCTION))
    if not direct.sha256() == z1.sha256() == bridge.sha256() == origin:
        raise RuntimeError("Fork input mutated")
    return {
        **row, **{key: str(path) for key, path in artifacts.items()},
        "z1_sha": origin, "direct_input_sha": left, "decoder_input_sha": right,
        "z2_sha": z2.sha256(), "zb2_sha": zb2.sha256(),
        "encoded_report_sha": encoded.sha256(), "report": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "zero-step", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    head = sealed_source(args.seal)
    adapter_hash = file_hash(args.zero_step)
    if adapter_hash != HASHES["zero_step"] or args.checkpoint.name != REVISION:
        raise ValueError("Frozen Gemma or adapter identity changed")
    rows = list(panel())
    validate(rows)
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    (out / "states").mkdir()
    (out / "records").mkdir()
    publish(out / "panel.json", rows)
    host = KVHost(args.checkpoint, width=WIDTH, adapter=args.zero_step)
    if any(p.requires_grad for p in host.model.parameters()):
        raise RuntimeError("Model or adapter not frozen")
    publish(out / "lineage.json", {
        "source": head, "checkpoint": REVISION, "zero_step_sha256": adapter_hash,
        "panel_sha256": file_hash(out / "panel.json"), "host": host.identity,
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "width": WIDTH, "report": REPORT, "max_report_tokens": LIMIT,
        "edit": EDIT_INSTRUCTION, "panel_states": len(rows),
    })
    index = []
    with torch.inference_mode():
        for i, row in enumerate(rows, 1):
            record = capture(host, row, out)
            publish(out / "records" / (row["id"] + ".json"), record)
            index.append(record)
            print(f"{i}/{len(rows)} {row['id']} report={record['report']['stop']}", flush=True)
    publish(out / "index.json", index)
    publish(out / "capture-complete.json", {
        "records": len(index), "states": 3 * len(index),
        "index_sha256": file_hash(out / "index.json"),
        "lineage_sha256": file_hash(out / "lineage.json"),
    })


if __name__ == "__main__":
    main()
