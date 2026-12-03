"""Fit a one-bit writer from 9B self-reports and feed only its text to the frozen editor."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory

import torch

from active9_tables import dataset, load_bank, score
from score_active9 import target_metrics
from selffold.records import digest, file_sha
from selffold.structured_report import COORDS, report_text
from experiments.b_self_learning.data import ARMS, build_acquisition, read_pool


def displayed_fields(prompt):
    # Read only the publicly shown four rows and the cue. No donor identity or menu ID.
    rows = {}
    for coord, name in re.findall(r"^(off/off|off/on|on/off|on/on) : (.+)$", prompt, re.M):
        if coord in rows:
            raise ValueError("Repeated row")
        rows[coord] = name
    cue = re.search(r"^The action currently at off/off has the (\w+) role\.", prompt, re.M)
    if not cue or set(rows) != set(COORDS) or len(set(rows.values())) != 2:
        raise ValueError("Expected two actions, four rows and one explicit role cue")
    return [rows[k] for k in COORDS], cue[1]


def write(prompt, logits, control):
    rows, cue = displayed_fields(prompt)
    bit = int(logits.get(cue, 0.0) > 0)
    if control == "erased":
        bit = 0
    elif control == "inverted":
        bit ^= 1
    elif control != "intact":
        raise ValueError(control)
    default = next(v for v in rows if v != rows[0]) if bit else rows[0]
    return report_text([*rows, default])


def update(logits, batch):
    # The teacher's two *emitted* fields determine which role its reference row played.
    gradients = defaultdict(float)
    for example in batch:
        _, cue = displayed_fields(example["prompt"])
        logit = logits.get(cue, 0.0)
        target = int(example["values"][4] != example["values"][0])
        gradients[cue] += 1 / (1 + math.exp(-logit)) - target
    for cue, total in gradients.items():
        logits[cue] = logits.get(cue, 0.0) - total / len(batch)


def evaluate(queries, logits, bank, control):
    pairs = defaultdict(dict)
    for q in queries:
        txt = write(q["prompt"], logits, control)
        pair = pairs[q["panel"], q["table_id"]]
        if q["default"] in pair:
            raise ValueError("Repeated donor")
        pair[q["default"]] = (score(q, txt, bank), digest(txt))
    rows = []
    for (panel, table), pair in sorted(pairs.items()):
        if set(pair) != {0, 1}:
            raise ValueError("Incomplete donor pair")
        rows.append(dict(panel=panel, table=table, wave=1 + int(table.split("/")[0]) // 4,
                         **target_metrics([pair[i][0] for i in (0, 1)]),
                         reports=[pair[i][1] for i in (0, 1)]))
    return rows


def strict_ids(rows, wave, panel):
    return {r["table"] for r in rows if r["panel"] == panel and r["wave"] == wave and r["joint"]}


def run(archive, out):
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    panels = dataset()
    selected, audit = build_acquisition(panels["pool"], read_pool(archive, panels["pool"]))
    # read_pool has checked the entire archive against its v1.2.1 hash.
    with TemporaryDirectory() as tmp, tarfile.open(archive) as source:
        folder = Path(tmp)
        for name in ("bank_binding.json", "scores.npz", "native.json", "calls.json", "host.json"):
            payload = source.extractfile(f"self-fold-active9-bank-20261202/{name}").read()
            (folder / name).write_bytes(payload)
        bank = load_bank(folder)
    endpoints = {"baseline/0": dict(logits={}, intact=evaluate(panels["final"], {}, bank, "intact"))}
    for arm in ARMS:
        logits = {}
        for wave in (1, 2):
            examples = selected[arm][wave]
            if len(examples) != 16:
                raise ValueError("Unexpected wave size")
            for batch in (examples[:8], examples[8:]):
                update(logits, batch)
            endpoints[f"{arm}/{2*wave}"] = dict(logits=logits.copy(), **{
                c: evaluate(panels["final"], logits, bank, c) for c in ("intact", "erased", "inverted")
            })
    summary = {}
    for key, value in endpoints.items():
        summary[key] = {
            control: {panel: [len(strict_ids(value[control], w, panel)) for w in (1, 2)]
                      for panel in ("target", "neighbor")} for control in value if control != "logits"
        }
    retention = {}
    for arm in ARMS:
        old, new = (strict_ids(endpoints[f"{arm}/{step}"]["intact"], 1, "target") for step in (2, 4))
        retention[arm] = dict(prior=len(old), retained=len(old & new), lost=sorted(old - new))
    receipt = dict(archive_sha256=file_sha(archive), acquisition_choices=audit["choices"],
                   started_from_zero=True, independent_table_count=32, printed_displays=2,
                   per_table_donors=2, decisions_per_report=112,
                   old_wave_retention=retention, summary=summary, endpoints=endpoints)
    with out.open("x") as handle:
        json.dump(receipt, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    print(json.dumps(dict(outcomes=summary, old_wave_retention=retention), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.out)
