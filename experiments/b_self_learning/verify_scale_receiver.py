"""Verify every matched native receipt and reproduce the paired table comparison."""
import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from scale import REVISIONS, checksum, table_panel
from scale_receiver import PLAN, cases, summarize


def verify(folder):
    panel = table_panel()
    result = {}
    shared_faithful = {}
    collisions = {}
    runner_sha256 = checksum(Path(__file__).with_name("scale_receiver.py"))
    for model in REVISIONS:
        arm = folder / model
        ident = json.loads((arm/"host.json").read_text())
        summary = json.loads((arm/"receiver-summary.json").read_text())
        closure = json.loads((arm/"completion.json").read_text())
        if (summary["protocol"] != PLAN or summary["runner_sha256"] != runner_sha256
                or summary["size"] != model or summary["device"] != "cpu" or summary["threads"] != 4
                or summary["dtype"] != "bfloat16" or checksum(arm/"host.json") != closure["host_sha256"]
                or closure["reports_sha256"] != summary["writer_receipt"]):
            raise ValueError("Receiver protocol, source or execution identity changed")
        if checksum(arm/"reports.jsonl") != summary["writer_receipt"]:
            raise ValueError("Writer output changed")
        if checksum(arm/"receiver.jsonl") != summary["records_sha256"]:
            raise ValueError("Receiver logit stream changed")
        reports = {r["id"]:r["text"] for r in map(json.loads,(arm/"reports.jsonl").read_text().splitlines())}
        by_table = {}
        for q in panel:
            if q["rotation"] == 0:
                by_table.setdefault(q["table_id"], {})[q["default"]] = reports[q["id"]]
        collisions[model] = sorted(t for t, pair in by_table.items() if pair[0] == pair[1])
        records = list(map(json.loads,(arm/"receiver.jsonl").read_text().splitlines()))
        a,b = summary["labels"]
        if (a == b or summary["revision"] != REVISIONS[model] or summary["revision"] != ident["revision"]
                or len(records) != 256):
            raise ValueError("Incomplete receiver or changed checkpoint")
        faithful = {}
        for (_, expected), r in zip(cases(panel,reports), records, strict=True):
            if any(r[k] != v for k,v in expected.items()):
                raise ValueError("Prompt, target, table, donor or report mismatch")
            la,lb = r["a_logit"],r["b_logit"]
            if not all(map(isfinite, (la,lb))) or la==lb and r["forced_correct"]:
                raise ValueError("Invalid tied or nonfinite margin")
            target = (a,b)[r["gold"]]
            if r["greedy_correct"] != (r["greedy_id"]==target):
                raise ValueError("Invalid full-vocabulary top-one score")
            pred = None if la==lb else a if la>lb else b
            if r["forced_correct"] != (pred==target):
                raise ValueError("Invalid forced-choice score")
            if r["route"] == "faithful":
                faithful[r["id"],r["row"],r["order"]]=r["input_sha256"]
        computed=summarize(records)
        if computed!=summary["summary"]:
            raise ValueError("Strict table or intermediate metric changed")
        if shared_faithful and shared_faithful != faithful:
            raise ValueError("Native models received different faithful prompt tokens")
        shared_faithful=faithful
        result[model]=summary
    comparison={}
    all_tables={q["table_id"] for q in panel}
    for metric in ("forced_correct", "greedy_correct"):
        comparison[metric]={}
        for route in ("generated","faithful"):
            s,t=[set(result[m]["summary"][metric]["arms"][route]["strict"]) for m in REVISIONS]
            comparison[metric][route]=dict(only_4b=sorted(s-t),only_12b=sorted(t-s),
                         both=sorted(s&t),neither=sorted(all_tables-(s|t)))
    return dict(models=result, matched_strict_tables=comparison,
                identical_faithful_token_inputs=len(shared_faithful),
                posthoc_generated_text_identical_across_donors=collisions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--repo",type=Path,required=True)
    args = cli.parse_args()
    sys.path[:0]=[str(args.repo/"scripts"),str(args.repo/"src")]
    import torch
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    with args.out.open("x") as stream:
        json.dump(verify(args.folder),stream,sort_keys=True,indent=2)
        stream.write("\n")
