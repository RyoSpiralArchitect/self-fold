"""Replay the training budget and endpoint receipts; summarize teacher imitation during fitting."""
import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from pilot_panel import OPERATIONS, render, tables


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory):
    def read(name):
        return json.loads((directory/name).read_text())
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    lock, closure = read("lock.json"), read("closed.json")
    schedule, history = read("inputs.json"), read("steps.json")
    require(closure["lock"] == file_hash(directory/"lock.json")
            and closure["history_sha256"] == file_hash(directory/"steps.json")
            and closure["offsets_sha256"] == file_hash(directory/"offsets.pt")
            and lock["inputs"] == file_hash(directory/"inputs.json"), "Run artifacts changed")
    require(len(schedule)==len(history)==closure["updates"]==lock["updates"]==64
            and lock["parameter_count"]==28672 and lock["lr"]==0.01 and lock["clip"]==1.0
            and lock["optimizer"]=="Adam" and lock["seed"]==120364 and not closure["final_opened"],
            "Training budget differs")
    parity = read("parity.json")
    require(set(parity)=={"exact","capture_exact","update_exact","capture_logits_exact","capture_greedy_exact",
                        "update_logits_exact","update_greedy_exact"} and all(parity.values()),
            "Zero-offset parity check incomplete")
    bank = {table["id"]:table for table in tables("train")}
    coverage = Counter()
    weighted = []
    distributions = 0
    stages = ("pre", *OPERATIONS)
    for i,(item,step) in enumerate(zip(schedule,history,strict=True)):
        require(step["step"]==i+1 and all(step[k]==item[k] for k in ("table","family","clause","pre","noop","keep_shift")),
                "Training history does not match original inputs")
        table = bank[item["table"]]
        kind = item["family"].split("_")[0]
        require(kind in {"source","faithful"} and item["family"]==f"{kind}_train{1+table['menu']%2}"
                and item["clause"] in (0,1), "Unexpected fitting rendering")
        coverage[table["id"],kind,item["clause"]]+=1
        require(item["donor_texts"]==[render(table,item["family"],d,item["clause"]) for d in (0,1)]
                and len(item["captures"])==2 and all(len(ids)>8 for ids in item["captures"]), "Donor inputs differ")
        require([g["operation"] for g in item["reads"]]==list(stages), "Missing training edit")
        parts = {}
        for group in item["reads"]:
            op = group["operation"]
            rows = [item["pre"]] if op=="pre" else [item["noop"]] if op=="noop" else [
                int(op[-1]),(int(op[-1])+item["keep_shift"])%4]
            require(group["rows"]==rows and len(set(rows))==len(rows)
                    and len(group["query_tokens"])==2*len(rows), "Probe rows or answer orders differ")
            parts[op] = 0.25 if op in {"pre","noop"} else 0.125
            require(group["weight"]==parts[op], "Unbalanced stage weights")
            distributions += 2*len(group["query_tokens"])
        require(len(step["losses"])==2 and all(set(d)==set(stages) for d in step["losses"]),
                "Missing donor KL measurements")
        value=mean(sum(d[k]*parts[k] for k in stages) for d in step["losses"])
        require(all(isfinite(x) for x in (value,step["gradient_norm"],step["offset_norm"])), "Nonfinite step")
        weighted.append(value)
    require(len(coverage)==64 and set(coverage.values())=={1} and distributions==2560, "Missing fitting cells")
    require(history[0]["gradient_norm"]>0 and history[-1]["offset_norm"]>0,"No measured offset adaptation")
    return dict(updates=len(history), distinct_train_tables=len(bank), trainable_parameters=lock["parameter_count"],
                binary_distributions=distributions, mode=lock["decision"]["mode"],
                mean_preupdate_weighted_training_kl_per_16step_pass=[mean(weighted[k:k+16]) for k in range(0,64,16)],
                first_gradient_norm=history[0]["gradient_norm"], final_offset_norm=history[-1]["offset_norm"],
                offset_file_sha256=closure["offsets_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(verify(parser.parse_args().directory),indent=2,sort_keys=True))
