"""Compare the fresh CPU zero-update readout against the archived CUDA endpoint."""

import argparse
import json
from pathlib import Path
import tarfile

import torch

import active9_tables
from score_active9 import change, measures, retention
from selffold.records import digest, file_sha
from experiments.b_self_learning.data import POOL_ARCHIVE_SHA


def baseline(lines):
    rows = [r for r in map(json.loads, lines) if r["arm"] == "baseline" and r["step"] == 0]
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate baseline ID")
    return result


def paired_ids(old, new, expected):
    if old.keys() != new.keys() or len(new) != expected or any(
        old[k]["prompt_sha256"] != new[k]["prompt_sha256"] for k in new
    ):
        raise ValueError("Different baseline panel")
    return sorted(new)


def compare(run, archive, bank_path):
    if file_sha(archive) != POOL_ARCHIVE_SHA:
        raise ValueError("Historical archive mismatch")
    with tarfile.open(archive) as source:
        saved = {name: baseline(source.extractfile(f"final/{name}").read().splitlines())
                 for name in ("reports.jsonl", "retention.jsonl")}
    fresh = {name: baseline((run / name).read_bytes().splitlines()) for name in saved}
    old, new = saved["reports.jsonl"], fresh["reports.jsonl"]
    ids = paired_ids(old, new, 128)
    matches = {key: sum(old[i][key] == new[i][key] for i in ids)
               for key in ("token_ids", "text", "stop")}
    diffs = {
        i: {"cpu": new[i]["text"], "cuda": old[i]["text"],
            "cpu_tokens_sha256": digest(new[i]["token_ids"]),
            "cuda_tokens_sha256": digest(old[i]["token_ids"])}
        for i in ids if any(old[i][k] != new[i][k] for k in matches)
    }
    bank = active9_tables.load_bank(bank_path)
    queries = active9_tables.dataset()["final"]
    cuda, cpu = (measures(queries, reports, bank) for reports in (old, new))
    fields = ("rows", "defaults", "next", "joint")
    strict = {
        panel: {k: change({i:r[k] for i,r in cuda[panel].items()},
                          {i:r[k] for i,r in cpu[panel].items()}) for k in fields}
        for panel in cuda
    }
    all_skill = "retention.jsonl"
    old, new = saved[all_skill], fresh[all_skill]
    ids = paired_ids(old, new, 64)
    cuda, cpu = (retention("final", list(out.values())) for out in (old, new))
    skill = {family: change(cuda[family], cpu[family]) for family in cuda}
    individual = {k: sum(old[i][k] == new[i][k] for i in ids)
                  for k in ("top_token_id", "correct", "forced_correct")}
    changed_choices = {
        i: {backend: {k: values[i][k] for k in
                      ("top_token_id", "expected", "correct", "margin")}
            for backend, values in (("cuda", old), ("cpu", new))}
        for i in ids if any(old[i][k] != new[i][k] for k in individual)
    }
    return dict(archive_sha256=file_sha(archive),
                scope="Descriptive. Both arms of the new comparison use their measured CPU baseline.",
                reports=dict(total=128, matches=matches, differences=diffs),
                paired_tables_cuda_to_cpu=strict, strict_abilities_cuda_to_cpu=skill,
                abilities=dict(total=64, matches=individual, differences=changed_choices))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "archive", "bank", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    torch.set_default_device('cpu')
    torch.set_num_threads(1)
    result = compare(args.run, args.archive, args.bank)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
