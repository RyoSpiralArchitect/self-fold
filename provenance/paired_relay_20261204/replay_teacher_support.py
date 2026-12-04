"""Count native teacher supervision available on the exact earlier 64-step relay schedule."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
TRAIN = (
    ROOT
    / "provenance/relay_distillation_20261203/training/relay-distillation-training-20261203.tgz"
)
PANEL = ROOT / "provenance/relay_expansion_20261204/expanded-receipts.tgz"


def digest(data):
    return sha256(data).hexdigest()


def member(archive, name):
    entry = archive.getmember(name)
    if not entry.isfile():
        raise ValueError(name)
    return archive.extractfile(entry).read()


def correct(r):
    return r["margin"] * (1 if r["gold"] == "A" else -1) > 0


def support():
    if (
        digest(TRAIN.read_bytes())
        != "a8ece2f8186dcb38f9c6f5889fe7c09fadc2c4ccb4165c0b58e4ce6580b0fb95"
        or digest(PANEL.read_bytes())
        != "c8165b1f77fecc3748a97383f68d9a071fd30cf93a2c2202e0aeae84379765b5"
    ):
        raise ValueError("Unexpected original receipts")
    with tarfile.open(TRAIN) as a:
        stored = member(a, "training/inputs.json")
        if json.loads(member(a, "training/lock.json"))["inputs"] != digest(stored):
            raise ValueError("Changed training inputs")
        schedule = json.loads(stored)
    seen = {}
    with tarfile.open(PANEL) as a:
        closure = json.loads(member(a, "expansion/teacher/closed.json"))
        for name, sha in closure["files"].items():
            if not name.startswith("fitted/"):
                continue
            data = member(a, "expansion/teacher/" + name)
            if digest(data) != sha:
                raise ValueError(name)
            for line in data.splitlines():
                r = json.loads(line)
                k = tuple(
                    r[field]
                    for field in (
                        "table",
                        "form",
                        "clause",
                        "op",
                        "row",
                        "donor",
                        "order",
                    )
                )
                if (
                    k in seen
                    or r["display"] != "fitted"
                    or r["route"] != "teacher"
                    or r["margin"] != r["a"] - r["b"]
                ):
                    raise ValueError(k)
                seen[k] = r
    if len(schedule) != 64 or len(seen) != 6144:
        raise ValueError("Bad schedule or teacher panel")
    stages = defaultdict(Counter)
    buckets = defaultdict(Counter)
    histogram = Counter()
    eligible = {}
    used = set()
    for idx, e in enumerate(schedule):
        total = 0
        for read in e["reads"]:
            op = read["operation"]
            support_by_stage = {}
            for row in read["rows"]:
                stage = (
                    op
                    if op in ("pre", "noop")
                    else "target"
                    if op == f"set{row}"
                    else "untouched"
                )
                cells = {}
                for d in (0, 1):
                    for order in (0, 1):
                        k = (e["table"], e["family"], e["clause"], op, row, d, order)
                        r = seen[k]
                        if k in used or r["text_sha256"] != digest(
                            e["donor_texts"][d].encode()
                        ):
                            raise ValueError("Schedule and evaluation disagree")
                        used.add(k)
                        cells[d, order] = r
                for order in (0, 1):
                    if (cells[0, order]["gold"] != cells[1, order]["gold"]) != (
                        stage == "target"
                    ):
                        raise ValueError("Incorrect donor relation")
                stats = stages[stage]
                stats["units"] += 1
                stats["individual_questions"] += 4
                stats["correct_individual_questions"] += sum(
                    map(correct, cells.values())
                )
                stats["teacher_ties"] += sum(r["margin"] == 0 for r in cells.values())
                stats["paired_answer_orders"] += 2
                stats["both_donors_correct_one_order"] += sum(
                    all(correct(cells[d, o]) for d in (0, 1)) for o in (0, 1)
                )
                matched = all(map(correct, cells.values()))
                stats["both_donors_and_orders_correct"] += matched
                support_by_stage[stage] = matched
                if stage == "target":
                    changes = [
                        (cells[0, o]["margin"] - cells[1, o]["margin"])
                        * (1 if o == 0 else -1)
                        for o in (0, 1)
                    ]
                    stats["expected_donor_contrast_in_both_orders"] += all(
                        x > 0 for x in changes
                    )
            if op in ("pre", "noop"):
                continue
            total += support_by_stage["target"]
            eligible.setdefault(str(idx + 1), {})[op] = support_by_stage
            for group in (
                "all",
                e["family"].split("_")[0],
                op,
                "menu-" + e["table"].split("-")[1],
            ):
                stats = buckets[group]
                stats["edit_units"] += 1
                stats["target_supported"] += support_by_stage["target"]
                stats["target_and_untouched_supported"] += all(
                    support_by_stage.values()
                )
        histogram[total] += 1
    if len(used) != 2560 or sum(histogram.values()) != 64:
        raise ValueError("Wrong supervised grid")
    return dict(
        train_archive_sha256=digest(TRAIN.read_bytes()),
        inference_archive_sha256=digest(PANEL.read_bytes()),
        updates=len(schedule),
        supervised_questions=len(used),
        stages=stages,
        target_buckets=buckets,
        updates_by_number_of_supported_target_addresses={
            str(i): histogram[i] for i in range(5)
        },
        supported_by_step_and_address=eligible,
    )


if __name__ == "__main__":
    print(json.dumps(support(), indent=2, sort_keys=True))
