"""Compare two possible loss contrasts on archived pre-training native margins."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import tarfile

ARCHIVE_SHA = "c8165b1f77fecc3748a97383f68d9a071fd30cf93a2c2202e0aeae84379765b5"


def signed_margins(archive):
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("The frozen expansion archive changed")
    routes = {route: {} for route in ("teacher", "trained")}
    with tarfile.open(archive) as bundle:
        for file in bundle.getmembers():
            parts = Path(file.name).parts
            if (
                len(parts) != 4
                or parts[1] not in routes
                or parts[2] != "fitted"
                or not file.name.endswith(".jsonl")
            ):
                continue
            for line in bundle.extractfile(file):
                row = json.loads(line)
                if row["op"] != f"set{row['row']}":
                    continue
                unit = (row["table"], row["form"], row["clause"], row["row"])
                pair = routes[parts[1]].setdefault(unit, {})
                key = row["donor"], row["order"]
                if key in pair:
                    raise ValueError("Repeated donor or answer order")
                pair[key] = row["margin"] * (1 if row["gold"] == "A" else -1)
    if (
        set(routes["teacher"]) != set(routes["trained"])
        or len(routes["teacher"]) != 256
    ):
        raise ValueError("Unexpected teacher or student units")
    return routes


def gradient_comparison(independent, paired):
    def norm(xs):
        return math.sqrt(sum(x * x for x in xs))

    return dict(
        signed_output_coordinates=len(independent),
        relative_l2_difference=norm(
            [i - p for i, p in zip(independent, paired, strict=True)]
        )
        / norm(independent),
        cosine=sum(i * p for i, p in zip(independent, paired, strict=True))
        / (norm(independent) * norm(paired)),
    )


def forecast(archive):
    routes = signed_margins(archive)
    candidates = {k: ([], []) for k in ("sign_softplus_only", "matched_teacher_gap")}
    student_gaps, teacher_gaps = [], []
    for unit, teacher in routes["teacher"].items():
        if len(teacher) != 4 or len(routes["trained"][unit]) != 4:
            raise ValueError("Incomplete target unit")
        if min(teacher.values()) <= 0:
            continue
        for order in (0, 1):
            student = [routes["trained"][unit][d, order] for d in (0, 1)]
            native = [teacher[d, order] for d in (0, 1)]
            target = [min(v, 8) for v in native]
            d = sum(student) / 2
            target_d = sum(target) / 2
            student_gaps.append(d)
            teacher_gaps.append(sum(native) / 2)
            for a, u in zip(student, target, strict=True):
                abs_grad = -0.5 / (1 + math.exp(a - 1))
                ind, pair = candidates["sign_softplus_only"]
                ind.append(abs_grad)
                pair.append(0.5 * abs_grad - 0.25 / (1 + math.exp(d - 1)))
                ind, pair = candidates["matched_teacher_gap"]
                ind.append(0.5 * abs_grad + (a - u) / 16)
                pair.append(0.5 * abs_grad + (d - target_d) / 16)
    if len(student_gaps) != 272:
        raise ValueError("Earlier teacher-supported eligibility changed")
    return dict(
        eligible_target_units=136,
        orders_per_unit=2,
        prior_cpu_fit_complete=True,
        source_archive_sha256=ARCHIVE_SHA,
        median_teacher_raw_halfgap=median(teacher_gaps),
        median_start_raw_halfgap=median(student_gaps),
        gradients={k: gradient_comparison(*v) for k, v in candidates.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(forecast(args.archive), sort_keys=True, indent=2))
