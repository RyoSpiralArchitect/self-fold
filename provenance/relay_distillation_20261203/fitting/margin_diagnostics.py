"""Descriptive margin diagnostics on the same four fitting tables."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from experiments.relay_distillation.fit_compatibility import load_closed
from experiments.relay_distillation.fit_evaluate import stage


def log_sigmoid(x):
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def binary_kl(teacher_margin, student_margin):
    teacher = [log_sigmoid(teacher_margin), log_sigmoid(-teacher_margin)]
    student = [log_sigmoid(student_margin), log_sigmoid(-student_margin)]
    return sum(math.exp(p) * (p - q) for p, q in zip(teacher, student))


def diagnostics(evaluation):
    teacher, _ = load_closed(evaluation, "teacher")
    labels = json.loads((evaluation / "protocol.json").read_text())["labels"]
    result = {}
    for route in ("zero", "trained"):
        records, _ = load_closed(evaluation, route)
        if records.keys() != teacher.keys():
            raise ValueError("Route and teacher decision grids differ")
        rows = list(records.values())
        by_stage = defaultdict(list)
        fair_by_stage = defaultdict(list)
        concordant = both_non_tied = 0
        for key, row in records.items():
            t, s = teacher[key]["margin"], row["margin"]
            by_stage[stage(row)].append(binary_kl(t, s))
            fair_by_stage[stage(row)].append(binary_kl(t, 0.0))
            both_non_tied += t != 0 and s != 0
            concordant += t*s > 0
        result[route] = {
            "count": len(rows),
            "equal_stage_mean_kl_nats": mean(mean(v) for v in by_stage.values()),
            "fair_binary_reference_equal_stage_kl_nats": mean(mean(v) for v in fair_by_stage.values()),
            "mean_kl_nats": mean(v for values in by_stage.values() for v in values),
            "median_abs_margin": median(abs(r["margin"]) for r in rows),
            "greedy_token_in_ab": sum(r["greedy"] in labels for r in rows),
            "both_non_tied": both_non_tied,
            "concordant": concordant,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    print(json.dumps(diagnostics(parser.parse_args().evaluation), indent=2, sort_keys=True))
