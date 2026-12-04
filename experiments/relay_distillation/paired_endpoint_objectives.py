"""Score both training objectives at all three fixed checkpoints on identical cells."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from experiments.relay_distillation import expanded_analysis as previous
from experiments.relay_distillation.paired_endpoint_eval import reference_identity
from experiments.relay_distillation.paired_endpoint_score import load_current
from provenance.relay_distillation_20261203.margin_audit.replay import (
    binary_kl,
    log_sigmoid,
)


def evaluate(reference, evaluation, training):
    reference_identity(reference)
    routes = previous.load_routes(reference)
    routes.update(load_current(evaluation, routes, training))
    schedule = json.loads((training / "inputs.json").read_bytes())
    result = {}
    for route in ("trained", "independent", "paired"):
        student, teacher = routes[route], routes["teacher"]
        observations = defaultdict(list)
        for step in schedule:
            for group in step["reads"]:
                op = group["operation"]
                for row in group["rows"]:

                    def record(data, donor, order):
                        key = (
                            "fitted",
                            step["table"],
                            step["family"],
                            donor,
                            step["clause"],
                            op,
                            row,
                            order,
                        )
                        return data[key]

                    if op != f"set{row}":
                        stage = op if op in ("pre", "noop") else "untouched"
                        for donor in (0, 1):
                            for order in (0, 1):
                                observations[stage].append(
                                    binary_kl(
                                        record(teacher, donor, order)["margin"],
                                        record(student, donor, order)["margin"],
                                    )
                                )
                        continue

                    def signed(data, donor, order):
                        r = record(data, donor, order)
                        return r["margin"] * (1 if r["gold"] == "A" else -1)

                    if min(signed(teacher, d, o) for d in (0, 1) for o in (0, 1)) <= 0:
                        continue
                    for o in (0, 1):
                        a, b = (signed(student, d, o) for d in (0, 1))
                        u, v = (min(signed(teacher, d, o), 8) for d in (0, 1))
                        d, c = (a + b) / 2, (a - b) / 2
                        target_d, target_c = (u + v) / 2, (u - v) / 2
                        observations["halfgap"].append(d)
                        observations["abs_center"].append(abs(c))
                        observations["gap_error_sq"].append((d - target_d) ** 2)
                        observations["center_error_sq"].append((c - target_c) ** 2)
                        observations["anchor"].append(
                            (-log_sigmoid(a - 1) - log_sigmoid(b - 1)) / 2
                        )
        counts = {
            key: len(observations[key])
            for key in ("pre", "noop", "untouched", "halfgap")
        }
        if counts != {"pre": 256, "noop": 256, "untouched": 1024, "halfgap": 272}:
            raise ValueError(f"Unexpected fitting-schedule coverage {counts}")
        common = sum(mean(observations[k]) for k in ("pre", "noop", "untouched")) / 6
        anchor = mean(observations["anchor"])
        gap = mean(observations["gap_error_sq"])
        center = mean(observations["center_error_sq"])
        pair_objective = common + 0.25 * (anchor + gap / 8)
        result[route] = dict(
            counts=counts,
            common_preservation_loss=common,
            mean_gap=mean(observations["halfgap"]),
            median_gap=median(observations["halfgap"]),
            median_abs_center=median(observations["abs_center"]),
            gap_rmse=math.sqrt(gap),
            center_rmse=math.sqrt(center),
            mean_absolute_label_loss=anchor,
            independent_objective=pair_objective + center / 32,
            paired_objective=pair_objective,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "evaluation", "training", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    a = parser.parse_args()
    payload = (
        json.dumps(
            evaluate(a.reference, a.evaluation, a.training),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    if a.out.exists() and a.out.read_text() != payload:
        raise ValueError("Existing analysis result differs")
    if not a.out.exists():
        a.out.write_text(payload)
