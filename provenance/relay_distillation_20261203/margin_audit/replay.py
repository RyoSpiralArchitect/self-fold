"""Post-hoc paired logit audit on the closed fitting evaluations."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean, median

ROUTES = ("teacher", "zero", "trained")
KEY = ("table", "form", "donor", "clause", "op", "row", "order")
OUTCOMES = ("correct", "wrong", "tie")


def load(directory, route):
    source = directory / route
    hashes = json.loads((source / "closed.json").read_bytes())
    rows = {}
    for name, expected in sorted(hashes.items()):
        data = (source / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
        for line in data.splitlines():
            row = json.loads(line)
            key = tuple(row[k] for k in KEY)
            if key in rows or row["route"] != route or row["a"] - row["b"] != row["margin"]:
                raise ValueError(f"Inconsistent {route} observation {key}")
            rows[key] = row
    if len(hashes) != 32 or len(rows) != 1536:
        raise ValueError(f"Incomplete {route} panel")
    return rows


def outcome(row):
    margin = row["margin"] * (1 if row["gold"] == "A" else -1)
    if margin == 0:
        return "tie"
    return "correct" if margin > 0 else "wrong"


def log_sigmoid(x):
    return min(x, 0) - log1p(exp(-abs(x)))


def binary_kl(t, s):
    total = 0.0
    for direction in (1, -1):
        logp = log_sigmoid(direction * t)
        total += exp(logp) * (logp - log_sigmoid(direction * s))
    return total


def stage(row):
    if row["op"] in ("pre", "noop"):
        return row["op"]
    return "target" if row["op"] == f"set{row['row']}" else "preserved"


def summarize(keys, routes):
    result = {}
    for route, observations in routes.items():
        rows = [observations[k] for k in keys]
        outcomes = Counter(map(outcome, rows))
        margins = [abs(r["margin"]) for r in rows]
        result[route] = {
            "count": len(rows), "outcomes": {name: outcomes[name] for name in OUTCOMES},
            "correct_among_non_ties": outcomes["correct"] / (len(rows) - outcomes["tie"]),
            "mean_abs_margin": mean(margins), "median_abs_margin": median(margins),
            "mean_binary_kl_teacher_to_route_nats_per_query": mean(
                binary_kl(routes["teacher"][k]["margin"], observations[k]["margin"]) for k in keys),
        }
    result["mean_binary_kl_teacher_to_equal_probabilities_nats_per_query"] = mean(
        binary_kl(routes["teacher"][k]["margin"], 0) for k in keys)
    stage_kl = {}
    for kind in ("pre", "noop", "target", "preserved"):
        group = [k for k in keys if stage(routes["teacher"][k]) == kind]
        stage_kl[kind] = {
            name: mean(binary_kl(routes["teacher"][k]["margin"], 0 if name == "equal_probabilities"
                                 else routes[name][k]["margin"]) for k in group)
            for name in ("zero", "trained", "equal_probabilities")}
    result["binary_kl_nats_per_stage"] = stage_kl
    result["binary_kl_nats_equal_four_stage_weights"] = {
        name: mean(group[name] for group in stage_kl.values()) for name in stage_kl["pre"]}
    changes = Counter((outcome(routes["zero"][k]), outcome(routes["trained"][k])) for k in keys)
    result["zero_to_trained"] = {a: {b: changes[a, b] for b in OUTCOMES} for a in OUTCOMES}
    return result


def audit(directory):
    routes = {name: load(directory, name) for name in ROUTES}
    keys = sorted(routes["teacher"])
    for route in ROUTES[1:]:
        if set(keys) != routes[route].keys():
            raise ValueError("Question grids differ")
        for k in keys:
            for field in ("gold", "prompt_sha256", "text_sha256"):
                if routes[route][k][field] != routes["teacher"][k][field]:
                    raise ValueError(f"Unmatched {field} for {k}")
    subsets = {"all": keys, **{
        kind: [k for k in keys if k[1].split("_")[0] == kind] for kind in ("source", "faithful")
    }}
    return {name: summarize(selected, routes) for name, selected in subsets.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.evaluation), indent=2, sort_keys=True, allow_nan=False))
