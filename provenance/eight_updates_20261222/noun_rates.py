"""Descriptive equal-noun averages on the fixed Field choices. See FIELD.md."""

from collections import defaultdict
from fractions import Fraction as Q
from statistics import mean

from experiments.relay_distillation.eight_panel import HERE, read, require
from experiments.relay_distillation.eight_score import compare
from .exposure_split import data, measure
from .tables import export


def support(coverage):
    """Treat reversed adjective pairs as the same vocabulary even if the labels swap."""
    def pair(c):
        return tuple(sorted((c["first"], c["second"])))

    trained = {pair(c) for c in coverage if int(c["training_slots"])}
    seen = {pair(c) for c in coverage if int(c["inspection_moves"])}
    return {c["noun"]: dict(directions=int(c["scoring_moves"]), trained=int(pair(c) in trained),
                            inspected=int(pair(c) in seen)) for c in coverage if int(c["scoring_moves"])}


def by_noun(scores, coverage, choices, result):
    blocks = defaultdict(lambda: defaultdict(list))
    for row in scores:
        noun = row["table"].removeprefix("word-transfer-").rsplit("-", 1)[0]
        blocks[noun][row["fit"]].append(row)
    require(blocks.keys() == coverage.keys(), "Noun inventory")
    table = []
    for noun, fits in sorted(blocks.items()):
        n = coverage[noun]["directions"]
        keys = {r["direction"] for r in fits["copy"]}
        require(len(keys) == n and all(len(v) == n and {r["direction"] for r in v} == keys
                                       for v in fits.values()), "Missing direction within noun")
        observed = {k: measure(v) for k, v in fits.items()}
        copy = observed.pop("copy")
        require(observed.keys() == result["candidates"].keys(), "Candidate coverage")
        policies = {"copy": copy, **compare(observed, choices)["means"]}
        for policy, score in policies.items():
            table.append(dict(noun=noun, **coverage[noun], rule=policy, full=score["full"],
                              fraction=Q(score["full"])/n))

    summary = []
    for policy, score in {"copy": result["copy"], **result["means"]}.items():
        part = [r for r in table if r["rule"] == policy]
        n = sum(q["directions"] for q in part)
        require(n == result["coverage"]["test"]["directions"] and
                sum(q["full"] for q in part) == Q(score["full"]), "Noun totals")
        summary.append(dict(rule=policy, nouns=len(part), directions=n, per_direction=Q(score["full"])/n,
                            per_table=score["table"], per_noun=mean(q["fraction"] for q in part)))
    return table, summary


if __name__ == "__main__":
    detail, means = by_noun(data("directions"), support(data("noun_coverage")),
                            read(HERE / "look1/decision.json")["choices"], read(HERE / "result.json"))
    export("noun_rates", detail)
    export("noun_means", means)
    for row in means:
        print(row["rule"], row["per_noun"])
