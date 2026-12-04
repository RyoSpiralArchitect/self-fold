"""Rebuild the input text and independently count matched within-table swap outcomes."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import render, tables

BANK = {t["id"]: t for t in tables("train")}
ORDERS = tuple(permutations(range(4)))
OPS = ("pre", "noop", *(f"set{i}" for i in range(4)))


@lru_cache(maxsize=None)
def prompt_truth(table, form, clause, donor, order):
    t = BANK[table]
    # Start from one known assignment, then move only its four literal lines.
    source = render(t, form, donor, clause, [0, 1, 2, 3]).splitlines()
    if len(source) != 7:
        raise ValueError("Unexpected source grammar")
    lines = [source[0], *(source[1 + i] for i in order), *source[-2:]]
    text = "\n".join(lines)
    final = lines[-1].lower()
    names = [i for i, word in enumerate(t["options"]) if word in final]
    role = ("default" in final) or ("normally" in final)
    if len(names) != 1 or role == ("alternative" in final):
        raise ValueError("Ambiguous literal final role")
    default = names[0] if role else 1 - names[0]
    if donor != default or clause != int(role):
        raise ValueError("Formal role differs from the final source clause")
    return hashlib.sha256(text.encode()).hexdigest(), names[0], int(role)


def sign_bit(x):
    if not math.isfinite(x):
        raise ValueError("Nonfinite score")
    return None if x == 0 else int(x > 0)


def load(path):
    cases = defaultdict(dict)
    metadata = Counter()
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            table, form, op = (r[k] for k in ("table", "form", "op"))
            order = tuple(r["permutation"])
            c, d = r["clause"], r["donor"]
            expected_family = 1 + BANK[table]["menu"] % 2
            if (form not in {f"source_train{expected_family}", f"faithful_train{expected_family}"}
                    or order not in ORDERS or op not in OPS or c not in (0, 1) or d not in (0, 1)):
                raise ValueError("Invalid observation coordinate")
            digest, name, role = prompt_truth(table, form, c, d, order)
            if r["text_sha256"] != digest:
                raise ValueError("Presented text differs from an exact row permutation")
            n, v, raw = (sign_bit(r[k]) for k in ("last_name", "last_default", "direct"))
            composed = None if n is None or v is None else (n if v else 1 - n)
            unit = cases[table, form, op, order]
            if (c, d) in unit:
                raise ValueError("Duplicate state")
            unit[c, d] = (name, n, composed == d, raw == d)
            metadata.update(states=1, name_correct=n == name, role_correct=v == role,
                            composed_correct=composed == d, direct_correct=raw == d,
                            name_ties=n is None, role_ties=v is None,
                            both_wrong_cancel=n is not None and v is not None and n != name and v != role)
    if len(cases) != 4608 or any(len(x) != 4 for x in cases.values()):
        raise ValueError("Expected all 18,432 single-state scores")
    return cases, dict(metadata)


def unique_edges(actions, partners):
    """All unordered adjacent/terminal interventions, counted once."""
    for x in ORDERS:
        for i, j in partners:
            y = list(x)
            y[i], y[j] = y[j], y[i]
            y = tuple(y)
            if x < y:
                yield x, y, ("keep" if actions[x[j]] == actions[y[j]] else "switch")


def score_edge(a, b, end_a, end_b):
    tally = Counter(edges=1, name_pairs=4)
    tally["strict_composed"] = int(all(v[2] for v in a.values()) and all(v[2] for v in b.values()))
    tally["strict_direct"] = int(all(v[3] for v in a.values()) and all(v[3] for v in b.values()))
    for case, (name, p, _, _) in a.items():
        other_name, q, _, _ = b[case]
        if other_name != name:
            raise ValueError("True final name changed")
        tally["flips"] += p != q
        ca, cb = p == name, q == name
        tally["directed_correct_origins"] += ca + cb
        tally["directed_correct_to_wrong"] += ca != cb
        tally["wrong_endpoints"] += (not ca) + (not cb)
        if end_a != end_b and p != q:
            if p is None or q is None:
                tally["changed_with_tie"] += 1
            elif (p, q) == (end_a, end_b):
                tally["tracks_table_tail"] += 1
            elif (p, q) == (end_b, end_a):
                tally["opposes_table_tail"] += 1
            else:
                raise ValueError("Unexpected two-choice transition")
    return tally


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return x


def measure(cases):
    positions = {
        "terminal": ((0, 3), (1, 3), (2, 3)),
        "adjacent_terminal": ((2, 3),),
        "adjacent_middle": ((1, 2),),
        # Descriptive follow-up to the registered terminal and adjacent comparisons.
        "first_second": ((0, 1),),
        "first_third": ((0, 2),),
        "first_fourth": ((0, 3),),
        "second_fourth": ((1, 3),),
    }
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    tables_by_arm = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    forms_by_arm = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for t in BANK.values():
        table, actions = t["id"], t["rows"]
        for position, ij in positions.items():
            for a, b, arm in unique_edges(actions, ij):
                for kind in ("source", "faithful"):
                    form = f"{kind}_train{1 + t['menu'] % 2}"
                    for op in OPS:
                        stage = op if op in ("pre", "noop") else "set"
                        counts = score_edge(cases[table, form, op, a], cases[table, form, op, b],
                                            actions[a[-1]], actions[b[-1]])
                        totals[stage][position][arm].update(counts)
                        if position == "terminal":
                            tables_by_arm[stage][table][arm].update(counts)
                            forms_by_arm[stage][kind][arm].update(counts)
    for stage, per_position in totals.items():
        for position, per_arm in per_position.items():
            keep, switch = per_arm["keep"], per_arm["switch"]
            scale = 4 if stage == "set" else 1
            k_expected = 384 * scale if position == "terminal" else 128 * scale
            if keep["edges"] != k_expected or switch["edges"] != 2 * keep["edges"]:
                raise ValueError("Wrong number of matched interventions")
            # A fixed adjacent position puts an order in only one arm. Regularity
            # holds when the terminal row can exchange with all three partners.
            if position == "terminal" and switch["wrong_endpoints"] != 2 * keep["wrong_endpoints"]:
                raise ValueError("The regular graphs must give the same marginal name error rate")
    return clean(totals), clean(tables_by_arm), clean(forms_by_arm)


def effect(groups):
    return (groups["switch"]["flips"] / groups["switch"]["name_pairs"]
            - groups["keep"]["flips"] / groups["keep"]["name_pairs"])


def assess(path):
    cases, statistics = load(path)
    totals, detail, forms = measure(cases)
    focus = totals["set"]
    table_effects = {k: effect(v) for k, v in detail["set"].items()}
    family_effects = {k: effect(v) for k, v in forms["set"].items()}
    delta = effect(focus["terminal"])
    positive = sum(v > 0 for v in table_effects.values())
    return dict(predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                checked=statistics, by_stage=totals, by_table=detail, by_family=forms,
                registered=dict(targeted_flip_risk_difference=delta, positive_tables=positive,
                                family_differences=family_effects, passes=delta >= .10 and positive >= 12
                                and all(v > 0 for v in family_effects.values())),
                matched_adjacent_difference_of_differences=effect(focus["adjacent_terminal"])
                - effect(focus["adjacent_middle"]))


def compare_primary(audit, other):
    if audit["predictions_sha256"] != other["predictions_sha256"]:
        raise ValueError("Scorers used different predictions")
    mapping = {
        "edges": "edge_units", "name_pairs": "name_instances", "flips": "name_changed",
        "strict_composed": "strict_composed", "strict_direct": "strict_direct",
        "wrong_endpoints": "target_name_wrong", "directed_correct_origins": "reference_name_correct",
        "directed_correct_to_wrong": "correct_to_wrong",
    }
    primary = other["comparisons"]["primary"]
    checks = 0
    for stage, block in audit["by_stage"].items():
        groups = [(block["terminal"], primary[stage]["overall"]["all"])]
        for subset in ("by_table", "by_family"):
            for label, tally in audit[subset][stage].items():
                groups.append((tally, primary[stage][subset][label]))
        for first, second in groups:
            for arm in ("keep", "switch"):
                for ours, theirs in mapping.items():
                    if first[arm].get(ours, 0) != second[arm].get(theirs, 0):
                        raise ValueError(f"Primary counts disagree for {stage}/{arm}/{ours}")
                    checks += 1
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--against", type=Path, help="Verify all primary table and form counts")
    args = p.parse_args()
    result = assess(args.predictions)
    if args.against:
        result["independent_checks"] = compare_primary(result, json.loads(args.against.read_bytes()))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
