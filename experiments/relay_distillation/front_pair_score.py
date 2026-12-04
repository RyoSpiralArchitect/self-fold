"""Score paired name-readout fits against the fixed, complementary-table development panel."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.relay_distillation.front_pair_schedule import DRAWS, swap_front
from experiments.relay_distillation.pilot_panel import tables
from experiments.relay_distillation.row_order_score import CELLS, OPS, ORDERS, forms

OLD_HASH = "cd6c2e7298ba8e55aecb680c4ce8bd9323ca2a9da249f42a5e0b4442589632da"
ARMS = ("front", "random", "front_unpaired", "random_unpaired")
STAGES = ("pre", "noop", "set")
FAMILIES = ("source", "faithful")


def order_edges(actions):
    if sorted(actions) != [0, 0, 1, 1]:
        raise ValueError("Each name must appear on two rows")
    return [(i, ORDERS.index(swap_front(p))) for i, p in enumerate(ORDERS)
            if p < swap_front(p) and actions[p[0]] != actions[p[1]]]


def read_margins(old_path, new_path):
    if sha256(old_path.read_bytes()).hexdigest() != OLD_HASH:
        raise ValueError("Frozen reference archive differs")
    bank = tables("train")
    groups = [(t["id"], form, op) for t in bank for form, op in product(forms(t), OPS)]
    positions = {(g, p, c): (i, j, k) for i, g in enumerate(groups)
                 for j, p in enumerate(ORDERS) for k, c in enumerate(CELLS)}
    shape = (len(groups), len(ORDERS), len(CELLS))
    reference = np.zeros((3, *shape), dtype=np.int8)
    predictions = np.zeros((len(ARMS), DRAWS, *shape), dtype=np.int8)
    filled = np.zeros(shape, dtype=bool)
    with gzip.open(old_path, "rt") as old, gzip.open(new_path, "rt") as new:
        for before, after in zip(old, new, strict=True):
            r, s = json.loads(before), json.loads(after)
            if any(s[k] != r[k] for k in ("menu", "index", "state_sha256")):
                raise ValueError("New and frozen predictions have different state identities")
            group = (r["table"], r["form"], r["op"])
            idx = positions[group, tuple(r["permutation"]), (r["clause"], r["donor"])]
            if filled[idx]:
                raise ValueError("Duplicate state")
            filled[idx] = True
            frozen = np.asarray([r["last_name"], r["last_default"], r["direct"]], dtype=float)
            margins = np.asarray([s[arm] for arm in ARMS], dtype=float)
            if margins.shape != (len(ARMS), DRAWS) or not np.isfinite(margins).all() or not np.isfinite(frozen).all():
                raise ValueError("Expected finite margins for every arm and draw")
            reference[(slice(None), *idx)] = np.sign(frozen)
            predictions[(slice(None), slice(None), *idx)] = np.sign(margins)
    if not filled.all():
        raise ValueError("Incomplete panel")
    actions = {t["id"]: t["rows"] for t in bank}
    edges = np.asarray([order_edges(actions[t]) for t, _, _ in groups])
    return groups, edges, reference, predictions


@dataclass
class Scores:
    counts: dict
    changes: np.ndarray
    strict: np.ndarray
    all24: np.ndarray

    def totals(self, mask):
        return {k: int(v[mask].sum()) for k, v in self.counts.items()}


def score(name, role, direct, edges):
    """One array row is a held table × input form × operation with 24 orders and four cells."""
    gold_default = np.asarray([2 * donor - 1 for clause, donor in CELLS])
    gold_role = np.asarray([2 * clause - 1 for clause, donor in CELLS])
    name_ok = name == gold_default * gold_role
    composed_ok = name * role == gold_default
    direct_ok = direct == gold_default
    unit = np.arange(len(name))[:, None]
    left, right = edges[..., 0], edges[..., 1]
    changes = name[unit, left] != name[unit, right]
    a, b = name_ok[unit, left], name_ok[unit, right]
    strict = (composed_ok[unit, left] & composed_ok[unit, right]).all(axis=-1)
    direct_strict = (direct_ok[unit, left] & direct_ok[unit, right]).all(axis=-1)
    all24 = composed_ok.all(axis=(1, 2))
    def count(flags):
        return flags.reshape(len(name), -1).sum(axis=1)
    def denom(n):
        return np.full(len(name), n, dtype=np.int64)
    counts = dict(
        states=denom(name.shape[1] * name.shape[2]), name_correct=count(name_ok),
        name_ties=count(name == 0), composed_correct=count(composed_ok),
        both_errors_cancelled=count(composed_ok & ~name_ok & (role != gold_role)),
        role_correct=count(role == gold_role), direct_correct=count(direct_ok),
        exchanges=denom(left.shape[1] * name.shape[2]), name_flips=count(changes),
        tie_either_end=count((name[unit, left] == 0) | (name[unit, right] == 0)),
        correct_to_wrong=count(a ^ b), correct_origins=count(a) + count(b),
        strict_edges=denom(left.shape[1]), strict_composed=count(strict), strict_direct=count(direct_strict),
        table_form_operations=denom(1), strict_all24=all24, direct_all24=direct_ok.all(axis=(1, 2)),
    )
    return Scores(counts, changes, strict, all24)


def changes(target, control, mask):
    def discordance(t, c):
        return {"gained": int((t[mask] & ~c[mask]).sum()),
                "lost": int((~t[mask] & c[mask]).sum())}
    # Desirable orientation throughout: a stable name and a correct composed default.
    return {"stable_name": discordance(~target.changes, ~control.changes),
            "strict_composed": discordance(target.strict, control.strict),
            "strict_all24": discordance(target.all24, control.all24)}


def primary_decision(contrasts, exchanges, edges, states):
    def gate(deltas, n, threshold):
        positive = sum(v > 0 for v in deltas)
        med = median(deltas)
        return dict(median_count=med, median_pp=100 * med / n, range_counts=[min(deltas), max(deltas)],
                    positive_draws=positive, threshold_pp=threshold,
                    passed=100 * med >= n * threshold and positive >= 6)
    flips = [v["flips_reduced"] for v in contrasts]
    strict = [v["strict_gained_net"] for v in contrasts]
    correct = [v["all24_single_composed_gain_net"] for v in contrasts]
    f, s = gate(flips, exchanges, 10), gate(strict, edges, 5)
    a = dict(sum_gain=sum(correct), sum_decisions=len(correct) * states,
             mean_gain_pp=100 * sum(correct) / (len(correct) * states), passed=sum(correct) >= 0)
    return dict(flip_reduction=f, strict_gain=s, accuracy_adequate=a,
                passed=f["passed"] and s["passed"] and a["passed"])


def analyze(old_path, new_path):
    groups, edges, (old_name, role, direct), predictions = read_margins(old_path, new_path)
    stage = np.array(["set" if op.startswith("set") else op for _, _, op in groups])
    family = np.array([form.split("_")[0] for _, form, _ in groups])
    table = np.array([tid for tid, _, _ in groups])
    post = stage == "set"
    table_ids = sorted(set(table.tolist()))

    def summarize(s):
        return {v: {"overall": s.totals(stage == v),
                    **{f: s.totals((stage == v) & (family == f)) for f in FAMILIES}} for v in STAGES}
    def by_table_post(s):
        return {k: [int(s.counts[k][post & (table == t)].sum()) for t in table_ids]
                for k in ("name_flips", "exchanges", "strict_composed", "strict_edges",
                          "composed_correct", "states", "strict_all24", "table_form_operations")}

    def all_four_edits(sc):
        strict_forms = {f: [bool(sc.all24[post & (family == f) & (table == t)].all()) for t in table_ids]
                        for f in FAMILIES}
        both = [a and b for a, b in zip(strict_forms["source"], strict_forms["faithful"], strict=True)]
        return dict(table_form_correct=sum(map(sum, strict_forms.values())), table_forms=2 * len(table_ids),
                    physical_table_correct=sum(both), physical_tables=len(table_ids),
                    table_flags_by_family=strict_forms)

    old = score(old_name, role, direct, edges)
    draws, contrasts = [], []
    supplement = dict(table_ids=table_ids, frozen_name=all_four_edits(old), draws=[])
    for d in range(DRAWS):
        arms = {arm: score(predictions[i, d], role, direct, edges) for i, arm in enumerate(ARMS)}
        supplement["draws"].append({arm: all_four_edits(sc) for arm, sc in arms.items()})
        a, b = arms["front"], arms["random"]
        target, control = a.totals(post), b.totals(post)
        contrast = dict(flips_reduced=control["name_flips"] - target["name_flips"],
                        strict_gained_net=target["strict_composed"] - control["strict_composed"],
                        all24_single_composed_gain_net=target["composed_correct"] - control["composed_correct"])
        contrasts.append(contrast)
        paired = {label: {v: changes(t, c, stage == v) for v in STAGES}
                  for label, t, c in (("front_vs_random", a, b), ("front_vs_old", a, old),
                                      ("random_vs_old", b, old))}
        draws.append(dict(draw=d, arms={arm: summarize(sc) for arm, sc in arms.items()},
                          post_by_table={arm: by_table_post(arms[arm]) for arm in ("front", "random")},
                          paired=paired, primary_contrast=contrast))
    counts = old.totals(post)
    if (counts["exchanges"], counts["strict_edges"], counts["states"], counts["table_form_operations"]) != (
            4096, 1024, 12288, 128):
        raise ValueError("Wrong primary support")
    result = dict(old_predictions_sha256=OLD_HASH, new_predictions_sha256=sha256(new_path.read_bytes()).hexdigest(),
                table_ids=table_ids, frozen_name=summarize(old), frozen_name_post_by_table=by_table_post(old),
                draws=draws, decision=primary_decision(contrasts, counts["exchanges"], counts["strict_edges"], counts["states"]))

    return result, supplement


def write_once(path, data):
    result = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != result:
        raise ValueError(f"Existing result differs at {path}")
    if not path.exists():
        path.write_text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-edits-output", type=Path, help="Descriptive all-edit strict totals")
    args = parser.parse_args()
    primary, supplement = analyze(args.old, args.new)
    write_once(args.output, primary)
    if args.all_edits_output:
        write_once(args.all_edits_output, supplement)
