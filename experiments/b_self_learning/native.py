"""Test self-labels and within-pair state collisions on archived same-midpoint reports."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha1, sha256
from io import BytesIO
import json
from math import exp, isfinite
from pathlib import Path
from random import Random
import tarfile

ARCHIVE = "e13621ef0ea4dd076616a0a18568c4b4c7cb1dd8503648ce7c123056e206e0a4"
GIT_BLOB = "d4d483ae258f25faa26164cc1ccb766a23cbb5db"
ARMS = ("baseline", "default_name", "role_fields", "table_fields", "menu_01", "menu_10")
ORDERS = ("default_first", "default_last")
SPLITS = ("initial", "acquisition", "final")
SUPPORT = ((3, 12), (5, 10), (6, 9), (3, 12))
ALL_MASKS = ((3, 12), (5, 10), (6, 9))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_archive(path):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == ARCHIVE, "Unexpected archive SHA-256")
    git_blob = sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
    require(git_blob == GIT_BLOB, "Unexpected archive Git blob")
    with tarfile.open(fileobj=BytesIO(payload), mode="r:gz") as tar:
        def read(name, expected=None):
            raw = tar.extractfile(name).read()
            if expected is not None:
                require(sha256(raw).hexdigest() == expected, "Hash mismatch in " + name)
            return json.loads(raw)

        bank = read("bank/index.json", read("bank/complete.json")["index_sha256"])
        index = read("run/index.json", read("run/capture-complete.json")["index_sha256"])
        scores = read("run/result.json", read("verification.json")["result_sha"])["cells"]
    return bank, index, scores


def parse_name(text, options):
    folded = [name.casefold() for name in options]
    key = text.strip().casefold()
    return folded.index(key) if key in folded else None


def predicted(margin):
    return None if margin == 0 else int(margin > 0)


@dataclass(frozen=True)
class View:
    menu: int
    table: str
    group: str
    member: int  # Supplied grouping key. Not an input feature or a pseudo-label.
    order: str
    x: float
    names: tuple
    reports: dict

    @property
    def label(self):
        a, b = self.names
        return a if a == b else None


def collect(bank, index, scores):
    captures = {(r["id"], r["arm"]): r for r in index}
    cells = {(r["id"], r["arm"]): r for r in scores}
    require(len(bank) == 384 == len({r["id"] for r in bank}), "Incomplete bank")
    require(len(captures) == len(index) == len(cells) == len(scores) == 2304, "Unmatched captures")
    grouped = defaultdict(dict)
    reference_rows = {}
    for b in bank:
        gid = b["group_id"]
        layout = (b["options"], b["rows"], b["display"])
        require(reference_rows.setdefault(gid, layout) == layout, "Opposed group changed rows or display")
        reports = {}
        names = []
        rid = b["id"]
        for arm in ARMS:
            capture, cell = captures[rid, arm], cells[rid, arm]
            require(capture["z1_sha"] == capture["decoder_input_sha"] == b["z1_sha"], "Unequal forks")
            require(capture["zb2_sha"] == cell["zb2_sha"], "Post-edit hash mismatch")
            require(isfinite(cell["margin"]) and predicted(cell["margin"]) == cell["reader"], "Bad margin")
            require(all(cell[k] == b[k] for k in ("group_id", "table_id", "menu", "donor", "order")),
                    "Presentation mismatch")
            text = capture["report"]["text"]
            reports[arm] = (text, capture["encoded_report_sha"], capture["zb2_sha"])
            if arm in ("menu_01", "menu_10"):
                label = parse_name(text, b["options"])
                require(label == cell["report_default"], "Parser does not reproduce archived name")
                names.append(label)
        view = View(b["menu"], b["table_id"], gid, b["donor"], b["order"],
                    cells[rid, "baseline"]["margin"], tuple(names), reports)
        grouped[gid][view.member, view.order] = view
    require(len(grouped) == 96 and all(len(g) == 4 for g in grouped.values()), "Incomplete groups")
    return grouped


def is_eligible(group):
    labels = [[group[d, order].label for order in ORDERS] for d in (0, 1)]
    return (all(a is not None and a == b for a, b in labels)
            and labels[0][0] != labels[1][0])


def assignment_split(view):
    mask = int(view.table.rsplit("-", 1)[1])
    partitions = [SUPPORT[view.menu]] + [p for p in ALL_MASKS if p != SUPPORT[view.menu]]
    return next(s for s, p in zip(SPLITS, partitions) if mask in p)


def collision_audit(groups):
    result = {}
    for arm in (*ARMS, "both_candidate_queries"):
        keys = ("menu_01", "menu_10") if arm == "both_candidate_queries" else (arm,)
        full = {}
        pair_sets = {}
        for column, stage in enumerate(("emitted_text", "reencoded_state", "updated_state")):
            blocked = []
            for gid, group in sorted(groups.items()):
                for order in ORDERS:
                    pair = [group[d, order] for d in (0, 1)]
                    values = [tuple(v.reports[k][column] for k in keys) for v in pair]
                    if values[0] == values[1]:
                        blocked.append([gid, order])
            bad_groups = {gid for gid, _ in blocked}
            bad_tables = {groups[gid][0, ORDERS[0]].table for gid in bad_groups}
            signature = tuple(map(tuple, blocked))
            pair_sets.setdefault(signature, []).append(stage)
            full[stage] = dict(colliding_opposed_pairs=len(blocked), opposed_pairs=192,
                               group_ceiling=96-len(bad_groups), table_ceiling=24-len(bad_tables),
                               blocked_pair_set=list(pair_sets).index(signature))
        full["pair_sets"] = [{"pairs": pairs, "stages": stages} for pairs, stages in pair_sets.items()]
        result[arm] = full
    return result


def score(groups, predictor):
    complete = defaultdict(list)
    correct = pairs = whole_groups = 0
    for group in groups.values():
        by_order = []
        for order in ORDERS:
            hits = [predictor(group[m, order]) == m for m in (0, 1)]
            correct += sum(hits)
            pairs += all(hits)
            by_order.append(all(hits))
        whole_groups += all(by_order)
        complete[group[0, ORDERS[0]].table].append(all(by_order))
    strict = sorted(table for table, values in complete.items() if all(values))
    return dict(singles=[correct, 4*len(groups)], opposed_pairs=[pairs, 2*len(groups)],
                whole_displays=[whole_groups, len(groups)], strict_tables=[len(strict), len(complete)],
                strict_table_ids=strict)


def learn(groups, partitions, pool):
    initial = partitions["initial"]
    initial_labels = pool["initial"]
    acquisition = pool["acquisition"]
    if any(not initial_labels[m] for m in range(4)):
        return {"stop": "insufficient_initial_groups", "external_reader_steps": 0}
    scales = {m: max(1., max(abs(v.x) for g in initial.values() for v in g.values() if v.menu == m))
              for m in range(4)}

    def logit(weights, v):
        slope, bias = weights[v.menu]
        return slope * v.x / scales[v.menu] + bias

    def update(weights, selected):
        new = dict(weights)
        for menu, gid in selected.items():
            slope, bias = weights[menu]
            grad_slope = grad_bias = 0.
            for v in groups[gid].values():
                error = 1. / (1. + exp(-logit(weights, v))) - v.label
                grad_bias += error / 4.
                grad_slope += error * v.x / scales[menu] / 4.
            new[menu] = (slope-grad_slope, bias-grad_bias)
        return new

    def evaluate(weights):
        return {s: score(partitions[s], lambda v: predicted(logit(weights, v))) for s in ("initial", "final")}

    selected = {m: min(initial_labels[m]) for m in range(4)}
    warm = update({m: (1., 0.) for m in range(4)}, selected)
    outcome = dict(initial_units=selected, initial_weights=warm, starting=evaluate(warm),
                   external_reader_steps=1)
    if any(len(acquisition[m]) < 2 for m in range(4)):
        return dict(outcome, stop="insufficient_acquisition_choice")
    rng = Random(20261203)
    random = {m: rng.choice(sorted(acquisition[m])) for m in range(4)}
    active = {m: min(acquisition[m], key=lambda gid: (
        sum(abs(logit(warm, v)) for v in groups[gid].values()) / 4., gid)) for m in range(4)}
    for name, selection in (("active", active), ("random", random)):
        updated = update(warm, selection)
        result = evaluate(updated)
        for split in result:
            before = set(outcome["starting"][split]["strict_table_ids"])
            after = set(result[split]["strict_table_ids"])
            result[split]["paired_tables"] = dict(retained=sorted(after & before), gained=sorted(after-before),
                                                  lost=sorted(before-after))
        outcome[name] = dict(units=selection, weights=updated, scores=result, added_steps=1)
    return dict(outcome, stop=None)


def study(path):
    bank, index, scores = read_archive(path)
    groups = collect(bank, index, scores)
    source_pairs = defaultdict(dict)
    for row in bank:
        source_pairs[row["group_id"], row["order"]][row["donor"]] = row
    input_control = {
        stage: sum(pair[0][stage] == pair[1][stage] for pair in source_pairs.values())
        for stage in ("z1_sha", "z2_sha", "direct_pred")
    }
    parts = {s: {} for s in SPLITS}
    eligible = {s: {m: [] for m in range(4)} for s in SPLITS}
    for gid, group in sorted(groups.items()):
        first = group[0, ORDERS[0]]
        split = assignment_split(first)
        parts[split][gid] = group
        if is_eligible(group):
            eligible[split][first.menu].append(gid)
    require(all(len(x) == 32 and len({g[0, ORDERS[0]].table for g in x.values()}) == 8
                for x in parts.values()), "Bad split")
    learned = learn(groups, parts, eligible)
    audit = {}
    for split, cell in {**parts, "all": groups}.items():
        views = [v for group in cell.values() for v in group.values()]
        agreed = [v for v in views if v.label is not None]
        admitted = [g for g in cell.values() if is_eligible(g)]
        clause_counts = {}
        donor_counts = {}
        both_available = {}
        for i, prompt in enumerate(("menu_01", "menu_10", "agreed_views")):
            def label(v):
                return v.label if i == 2 else v.names[i]
            clause = [(label(g[d, ORDERS[0]]), label(g[d, ORDERS[1]])) for g in cell.values() for d in (0, 1)]
            opposed = [(label(g[0, o]), label(g[1, o])) for g in cell.values() for o in ORDERS]
            clause_counts[prompt] = [sum(x is not None and x == y for x,y in clause), len(clause)]
            both_available[prompt] = sum(x is not None and y is not None for x, y in opposed)
            donor_counts[prompt] = [sum(x is not None and y is not None and x != y for x,y in opposed), len(opposed)]
        audit[split] = dict(presentations=len(views), agreeing=len(agreed),
                            agreed_correct=sum(v.label == v.member for v in agreed),
                            clause_stable=clause_counts, opposed_names=donor_counts,
                            opposed_pairs_both_available=both_available,
                            four_views_agree=sum(all(v.label is not None for v in g.values()) for g in cell.values()),
                            consistent_for_both_donors=sum(all(g[d, ORDERS[0]].label is not None and
                                g[d, ORDERS[0]].label == g[d, ORDERS[1]].label for d in (0,1)) for g in cell.values()),
                            admitted_groups=len(admitted), groups=len(cell),
                            admitted_correct_groups=sum(g[0, ORDERS[0]].label == 0 for g in admitted),
                            original_B=score(cell,lambda v: predicted(v.x)))
    return dict(protocol="97cbd2d04f52bcaedf7e507edf605502a2509617",archive_sha256=ARCHIVE,
                archive_git_blob=GIT_BLOB,gemma_training_steps=0,new_gemma_generations=0,
                audit=audit,admitted_by_menu=eligible,
                split_tables={s: sorted({g[0, ORDERS[0]].table for g in gs.values()}) for s,gs in parts.items()},
                learning=learned,collisions=collision_audit(groups),
                descriptive_direct_control=input_control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("result", type=Path)
    args = cli.parse_args()
    out = study(args.archive)
    args.result.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"learning":out["learning"],"audit":out["audit"]["all"]}))
