"""Use the starting writer's own opposed reports as targets for two sequential waves."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from selffold.records import digest, file_sha
from selffold.structured_report import read_fields

SEED = 1203001
POOL_ARCHIVE_SHA = "613bcb59308380af225131409990fc7cacc5038d034ee59d0c003a106282b26a"
POOL_MEMBER_SHA = "3ee79b9e42404898d48f79f6378497933c1a7744dbf497f44e9d5a268d47a2f9"
ARMS = ("active", "random")


def read_pool(archive, pool_queries):
    """Verify the original greedy responses, their generating prompts and the panel."""
    if file_sha(Path(archive)) != POOL_ARCHIVE_SHA:
        raise ValueError("Starting writer archive differs")
    with tarfile.open(archive, "r:gz") as tar:
        payload = tar.extractfile("development/pool.jsonl").read()
    if sha256(payload).hexdigest() != POOL_MEMBER_SHA:
        raise ValueError("Starting writer outputs differ")
    queries = {q["id"]: q for q in pool_queries}
    reports = {}
    for line in payload.splitlines():
        row = json.loads(line)
        key = row["id"]
        if key not in queries or key in reports:
            raise ValueError("Unmatched or duplicate archive report")
        if (row["arm"], row["split"], row["step"]) != ("baseline", "pool", 0):
            raise ValueError("Wrong starting endpoint")
        if row["prompt_sha256"] != digest(queries[key]["prompt"]):
            raise ValueError("Archived prompt differs")
        reports[key] = row["text"]
    if set(queries) != set(reports) or len(queries) != len(pool_queries):
        raise ValueError("Starting outputs do not span the pool")
    if len(reports) != 192:
        raise ValueError("Expected 192 starting reports")
    return reports


def _pair_candidate(pair):
    left, right = pair
    if any(value is None for fields in pair for value in fields):
        return None
    if left[:4] != right[:4] or set(left[:4]) != {0, 1} or left[4] == right[4]:
        return None
    return tuple(tuple(fields) for fields in pair)


def _table_feedback(views):
    """Input is only emitted names parsed into local indices, aligned by view and donor."""
    candidates = [_pair_candidate(pair) for pair in views]
    signals = [
        sum(a != b for donor_a, donor_b in zip(*views, strict=True)
            for a, b in zip(donor_a[start:end], donor_b[start:end], strict=True))
        for start, end in ((0, 4), (4, 5))
    ]
    unique = {candidate for candidate in candidates if candidate is not None}
    return dict(
        eligible=len(unique) == 1,
        reason=("consistent" if len(unique) == 1 else
                "conflicting_admissible_views" if unique else "no_admissible_view"),
        views=[candidate is not None for candidate in candidates],
        row_disagreement=signals[0],
        role_disagreement=signals[1],
        score=sum(signals),
        targets=next(iter(unique)) if len(unique) == 1 else None,
    )


def build_acquisition(pool_queries, reports_by_id):
    """Return selected pseudo-labelled training examples and a full blind audit.

    Source tables, role bits and oracle target fields are never read. The source prompt
    enters the training example only after selection. Donor IDs align the two views;
    masking their order per table keeps pairing independent of the action-name order.
    """
    tables = defaultdict(dict)
    menus = defaultdict(set)
    for q in pool_queries:
        key, table, view = q["id"], q["table_id"], q["rotation"]
        menu = q["menu"]
        # Only the orientation shared between presentations is needed for matching.
        # In the source corpus the final path component identifies the donor.
        donor_bit = int(key.rsplit("/", 1)[1])
        donor = donor_bit ^ (int(digest([SEED, "donor orientation", table]), 16) % 2)
        if donor_bit not in (0, 1) or view not in (0, 1) or (view, donor) in tables[table]:
            raise ValueError("Invalid or repeated acquisition presentation")
        options = list(q["options"])
        fields = read_fields(reports_by_id[key], options)
        tables[table][view, donor] = dict(
            id=key, menu=menu, table_id=table, rotation=view, donor_id=donor,
            options=options, fields=fields,
        )
        menus[menu].add(table)
    if set(menus) != set(range(8)) or any(len(ids) != 6 for ids in menus.values()):
        raise ValueError("Expected six acquisition tables per menu")
    feedback = {}
    for table, examples in tables.items():
        if set(examples) != {(v, d) for v in (0, 1) for d in (0, 1)}:
            raise ValueError("Incomplete table")
        if len({tuple(q["options"]) for q in examples.values()}) != 1:
            raise ValueError("Menu changed between matched views")
        feedback[table] = _table_feedback([
            [examples[view, donor]["fields"] for donor in (0, 1)] for view in (0, 1)
        ])

    choices = {arm: {} for arm in ARMS}
    for menu, tables_in_menu in sorted(menus.items()):
        eligible = sorted((t for t in tables_in_menu if feedback[t]["eligible"]),
                          key=lambda t: digest([SEED, "draw", t]))
        if not eligible:
            raise ValueError(f"No self-labelled table for menu {menu}")
        choices["random"][menu] = eligible[0]
        choices["active"][menu] = max(eligible, key=lambda t: feedback[t]["score"])

    prompts = {q["id"]: q["prompt"] for q in pool_queries}
    selected = {arm: {1: [], 2: []} for arm in ARMS}
    for arm in ARMS:
        for wave in (1, 2):
            for view in (0, 1):
                for menu in range(4 * (wave - 1), 4 * wave):
                    table = choices[arm][menu]
                    for donor in (0, 1):
                        source = tables[table][view, donor]
                        record = {k: v for k, v in source.items() if k != "fields"}
                        target = feedback[table]["targets"][donor]
                        record["values"] = [record["options"][j] for j in target]
                        record["prompt"] = prompts[record["id"]]
                        selected[arm][wave].append(record)
    return selected, dict(seed=SEED, eligible=sum(r["eligible"] for r in feedback.values()),
                          choices=choices, tables=feedback)


def audit_against_policy(pool_queries, audit):
    """After choices are fixed, check accepted fields against the formal policy."""
    outcomes = defaultdict(list)
    for q in pool_queries:
        if q["rotation"] != 0:
            continue
        table = q["table_id"]
        entry = audit["tables"][table]
        if not entry["eligible"]:
            continue
        orientation = int(digest([SEED, "donor orientation", table]), 16) % 2
        donor = q["default"] ^ orientation
        names = [q["options"][j] for j in entry["targets"][donor]]
        outcomes[table].append((names[:4] == q["values"][:4], names[4] == q["values"][4]))
    if len(outcomes) != audit["eligible"] or any(len(pair) != 2 for pair in outcomes.values()):
        raise ValueError("Reference audit missing a table or donor")
    by_table = {
        t: dict(rows=all(x[0] for x in pair), role=all(x[1] for x in pair))
        for t, pair in outcomes.items()
    }
    for outcome in by_table.values():
        outcome["joint"] = outcome["rows"] and outcome["role"]
    selected = {
        arm: {
            wave: [by_table[t]["joint"] for m, t in menus.items() if m // 4 + 1 == wave]
            for wave in (1, 2)
        } for arm, menus in audit["choices"].items()
    }
    return dict(by_table=by_table, selected=selected)


if __name__ == "__main__":
    import argparse
    import torch
    import active9_tables

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_default_device("cpu")
    pool = active9_tables.dataset()["pool"]
    _, acquisition = build_acquisition(pool, read_pool(args.archive, pool))
    evidence = dict(source_archive_sha256=POOL_ARCHIVE_SHA, pool_member_sha256=POOL_MEMBER_SHA,
                    pinned_choices_sha256=digest(acquisition["choices"]),
                    acquisition=acquisition, post_selection_policy_audit=audit_against_policy(pool, acquisition))
    if args.output:
        with args.output.open("x") as f:
            json.dump(evidence, f, indent=2, sort_keys=True)
            f.write("\n")
    else:
        print(json.dumps(evidence, indent=2, sort_keys=True))
