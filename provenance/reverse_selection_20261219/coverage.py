"""Count every offered edit, including unused correct endpoints, by pool and role order."""

import argparse
from collections import Counter
from math import comb

from provenance.active_edit_20261217.audit import actions, check, policy, read
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE, POOLS, read_bank


def coverage(stage):
    cases, teachers, expected, eligible = read_bank(stage)
    pools = POOLS if stage == "screen" else ("coast", "ridge")
    blocks = 5 if stage == "screen" else 6
    inventory = {c["id"]: p for p in pools for b in range(1, blocks+1)
                 for c in read(HERE / f"{p}{b}" / "candidates.json")["cases"]}
    check(inventory.keys() == cases.keys(), stage)
    out = []
    for group in pools:
        local = [c for rid, c in cases.items() if inventory[rid] == group]
        for clause in (0, 1, None):
            chosen = [c for c in local if clause is None or c["clause"] == clause]
            hits, perfect = Counter(), Counter()
            names = {}
            for case in chosen:
                rows, default = policy(case)
                table = case["table"]
                names[table] = tuple(case["options"])
                for edit in range(4):
                    answers = actions(case, teachers[case["id"], edit])
                    hits[table, case["clause"], edit] += sum(
                        value == (default if r == edit else rows[r])
                        for r, pair in enumerate(answers) for value in pair)
            for (table, c, _), n in hits.items():
                if n == 16:
                    perfect[table, c] += 1
            by_row = Counter(r for (*_, r), n in hits.items() if n == 16)
            used = [(t, c) for (t, c), count in perfect.items() if count > 1]
            pairs = sum(comb(n, 2) for n in perfect.values())
            directions = [k for k, b in expected.items() if b.startswith(group) and (clause is None or k[1] == clause)]
            check(2*pairs == len(directions), group)
            out.append(dict(pool=group, clause="all" if clause is None else clause,
                            correct=sum(hits.values()), offered=16*len(hits), endpoints=len(hits),
                            perfect=sum(perfect.values()), tables=len(names),
                            usable_tables=len({t for t, _ in used}), usable_names=len({names[t] for t, _ in used}),
                            used_endpoints=sum(perfect[k] for k in used),
                            **{f"edit{r}": by_row[r] for r in range(4)},
                            **{f"sets_of_{n}": sum(v == n for v in perfect.values()) for n in (2, 3, 4)},
                            pairs=pairs, directions=len(directions)))
    overall = [r for r in out if r["clause"] == "all"]
    check(sum(r["perfect"] for r in overall) == eligible, "eligibility")
    check(sum(r["directions"] for r in overall) == len(expected), "directions")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "evaluate"))
    stage = cli.parse_args().stage
    panel = coverage(stage)
    export(HERE / f"{stage}_coverage.csv", panel)
    print("Verified", sum(r["directions"] for r in panel if r["clause"] == "all"), stage, "directions")
