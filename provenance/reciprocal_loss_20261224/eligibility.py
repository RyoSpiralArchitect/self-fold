"""Independently reconstruct eligibility from the printed policies, questions and A/B logits."""

from collections import Counter, defaultdict
from itertools import permutations, combinations

from provenance.active_edit_20261217.audit import actions, policy, read, records
from .tables import FRESH, HERE, export, groups, require


def reconstruct(path):
    bank = read(path / "candidates.json")["cases"]
    by_id = {c["id"]: c for c in bank}
    require(len(bank) == len(by_id) == 96, "Incomplete qualification inputs")
    require(len({x["menu"] for x in bank}) == 4 and len({x["table"] for x in bank}) == 24,
            "Four nouns and six masks")
    answers = defaultdict(dict)
    for row in records(path / "qualification"):
        case = by_id[row["id"]]
        require(row["text_sha256"] == case["text_sha256"] and row["menu_order"] == case["menu_order"] == 0
                and case["display"] == [2, 0, 1, 3] and row["partner_id"] == case["partner_id"]
                and case["mask"] == sum(v << i for i, v in enumerate(case["rows"])), case["id"])
        original, default = policy(case)
        for edit in range(4):
            key = case["table"], case["clause"], edit
            require(case["donor"] not in answers[key], "Repeated donor")
            choice = actions(case, row["cells"][f"set{edit}"])
            hits = sum(x == (default if i == edit else original[i])
                       for i, pair in enumerate(choice) for x in pair)
            answers[key][case["donor"]] = (case["id"], hits)
    require(len(answers) == 192 and all(set(q) == {0, 1} for q in answers.values()), "Missing endpoint")
    ledger = read(path / "qualified.json")
    endpoints = ledger["endpoints"]
    allowed = defaultdict(list)
    seen = set()
    for item in endpoints:
        t, c, e = item["table"], item["clause"], int(item["op"][-1])
        k = t, c, e
        ids, hits = zip(*(answers[k][d] for d in (0, 1)), strict=True)
        require(k not in seen and list(ids) == item["donor_ids"] and list(hits) == item["donor_hits"]
                and (sum(hits) == 16) == item["eligible"], k)
        seen.add(k)
        if sum(hits) == 16:
            allowed[t, c].append(e)
    require(seen == answers.keys(), "Coverage")
    expected = {(t, c, i, j) for (t, c), edits in allowed.items() for i, j in permutations(edits, 2)}
    observed = {(u["table"], u["clause"], int(u["recipient_op"][-1]), int(u["source_op"][-1]))
                for u in ledger["units"]}
    require(expected == observed and len(expected) == len(ledger["units"]), "Both directions required")
    detail = []
    for t, c in sorted({k[:2] for k in answers}):
        ref = by_id[answers[t, c, 0][0][0]]
        edits = sorted(allowed[t, c])
        counts = [sum(answers[t, c, e][d][1] for d in (0, 1)) for e in range(4)]
        detail.append(dict(block=path.name, table=t, noun=ref["menu"], mask=ref["mask"], clause=c,
                           default="last" if c else "first", **{f"hits{e}": n for e, n in enumerate(counts)},
                           eligible=len(edits), rows=" ".join(map(str, edits)),
                           pairs=len(edits)*(len(edits)-1)//2, directions=len(edits)*(len(edits)-1)))
    return detail, by_id, expected


def summary(panel, rows):
    def stats(kind, label, data, row=None):
        endpoints = range(4) if row is None else (row,)
        # For a single row count moves into that row. Otherwise count both directions once.
        counts = {(x["table"], x["clause"], i): x[f"hits{i}"] for x in data for i in endpoints}
        actual = sum(v == 16 for v in counts.values())
        matches = sum(v == 16 and counts.get((t, 1-c, i)) == 16 for (t, c, i), v in counts.items())
        possible = len(counts)*3
        number = [x["directions"] if row is None else (x["eligible"]-1 if x[f"hits{row}"] == 16 else 0)
                  for x in data]
        kept = [x for x, n in zip(data, number, strict=True) if n]
        return dict(panel=panel, group=kind, level=label, tables=len({x["table"] for x in data}),
                    table_orders=len(data), hits=sum(counts.values()), questions=len(counts)*16,
                    eligible=actual, endpoints=len(counts), also_eligible_other_clause=matches if kind != "clause" else "",
                    usable_nouns=len({x["noun"] for x in kept}), usable_tables=len({x["table"] for x in kept}),
                    usable_orders=len(kept), qualified_directions=sum(number), possible_directions=possible)

    yield stats("panel", "all", rows)
    for field in ("clause", "mask", "noun", "block"):
        for key, group in groups(rows, lambda r: r[field]):
            yield stats(field, key, group)
    for i in range(4):
        yield stats("destination", i, rows, row=i)


def run():
    details, coverage, counts = [], [], []
    names = set()
    for panel in FRESH:
        data = [dict(panel=panel, **r) for b in range(1, 13)
                for r in reconstruct(HERE / f"{panel}{b}")[0]]
        nouns = {r["noun"] for r in data}
        require(len(nouns) == 48 and not names & nouns and len(data) == 576, "Panel overlap")
        names.update(nouns)
        details.extend(data)
        coverage.extend(summary(panel, data))
        for k, chunk in groups(data, lambda r: r["clause"]):
            hist = Counter(r["eligible"] for r in chunk)
            pairs = Counter((i, j) for r in chunk for i, j in combinations(map(int, r["rows"].split()), 2))
            counts.append(dict(panel=panel, clause=k, **{f"edits_{i}": hist[i] for i in range(5)},
                               **{f"pair_{i}_{j}": pairs[i, j] for i, j in combinations(range(4), 2)}))
    export("table_support.csv", details)
    export("coverage.csv", coverage)
    export("pair_support.csv", counts)
    for r in coverage:
        if r["group"] in ("panel", "clause"):
            print(r["panel"], r["group"], r["level"], "tables", r["usable_tables"],
                  "edits", r["eligible"], "directions", r["qualified_directions"])


if __name__ == "__main__":
    run()
