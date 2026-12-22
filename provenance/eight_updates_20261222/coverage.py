"""Descriptive coverage for the same table and edit under both role-clause orders."""

from collections import Counter, defaultdict

from experiments.relay_distillation.eight_panel import HERE, PANELS, read, require
from .tables import export


def coverage(stage):
    cells = defaultdict(dict)
    for block in PANELS[stage]:
        for e in read(HERE / block / "qualified.json")["endpoints"]:
            key = e["table"], e["op"]
            hits = sum(e["donor_hits"])
            require(e["clause"] not in cells[key] and e["eligible"] == (hits == 16), key)
            cells[key][e["clause"]] = hits
    require(all(set(v) == {0, 1} for v in cells.values()), "Missing clause")
    matched = Counter((v[0] == 16, v[1] == 16) for v in cells.values())
    for clause in (0, 1):
        count = Counter()
        for (table, _), v in cells.items():
            count[table] += int(v[clause] == 16)
        hist = Counter(count.values())
        require(len(count) * 4 == len(cells), "Four edits per table")
        units = sum(n * (n - 1) for n in count.values())
        yield dict(panel=stage, default="first" if clause == 0 else "last",
                   tables=len(count), questions=16*len(cells), hits=sum(v[clause] for v in cells.values()),
                   endpoints=len(cells), eligible=sum(count.values()),
                   also_passed_other_order=matched[True, True], **{f"tables_with_{k}": hist[k] for k in range(5)},
                   usable=len(count)-hist[0]-hist[1], directions=units)


if __name__ == "__main__":
    data = [r for stage in PANELS for r in coverage(stage)]
    export("clause_coverage", data)
    for row in data:
        print(row)
