"""Descriptive coverage for the same table and edit under both role-clause orders."""

from collections import Counter, defaultdict
import csv

from experiments.relay_distillation.within_panel import HERE, ACQUISITION, PANELS, read, require, prior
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


def noun_coverage():
    """Report the extent of modifier reuse, without reading any Vale outcomes."""
    names, opportunities = {}, {}
    previous = set()
    for stage, blocks in {"intake": ACQUISITION, **PANELS}.items():
        root = prior.HERE if stage == "intake" else HERE
        labels = {}
        usable = Counter()
        for block in blocks:
            bank = read(root / block / "candidates.json")["cases"]
            by_table = {}
            for c in bank:
                noun = c["menu"]
                adj = tuple(a.rsplit(" ", 1)[0] for a in c["options"])
                require(all(a.endswith(" " + noun) for a in c["options"]), noun)
                require(labels.setdefault(noun, adj) == adj, noun)
                require(by_table.setdefault(c["table"], noun) == noun, c["table"])
            for u in read(root / block / "qualified.json")["units"]:
                usable[by_table[u["table"]]] += 1
        require(not previous.intersection(labels), "Noun reused across panels")
        previous.update(labels)
        names[stage], opportunities[stage] = labels, usable

    with (HERE / "exposure.csv").open(newline="") as stream:
        training = Counter(names["intake"][r["noun"]] for r in csv.DictReader(stream))
    pool = Counter(names["intake"].values())
    inspected = Counter(names["inspect"].values())
    active = Counter()
    for noun, n in opportunities["inspect"].items():
        active[names["inspect"][noun]] += n
    for noun, pair in sorted(names["test"].items()):
        yield dict(noun=noun, first=pair[0], second=pair[1], training_pool_nouns=pool[pair],
                   training_slots=training[pair], inspection_pool_nouns=inspected[pair],
                   inspection_moves=active[pair], scoring_moves=opportunities["test"][noun])


if __name__ == "__main__":
    data = [r for stage in PANELS for r in coverage(stage)]
    export("clause_coverage", data)
    export("noun_coverage", noun_coverage())
    for row in data:
        print(row)
