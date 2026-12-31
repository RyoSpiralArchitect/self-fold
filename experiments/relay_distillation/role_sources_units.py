"""Score decisions by physical action, with both opposed donors always in a unit."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation.active_edit_panel import require

LABELS = tuple(r.read(r.PIN)["native"]["label_ids"])
NOUNS = tuple(noun for group in p.NOUNS.values() for noun in group.split())
HALF = {noun: 1 + (n >= 8) for n, noun in enumerate(NOUNS)}


def noun(key):
    return key[0].rsplit("-", 2)[1]


def strata(keys, *, omissions=False):
    keys = tuple(keys)
    yield "all", keys
    for c in p.ORDERS:
        yield f"clause{c}", tuple(k for k in keys if k[1] == c)
    for h in (1, 2):
        yield f"half{h}", tuple(k for k in keys if HALF[noun(k)] == h)
    for word in NOUNS:
        yield word, tuple(k for k in keys if noun(k) == word)
        if omissions:
            yield f"omit_{word}", tuple(k for k in keys if noun(k) != word)


@dataclass(frozen=True, slots=True)
class Result:
    target: bool
    protected: bool
    restored: bool
    remaining: bool
    target_hits: int
    protected_hits: int
    ties: int
    greedy_hits: int
    greedy_other: int
    destination: tuple
    original: int

    @property
    def complete(self):
        return self.target and self.protected

    def pattern(self):
        if None in self.destination:
            return "ties"
        if self.target:
            return "owner"
        if self.destination == (1, 1, 0, 0):
            return "inverse"
        if len(set(self.destination)) == 1:
            return "unchanged" if self.original == self.destination[0] else "opposite_initial"
        if self.destination in ((0, 1, 0, 1), (1, 0, 1, 0)):
            return "constant_label"
        return "mixed"


def score(votes, rows, j, i=None):
    """Two lists of eight triples in fixed donor order. A tie is never correct."""
    require(len(votes) == 2 and len(rows) == 4 and j in range(4)
            and (i is None or i in range(4) and i != j), "Invalid decision unit")
    choices = tuple(v.answers(data) for data in votes)
    target = tuple(ds[2*j + o] for ds in choices for o in p.ORDERS)
    hits = [0] * 4
    ties = greedy_hits = greedy_other = 0
    for d, row, order in product(p.ORDERS, range(4), p.ORDERS):
        k = 2*row + order
        expected = d if row == j else rows[row]
        hits[row] += choices[d][k] == expected
        ties += choices[d][k] is None
        greedy = votes[d][k][2]
        greedy_hits += greedy == LABELS[expected ^ order]
        greedy_other += greedy not in LABELS
    kept = sum(hits) - hits[j]
    return Result(hits[j] == 4, kept == 12, i is not None and hits[i] == 4,
                  all(hits[k] == 4 for k in range(4) if k not in (i, j)),
                  hits[j], kept, ties, greedy_hits, greedy_other, target, rows[j])


def total(items, *, move=False):
    data = list(items)
    numbers = ("complete", "target", "protected", "target_hits", "protected_hits", "ties",
               "greedy_hits", "greedy_other") + (("restored", "remaining") if move else ())
    result = {k: sum(getattr(x, k) for x in data) for k in numbers}
    patterns = Counter(x.pattern() for x in data)
    return dict(n=len(data), **result, greedy_complete=sum(x.greedy_hits == 16 for x in data),
                patterns=dict(sorted(patterns.items())))


def changes(left, right, keys, outcome="complete"):
    """Read from left to right. Preserve both directions of disagreement."""
    cells = Counter((getattr(left[k], outcome), getattr(right[k], outcome)) for k in keys)
    gains, losses = cells[False, True], cells[True, False]
    return dict(gained=gains, lost=losses, both=cells[True, True], neither=cells[False, False],
                net=gains-losses)


def compare(left, right, keys):
    return {measure: changes(left, right, keys, measure) for measure in ("complete", "target", "protected")}


def gate(joint, hidden, text, keys):
    """Confirm complete gains and protected nondecrease vs both controls at every locked scale."""
    keys = tuple(keys)
    groups = {name: subset for name, subset in strata(keys, omissions=True)
              if name == "all" or name.startswith(("clause", "omit_"))}
    decisions = {}
    for name, group in groups.items():
        relative = {source: compare(baseline, joint, group)
                    for source, baseline in (("hidden", hidden), ("text", text))}
        ok = bool(group) and all(delta["complete"]["net"] > 0 and delta["protected"]["net"] >= 0
                                 for delta in relative.values())
        decisions[name] = dict(n=len(group), passed=ok, **relative)
    return dict(passed=all(group["passed"] for group in decisions.values()), groups=decisions)


def three_way(joint, hidden, text, keys):
    """Counts keyed by complete flags in the order joint, hidden, text."""
    counts = Counter("".join(str(int(route[k].complete)) for route in (joint, hidden, text))
                     for k in keys)
    return {format(i, "03b"): counts[format(i, "03b")] for i in range(8)}


def qualification(panels):
    intact, eligible = {}, set()
    for block, panel in panels.items():
        records = v.intact_records(block)
        ledger = p.locked_ledger(block)
        for name, grid in p.tables(panel).items():
            for c, j in product(p.ORDERS, range(4)):
                scores = []
                for d in p.ORDERS:
                    rows = records[grid[c, d]["id"]][p.OPS[j]]["judgments"]
                    require([x["prompt_sha256"] for x in rows] == v.prompt_hashes(grid[c, d]),
                            "Unexpected qualification order")
                    scores.append([[x["a"], x["b"], x["greedy"]] for x in rows])
                intact[name, c, j] = score(scores, grid[c, 0]["rows"], j)
        eligible.update((u["table"], u["clause"], p.OPS.index(u["recipient_op"]),
                         p.OPS.index(u["source_op"])) for u in ledger["units"])
    computed = {(t, c, i, j) for t, c, i in intact if intact[t, c, i].complete
                for j in range(4) if i != j and intact[t, c, j].complete}
    require(len(intact) == 768 and computed == eligible, "Eligibility changed")
    return intact, eligible
