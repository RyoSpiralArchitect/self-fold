"""Which training examples did the 1-flag to 2-flag substitutions remove?"""

from collections import Counter
import csv

from experiments.relay_distillation.double_selection_panel import ACQUISITION, HERE, read, require
from experiments.relay_distillation.pilot_panel import WORLDS
from provenance.donor_selection_20261217.summaries import export


def substitutions():
    cases = {c["id"]: c for block in ACQUISITION for c in read(HERE / block / "candidates.json")["cases"]}
    with (HERE / "screen/pairs.csv").open(newline="") as stream:
        pairs = {r["key"]: r for r in csv.DictReader(stream)}
    with (HERE / "screen/slots.csv").open(newline="") as stream:
        slots = list(csv.DictReader(stream))
    for slot in slots:
        a, b = slot["either"], slot["both"]
        if a == b:
            continue
        x, y = [cases[k.split(":")[0]] for k in (a, b)]
        previous, current = [pairs[k] for k in (a, b)]
        require(previous["kind"] == current["kind"] == slot["kind"], "Unmatched rows")
        clause, i, j = (int(s[-1]) for s in slot["kind"].split("/"))
        require(x["clause"] == y["clause"] == clause and i < j, "Different clause or order")
        flags = ("low_to_high", "high_to_low")
        require(sum(previous[k] == "flagged" for k in flags) == 1 and
                all(current[k] == "flagged" for k in flags), "Unexpected substitution")
        old, new = (i, j) if previous[flags[0]] != "flagged" else (j, i)
        state = previous["low_to_high" if old < new else "high_to_low"]
        def layout(case):
            return "".join(str(v) for v in case["rows"])
        yield dict(pool=slot["pool"], seed=slot["seed"], slot=slot["slot"],
                   from_row=WORLDS[old], to_row=WORLDS[new], unflagged_result=state,
                   before=x["table"], after=y["table"],
                   same_names=int(x["options"] == y["options"]),
                   layout_before=layout(x), layout_after=layout(y),
                   same_layout=int(x["rows"] == y["rows"]),
                   before_same_switcher=int(x["rows"][i] == x["rows"][j]),
                   after_same_switcher=int(y["rows"][i] == y["rows"][j]))


if __name__ == "__main__":
    changes = list(substitutions())
    export(HERE / "substitutions.csv", changes)
    print("Both compared with Either", len(changes),
          "unchanged assignment", sum(c["same_layout"] for c in changes),
          "unchanged action names", sum(c["same_names"] for c in changes),
          "removed directions without a flag", dict(Counter(c["unflagged_result"] for c in changes)))
