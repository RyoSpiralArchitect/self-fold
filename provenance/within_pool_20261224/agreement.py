"""Compare inspection signals with later outcomes. No alternative fits are selected.

The primary policy counts all relation violations. Protected-row checks
are evaluated only as paired associations, on the same twelve draws.
The comparison never uses the size of a flag gap as a weight.
"""

from collections import Counter
from provenance.six_updates_20261222.depth import read_csv
from .audit import HERE, SEEDS, SIDES, check, read
from .tables import export

SIGNALS = ("flag", "split", "onset", "drift")
OUTCOMES = ("full2", "full6", "gain", "losses6", "fresh_losses")


def compare(x, y, smaller_is_better):
    """x counts warnings, y an outcome. Either sign can be compared without tie breaks."""
    warning_gap, outcome_gap = x[0]-x[1], y[0]-y[1]
    if not warning_gap:
        return "signal_tie"
    if not outcome_gap:
        return "outcome_tie"
    same_order = warning_gap * outcome_gap > 0
    return "agrees" if same_order == smaller_is_better else "disagrees"


def associations(data, follow, scores):
    for step in (1, 2):
        for signal in SIGNALS:
            for outcome in OUTCOMES:
                counts = Counter()
                for seed in SEEDS:
                    fits = [f"{p}_{seed}_uniform" for p in SIDES]
                    x = [int(data[step, f][signal]) for f in fits]
                    y = []
                    for fit in fits:
                        row = follow[fit]
                        v = dict(full2=int(row["start"]), full6=int(row["end"]), gain=int(row["gain"]),
                                 losses6=scores[fit+"_s6"]["losses"], fresh_losses=int(row["fresh"]))
                        y.append(v[outcome])
                    counts[compare(x, y, outcome in ("losses6", "fresh_losses"))] += 1
                check(sum(counts.values()) == len(SEEDS), "Paired prediction total")
                yield dict(step=step, signal=signal, outcome=outcome,
                           **{k: counts[k] for k in ("agrees", "outcome_tie", "disagrees", "signal_tie")})


def report():
    data = {(int(r["step"]), r["fit"]): r for r in read_csv(HERE / "signal_counts.csv") if r["panel"] == "glen"}
    held = read(HERE / "result.json")["future"]["paired"]
    follow = {f"{side}_{seed}_uniform": v[side+"6"] for seed, v in held.items() for side in SIDES}
    comparison = {(int(r["step"]), r["metric"]): r for r in read_csv(HERE / "prediction.csv")
                  if r["group"] == "all"}
    scores = read(HERE / "result.json")["candidates"]
    check(len(data) == 48 and len(follow) == 24, "Inspection and continuation sets")
    rows = list(associations(data, follow, scores))
    names = {"full2": "start", "full6": "end", "gain": "gain", "fresh_losses": "fresh"}
    for r in rows:
        if r["signal"] != "flag" or r["outcome"] not in names:
            continue
        ref = comparison[r["step"], names[r["outcome"]]]
        check([r[k] for k in ("agrees", "outcome_tie", "disagrees", "signal_tie")] ==
              [int(ref[k]) for k in ("win", "outcome_tie", "loss", "no_choice")], "Prediction mismatch")
    export("agreement", rows)
    return rows


if __name__ == "__main__":
    for row in report():
        if row["signal"] in ("flag", "drift") and row["outcome"] in ("full6", "gain", "fresh_losses"):
            print(row)
