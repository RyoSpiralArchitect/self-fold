"""Additional descriptive split after seeing the draws, before inspection and Field.

Keep the four Cedar fits containing the middle address pair separate from
the four other Cedar fits. No assignment is changed by this analysis.
"""

from collections import Counter
import json

from .depth import FITS, HERE, STEPS, grid, read_csv, require
from .tables import export


def groups(exposure):
    seen = Counter()
    for r in exposure:
        if {r["origin"], r["destination"]} == {"set1", "set2"}:
            seen[f"{r['pool']}_{r['seed']}_uniform", r["destination"]] += 1
    bank = {k: [] for k in ("cedar_included", "cedar_absent", "other_absent")}
    for fit in FITS:
        n = seen[fit, "set1"]
        require(seen[fit, "set2"] == n, "Unpaired training exposure")
        if fit.startswith("cedar_"):
            require(n in (0, 2), "Unexpected exposure")
            bank["cedar_included" if n else "cedar_absent"].append(fit)
        else:
            require(n == 0, "Outside Cedar")
            bank["other_absent"].append(fit)
    require([len(v) for v in bank.values()] == [4, 4, 16], "Different groups")
    return bank


def trajectory(ids, cells, bank):
    # x receives the OFF/ON destination. y is the reverse move.
    pairs = [(key, ids[t, c, j, i]) for (t, c, i, j), key in ids.items() if (i, j) == ("set2", "set1")]
    for name, fits in bank.items():
        for step in (0, *STEPS):
            def checkpoint(m):
                return "copy" if not step else f"{m}_s{step}"

            rows = [(cells[x][checkpoint(m)], cells[y][checkpoint(m)]) for m in fits for x, y in pairs]
            yield dict(group=name, step=step, fits=len(fits), pairs=len(pairs), observations=len(rows),
                       to_off_on=sum(a.full for a, _ in rows), to_on_off=sum(b.full for _, b in rows),
                       both=sum(a.full and b.full for a, b in rows),
                       lost_to_off_on=sum(a.new_loss for a, _ in rows), lost_to_on_off=sum(b.new_loss for _, b in rows))


def verify(table, matched):
    for k in STEPS:
        sample = [r for r in table if r["step"] == k]
        ref = [r for r in matched if r["group"] == "all" and r["x"] == "set1" and r["y"] == "set2"
               and k in (int(r["before"]), int(r["after"]))]
        require(bool(ref) == bool(sample[0]["pairs"]), "Missing reciprocal rows")
        for r in ref:
            when = "before" if int(r["before"]) == k else "after"
            for item, prefix in (("to_off_on", "to_x_"), ("to_on_off", "to_y_"), ("both", "both_")):
                require(sum(d[item] for d in sample) == int(r[prefix + when]), "Totals do not match")


if __name__ == "__main__":
    n = json.loads((HERE / "result.json").read_bytes())["coverage"]["test"]["directions"]
    ids, cells = grid(read_csv(HERE / "directions.csv"), n)
    data = list(trajectory(ids, cells, groups(read_csv(HERE / "exposure.csv"))))
    verify(data, read_csv(HERE / "reciprocal_depth.csv"))
    export("address_exposure", data)
    print("Paired opportunities per fit", data[0]["pairs"])
