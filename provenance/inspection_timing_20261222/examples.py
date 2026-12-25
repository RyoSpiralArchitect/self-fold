"""Readable, retrospective breakdowns of the registered decision. No selection inputs."""

from fractions import Fraction as Q
from statistics import mean

from provenance.active_edit_20261217.audit import actions, policy
from provenance.donor_selection_20261217.audit import unit_id
from .audit import FITS, HERE, K, POOLS, SEEDS, check, paired, read
from .tables import export


def fixed_groups(result):
    for t in (1, 2, 6, 8):
        for p in POOLS:
            counts = [result["candidates"][f"{p}_{s}_uniform_s{t}"] for s in SEEDS]
            scores = {k: mean(Q(x[k]) for x in counts) for k in K}
            yield dict(pool=p, step=t, **scores)


def silent_case(result):
    """Show every checkpoint of the only complete relation check that missed a failure."""
    misses = result["audit"]["misses"]
    check(len(misses) == 1, "Named example no longer unique")
    event = misses[0]
    family, _ = event["fit"].rsplit("_s", 1)
    check(family in FITS, family)
    for key, pair, _ in paired("evaluate", ["copy", *result["candidates"]]):
        if unit_id(key) != event["direction"]:
            continue
        i, j = key[-2:]
        for t in (0, 1, 2, 6, 8):
            label = f"{family}_s{t}" if t else "copy"
            for c, row in pair:
                initial, default = policy(c)
                votes = actions(c, row["cells"][label])
                for r in range(4):
                    yield dict(direction=event["direction"], fit=label, donor=c["donor"], row=r,
                               role="destination" if r == j else "origin" if r == i else "other",
                               expected=default if r == j else initial[r],
                               order0=votes[r][0], order1=votes[r][1])
        return
    raise ValueError("Missing case")


def switches(result):
    early, late = (read(HERE / f"look{t}/decision.json")["choices"] for t in (1, 2))
    for seed in map(str, SEEDS):
        a, b = early[seed], late[seed]
        check(len(a["tied"]) == len(b["tied"]) == 1, "Cannot use fixed choices for tied minima")
        start = result["paired"][seed]
        left, right = Q(start["early2"]["full"]), Q(start["late2"]["full"])
        end_a, end_b = Q(start["early6"]["full"]), Q(start["late6"]["full"])
        change = (end_b-right) - (end_a-left)
        check(change == Q(result["growth"]["late6-early6"]["differences"][seed]["full"]), seed)
        yield dict(seed=seed, early=a["winner"], late=b["winner"], switched=int(a["winner"] != b["winner"]),
                   early_start=left, late_start=right, early_end=end_a, late_end=end_b,
                   initial_lead=right-left, extra_growth=change, final_lead=end_b-end_a)


if __name__ == "__main__":
    r = read(HERE / "result.json")
    outcomes = list(fixed_groups(r))
    export("pool_means", outcomes)
    export("silent_case", silent_case(r))
    rows = list(switches(r))
    export("switches", rows)
    print("Different choice", sum(v["switched"] for v in rows))
    for k in ("initial_lead", "extra_growth", "final_lead"):
        print(k, sum(v[k] for v in rows), sum(v[k] > 0 for v in rows))
