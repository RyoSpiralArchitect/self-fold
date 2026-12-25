"""An observed four-bit history per direction. No inference and no new choices.

The bits indicate correctness at copy, then updates 1, 2 and 6. These
are scores at sampled checkpoints, never memory channels in the model.
Sum both members of a tied pair at half weight. Use the original draws
for both studies. Never pair candidates across studies.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q

from .audit import HERE, SOURCE, check, read
from .tables import export
from .units import banks

TAGS = tuple(f"b{i:04b}" for i in range(16))
CUTS = ("both_failed", "separate", "both_passed")
RULES = ("early6", "late6", "blind6")


def summarize(counts):
    """All four observed checkpoints, including the unmodified copy."""
    def n(pattern):
        return sum(counts[tag] for tag in TAGS if tag.endswith(pattern))

    return dict(observed=n(""), start=n("10")+n("11"), end=n("1"),
                repaired=n("01"), first_at_six=n("0001"), regained=n("01")-n("0001"),
                spoiled=n("10"), all_four=n("1111"), **{tag: counts[tag] for tag in TAGS})


def paths(data, fits, index):
    """Use all moves for complete transfer, only copy-preserved moves for retention."""
    check(len(fits) == 2 and len(set(fits)) == 2 and index in (1, 2), "history input")
    counts = {(f, g): Counter() for f in fits for g in CUTS}
    for uid, copy in data["copy"].items():
        if index == 2 and not copy[index]:
            continue
        pair = [[copy[index], *(data[f"{f}_s{t}"][uid][index] for t in (1, 2, 6))] for f in fits]
        cut = CUTS[sum(v[2] for v in pair)]
        for f, bits in zip(fits, pair, strict=True):
            tag = "b" + "".join(map(str, bits))
            check(tag in TAGS, tag)
            counts[f, cut][tag] += 1
    return counts


def histories(root):
    data = banks(root)[0]
    result = read(root / "result.json")
    plans = [read(root / f"look{step}/decision.json")["tickets"] for step in (1, 2)]
    check(set(plans[0]) == set(plans[1]) == set(result["paired"]), "draw coverage")
    for index, measure in ((1, "full"), (2, "kept_at_copy")):
        total = {(rule, g): Counter() for rule in RULES for g in CUTS}
        for seed in sorted(plans[0]):
            early, late = [p[seed] for p in plans]
            check(set(early) == set(late) and len(early) == 2, seed)
            fits = {s: f"{s}_{seed}_uniform" for s in early}
            counts = paths(data, list(fits.values()), index)
            for rule, tickets in zip(RULES, (early, late, dict.fromkeys(early, 1)), strict=True):
                check(sum(tickets.values()) == 2 and set(tickets.values()) <= {0, 1, 2}, "tickets")
                for cut in CUTS:
                    for side, fit in fits.items():
                        for tag, n in counts[fit, cut].items():
                            total[rule, cut][tag] += Q(tickets[side]*n, 2)
        for rule in RULES:
            rows = {g: summarize(total[rule, g]) for g in CUTS}
            full = summarize(sum((total[rule, g] for g in CUTS), Counter()))
            paired = result["paired"]
            for t, key in ((2, "start"), (6, "end")):
                n = sum(Q(x[rule[:-1]+str(t)]["full" if index == 1 else "losses"]) for x in paired.values())
                check(n == (full[key] if index == 1 else full["observed"]-full[key]), (rule, key))
            if "future" in result:
                expected = result["future"]["totals"][rule]
                if index == 1:
                    check(rows["both_failed"]["repaired"] == Q(expected["repaired"]) and
                          rows["both_passed"]["spoiled"] == Q(expected["spoiled"]) and
                          rows["separate"]["end"] == Q(expected["separate_end"]), rule)
                else:
                    check(rows["both_passed"]["observed"] == Q(expected["risk"]) and
                          rows["both_passed"]["spoiled"] == Q(expected["fresh"]), rule)
            for cut, values in {"all": full, **rows}.items():
                check(values["end"]-values["start"] == values["repaired"]-values["spoiled"], cut)
                yield dict(measure=measure, rule=rule, at_two=cut, **values)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--previous", action="store_true", help="Original between-pool draws only")
    old = cli.parse_args().previous
    out = list(histories(SOURCE if old else HERE))
    export(("previous_" if old else "")+"histories", out)
    for r in out:
        if r["at_two"] == "both_failed" and r["measure"] == "full":
            print(*(r[k] for k in ("rule", "observed", "repaired", "first_at_six", "regained")))
