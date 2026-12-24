"""Feasibility only. Count possible substitutes on the old training reports, without fitting."""

from math import comb

from experiments.relay_distillation import reciprocal_loss_panel as p
from .origins import design
from .tables import export, require


def possible():
    pool = design()
    units, cases, _ = p.collect(p.ACQUISITION)
    available = {p.identify(u) for u in units}
    for fit, ids in sorted(p.specifications()["fits"].items()):
        contexts = {u.rsplit(":", 2)[0] for u in ids}
        require(len(contexts) == 6 and set(ids) <= available, "Training coverage")
        # Both directions must be eligible on the very same donors, display and clause order.
        need = (":set1:set3", ":set3:set1", ":set2:set3", ":set3:set2")
        both = {c for c in contexts if all(c+suffix in available for suffix in need)}
        def mask(prefix):
            rid, cue = prefix.rsplit(":", 1)
            return cases[rid, int(cue)]["mask"]

        name, exposed = pool[fit]
        switchable = [z for z in both if z+":set1:set3" in ids]
        yield dict(fit=fit, pool=name, draw=fit.split("_")[1], existing_pairs_23=exposed,
                   eligible_for_both=len(both), already_13=len(switchable),
                   available_mask3=sum(mask(z) == 3 for z in switchable),
                   available_mask12=sum(mask(z) == 12 for z in switchable),
                   ways_to_replace_two=comb(len(switchable), 2),
                   can_use_six_13=int(all(c+suffix in available for c in contexts for suffix in need[:2])))


if __name__ == "__main__":
    data = list(possible())
    export("training_alternatives.csv", data)
    print(len(data), "batches,", sum(r["existing_pairs_23"] == 0 and r["ways_to_replace_two"] > 0
                                     for r in data), "pure batches admit two substitutions on identical reports")
