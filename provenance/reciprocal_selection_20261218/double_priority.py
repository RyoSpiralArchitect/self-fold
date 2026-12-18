"""Retrospective selection only. No fitted outputs or test records are used to form these draws."""

from collections import Counter

from experiments.relay_distillation.active_edit_panel import model_id, ranking, read, require
from experiments.relay_distillation.reciprocal_selection_panel import HERE, PAIRS, POOLS, SEEDS, pairs
from provenance.donor_selection_20261217.summaries import export


def identity(uid):
    """Recover the action pair and table from a direction ID in this bank."""
    table = uid.split(":")[0].rsplit("-c", 1)[0]
    return table.rsplit("-", 1)[0], table


def pattern(keys, data):
    """Demand the same stratum in every slot and the same repeats across all slot pairs."""
    ids = list(map(identity, keys))
    return ([data[k]["stratum"] for k in keys],
            [(a == x, b == y) for a, b in ids for x, y in ids])


def propose(signals, seed):
    data = pairs(signals)
    order = sorted(data, key=lambda uid: ranking(seed, "pair/"+uid))
    random = order[:PAIRS]
    flagged = {s["id"] for s in signals if s["stable_collapse"]}
    count = {k: len(flagged.intersection(v["ids"])) for k, v in data.items()}
    original = pattern(random, data)

    def upgrade(start, before, accept):
        out = list(start)
        for i, current in enumerate(start):
            if count[current] != before:
                continue
            for key in order:
                if key in out or count[key] not in accept or data[key]["stratum"] != data[current]["stratum"]:
                    continue
                new = out[:i] + [key] + out[i+1:]
                if pattern(new, data) == original:
                    out = new
                    break
        require(original == pattern(out, data) and len(set(out)) == len(start), "Changed draw structure")
        return out

    any_flag = upgrade(random, 0, (1, 2))
    two_flags = upgrade(any_flag, 1, (2,))
    require([count[k] > 0 for k in any_flag] == [count[k] > 0 for k in two_flags], "Changed coverage of flags")
    return random, any_flag, two_flags, count


def diagnostics(selection):
    for pool in POOLS:
        signals = selection["signals"][pool]
        data = pairs(signals)
        if len(data) < PAIRS:
            continue
        for seed in SEEDS:
            d, first, second, n = propose(signals, seed)
            recorded = selection["fits"][model_id(pool, seed, "random")]
            require(sorted(u for key in d for u in data[key]["ids"]) == recorded, "Changed random base")
            counts = [Counter(n[k] for k in batch) for batch in (d, first, second)]
            yield dict(pool=pool, seed=seed, tables=len({identity(k)[1] for k in d}),
                       names=len({identity(k)[0] for k in d}), original_double=counts[0][2],
                       first_double=counts[1][2], second_double=counts[2][2],
                       first_vs_random=len(set(first)-set(d)), second_vs_first=len(set(second)-set(first)),
                       second_vs_random=len(set(second)-set(d)),
                       random="|".join(d), any_flag="|".join(first), two_flags="|".join(second))


if __name__ == "__main__":
    export(HERE / "screen/proposed_draws.csv", list(diagnostics(read(HERE / "selection.json"))))
