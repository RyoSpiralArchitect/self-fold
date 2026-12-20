"""Count both required switches and required stays on a common evaluation bank."""

from collections import Counter, defaultdict
from statistics import mean

from experiments.relay_distillation.donor_selection_panel import HERE, METHODS, POOLS, SENTINEL
from experiments.relay_distillation.donor_selection_score import measurements, stratum
from provenance.donor_selection_20261217.summaries import export


def parts(u, name):
    s = u["arms"][name]
    switch = s["new_address_changed_hits"]
    stay = s["new_address_hits"] - switch
    if not (0 <= switch <= 2 and 0 <= stay <= 2):
        raise ValueError(f"Unexpected destination scores in {u['id']}")
    protected = s["restored_old_address_hits"] + s["other_two_hits"] == 12
    passed = s["category"] == "source"
    if passed != (switch == stay == 2 and protected):
        raise ValueError(f"Inconsistent complete direction in {u['id']}")
    return Counter(n=1, switch=switch == 2, stay=stay == 2, both=switch == stay == 2,
                   protected=protected, full=passed, target_only=(switch == stay == 2 and not protected))


def role_data(units):
    grouped = defaultdict(list)
    for u in units:
        if u["block"] == SENTINEL:
            continue
        grouped["all"].append(u)
        kind = "original_success" if u["arms"]["copy"]["category"] == "source" else stratum(u)
        grouped[kind].append(u)
    if not grouped:
        return
    names = list(grouped["all"][0]["arms"])
    methods = [("reference", key, [key]) for key in ("copy", "layerwise_4")]
    for pool in POOLS:
        for method in METHODS:
            labels = [n for n in names if n.startswith(pool + "_") and n.endswith("_" + method)]
            if labels:
                methods.append((pool, method, labels))
    for pool, method, labels in methods:
        total = 0
        for group, records in grouped.items():
            items = []
            for name in labels:
                counts = Counter()
                for u in records:
                    counts.update(parts(u, name))
                items.append(counts)
            # Counts are averaged over fits, never treated as independent tasks.
            values = {k: mean(item[k] for item in items) for k in items[0]}
            if group == "all":
                total = values["full"]
            else:
                total -= values["full"]
            yield dict(pool=pool, method=method, fits=len(labels), copy_group=group, **values)
        if abs(total) > 1e-10:
            raise ValueError("Stratum counts must recover complete transfers")


if __name__ == "__main__":
    export(HERE / "donors.csv", list(role_data(measurements("evaluate"))))
