"""Descriptive composition of the intact eligibility screen before the full crossing."""

from collections import Counter

from experiments.relay_distillation import role_sources_receipts as r, role_sources_units as u
from experiments.relay_distillation import role_sources_panel as p


def describe():
    observed, selected = u.qualification(r.banks())
    keys = [k for k in observed if k[1] == 0]
    second = {(t, c, j): observed[t, 1, j] for t, c, j in keys}
    histograms = {}
    endpoints = {}
    for c in p.ORDERS:
        distribution = Counter(sum(observed[t, c, j].complete for j in range(4))
                               for t, _, i in keys if i == 0)
        histograms[str(c)] = [distribution[n] for n in range(5)]
        endpoints[str(c)] = u.total(outcome for key, outcome in observed.items() if key[1] == c)
    eligible = Counter(u.noun(k) for k in selected)
    return dict(default_first_to_last=u.compare(observed, second, keys), endpoints=endpoints,
                tables_by_number_of_passing_commands=histograms,
                eligible_by_noun={word: eligible[word] for word in u.NOUNS},
                eligible_tables=len({k[0] for k in selected}),
                eligible_by_pair={f"{i}->{j}": sum(k[2:] == (i, j) for k in selected) for i, j in p.MOVES})


if __name__ == "__main__":
    data = describe()
    p.save_once(p.HERE / "screen.json", data)
    print(data["default_first_to_last"])
