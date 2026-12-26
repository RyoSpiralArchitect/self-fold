"""Retrospective decomposition. No reader records, scores or choices are used here."""
from collections import Counter, defaultdict

from experiments.relay_distillation import role_sources_receipts as r, row_order_panel as q
from experiments.relay_distillation import row_order_fresh as f, row_order_selector as rule
from experiments.relay_distillation.active_edit_panel import require, save_once


def locate(names, first, second, i, j):
    a, b = rule.parse(names, first, i), rule.parse(names, second, j)
    if a is None or b is None:
        return int(a is None), "malformed"
    changes = tuple(a[rule.LAYOUT[h]] != b[rule.LAYOUT[h]] for h in (i, j))
    return int(changes != (False, True)), "".join(str(int(x)) for x in changes)


def compare(banks, reports, original, shifted, i, j, expected):
    by_person = []
    by_group = defaultdict(list)
    contrast = defaultdict(Counter)
    first_errors = defaultdict(Counter)
    for bank in banks.values():
        for case in bank["cases"]:
            texts = reports[case["id"]]
            if shifted not in texts:
                continue
            names = tuple(case["options"])
            a, b = texts[original]["text"], texts[shifted]["text"]
            which, pattern = locate(names, a, b, i, j)
            hits = a == q.visible(case, case["mask"], i), b == q.visible(case, case["mask"], j)
            outcome = {(True, True): "both", (True, False): "only_original",
                       (False, True): "only_shifted", (False, False): "neither"}[hits]
            contrast[pattern][outcome] += 1
            for key, text, step, correct in zip(("original", "shifted"), (a, b), (i, j), hits, strict=True):
                if correct:
                    continue
                flags = first_errors[key]
                flags["wrong"] += 1
                flags["same_names_at_starts"] += case["rows"][q.DISPLAY[i]] == case["rows"][q.DISPLAY[j]]
                lines = rule.parse(names, text, step)
                if lines is not None:
                    wrong = lines[rule.LAYOUT[step]] != case["rows"][q.DISPLAY[step]]
                    flags["wrong_first"] += wrong
                    flags["wrong_first_to_default"] += wrong and lines[rule.LAYOUT[step]] == case["donor"]
            record = dict(original=hits[0], shifted=hits[1], picked=hits[which], oracle=any(hits))
            by_person.append(record)
            mask = case["mask"]
            group = names, min(mask, 15-mask), case["clause"]
            by_group[group].append(record)
    require(expected == len(by_person) == 4*len(by_group) and all(len(g) == 4 for g in by_group.values()),
            "Missing secondary contrast")
    by_quartet = [{k: all(x[k] for x in g) for k in g[0]} for g in by_group.values()]

    def count(items):
        totals = {k: sum(x[k] for x in items) for k in items[0]}
        return dict(n=len(items), **totals, neither=len(items)-totals["oracle"],
                    lost_available=totals["oracle"]-totals["picked"],
                    gains=sum(x["picked"] and not x["shifted"] for x in items),
                    losses=sum(x["shifted"] and not x["picked"] for x in items))

    return dict(cases=count(by_person), quartets=count(by_quartet), disagreement=contrast, errors=first_errors)


def study():
    panels = r.banks()
    existing = q.writers(panels, r.written(panels))
    data = {f"development_{k}": compare(panels, existing, "original", f"output{k}", 0, k, 384)
            for k in (1, 2, 3)}
    banks = f.panels()
    candidates = {key: obj["reports"] for key, obj in f.written(banks).items()}
    data["primary"] = compare(banks, candidates, "original", "next", 0, 1, 1152)
    data["auxiliary"] = compare(banks, candidates, "matched", "advance", 2, 3, 384)
    return data


if __name__ == "__main__":
    data = study()
    save_once(q.HERE/"disagreement.json", data)
    for key, detail in data.items():
        print(key, detail["cases"], detail["quartets"])
        print(detail["disagreement"] if key == "primary" else "")
