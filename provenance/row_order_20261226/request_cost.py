"""Replay the exact two-emission decision, paying for the second report only when needed."""
import argparse
from collections import Counter, defaultdict

from experiments.relay_distillation import role_sources_receipts as r, row_order_fresh as f, row_order_panel as q
from experiments.relay_distillation import row_order_selector as rule, row_order_staged as staged
from experiments.relay_distillation.active_edit_panel import require, save_once
from provenance.row_order_20261226 import selection_scores as scores


def length(report):
    return len(report["token_ids"]) + int(report["stop"] == "eos")


def relation(left, right, correct):
    if left is None or right is None:
        return "format"
    if left == right:
        return "same_correct" if all(correct) else "same_wrong"
    if not any(correct):
        return "different_neither"
    return "different_original" if correct[0] else "different_next"


def one(case, a, b, fixed_choice):
    names = tuple(case["options"])
    original, shifted = a["text"], b["text"]
    fetched = []

    def fetch():
        fetched.append(True)
        return original

    index, text = staged.choose(names, shifted, fetch)
    require(index == fixed_choice and text == (original, shifted)[index] and len(fetched) <= 1,
            "Staged selector changed a choice or exceeded budget")
    gold = tuple(q.visible(case, case["mask"], k) for k in (0, 1))
    good = original == gold[0], shifted == gold[1]
    left, right = rule.parse(names, original, 0), rule.parse(names, shifted, 1)
    status = relation(left, right, good)
    balanced = all(x is not None and sum(x.values()) == 2 for x in (left, right))
    return dict(status=status, balanced=balanced, second=len(fetched), exact=good[index],
                oracle=any(good), original_tokens=length(a), next_tokens=length(b))


def group(records):
    calls = len(records)
    second = sum(x["second"] for x in records)
    def count(key):
        return sum(x[key] for x in records)

    return dict(n=calls, both_calls=calls*2, staged_calls=calls+second, skipped=calls-second,
                exact=count("exact"), oracle=count("oracle"), both_tokens=count("original_tokens")+count("next_tokens"),
                staged_tokens=count("next_tokens")+sum(x["original_tokens"]*x["second"] for x in records),
                next_tokens=count("next_tokens"),
                relations=Counter(x["status"] for x in records),
                balanced_relations=Counter(x["status"] for x in records if x["balanced"]),
                by_calls={n: dict(n=sum(x["second"] == n-1 for x in records),
                                  misses=sum(x["second"] == n-1 and not x["exact"] for x in records))
                          for n in (1, 2)})


def cost(cohort):
    fresh = cohort == "fresh"
    panels = f.panels() if fresh else r.banks()
    writer = f.written(panels) if fresh else q.writers(panels, r.written(panels))
    choices = scores.decisions(panels, writer, cohort)
    sets = defaultdict(list)
    for bank in panels.values():
        for case in bank["cases"]:
            rid = case["id"]
            texts = writer[rid]["reports"] if fresh else writer[rid]
            observation = one(case, texts["original"], texts["next" if fresh else "output1"], choices[rid]["cue"])
            for key in ("all", "noun."+case["menu"], "pair."+" ".join(x.split()[0] for x in case["options"]),
                        "clause."+str(case["clause"])):
                sets[key].append(observation)
    require(len(sets["all"]) == len(choices), "Missing staged replay")
    _, quartets = scores.reports(panels, writer, choices, fresh)
    ceiling = sum(x["random_out_of_16"] > 0 for x in quartets)
    return dict(groups={k: group(rows) for k, rows in sets.items()}, quartets=len(quartets),
                oracle_quartets=ceiling, selected_quartets=sum(x["cue"] for x in quartets))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("development", "fresh"))
    cohort = cli.parse_args().cohort
    report = cost(cohort)
    save_once(q.HERE/f"{cohort}_request_cost.json", report)
    print(cohort, report["groups"]["all"])
