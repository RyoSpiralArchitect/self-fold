"""Evaluate already fixed decisions. Preserve each donor, origin and presentation."""
import argparse
from itertools import product
from math import prod

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r, role_sources_units as u
from experiments.relay_distillation import row_order_crossing as design, row_order_panel as q
from experiments.relay_distillation import row_order_fresh as f, row_order_test_scores as scoring
from experiments.relay_distillation.active_edit_panel import require, read, save_once
from experiments.relay_distillation.role_sources_routes import complementary
from experiments.relay_distillation.row_order_reader_scores import compare, rows, get_id
from experiments.relay_distillation.row_order_writer_scores import write_csv
from provenance.row_order_20261226 import selection

POLICIES = ("original", "reset", "syntax", "mirror", "cue")


def decisions(banks, reports, cohort):
    target = q.HERE/(cohort+"_choices.json")
    require(target.is_file(), "Freeze decisions before scoring")
    choices = selection.freeze(banks, reports, cohort)
    return {rid: dict(original=0, reset=1, **{a: row[a] for a in POLICIES[2:]}) for rid, row in choices.items()}


def known(rid, channel, decisions):
    """The selector is applied to the writer that owns the visible text."""
    return ("original", "reset")[decisions[rid][channel]]


def reports(banks, writer, chosen, fresh):
    all_cases = {case["id"]: case for bank in banks.values() for case in bank["cases"]}
    flags, groups = {}, {}
    rendered = []
    for rid, case in all_cases.items():
        text = writer[rid]["reports"] if fresh else writer[rid]
        gold = q.visible(case, case["mask"], 0)
        first = text["original"]["text"]
        second = text["next" if fresh else "output1"]["text"]
        fixed = design.reset(second)
        good = (first == gold, second == q.visible(case, case["mask"], 1) and fixed == gold)
        flags[rid] = good
        rendered.append(dict(id=rid, noun=case["menu"], clause=case["clause"],
                             mask=case["mask"], donor=case["donor"],
                             **{a: good[chosen[rid][a]] for a in POLICIES}))
        if case["donor"] == 0 and case["mask"] < 8:
            table = case["table"]
            c = case["clause"]
            groups[table, c] = [get_id(t, c, d) for t, d in product((table, complementary(case)), p.ORDERS)]
    result = []
    for (table, c), keys in groups.items():
        case = all_cases[keys[0]]
        options = " ".join(x.split()[0] for x in case["options"])
        result.append(dict(table=table, noun=case["menu"], adjectives=options,
                           clause=c, mask=case["mask"], random_out_of_16=prod(sum(flags[k]) for k in keys),
                           **{name: all(flags[k][chosen[k][name]] for k in keys) for name in POLICIES}))
    require(len(result)*4 == len(rendered) == len(chosen), "Different candidate support")
    return rendered, result



def writing_report(rendered, groups, decisions):
    comparison = scoring.delta_screen(groups, "syntax", "cue")
    counts = scoring.groups(groups, POLICIES, ["noun", "adjectives", "mask", "clause"])
    totals = counts["all"]
    expected = sum(x["random_out_of_16"] for x in groups)
    return dict(passed=comparison["passed"] and all(totals["cue"] > totals[a] for a in POLICIES[:-1])
                and totals["cue"]*16 > expected, quartet=counts, expected_numerator=expected, denominator=16,
                cases=scoring.groups(rendered, POLICIES, ["noun", "clause", "donor", "mask"]),
                switches={a: sum(not x[a] for x in decisions.values()) for a in POLICIES},
                vs_format=comparison, changes={a: dict(
                    single=scoring.matched(rendered, a, "cue"),
                    quartet=scoring.matched(groups, a, "cue")) for a in POLICIES[:-1]})



def read_route(case, command, report, data, chosen):
    """Match the visible writer separately for each direction before looking at scores."""
    m, c = case["mask"], case["clause"]
    own, other = case["table"], complementary(case)
    votes = {k: [] for k in ("own", "opposite", "text", "hidden")}
    for d in p.ORDERS:
        rid = get_id(own, c, d)
        origin = known(rid, report, chosen)
        exchanged = known(get_id(other, c, d), report, chosen)
        cells = data[rid][p.OPS[command]]
        for k, route in (("own", origin+".own"), ("opposite", exchanged+".opposite"),
                         ("text", origin+".text"), ("hidden", "hidden")):
            votes[k].append(cells[route]["votes"])
    outcome = {k: u.score(ballots, rows(15-m if k == "opposite" else m), command)
               for k, ballots in votes.items()}
    outcome["hidden_opposite"] = u.score(votes["hidden"], rows(15-m), command)
    return outcome


def summarize(episodes, observations):
    results = scoring.groups(episodes, POLICIES, ["clause", "noun", "adjectives", "mask", "j"])
    agreements = {}
    for control in POLICIES[:-1]:
        joint = scoring.matched(episodes, control, "cue")
        detail = {}
        for pos in design.POSITIONS:
            detail[pos] = compare([x[control][pos] for x in observations], [x["cue"][pos] for x in observations])
        ok = joint["gain"] > joint["loss"] and all(
            group["protected"]["gain"] >= group["protected"]["loss"] for group in detail.values())
        agreements[control] = dict(passed=ok, paired=joint, shifts=detail)
    control_set = ("syntax", "reset")
    clauses = {(x["table"], x["clause"], x["j"]): x for x in episodes}
    combined = {name: sum(row[name] and clauses[t, 1, j][name] for (t, c, j), row in clauses.items() if not c)
                for name in POLICIES}
    return dict(passed=all(agreements[k]["passed"] for k in control_set), counts=results, paired=agreements,
                all_top={a: sum(row[a+"_top"] for row in episodes) for a in POLICIES},
                both_clauses=combined, both_clauses_n=len(clauses)//2,
                expected_numerator=sum(row["random_out_of_16"] for row in episodes), denominator=16,
                unfiltered={a: {pos: u.total(episode[a][pos] for episode in observations)
                                for pos in design.POSITIONS} for a in POLICIES})


def cross_outcomes(banks, records, choices, quartets):
    cases = {s["id"]: s for panel in banks.values() for s in panel["cases"]}
    episodes, observations = [], []
    for group, j in product(quartets, q.SHIFTS):
        c = group["clause"]
        first = cases[get_id(group["table"], c, 0)]
        second = cases[get_id(complementary(first), c, 0)]
        trials = [{a: read_route(s, j, a, records, choices) for a in POLICIES} for s in (first, second)]
        observations.extend(trials)
        episode = dict(table=first["table"], noun=first["menu"], adjectives=first["pair"],
                       mask=first["mask"], clause=c, j=j)
        # Exact reports have the same supplied bytes. This also fixes the expected success
        # under an independent fair choice per person and per assignment.
        with_supplied = True
        for s in (first, second):
            for name in design.POSITIONS:
                votes = [records[get_id(s["table"], c, d)][p.OPS[j]]["supplied."+name]["votes"] for d in p.ORDERS]
                visible = s["mask"] if name == "own" else 15-s["mask"]
                with_supplied &= u.score(votes, rows(visible), j).complete
        for a in POLICIES:
            states = [trial[a] for trial in trials]
            full = [x[k] for x, k in product(states, design.POSITIONS)]
            isolated = [x[k] for x, k in product(states, ("hidden", "hidden_opposite", "text"))]
            episode[a] = group[a] and all(x.complete for x in full) and not any(x.complete for x in isolated)
            episode[a+"_top"] = (group[a] and all(x.greedy_hits == 16 for x in full)
                                and not any(x.greedy_hits == 16 for x in isolated))
            if group[a]:
                require(not any(x["text"].target for x in states), "Identical text revealed owner")
        isolated_ok = not any(state["original"][k].complete for state in trials for k in ("hidden", "hidden_opposite"))
        expected = with_supplied and isolated_ok
        require(all(episode[k] == (expected and group[k]) for k in POLICIES),
                "Inconsistent choice or display mapping")
        episode["random_out_of_16"] = group["random_out_of_16"] if expected else 0
        episodes.append(episode)
    result = summarize(episodes, observations)
    ref = read(q.HERE/"fresh_reader.json")
    require(result["counts"]["all"]["cue"] <= ref["pairs"]["all"]["supplied"], "Exceeded exact ceiling")
    for a in ("original", "reset"):
        require(result["counts"]["all"][a] == ref["pairs"]["all"][a] and
                all(result["unfiltered"][a][pos] == ref["routes"][a+"."+pos] for pos in design.POSITIONS),
                "Changed fixed baseline")
    return result, episodes


def compute(cohort, reading):
    is_new = cohort == "fresh"
    panels = f.panels() if is_new else r.banks()
    writer = f.written(panels) if is_new else q.writers(panels, r.written(panels))
    actions = decisions(panels, writer, cohort)
    entries, quartets = reports(panels, writer, actions, is_new)
    report = writing_report(entries, quartets, actions)
    write_csv(cohort+"_selection.csv", quartets)
    save_once(q.HERE/(cohort+"_selected_writing.json"), report)
    print(cohort, report["cases"]["all"], report["quartet"]["all"], report["passed"])
    if reading:
        require(is_new, "Only the fresh study has full counterfactuals for every generated string")
        result, rows_out = cross_outcomes(panels, design.verified(panels, writer), actions, quartets)
        write_csv("selected_pairs.csv", rows_out)
        save_once(q.HERE/"selected_reading.json", result)
        print("Selected", result["counts"]["all"], result["both_clauses"], result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("development", "fresh"))
    cli.add_argument("--reading", action="store_true")
    args = cli.parse_args()
    compute(args.cohort, args.reading)
