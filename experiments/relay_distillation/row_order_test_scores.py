"""Precommitted fresh-noun checks. Keep aligned reads, isolated controls and crossings apart."""
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u
from experiments.relay_distillation import row_order_crossing as design, row_order_fresh as f
from experiments.relay_distillation import row_order_panel as q, row_order_signals as signals
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.role_sources_routes import complementary
from experiments.relay_distillation.row_order_reader_scores import compare, rows, get_id
from experiments.relay_distillation.row_order_writer_scores import paired, write_csv

NOUNS = tuple(w for block in f.NOUNS.values() for w in block)
MODES = design.FORMATS


def split(items, field):
    return {str(k): [row for row in items if row[field] == k] for k in sorted({s[field] for s in items})}


def subset_counts(items, names):
    return dict(n=len(items), **{name: sum(x[name] for x in items) for name in names})


def groups(items, indicators, fields):
    return dict(all=subset_counts(items, indicators), **{
        f: {key: subset_counts(sub, indicators) for key, sub in split(items, f).items()} for f in fields})


def matched(items, before, now):
    return paired([r[before] for r in items], [r[now] for r in items])


def delta_screen(items, before, now):
    tests = {"all": items, **{f"clause{key}": xs for key, xs in split(items, "clause").items()}}
    for noun in NOUNS:
        tests[f"omit_{noun}"] = [s for s in items if s["noun"] != noun]
    moves = {k: matched(v, before, now) for k, v in tests.items()}
    return dict(passed=all(x["gain"] > x["loss"] for x in moves.values()), checks=moves)


def correct_report(case, name, writer):
    shift = f.arms(case)[name][1]
    expected = q.visible(case, case["mask"], shift)
    return writer[case["id"]]["reports"][name]["text"] == expected


def common(table, c, name, grid, writer):
    return all(correct_report(grid[table][c, d], name, writer) for d in p.ORDERS)


def writing(banks, writer):
    individuals, pairs, quartets, aux = [], [], [], []
    for panel in banks.values():
        grid = f.tables(panel)
        for table, cells in grid.items():
            for c in p.ORDERS:
                case = cells[c, 0]
                attr = dict(noun=case["menu"], adjectives=case["pair"], clause=c, mask=case["mask"])
                for d in p.ORDERS:
                    donor = cells[c, d]
                    individuals.append(dict(**attr, donor=d, **{
                        name: correct_report(donor, name, writer) for name in f.PRIMARY}))
                pairs.append(dict(**attr, **{name: common(table, c, name, grid, writer) for name in f.PRIMARY}))
                if case["pair"] in f.AUXILIARY:
                    aux.append(dict(**attr, **{name: common(table, c, name, grid, writer) for name in f.EXTRA}))
                if case["mask"] < 8:
                    quartets.append(dict(**attr, **{name: all(common(t, c, name, grid, writer)
                                         for t in (table, complementary(case))) for name in f.PRIMARY}))
    require((len(individuals), len(pairs), len(quartets), len(aux)) == (1152, 576, 288, 192),
            "Reduced support")
    results = {}
    for key, data in (("individuals", individuals), ("pairs", pairs), ("quartets", quartets)):
        fields = ["noun", "adjectives", "mask", "clause"]
        results[key] = dict(groups=groups(data, f.PRIMARY, fields+["donor"] if key == "individuals" else fields),
                            paired=matched(data, "original", "next"))
    results["primary"] = delta_screen(quartets, "original", "next")
    aux_groups = {"overall": aux, **split(aux, "adjectives")}
    tests = {key: {name: matched(data, name, "advance") for name in ("matched", "fixed")}
             for key, data in aux_groups.items()}
    results["secondary"] = dict(groups=groups(aux, f.EXTRA, fields), comparisons=tests,
                                passed=all(d["gain"] > d["loss"] for x in tests.values() for d in x.values()))
    results["stops"] = {name: {s: sum(x["reports"][name]["stop"] == s for x in writer.values()
                                         if name in x["reports"]) for s in ("eos", "length")}
                        for name in (*f.PRIMARY, *f.EXTRA)}
    return results, quartets, aux



def collect(banks, views):
    """Score wrong reports against the intended donor table, never their mistakes."""
    grid = {t: cells for panel in banks.values() for t, cells in f.tables(panel).items()}
    cases, scores = {}, {name: {} for name in (*design.READS, "hidden.opposite")}
    raw = []
    for table, cells in grid.items():
        for c, j in product(p.ORDERS, q.SHIFTS):
            key = table, c, j
            case = cases[key] = cells[c, 0]
            m = case["mask"]
            ballots = [views[cells[c, d]["id"]][p.OPS[j]] for d in p.ORDERS]
            for name in scores:
                arm = "hidden" if name == "hidden.opposite" else name
                target = 15-m if name.endswith(".opposite") else m
                scores[name][key] = result = u.score([b[arm]["votes"] for b in ballots], rows(target), j)
                raw.append(dict(table=table, clause=c, j=j, route=name, visible=target,
                                target=int(result.target), kept=int(result.protected), complete=int(result.complete),
                                target_hits=result.target_hits, protected_hits=result.protected_hits,
                                ties=result.ties, greedy_hits=result.greedy_hits, greedy_other=result.greedy_other))
    require(len(cases) == 2304 and len(raw) == 2304*17, "Missing scored origin")
    return cases, scores, raw


def paired_outcomes(cases, scores, quartets, views):
    lookup = {(row["noun"], row["adjectives"], row["mask"], row["clause"]): row for row in quartets}
    records = []
    for key, case in cases.items():
        if case["mask"] > 7:
            continue
        _, c, j = key
        sides = (key, (complementary(case), c, j))
        entry = lookup[case["menu"], case["pair"], case["mask"], c]
        result = dict(noun=case["menu"], adjectives=case["pair"], clause=c, mask=case["mask"], j=j,
                      original_exact=entry["original"], next_exact=entry["next"])
        for name in MODES:
            exact = (name.startswith("supplied") or
                     entry["next" if name == "reset" else name])
            own = [scores[name+".own"][side] for side in sides]
            opposite = [scores[name+".opposite"][side] for side in sides]
            pure = [scores[name+".text"][side] for side in sides]
            hidden = [scores[route][side] for side in sides for route in ("hidden", "hidden.opposite")]
            if exact:
                require(not any(x.target for x in pure), "Identical reports alone revealed the owners")
            local = all(x.complete for x in own)
            crossed = all(x.complete for x in opposite)
            controls = not any(x.complete for x in pure+hidden)
            full = all(x.greedy_hits == 16 for x in own+opposite)
            full_controls = not any(x.greedy_hits == 16 for x in pure+hidden)
            result.update({name+"_aligned": local, name+"_crossed": crossed,
                           name+"_controls": controls, name: exact and local and crossed and controls,
                           name+"_top": exact and full and full_controls})
        for name, anchor, valid in (("original", "supplied", "original_exact"),
                                    ("next", "supplied_next", "next_exact"),
                                    ("reset", "supplied", "next_exact")):
            require(result[name] == (result[anchor] and result[valid]),
                    "The claimed generated pass does not reproduce the matched input")
            if result[valid]:
                for side in sides:
                    for part in ("own", "opposite", "text"):
                        require(scores[f"{name}.{part}"][side] == scores[f"{anchor}.{part}"][side],
                                "Same surface gave different outcomes")
        for arm, prefix in (("supplied.own", ""), ("hidden", "internal_")):
            raw = {(cases[h]["mask"], d): views[get_id(h[0], c, d)][p.OPS[j]][arm]["votes"]
                   for h, d in product(sides, p.ORDERS)}
            result.update({prefix+name: value for name, value in signals.summarize(raw, j).items()})
        require(result["supplied_aligned"] == (result["floor"] > 0 and result["preserve"] > 0),
                "Aligned margins disagree with paired successes")
        records.append(result)
    require(len(records) == 1152, "Incomplete pairing")
    return records


def aggregate(records):
    metrics = [k for k, v in records[0].items() if type(v) is bool]
    all_stats = groups(records, metrics, ("noun", "adjectives", "mask", "clause", "j"))
    both = {}
    for row in records:
        key = (row["noun"], row["adjectives"], row["mask"], row["j"])
        both.setdefault(key, {})[row["clause"]] = row
    require(len(both) == 576 and all(set(x) == set(p.ORDERS) for x in both.values()), "Missing clause")
    both_counts = dict(n=len(both))
    for label in metrics:
        both_counts[label] = sum(x[0][label] and x[1][label] for x in both.values())
    return dict(**all_stats, both_clauses=both_counts,
                table={word: groups(sub, MODES, ("adjectives",))["adjectives"]
                       for word, sub in split(records, "noun").items()})


def route_comparison(records, scores):
    decisions = {}
    for name in ("next", "reset"):
        primary = delta_screen(records, "original", name)
        pairs = {}
        for pos in design.POSITIONS:
            keys = list(scores["original."+pos])
            pairs[pos] = compare([scores["original."+pos][k] for k in keys],
                                 [scores[name+"."+pos][k] for k in keys])
        kept = all(v["protected"]["gain"] >= v["protected"]["loss"] for v in pairs.values())
        decisions[name] = dict(passed=primary["passed"] and kept, strict=primary, retention=kept,
                               unfiltered=pairs, vs_original_by_noun={
                                   w: matched(sub, "original", name) for w, sub in split(records, "noun").items()})
    return decisions


def adjective_screen(table):
    colors = ("red blue", "black white", "green yellow")
    sizes = ("large small", "big little", "wide narrow")
    data = table["table"]
    result = {}
    for name in sizes:
        locally = {}
        for noun in NOUNS:
            counts = {key: data[noun][key]["supplied"] for key in (*colors, name)}
            locally[noun] = 3*counts[name] - sum(counts[key] for key in colors)
        pooled = {key: table["adjectives"][key]["supplied"] for key in (*colors, name)}
        above = sum(delta > 0 for delta in locally.values())
        result[name] = dict(nouns_above=above, three_times_differences=locally,
                            passed=above >= 6 and all(pooled[name] > pooled[key] for key in colors))
    return dict(passed=all(x["passed"] for x in result.values()), tests=result)


def predict(records):
    good = [row for row in records if row["supplied_aligned"]]
    contrasts = split(good, "noun")

    def test(rows, cols=("noun", "adjectives")):
        joint, hidden = (signals.rank(rows, key, cols, "supplied_crossed")
                         for key in ("gap", "internal_gap"))
        require(joint["n"] == hidden["n"], "Unmatched signal")
        positive = joint["higher"] > joint["lower"] and (
            joint["higher"]-joint["lower"] > hidden["higher"]-hidden["lower"])
        return dict(n=len(rows), passed=positive if joint["n"] else None, visible=joint, hidden=hidden)

    tests = {"all": test(good), **{f"omit_{w}": test([x for x in good if x["noun"] != w]) for w in NOUNS}}
    local = {w: test(contrasts.get(w, [])) for w in NOUNS}
    return dict(passed=all(x["passed"] is True for x in tests.values()),
                informative_nouns=sum(x["visible"]["n"] > 0 for x in local.values()),
                checks=tests, by_noun=local, pooled=test(good, ()),
                matched_task=test(good, ("noun", "adjectives", "clause", "j")))


def check_writer(banks, writer):
    story, quartets, aux = writing(banks, writer)
    save_once(q.HERE/"fresh_writer.json", dict(**story, cost=design.cost(banks, writer)))
    write_csv("fresh_quartets.csv", quartets)
    write_csv("fresh_aux.csv", aux)
    return story, quartets


def main():
    banks = f.panels()
    writer = f.written(banks)
    written, quartets = check_writer(banks, writer)
    queries = design.verified(banks, writer)
    cases, scores, raw = collect(banks, queries)
    pairs = paired_outcomes(cases, scores, quartets, queries)
    summary = aggregate(pairs)
    report = dict(pairs=summary, routes={name: u.total(v.values()) for name, v in scores.items()},
                  comparison=route_comparison(pairs, scores),
                  adjectives=adjective_screen(summary), diagnostic=predict(pairs))
    save_once(q.HERE/"fresh_reader.json", report)
    write_csv("fresh_pairs.csv", pairs)
    write_csv("fresh_decisions.csv", raw)
    print("Writing", written["quartets"]["groups"]["all"], written["primary"]["passed"])
    print("Joint", summary["all"])
    print("Joint screen", {k: v["passed"] for k, v in report["comparison"].items()})
    print("Words", report["adjectives"]["passed"], "Diagnostic", report["diagnostic"]["passed"])


if __name__ == "__main__":
    main()
