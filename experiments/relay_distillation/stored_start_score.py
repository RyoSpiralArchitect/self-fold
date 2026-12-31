"""One record per complete crossing. Leave unsuccessful reports and all A/B ties in place."""

import csv
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_units as u, role_sources_views as v
from experiments.relay_distillation import row_order_panel as q, stored_start_panel as plan
from experiments.relay_distillation import stored_start_views as design
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.role_sources_routes import complementary
from experiments.relay_distillation.row_order_writer_scores import bits
from experiments.relay_distillation.stored_start_writing import export

STEPS = plan.STARTS
SLOTS = range(4)
TWO = p.ORDERS
TYPES = design.KINDS


def answer_string(votes):
    """Two people, four rows, two answer orders. A tie is encoded as ?."""
    return "".join(bits(v.answers(item)) for item in votes)


def ballots(records, table, c, j, s, route):
    items = []
    for d in TWO:
        row = records[f"{table}-c{c}-d{d}", s]
        alias = row["aliases"][route]
        items.append(row["edits"][p.OPS[j]]["cells"][alias]["votes"])
    return items


def expected(mask):
    return [(mask >> j) & 1 for j in SLOTS]


def compare_choices(paired, mask, j):
    """Compare physically chosen names under a fixed edit, one owner and one order."""
    require(len(paired) == 16 and set(paired) <= {"0", "1", "?"}, "Invalid destination string")
    motion = []
    for pos in range(0, 16, 2):
        origin, person = pos//8, (pos//4) % 2
        a, b = paired[pos:pos+2]
        first = str(((mask >> j) & 1) ^ origin)
        if "?" in (a, b):
            motion.append("?")
        elif a == b:
            motion.append("C" if a == str(person) else "W")
        else:
            motion.append("F" if a == first else "O")
    return "".join(motion)


def relation(answers):
    """Only person membership and physical choices enter this check."""
    require(len(answers) == 16, "Wrong number of answers")
    stable = "?" not in answers and answers[::2] == answers[1::2]
    a = set(answers[:4]+answers[8:12])
    b = set(answers[4:8]+answers[12:])
    coherent = stable and len(a) == len(b) == 1 and a != b
    return int(stable), int(coherent)


def single_pair(case, j, s, k, kind, records, exact):
    """Tally, then score isolated routes against both assignments independently."""
    c, mask = case["clause"], case["mask"]
    mode = kind+str(k)
    cells = []
    controls = []
    answers = []
    origins = (case["table"], complementary(case))
    for origin, table in enumerate(origins):
        m = mask if not origin else 15-mask
        hidden = ballots(records, table, c, j, s, "hidden")
        text = ballots(records, table, c, j, s, mode+".text")
        text_score = u.score(text, expected(m), j)
        if exact:
            require(text[0] == text[1] and not text_score.target, "Identical text identifies the owner")
        controls.append(text_score)
        for flip, side in enumerate(design.DISPLAYS):
            visible = expected(15-m if flip else m)
            votes = ballots(records, table, c, j, s, mode+"."+side)
            result = u.score(votes, visible, j)
            answers.append(answer_string(votes))
            cells.append(result)
            controls.append(u.score(hidden, visible, j))
    target = all(x.target for x in cells)
    kept = all(x.protected for x in cells)
    protected = "".join(str(int(x.protected)) for x in cells)
    dest = "".join(str(int(x.target)) for x in cells)
    choices = bits(cells[2*origin+flip].destination[2*d+o]
                   for origin, d, o, flip in product(TWO, repeat=4))
    change = compare_choices(choices, mask, j)
    stable, coherent = relation(choices)
    require(not target or coherent, "A perfect answer must pass the relation")
    require((change == "C"*8) == target, "Wrong target label")
    control = not any(z.complete for z in controls)
    strict = target and kept and exact and control
    top = exact and all(x.greedy_hits == 16 for x in cells) and not any(x.greedy_hits == 16 for x in controls)
    return dict(key=plan.identity(case["table"], c, j), noun=case["menu"], names=case["pair"], clause=c, mask=mask,
                j=j, s=s, r=k, kind=kind, source_slot=q.rotation(s).index(j), visible_slot=q.rotation(k).index(j),
                exact=int(exact), controls=int(control), target=int(target), kept=int(kept), passed=int(strict),
                greedy=int(top), aligned=int(all(x.complete for x in cells[::2])),
                exchanged=int(all(x.complete for x in cells[1::2])),
                target_own=int(all(x.target for x in cells[::2])),
                target_opposite=int(all(x.target for x in cells[1::2])),
                target_hits=sum(x.target_hits for x in cells), kept_hits=sum(x.protected_hits for x in cells),
                kept_cells=protected, target_cells=dest, ties=sum(x.ties for x in cells),
                stable=stable, coherent=coherent, follow=change.count("F"), oppose=change.count("O"),
                wrong=change.count("W"), tie_pairs=change.count("?"), any_follow=int("F" in change),
                motion=change, choices=choices, answers="".join(answers))


def prior_index():
    with plan.PRIOR.open(newline="") as stream:
        return {(plan.identity(x["table"], x["clause"], x["j"]), x["route"]): x for x in csv.DictReader(stream)
                if x["route"] in design.PARITY.values()}


def parity(row, old):
    requested = row["kind"]+str(row["r"])
    if row["s"] == 0 and requested in design.PARITY:
        before = old.pop((row["key"], design.PARITY[requested]))
        require(row["choices"].replace("?", "x") == before["choices"] and row["kept_hits"] == int(before["kept"])
                and all(row[name] == int(before[prev]) for name, prev in
                        (("passed", "endpoint"), ("target", "target"), ("exact", "exact"),
                         ("controls", "controls"))), "Historical outcomes differ")


def score_block(panel, records, writer, old):
    data = []
    for case in panel["cases"]:
        if case["donor"] or case["mask"] > 7:
            continue
        for s in STEPS:
            exact = plan.quartet(case, s, writer)
            for k, j in product(STEPS, SLOTS):
                given = single_pair(case, j, s, k, "given", records, True)
                written = single_pair(case, j, s, k, "written", records, exact)
                if exact:
                    require(all(written[h] == val for h, val in given.items() if h != "kind"),
                            "Identical display bytes yielded different answers")
                require(written["passed"] == int(given["passed"] and exact), "Wrong written pairing")
                for row in (given, written):
                    parity(row, old)
                    data.append(row)
    require(len(data) == 288*16*2, "Incomplete crossing")
    return data


def main():
    banks = plan.panels()
    writer = plan.written(banks)
    prior = prior_index()
    data = []
    for bank, records in design.verified(banks, writer):
        items = score_block(banks[bank], records, writer, prior)
        print(bank, len(items))
        data.extend(items)
    require(not prior and len(data) == len({(x["key"], x["kind"], x["s"], x["r"]) for x in data})
            == 1152*16*2, "Lost observations")
    export("pairs.csv", data)


if __name__ == "__main__":
    main()
