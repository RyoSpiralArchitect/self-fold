"""Cross the same unseen nouns with each action pair, keeping all six row assignments."""
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v, row_order_panel as q
from experiments.relay_distillation.active_edit_panel import file_hash, read, require, save_once
from experiments.relay_distillation.word_transfer_panel import read_literal, render

NOUNS = {"reed": ("laptops", "paintbrushes"), "fern": ("telescopes", "pawns"),
         "moss": ("cameras", "globes"), "pine": ("robots", "erasers")}
PAIR_NAMES = (*p.MODIFIERS, "big little", "wide narrow")
AUXILIARY = ("large small", "green yellow")
FRESH = q.HERE/"fresh"
TRANSFER = q.HERE/"TRANSFER.md"
N = 8*6*6*2*2
COUNTS = dict(records=N, generations=N*2+8*2*6*2*2*3, judgments=0, parity_reports=0, parity_judgments=0)
PRIMARY = {"original": (0, 0), "next": (0, 1)}
EXTRA = {"matched": (2, 2), "advance": (2, 3), "fixed": (2, 1)}


def case_for(noun, pair, mask, c, d):
    require(pair in PAIR_NAMES and mask in q.MASKS and (c, d) in set(product(p.ORDERS, repeat=2)),
            "Unregistered treatment")
    options = [f"{word} {noun}" for word in pair.split()]
    values = [(mask >> j) & 1 for j in q.SHIFTS]
    table = f"fresh-p{PAIR_NAMES.index(pair)}-{noun}-{mask:02d}"
    text = render(values, options, d, c)
    case = dict(id=f"{table}-c{c}-d{d}", partner_id=f"{table}-c{c}-d{1-d}", table=table,
                menu=noun, pair=pair, menu_order=0, display=list(q.DISPLAY), mask=mask, rows=values,
                worlds=list(p.WORLDS), options=options, clause=c, donor=d, text=text,
                text_sha256=r.sha(text.encode()))
    actual, extra = read_literal(case, text)
    require(not extra and actual == dict(zip(p.WORLDS, values, strict=True), default=d, alternative=1-d)
            and q.source(case, 0) == text, "Invalid source")
    return case


def build():
    prior = p.previous_nouns() | {w for block in p.NOUNS.values() for w in block.split()}
    nouns = {w for block in NOUNS.values() for w in block}
    require(len(nouns) == 8 and not nouns.intersection(prior), "Existing word or repeated noun")
    result = {}
    for bank, subset in NOUNS.items():
        cases = [case_for(*key) for key in product(subset, PAIR_NAMES, q.MASKS, p.ORDERS, p.ORDERS)]
        result[bank] = dict(cases=cases, nouns=list(subset), pairs=list(PAIR_NAMES))
    all_cases = [case for bank in result.values() for case in bank["cases"]]
    require(len(all_cases) == len({c["id"] for c in all_cases}) ==
            len({c["text_sha256"] for c in all_cases}) == N, "Duplicated sources")
    require(sum(len(arms(c)) for c in all_cases) == COUNTS["generations"], "Generation budget changed")
    return result


def tables(panel):
    grids = {}
    for case in panel["cases"]:
        key = case["clause"], case["donor"]
        grid = grids.setdefault(case["table"], {})
        require(key not in grid, "Repeated cell")
        grid[key] = case
    require(len(grids) == 72 and all(len(g) == 4 for g in grids.values()), "Missing input")
    return grids


def panels(prepare=False):
    r.banks()
    result = build()
    for bank, panel in result.items():
        path = FRESH/f"{bank}.json"
        if prepare:
            save_once(path, panel)
        require(panel == read(path), "Prospective panel changed")
        tables(panel)
    return result


def arms(case):
    return {**PRIMARY, **EXTRA} if case["pair"] in AUXILIARY else PRIMARY


def prompts(case):
    return {a: q.request(case, o, 0) for a, (_, o) in arms(case).items()}


def sources(case):
    return {str(i): q.source(case, i) for i, _ in arms(case).values()}


def writer_settings():
    return dict(plan_sha256=file_hash(TRANSFER), primary={a: list(v) for a, v in PRIMARY.items()},
                supplemental={a: list(v) for a, v in EXTRA.items()}, extra_on=list(AUXILIARY),
                cap=p.CAP, method="greedy", menu_order=0, evaluation="all")


def verify(row, case, signature, decoder=None):
    text = sources(case)
    require(row["id"] == case["id"] and row["runtime_sha256"] == signature
            and row["source_sha256"] == {k: r.sha(s.encode()) for k, s in text.items()},
            "Wrong source or stage")
    states = row["captures"]
    require(states.keys() == text.keys() and len({s["sha256"] for s in states.values()}) == len(text),
            "Source reused for different stored orders")
    for state in states.values():
        require(8 < state["physical"] <= 392, "Bad source length")
        v.check_state(state, states["0"]["physical"], 392)
    require(row["reports"].keys() == arms(case).keys(), "Missing or unplanned arm")
    requests = prompts(case)
    for name, (i, _) in arms(case).items():
        q.verify_output(row["reports"][name], states[str(i)], requests[name], decoder)


def written(banks, decoder=None):
    signature = q.closed("transfer", writer_settings(), banks, COUNTS)
    observed = {}
    for bank, panel in banks.items():
        for case, row in zip(panel["cases"], r.records(q.HERE/"transfer", bank), strict=True):
            verify(row, case, signature, decoder)
            observed[case["id"]] = row
    require(len(observed) == N, "Missing reports")
    return observed


if __name__ == "__main__":
    print({k: len(v["cases"]) for k, v in panels(prepare=True).items()}, COUNTS)
