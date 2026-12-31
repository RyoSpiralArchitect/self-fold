"""Link every reading to its own edit and the exact pre-edit report, including errors."""

from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_crossing as old, row_order_fresh as f, row_order_panel as q
from experiments.relay_distillation import stored_start_panel as plan
from experiments.relay_distillation.active_edit_panel import file_hash, require
from experiments.relay_distillation.role_sources_routes import complementary

KINDS = ("given", "written")
DISPLAYS = ("own", "opposite")
MODES = tuple(f"{kind}{k}" for kind, k in product(KINDS, plan.STARTS))
JOIN = tuple(f"{mode}.{side}" for mode, side in product(MODES, DISPLAYS))
ISOLATED = tuple(mode+".text" for mode in MODES)
ROUTES = ("hidden", *JOIN, *ISOLATED)
PARITY = {"given0": "supplied", "given1": "supplied_next", "written0": "reset", "written1": "next"}
NOMINAL = f.N*len(plan.STARTS)*len(p.OPS)*len(ROUTES)*8
RECORDS = f.N * len(plan.STARTS)
PARITY_CHOICES = f.N*len(p.OPS)*(1+3*len(PARITY))*8


def key(case, s):
    return f"{case['id']}-s{s}"


def materials(case, s, writer):
    """The opposite report came from the other assignment with the same person."""
    texts = {}
    for display in DISPLAYS:
        own = display == "own"
        name = case["table"] if own else complementary(case)
        mask = case["mask"] if own else 15-case["mask"]
        subject = f"{name}-c{case['clause']}-d{case['donor']}"
        report = writer[subject]["reports"][str(s)]["text"]
        for k in plan.STARTS:
            texts[f"given{k}.{display}"] = q.visible(case, mask, k)
            texts[f"written{k}.{display}"] = plan.order(report, s, k)
    return texts


def representative(texts):
    """Never reuse an edit from another stored start, command or person."""
    require(texts.keys() == set(JOIN), "Unplanned text")
    links = {"hidden": "hidden"}
    lookup = {}
    for name in JOIN:
        links[name] = lookup.setdefault(("joined", texts[name]), name)
    for name in ISOLATED:
        links[name] = lookup.setdefault(("text", texts[name.split(".")[0]+".own"]), name)
    return links


def settings():
    return dict(writer_sha256=file_hash(plan.HERE/"write/closed.json"),
                prior_read_sha256=file_hash(q.HERE/"evaluate/closed.json"),
                cohort_sha256=file_hash(plan.PRIOR), routes=list(ROUTES),
                parity_modes=PARITY, operations=list(p.OPS), suffix=30, question=414,
                starts=[list(q.rotation(k)) for k in plan.STARTS],
                reuse="same stored source, command, kind and identical string")


def cost(banks, writer):
    n = sum(len(set(representative(materials(case, s, writer)).values()))
            for panel in banks.values() for case in panel["cases"] for s in plan.STARTS)
    actual = n*len(p.OPS)*8
    require(RECORDS == 4608 and NOMINAL == 3686400 and actual <= NOMINAL, "Wrong read budget")
    return dict(records=RECORDS, generations=0, nominal_judgments=NOMINAL, native_judgments=actual,
                reused=NOMINAL-actual, archived_comparisons=PARITY_CHOICES)


def check_prior(banks):
    return q.closed("evaluate", old.settings(), banks, old.COUNTS)


def prior_cases(panel, bank, old_writer, prior_sig):
    seen = {}
    for case, prior in zip(panel["cases"], r.records(q.HERE/"evaluate", bank), strict=True):
        old.check_record(case, prior, old_writer, prior_sig, seen)
        yield case, prior


def parity(row, prior):
    """All s=0 shared views must reproduce raw state hashes and votes, not only decisions."""
    require(row["s"] == 0 and row["source"] == prior["source"]
            and row["questions"] == prior["questions"], "Wrong baseline")
    links = {"hidden": "hidden"}
    for mode, previous in PARITY.items():
        for side in (*DISPLAYS, "text"):
            key, other = mode+"."+side, previous+"."+side
            if side != "text":
                for field in ("text_sha256", "captures"):
                    require(row[field][key] == prior[field][other], "Display parity changed")
            links[key] = other
    for op in p.OPS:
        new, before = row["edits"][op], prior["edits"][op]
        require(new["tail"] == before["tail"], "Edit parity changed")
        for a, b in links.items():
            require(r.canonical(new["cells"][row["aliases"][a]]) ==
                    r.canonical(before["cells"][prior["aliases"][b]]),
                    "Read parity changed")


def verify(row, case, s, writer, prior, signature, seen):
    rid = case["id"]
    texts = materials(case, s, writer)
    links = representative(texts)
    require(row["id"] == key(case, s) and row["s"] == s and row["runtime_sha256"] == signature
            and row["source"] == writer[rid]["captures"][str(s)]
            and row["questions"] == v.prompt_hashes(case)
            and row["text_sha256"] == {k: r.sha(t.encode()) for k, t in texts.items()}
            and row["aliases"] == links, "Different writer, prompts or pair")
    states = row["captures"]
    require(states.keys() == texts.keys() and set(row["edits"]) == set(p.OPS), "Incomplete intervention")
    for route, state in states.items():
        require(8 < state["physical"] <= 392, "Bad report width")
        v.check_state(state, state["physical"], 392)
        v.same(seen, ("capture", texts[route]), state, "Different encoding of identical report")
    for op, result in row["edits"].items():
        tail, cells = result["tail"], result["cells"]
        v.check_state(tail, 30)
        require(cells.keys() == set(links.values()), "Missing measured cells or duplicate")
        require(all(cells["hidden"][k] == tail[k] for k in tail), "Wrong hidden-only state")
        for route, item in cells.items():
            if route == "hidden":
                width = 30
            elif route in ISOLATED:
                prefix = route.split(".")[0]+".own"
                width = states[prefix]["physical"] + 22
                v.same(seen, ("text", case["pair"], case["menu"], op, texts[prefix]), item,
                       "Text-only answers depended on more than the words")
            else:
                width = states[route]["physical"] + 22
            v.check_state(item, width)
            v.validate_votes(item["votes"])
    if s == 0:
        parity(row, prior)


def verified(banks, writer):
    """Yield per block to keep the offline replay bounded in memory."""
    sig = plan.closed("read", settings(), banks, cost(banks, writer))
    before = check_prior(banks)
    original = f.written(banks)
    count = n = 0
    for bank, panel in banks.items():
        seen, rows = {}, {}
        data = r.records(plan.HERE/"read", bank)
        for case, prior in prior_cases(panel, bank, original, before):
            for s in plan.STARTS:
                row = next(data, None)
                require(row is not None, "Missing read record")
                verify(row, case, s, writer, prior, sig, seen)
                rows[case["id"], s] = row
                count += sum(len(edit["cells"])*8 for edit in row["edits"].values())
        require(next(data, None) is None and len(rows) == 4*len(panel["cases"]), "Incomplete read block")
        n += len(rows)
        yield bank, rows
    require(n == RECORDS and count == cost(banks, writer)["native_judgments"], "Unexpected dose")
