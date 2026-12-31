"""Frozen display, report and isolation controls for the crossed noun test."""
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_fresh as f, row_order_panel as q
from experiments.relay_distillation.active_edit_panel import file_hash, require
from experiments.relay_distillation.role_sources_routes import complementary

# Read the updated original with two prefixes per format. Each format also has a
# text-only edit made from the emitted or supplied words without any original state.
FORMATS = ("supplied", "supplied_next", "original", "next", "reset")
POSITIONS = ("own", "opposite")
JOINS = tuple(f"{name}.{pos}" for name, pos in product(FORMATS, POSITIONS))
TEXT = tuple(name+".text" for name in FORMATS)
READS = ("hidden", *JOINS, *TEXT)
COUNTS = dict(records=f.N, generations=0, nominal_judgments=f.N*4*len(READS)*8,
              parity_reports=0, parity_judgments=0)


def reset(text):
    """Fixed inverse permutation. Do not inspect addresses or action names."""
    parts = text.split("\n")
    return "\n".join(parts[-1:]+parts[:-1]) if len(parts) == 4 else text


def settings():
    return dict(plan_sha256=file_hash(f.TRANSFER), writer_sha256=file_hash(q.HERE/"transfer/closed.json"),
                reads=list(READS), operations=list(p.OPS), suffix=30, question_start=414,
                reuse="same capture bytes and read within a source and command")


def materials(case, reports):
    def for_mask(table, mask, pos):
        rid = f"{table}-c{case['clause']}-d{case['donor']}"
        texts = reports[rid]["reports"]
        own = texts["original"]["text"]
        shifted = texts["next"]["text"]
        return {f"supplied.{pos}": q.visible(case, mask, 0),
                f"supplied_next.{pos}": q.visible(case, mask, 1),
                f"original.{pos}": own, f"next.{pos}": shifted, f"reset.{pos}": reset(shifted)}
    return {**for_mask(case["table"], case["mask"], "own"),
            **for_mask(complementary(case), 15-case["mask"], "opposite")}


def representatives(texts):
    """One edit or read for byte-identical combined inputs within a single command."""
    require(set(texts) == set(JOINS), "Missing surface")
    names = {"hidden": "hidden"}
    lookup = {}
    for key in JOINS:
        names[key] = lookup.setdefault(("joined", texts[key]), key)
    for name in FORMATS:
        key = name+".text"
        text = texts[name+".own"]
        names[key] = lookup.setdefault(("only", text), key)
    return names


def check_record(case, row, writer, signature, seen):
    rid = case["id"]
    texts = materials(case, writer)
    aliases = representatives(texts)
    require(row["id"] == rid and row["runtime_sha256"] == signature
            and row["source"] == writer[rid]["captures"]["0"]
            and row["questions"] == v.prompt_hashes(case)
            and row["text_sha256"] == {k: r.sha(s.encode()) for k, s in texts.items()}
            and row["aliases"] == aliases, "Read changed a source, report or operation")
    states = row["captures"]
    require(states.keys() == texts.keys() and set(row["edits"]) == set(p.OPS), "Incomplete intervention")
    for key, state in states.items():
        require(8 < state["physical"] <= 392, "Bad report width")
        v.check_state(state, state["physical"], 392)
        v.same(seen, ("capture", texts[key]), state, "Different encodings of the same words")
    v.same(seen, ("source", rid), row["source"], "Pre-edit state changed")
    expanded = {}
    for op, result in row["edits"].items():
        tail, cells = result["tail"], result["cells"]
        v.check_state(tail, 30)
        require(cells.keys() == set(aliases.values()), "Missing measured cells or duplicate")
        require(all(cells["hidden"][k] == tail[k] for k in tail), "Wrong hidden-only state")
        for key in READS:
            item = cells[aliases[key]]
            if key == "hidden":
                width = 30
            elif key in TEXT:
                prefix = key.split(".")[0]+".own"
                width = states[prefix]["physical"] + 22
                v.same(seen, ("text", case["pair"], case["menu"], op, texts[prefix]), item,
                       "Text-only answers depend on something beyond the text")
            else:
                width = states[key]["physical"] + 22
            v.check_state(item, width)
            v.validate_votes(item["votes"])
        expanded[op] = {k: cells[a] for k, a in aliases.items()}
    return expanded


def verified(banks, writer):
    signature = q.closed("evaluate", settings(), banks, COUNTS)
    observed = {}
    for bank, panel in banks.items():
        seen = {}
        for case, row in zip(panel["cases"], r.records(q.HERE/"evaluate", bank), strict=True):
            rid = case["id"]
            observed[rid] = check_record(case, row, writer, signature, seen)
    require(len(observed) == f.N, "Missing source")
    return observed


def cost(banks, writer):
    calls = sum(len(set(representatives(materials(case, writer)).values()))*4*8
                for bank in banks.values() for case in bank["cases"])
    return dict(native_judgments=calls, nominal_judgments=COUNTS["nominal_judgments"],
                reused=COUNTS["nominal_judgments"]-calls, generations=f.COUNTS["generations"])
