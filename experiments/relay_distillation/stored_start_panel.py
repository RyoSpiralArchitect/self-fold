"""Study 36. Reuse the full study 35 panel, including failures, at four stored starts."""

import csv
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation import row_order_fresh as f, row_order_panel as q
from experiments.relay_distillation.active_edit_panel import file_hash, read, require

HERE = p.ROOT / "provenance/stored_start_20261227"
BASE = "5177b430ba56a4d3a07b494ae26f1e381d6a55fd"
STARTS = (0, 1, 2, 3)
WORDS = tuple(p.WORLDS[j] for j in q.DISPLAY)
WRITES = dict(records=1152, scheduled_reports=4608, archived_reports=1536,
              generations=3072, parity_reports=8, judgments=0)
PRIOR = q.HERE/"stability.csv"


def start_after(s):
    require(s in STARTS, "Unknown start")
    return (s + 1) % 4


def order(text, s, display):
    """Move intact lines by a fixed offset, without reading names or addresses."""
    require(display in STARTS, "Unknown display")
    n = (display - start_after(s)) % 4
    lines = text.split("\n")
    return "\n".join(lines[n:] + lines[:n]) if len(lines) == 4 else text


def identity(table, c, j):
    return f"{table}-c{c}-j{j}"


def cohorts():
    """Never use study 36 outcomes to select which prior examples to follow."""
    out = {}
    with PRIOR.open(newline="") as stream:
        for x in csv.DictReader(stream):
            if x["route"] != "reset":
                continue
            key = identity(x["table"], x["clause"], x["j"])
            require(key not in out, "Duplicated previous crossing")
            focus = x["j"] == "2" and x["exact"] == "1" and x["kept"] == "48"
            own = x["choices"][::2] == "00110011"
            if focus:
                require(x["choices"][1::2] != "00110011", "Unexpected prior success")
            out[key] = dict(focus=focus, own=focus and own, success=x["endpoint"] == "1")
    require(len(out) == 1152 and [sum(d[k] for d in out.values()) for k in ("focus", "own", "success")]
            == [252, 42, 98], "Prior support changed")
    return out


def archives(case):
    return {0: "next", 2: "advance"} if case["pair"] in f.AUXILIARY else {0: "next"}


def scheduled(panel):
    sampled = set()
    for case in panel["cases"]:
        prior = archives(case)
        replay = tuple(k for k in prior if k not in sampled)
        sampled.update(prior)
        yield case, replay
    require(sampled == {0, 2}, "Missing parity starts")


def panels():
    banks = f.panels()
    cases = [case for bank in banks.values() for case in bank["cases"]]
    keys = [identity(x["table"], x["clause"], j) for x in cases
            if x["donor"] == 0 and x["mask"] < 8 for j in STARTS]
    require(len(set(keys)) == len(keys) == 1152 and set(keys) == set(cohorts()), "Panel changed")
    require(len(cases) == WRITES["records"] and len(cases)*4 == WRITES["scheduled_reports"]
            and sum(len(archives(c)) for c in cases) == WRITES["archived_reports"]
            and sum(4-len(archives(c)) for c in cases) == WRITES["generations"]
            and sum(len(t) for b in banks.values() for _, t in scheduled(b)) == WRITES["parity_reports"],
            "Unexpected writer budget")
    return banks


def settings():
    return dict(order=[list(q.rotation(k)) for k in STARTS], cap=p.CAP, method="greedy",
                issue_at=[start_after(s) for s in STARTS], names="original", previous=file_hash(PRIOR),
                transfer=file_hash(q.HERE/"transfer/closed.json"),
                auxiliary=list(f.AUXILIARY), parity="first archived per start in each block")


def manifest(stage, seal, config, banks):
    require(stage in ("write", "read"), "Unknown stage")
    data = q.manifest(stage, seal, config, banks)
    return dict(data, base=BASE, protocol_sha256=file_hash(HERE/"PROTOCOL.md"),
                edit_token_ids=read(r.PIN)["edit_token_ids"])


def closed(stage, config, banks, counts):
    path = HERE/stage
    meta = read(path/"runtime.json")
    require(meta == manifest(stage, meta["seal"], config, banks), "Settings changed")
    signature = file_hash(path/"runtime.json")
    checksums = {bank: file_hash(path/f"{bank}.jsonl.gz") for bank in banks}
    receipt = q.closure(stage, signature, checksums, counts)
    require(read(path/"closed.json") == receipt
            and file_hash(path/"archive_control.json") == receipt["archive_control_sha256"],
            "Missing or inconsistent records")
    return signature


def verify_write(row, case, replay, old, signature, decoder=None):
    rid = case["id"]
    sources = {str(s): r.sha(q.source(case, s).encode()) for s in STARTS}
    require(row["id"] == rid and row["runtime_sha256"] == signature and row["source_sha256"] == sources
            and len(set(sources.values())) == 4, "Source or stage changed")
    states = row["captures"]
    prior = archives(case)
    require(states.keys() == sources.keys() == row["reports"].keys()
            and len({s["sha256"] for s in states.values()}) == 4, "Missing distinct captures")
    require(row["replays"] == list(replay) and row["archive"] == {str(s): k for s, k in prior.items()},
            "Parity or reuse changed")
    width = old[rid]["captures"]["0"]["physical"]
    require(8 < width <= 392, "Bad source geometry")
    for s in STARTS:
        item, report = states[str(s)], row["reports"][str(s)]
        v.check_state(item, width, 392)
        if s in prior:
            require(item == old[rid]["captures"][str(s)] and report == old[rid]["reports"][prior[s]],
                    "Archived capture or emission differs")
        q.verify_output(report, item, q.request(case, start_after(s), 0), decoder)


def written(banks, decoder=None):
    old = f.written(banks, decoder)
    sig = closed("write", settings(), banks, WRITES)
    records = {}
    for bank, panel in banks.items():
        for (case, replay), row in zip(scheduled(panel), r.records(HERE/"write", bank), strict=True):
            verify_write(row, case, replay, old, sig, decoder)
            records[case["id"]] = row
    require(len(records) == WRITES["records"], "Missing writer")
    return records


def quartet(case, s, records):
    masks = (case["mask"], 15-case["mask"])
    prefix, c = case["table"].rsplit("-", 1)[0], case["clause"]
    return all(records[f"{prefix}-{m:02}-c{c}-d{d}"]["reports"][str(s)]["text"]
               == q.visible(case, m, start_after(s)) for m, d in product(masks, p.ORDERS))
