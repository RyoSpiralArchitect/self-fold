"""Study 35. Fixed cyclic interventions and lossless receipts, standard library only."""
import re

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation.active_edit_panel import file_hash, read, require

HERE = p.ROOT / "provenance/row_order_20261226"
BASE = "211a39a21e5371b286a8b483e48042009418d9c3"
DISPLAY = tuple(p.DISPLAY)
SHIFTS = tuple(range(4))
ARMS = {"original": (0, 0, 0), "menu": (0, 0, 1)}
for step in SHIFTS[1:]:
    ARMS[f"input{step}"] = (step, 0, 0)
    ARMS[f"output{step}"] = (0, step, 0)
    ARMS[f"both{step}"] = (step, step, 0)
NEW = tuple(list(ARMS)[1:])
MASKS = (3, 5, 6, 9, 10, 12)
COUNTS = dict(records=384, generations=3840, judgments=0, parity_reports=4, parity_judgments=0)


def rotation(k):
    require(k in SHIFTS, "Invalid rotation")
    return DISPLAY[k:] + DISPLAY[:k]


def visible(case, mask, k):
    require(mask in MASKS, "Not a balanced assignment")
    return "\n".join(f"{case['options'][(mask >> i) & 1]} applies at {p.WORLDS[i]}." for i in rotation(k))


def source(case, k):
    text = visible(case, case["mask"], k) + "\n" + "\n".join(case["text"].splitlines()[4:])
    require(k or text == case["text"], "Baseline input mismatch")
    return text


def request(case, k, menu):
    options = case["options"]
    lines = p.request(options[::-1] if menu else options).splitlines()
    require(len(lines) == 5, "Unexpected template")
    return "\n".join([lines[0], *lines[1+k:], *lines[1:1+k]])


def write_settings():
    return dict(arms={k: list(v) for k, v in ARMS.items()}, cap=p.CAP, method="greedy",
                old_sha256=file_hash(p.HERE / "write/closed.json"))


def manifest(stage, seal, settings, panels):
    require(re.fullmatch(r"[a-f0-9]{40}", seal), "Missing seal")
    return dict(stage=stage, seal=seal, base=BASE, settings=settings,
                protocol_sha256=file_hash(HERE/"PROTOCOL.md"), model=read(r.PIN)["native"],
                panel_sha256={k: r.sha(r.canonical(v)) for k, v in panels.items()},
                offsets="zero", model_updates=0, final_opened=False)


def closure(stage, signature, checksums, counts):
    return dict(stage=stage, runtime_sha256=signature, records_sha256=checksums, calibration_judgments=8,
                archive_control_sha256=file_hash(p.HERE / p.BLOCKS[0] / "qualification/archive_control.json"),
                model_updates=0, final_opened=False, **counts)


def closed(stage, settings, panels, counts):
    folder = HERE / stage
    meta = read(folder/"runtime.json")
    require(meta == manifest(stage, meta["seal"], settings, panels), "Study inputs changed")
    hashes = {k: file_hash(folder/f"{k}.jsonl.gz") for k in panels}
    signature = file_hash(folder/"runtime.json")
    done = closure(stage, signature, hashes, counts)
    require(done == read(folder/"closed.json") and done["archive_control_sha256"]
            == file_hash(folder/"archive_control.json"), "Closed stage differs")
    return signature


def verify_output(value, state, prompt, decoder=None):
    require(value["start_sha256"] == state["sha256"] and value["request"] == prompt,
            "Report read from the wrong capture or request")
    r.verify_generation(value, STOPS, decoder)


STOPS = read(r.PIN)["native"]["stop_ids"]


def verify_writer(record, case, old, signature, replay, decoder=None):
    rid = case["id"]
    require(record["id"] == rid and record["runtime_sha256"] == signature, "Wrong writer record")
    states = record["captures"]
    base = old[rid]["states"]["P"]
    require(set(states) == set(map(str, SHIFTS)) and states["0"] == base, "Wrong starting capture")
    for item in states.values():
        require(item["physical"] == base["physical"] and item["next_position"] == 392
                and r.DIGEST.fullmatch(item["sha256"]), "Bad capture geometry")
    require(len({v["sha256"] for v in states.values()}) == 4, "Unchanged capture under rotation")
    require(record["source_sha256"] == [r.sha(source(case, k).encode()) for k in SHIFTS], "Source changed")
    results = record["reports"]
    require(set(results) == set(ARMS if replay else NEW), "Missing report")
    for arm, output in results.items():
        i, o, menu = ARMS[arm]
        verify_output(output, states[str(i)], request(case, o, menu), decoder)
    if replay:
        original = dict(old[rid]["reports"]["P4"], request=old[rid]["requests"]["P4"])
        require(results["original"] == original, "Writer parity failed")


def writers(panels, old):
    signature = closed("write", write_settings(), panels, COUNTS)
    data = {}
    for bank, panel in panels.items():
        for n, (case, row) in enumerate(zip(panel["cases"], r.records(HERE/"write", bank), strict=True)):
            verify_writer(row, case, old, signature, n == 0)
            rid = case["id"]
            data[rid] = dict(row["reports"], original=old[rid]["reports"]["P4"])
    require(len(data) == 384, "Missing writer")
    return data
