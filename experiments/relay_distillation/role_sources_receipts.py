"""Input bindings and lossless raw record checks for the role source study (stdlib)."""

import gzip
from hashlib import sha256
import json
import re

from experiments.relay_distillation import role_sources_panel as p
from experiments.relay_distillation.active_edit_panel import file_hash, read, require

PLAN_HASH = "4961bc74a4304559608a59b09b17e0806d00cea02b1efeccb1ff86576fa0d5a3"
QUALIFY_SEAL = "2d1e0695e516166171ceff3b125627a2016aa732"
PIN = p.ROOT / "provenance/instruction_word_20261208/native/runtime.json"
PIN_HASH = "859b0bd87df7b7b5cedde65b12caedb7966a89086b3673ca3beabc9e71848756"
FORMATS = ("P4", "P6", "Z4", "Z6")
DIGEST = re.compile(r"[0-9a-f]{64}")


def sha(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def banks():
    require(file_hash(p.PROTOCOL) == PLAN_HASH and file_hash(PIN) == PIN_HASH, "Study inputs changed")
    result = p.candidates()
    for block, bank in result.items():
        folder = p.HERE / block
        require(bank == read(folder / "candidates.json"), "Panel differs from the original builder")
        p.locked_ledger(block)
        require(read(folder / "qualification/runtime.json")["seal"] == QUALIFY_SEAL,
                "Qualification is from another revision")
    return result


def bindings(stage, seal, extra):
    require(re.fullmatch(r"[a-f0-9]{40}", seal) and stage in ("write", "move", "read"), "Invalid run")
    pinned = read(PIN)
    inputs = {b: {name: file_hash(p.HERE / b / (name + ".json"))
                  for name in ("candidates", "qualified")} for b in p.BLOCKS}
    return dict(stage=stage, seal=seal, prior_runtime_sha256=PIN_HASH, protocol_sha256=PLAN_HASH,
                model=pinned["native"], relay_offsets="zero", edit_token_ids=pinned["edit_token_ids"],
                inputs=inputs, model_updates=0, final_opened=False, settings=extra)


def requests(case):
    return {f: p.request(case["options"], f.endswith("6")) for f in FORMATS}


def writer_settings():
    return dict(max_new_tokens=p.CAP, method="greedy", start_positions={"P": 392, "Z": 392},
                requests=list(FORMATS), prompt_menu_order=0)


def verify_generation(output, stops, decoder=None):
    ids, stop, token = (output[k] for k in ("token_ids", "stop", "stop_token_id"))
    require(isinstance(ids, list) and all(type(i) is int and i >= 0 and i not in stops for i in ids)
            and ((stop == "length" and len(ids) == p.CAP and token is None)
                 or (stop == "eos" and len(ids) < p.CAP and type(token) is int and token in stops)),
            "Invalid generation boundary")
    require(isinstance(output["text"], str) and sha(output["text"].encode()) == output["text_sha256"],
            "Text differs from receipt")
    if decoder is not None:
        require(decoder.decode(ids, skip_special_tokens=True,
                               clean_up_tokenization_spaces=False) == output["text"], "Token decode changed")


def verify_written(record, case, runtime_sha, stops, decoder=None):
    require(record["id"] == case["id"] and record["source_text_sha256"] == case["text_sha256"]
            and record["runtime_sha256"] == runtime_sha and record["requests"] == requests(case)
            and set(record["reports"]) == set(FORMATS), "Wrong writer source or request")
    require(set(record["states"]) == {"P", "Z"} and record["states"]["Z"]["physical"] == 8
            and 8 < record["states"]["P"]["physical"] <= 392, "Wrong writing geometry")
    for mode, report in record["reports"].items():
        state = record["states"][mode[0]]
        require(state["next_position"] == 392 and DIGEST.fullmatch(state["sha256"])
                and state["sha256"] == report["start_sha256"], "Writer did not begin at the locked state")
        verify_generation(report, stops, decoder)


def check_run(folder, stage, settings, counts):
    run, done = read(folder / "runtime.json"), read(folder / "closed.json")
    require(run == bindings(stage, run["seal"], settings), f"Invalid {stage} manifest")
    control = p.HERE / p.BLOCKS[0] / "qualification/archive_control.json"
    require(file_hash(folder / "archive_control.json") == file_hash(control), "Intact control changed")
    receipts = {name: file_hash(folder / f"{name}.jsonl.gz") for name in p.BLOCKS}
    expected = dict(stage=stage, model_updates=0, final_opened=False, calibration_judgments=8,
                    records_sha256=receipts, runtime_sha256=file_hash(folder / "runtime.json"),
                    archive_control_sha256=file_hash(control), **counts)
    require(expected == done, f"Incomplete {stage} closure")
    return done["runtime_sha256"]


def records(folder, name):
    with gzip.open(folder / f"{name}.jsonl.gz", "rb") as stream:
        for line in stream:
            obj = json.loads(line)
            require(line == canonical(obj), "Record is not canonical")
            yield obj


WRITE_COUNTS = dict(records=384, judgments=0, generations=1536, replay_judgments=0)


def written(panels, decoder=None):
    folder = p.HERE / "write"
    signature = check_run(folder, "write", writer_settings(), WRITE_COUNTS)
    stops = read(PIN)["native"]["stop_ids"]
    out = {}
    for bank, panel in panels.items():
        for record, case in zip(records(folder, bank), panel["cases"], strict=True):
            verify_written(record, case, signature, stops, decoder)
            require(record["id"] not in out, "Duplicate generated reports")
            out[record["id"]] = record
    require(len(out) == WRITE_COUNTS["records"], "Missing writer sources")
    return out


if __name__ == "__main__":
    print(len(written(banks())), "verified writer inputs")
