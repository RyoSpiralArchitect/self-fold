"""Replay stored states through both native updates without presenting the source text."""
import argparse
import json
from pathlib import Path
import sys

from capture_order import KVHost, REVISION, HASHES, WIDTH, LIMIT, REPORT, EDIT_INSTRUCTION, file_hash, publish
from role_capture import load_mid


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "zero-step", "checkpoint"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out is not None and args.out.exists():
        raise FileExistsError(args.out)
    run = args.run
    completion = json.loads((run / "capture-complete.json").read_text())
    lineage = json.loads((run / "lineage.json").read_text())
    require(completion["lineage_sha256"] == file_hash(run / "lineage.json") and
            completion["index_sha256"] == file_hash(run / "index.json"), "Incomplete or changed capture")
    require(args.checkpoint.name == lineage["checkpoint"] == REVISION and
            file_hash(args.zero_step) == lineage["zero_step_sha256"] == HASHES["zero_step"], "Wrong model")
    require((lineage["width"], lineage["max_report_tokens"], lineage["report"], lineage["edit"]) ==
            (WIDTH, LIMIT, REPORT, EDIT_INSTRUCTION), "Changed capture instructions")
    records = json.loads((run / "index.json").read_text())
    require(len(records) == completion["records"] == len({r["id"] for r in records}) == 56, "Wrong panel")
    first_tables = {menu: min(r["table_id"] for r in records if r["menu"] == menu)
                    for menu in {r["menu"] for r in records}}
    require(len(first_tables) == 4, "Expected four menus")
    for menu, first in first_tables.items():
        members = [r for r in records if r["menu"] == menu and r["table_id"] == first]
        require(len(members) == 4 and {(r["donor"], r["order"]) for r in members} ==
                {(d, o) for d in (0, 1) for o in ("default_first", "default_last")}, "Missing replay members")

    host = KVHost(args.checkpoint, width=WIDTH, adapter=args.zero_step)
    require(json.loads(json.dumps(host.identity)) == lineage["host"] and host.depth == 42, "Different model state")
    report_replays = []
    for i, r in enumerate(records, 1):
        def archived(key):
            expected = Path("states") / (r["id"] + "-" + key + ".npz")
            require(Path(r[key]) == expected, "Unexpected state path")
            result = load_mid(run / expected, host.depth)
            require(result.sha256() == r[key + "_sha"], "Changed stored " + key)
            return result

        state = archived("z1")
        direct, bridge = state.clone(), state.clone()
        require(state.sha256() == direct.sha256() == r["direct_input_sha"] ==
                bridge.sha256() == r["decoder_input_sha"], "Fork identity mismatch")
        require(host.update(direct, EDIT_INSTRUCTION).sha256() == archived("z2").sha256(), "Direct drift")
        report = r["report"]
        ids = report["token_ids"]
        require(isinstance(ids, list) and all(isinstance(t, int) and t >= 0 and t not in host.eos for t in ids),
                "Invalid emitted report token IDs")
        require((report["stop"] == "length" and len(ids) == LIMIT and report["stop_token_id"] is None) or
                (report["stop"] == "eos" and len(ids) < LIMIT and report["stop_token_id"] in host.eos),
                "Invalid greedy stop or emitted length")
        require(report["text"] == host.tokenizer.decode(ids, skip_special_tokens=True,
                clean_up_tokenization_spaces=False), "Token decoding differs from stored report")
        if r["table_id"] == first_tables[r["menu"]]:
            require(host.report(bridge, REPORT, LIMIT) == report, "Greedy report replay drift")
            report_replays.append(r["id"])
        reencoded = host.capture(report["text"])
        require(reencoded.sha256() == r["encoded_report_sha"], "Report re-encoding drift")
        require(host.update(reencoded, EDIT_INSTRUCTION).sha256() == archived("zb2").sha256(),
                "Language-route state drift")
        require(direct.sha256() == bridge.sha256() == state.sha256(), "Fork state changed during replay")
        if i % 8 == 0:
            print(f"verified {i}/{len(records)}", file=sys.stderr, flush=True)
    require(len(report_replays) == 16, "Missing greedy report replays")
    verification = {"status":"verified", "source_seal":lineage["source"],
                    "checkpoint":REVISION, "zero_step_sha256":HASHES["zero_step"],
                    "index_sha256":completion["index_sha256"], "lineage_sha256":completion["lineage_sha256"],
                    "stored_states_checked":3*len(records), "exact_forks":len(records),
                    "exact_direct_updates":len(records), "exact_reencodings":len(records),
                    "exact_language_updates":len(records), "exact_regenerations":len(report_replays),
                    "regenerated_record_ids":report_replays}
    if args.out is None:
        print(json.dumps(verification, indent=2, sort_keys=True))
    else:
        publish(args.out, verification)


if __name__ == "__main__":
    main()
