"""Collect intact endpoint judgments, then intervene only on an independently sealed panel."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import torch

from experiments.relay_distillation.address_token_native import load_raw, token_positions
from experiments.relay_distillation.edit_tail_native import CROSS, CROSS_SHA
from experiments.relay_distillation.expanded_analysis import digest, read, require
from experiments.relay_distillation.fit_evaluate import check_manifest, encoded, locked, sha, write_atomic
from experiments.relay_distillation.instruction_word_native import ARMS, WORD_IDS, WORD_POSITIONS, measure_words
from experiments.relay_distillation.pilot_panel import questions
from experiments.relay_distillation.report_cut_timing import append, measure, physical, restore_prefix, suffix
from experiments.relay_distillation.report_reentry_native import EDITS, open_endpoint
from experiments.relay_distillation.train import ROOT

PRIOR_RUNTIME = ROOT / "provenance/instruction_word_20261208/native/runtime.json"
PRIOR_RUNTIME_SHA = "859b0bd87df7b7b5cedde65b12caedb7966a89086b3673ca3beabc9e71848756"
CONTROL = ("train-0-03-p0-c0-d0", 0, "set0")
FIELDS = ("id", "menu_order", "partner_id", "text_sha256")
DESTINATIONS = ("set0", "set2", "set3")


def check_seal(args):
    def git(*command):
        return subprocess.check_output(["git", *command], cwd=ROOT).decode().strip()

    require(git("rev-parse", "HEAD") == args.seal and not git("status", "--porcelain", "-uno"),
            "Run inside the sealed clean checkout")
    require(not args.out.resolve().is_relative_to(ROOT), "Use an output directory outside the checkout")
    inputs = [Path(__file__), args.candidates, args.protocol]
    if args.stage == "intervene":
        inputs.append(args.panel)
        if args.reverse_protocol:
            inputs.append(args.reverse_protocol)
    for path in inputs:
        relative = path.resolve().relative_to(ROOT.resolve())
        require(git("rev-parse", f"HEAD:{relative}") == git("hash-object", str(path)),
                f"Input is absent from the seal or changed: {relative}")


def paired_cases(candidates):
    cases = {(r["id"], r["menu_order"]): r for r in candidates["cases"]}
    require(len(cases) == len(candidates["cases"]) == 96, "Expected 96 distinct donor presentations")
    pairs = []
    for (rid, cue), own in cases.items():
        partner = cases[own["partner_id"], cue]
        require(cue == 0 and partner["partner_id"] == rid and own["donor"] in (0, 1)
                and own["donor"] == 1 - partner["donor"]
                and all(own[k] == partner[k] for k in ("table", "clause", "rows", "options"))
                and own["text_sha256"] == sha(own["text"].encode()), f"Invalid pair for {rid}")
        if own["donor"] == 0:
            pairs.append((own, partner))
    require(len(pairs) == len({(p["table"], p["clause"]) for p, _ in pairs}) == 48, "Incomplete paired bank")
    return pairs


def capture_pair(host, pair):
    ref = host.reference
    reports = []
    for case in pair:
        tokens = [ref.tokenizer.bos_token_id] + ref._ids("<start_of_turn>user\n" + case["text"])
        require(len(ref.relay) == 8 and len(tokens) <= ref.width, "Report exceeds archived geometry")
        reports.append(append(host, None, tokens + ref.relay, ref.width - len(tokens), False))
    require(reports[0].next_pos == reports[1].next_pos == 392
            and physical(reports[0]) == physical(reports[1]),
            f"Donors have different report geometry: {[c['id'] for c in pair]}")
    return reports


def intact_state(host, own, opposed, edit_ids):
    """Edit with own report, then restore the opposed report immediately before the read."""
    updated = append(host, own, edit_ids, own.next_pos, False)
    joined = restore_prefix(opposed, suffix(updated, 8 + len(edit_ids)))
    require(physical(joined) == physical(updated) == physical(own) + len(edit_ids)
            and joined.next_pos == updated.next_pos == 414, "Changed opposed-report edit geometry")
    return joined


def intact_cell(host, case, state, op):
    return dict(state_sha256=state.sha256(), physical=physical(state), next_position=state.next_pos,
                judgments=measure(host, state, case, op, questions(case)))


def archive_control(host, ids):
    rid, cue, op = CONTROL
    cases = {(c["id"], c["menu_order"]): c for c in read(CROSS / "panel.json")["cases"]}
    own = cases[rid, cue]
    reports = capture_pair(host, (own, cases[own["partner_id"], cue]))
    state = intact_state(host, *reports, ids[op])
    observed = intact_cell(host, own, state, op)
    archive = load_raw(CROSS / "native/records.jsonl.gz", CROSS_SHA)[rid, cue]["routes"]["crossed"]
    reference = dict(state_sha256=archive["updated_sha256"][op], physical=archive["physical"][op],
                     next_position=archive["next_position"][op], judgments=[r for r in archive["judgments"] if r["op"] == op])
    require(observed == reference and len(observed["judgments"]) == 8,
            "Same-host archive parity failed on intact state, native logits or greedy IDs")
    return dict(id=rid, menu_order=cue, op=op, archive_sha256=CROSS_SHA, cell=observed)


def qualification_inputs(args, pairs):
    """Bind the measured intact cells and independently check the exact eligible Cartesian pairs."""
    panel = read(args.panel)
    hashes = {f"qualification_{key}_sha256": digest(args.qualification / name) for key, name in (
        ("records", "records.jsonl.gz"), ("runtime", "runtime.json"), ("closed", "closed.json"))}
    require(all(panel[k] == v for k, v in hashes.items())
            and panel["candidates_sha256"] == digest(args.candidates), "Panel references different intact evidence")
    destinations = DESTINATIONS
    if args.reverse_protocol:
        destinations = ("set1",)
        hashes["reverse_protocol_sha256"] = digest(args.reverse_protocol)
        require(panel["reverse_protocol_sha256"] == hashes["reverse_protocol_sha256"]
                and len(panel["units"]) == 6, "Expected the six reverse directions")
    runtime = read(args.qualification / "runtime.json")
    closure = read(args.qualification / "closed.json")
    require(runtime["stage"] == closure["stage"] == "qualify" and runtime["protocol_sha256"] == digest(args.protocol)
            and runtime["candidates_sha256"] == digest(args.candidates)
            and closure["records_sha256"] == hashes["qualification_records_sha256"]
            and closure["runtime_sha256"] == hashes["qualification_runtime_sha256"]
            and closure["record_count"] == 96 and closure["judgments"] == 3072, "Incomplete qualification stage")
    with gzip.open(args.qualification / "records.jsonl.gz", "rt") as stream:
        raw = [json.loads(line) for line in stream]
    endpoints = {(r["id"], r["menu_order"]): r for r in raw}
    expected, operations = set(), defaultdict(list)
    for pair in pairs:
        good = []
        for case in pair:
            row = endpoints[case["id"], case["menu_order"]]
            require(all(row[k] == case[k] for k in FIELDS) and set(row["cells"]) == set(EDITS)
                    and row["runtime_sha256"] == hashes["qualification_runtime_sha256"], "Wrong qualification case")
            donor_good = set()
            for op, cell in row["cells"].items():
                js = cell["judgments"]
                require(len(js) == 8 and all(j["margin"] == j["a"] - j["b"] for j in js),
                        "Incomplete qualification evidence")
                if all(j["margin"] * (1 if j["gold"] == "A" else -1) > 0 for j in js):
                    donor_good.add(op)
            good.append(donor_good)
        group = tuple(r["id"] for r in pair), pair[0]["menu_order"]
        shared = good[0] & good[1]
        for i in shared:
            for j in shared.intersection(destinations) - {i}:
                expected.add((*group, i, j))
    require(len(raw) == len(endpoints) == 96, "Duplicate intact records")
    observed = set()
    for unit in panel["units"]:
        group = tuple(unit["donor_ids"]), unit["menu_order"]
        i, j = unit["recipient_op"], unit["source_op"]
        observed.add((*group, i, j))
        operations[group].append((i, j))
    require(len(observed) == len(panel["units"]) and observed == expected,
            "Sealed panel does not enumerate exactly the independently qualified endpoints")
    return endpoints, operations, dict(qualified_sha256=digest(args.panel), **hashes)


def qualify_pair(host, pair, ids, runtime_sha, cases_dir):
    reports = capture_pair(host, pair)
    results = []
    for donor, case in enumerate(pair):
        row = {k: case[k] for k in FIELDS}
        cells = {}
        for op in EDITS:
            state = intact_state(host, reports[donor], reports[1 - donor], ids[op])
            cells[op] = intact_cell(host, case, state, op)
        row.update(runtime_sha256=runtime_sha, cells=cells)
        check_manifest(cases_dir / f"{case['id']}-m{case['menu_order']}.json", row)
        results.append(row)
    return results


def intervene_pair(host, pair, directions, ids, endpoints, runtime_sha, cases_dir):
    reports = capture_pair(host, pair)
    checked, results = [], []
    needed = sorted({op for direction in directions for op in direction})
    for donor, case in enumerate(pair):
        states = {}
        ref = endpoints[case["id"], case["menu_order"]]["cells"]
        for op in needed:
            state = intact_state(host, reports[donor], reports[1 - donor], ids[op])
            observed = intact_cell(host, case, state, op)
            require(observed == ref[op], f"Qualification replay differs for {case['id']} {op}")
            checked.append(dict(id=case["id"], menu_order=case["menu_order"], op=op, cell_sha256=sha(encoded(observed))))
            states[op] = state
        for i, j in directions:
            row = {k: case[k] for k in FIELDS}
            arms = measure_words(host, case, states, i, j)
            for arm, absolute in ARMS.items():
                cell = arms["cells"][arm]
                require(cell["physical"] == ref[i]["physical"] and cell["next_position"] == 414
                        and arms["positions"][arm] == [cell["physical"] - 414 + p for p in absolute],
                        "Wrong intervention coordinates")
                require(len(cell["judgments"]) == 8 and all(
                    all(choice[k] == original[k] for k in ("row", "order", "gold", "op", "prompt_sha256"))
                    for choice, original in zip(cell["judgments"], ref[i]["judgments"], strict=True)),
                    "Arm changed the native questions")
            row.update(recipient_op=i, source_op=j, runtime_sha256=runtime_sha, **arms)
            check_manifest(cases_dir / f"{case['id']}-m{case['menu_order']}-{i}-{j}.json", row)
            results.append(row)
    return checked, results


def close(args, rows, checked, units):
    out = args.out
    path = out / "records.jsonl.gz"
    data = gzip.compress(b"".join(encoded(r) for r in rows), mtime=0)
    if path.exists():
        require(path.read_bytes() == data, "Different raw records already exist")
    else:
        write_atomic(path, data)
    judgment_count = sum(len(cell["judgments"]) for row in rows for cell in row["cells"].values())
    stage = args.stage
    require((stage == "qualify" and len(rows) == 96 and judgment_count == 3072)
            or (stage == "intervene" and len(rows) == 2 * units and judgment_count == 48 * units),
            "Incomplete native measurement")
    extra = {}
    if stage == "intervene":
        check_manifest(out / "replay.json", checked)
        extra.update(replay_sha256=digest(out / "replay.json"), directed_units=units)
    check_manifest(out / "closed.json", dict(stage=stage, records_sha256=digest(path),
                   runtime_sha256=digest(out / "runtime.json"), archive_control_sha256=digest(out / "archive_control.json"),
                   record_count=len(rows), judgments=judgment_count, calibration_judgments=8,
                   replay_judgments=8 * len(checked), model_updates=0, generations=0, final_opened=False, **extra))


def run(args):
    check_seal(args)
    pairs = paired_cases(read(args.candidates))
    require(digest(PRIOR_RUNTIME) == PRIOR_RUNTIME_SHA, "Archived host manifest changed")
    prior = read(PRIOR_RUNTIME)
    endpoints, directions, bindings = {}, {}, {}
    if args.stage == "intervene":
        endpoints, directions, bindings = qualification_inputs(args, pairs)
    cases_dir = args.out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    with locked(args.out, "run"), torch.inference_mode():
        torch.set_num_threads(2)
        host, native = open_endpoint(args)
        require(native == prior["native"], "Frozen host differs from archive")
        host.offsets.zero_()
        ids, address_words = token_positions(host.reference, prior)
        for word, absolute in WORD_POSITIONS.items():
            for tokens in ids.values():
                token = tokens[absolute - 392]
                require(token == WORD_IDS[word] and
                        host.reference.tokenizer.decode([token], clean_up_tokenization_spaces=False).strip() == word,
                        f"Unexpected token for {word}")
        manifest = dict(stage=args.stage, seal=args.seal, model=native, menu_ids=[0], relay_offsets="zero",
                        candidates_sha256=digest(args.candidates), protocol_sha256=digest(args.protocol),
                        archive_sha256=CROSS_SHA, prior_runtime_sha256=PRIOR_RUNTIME_SHA, edit_token_ids=ids,
                        address_tokens=address_words, absolute_positions=ARMS, word_token_ids=WORD_IDS,
                        model_updates=0, generations=0, **bindings)
        check_manifest(args.out / "runtime.json", manifest)
        runtime_sha = digest(args.out / "runtime.json")
        check_manifest(args.out / "archive_control.json", archive_control(host, ids))
        rows, checked = [], []
        for index, pair in enumerate(pairs, 1):
            group = tuple(r["id"] for r in pair), pair[0]["menu_order"]
            if args.stage == "qualify":
                rows.extend(qualify_pair(host, pair, ids, runtime_sha, cases_dir))
            elif group in directions:
                replays, results = intervene_pair(host, pair, directions[group], ids, endpoints, runtime_sha, cases_dir)
                checked.extend(replays)
                rows.extend(results)
            else:
                continue
            print(f"{args.stage}: group {index}/{len(pairs)}, {len(rows)} donor records", flush=True)
        require(not torch.count_nonzero(host.offsets).item(), "Frozen offsets changed")
        close(args, rows, checked, sum(map(len, directions.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("qualify", "intervene"):
        cli = sub.add_parser(stage)
        path_args = ["checkpoint", "training", "evaluation", "candidates", "protocol", "out"]
        if stage == "intervene":
            path_args.extend(["panel", "qualification"])
            cli.add_argument("--reverse-protocol", type=Path)
        for key in path_args:
            cli.add_argument("--" + key, type=Path, required=True)
        cli.add_argument("--seal", required=True)
    torch.set_num_interop_threads(1)
    run(parser.parse_args())
