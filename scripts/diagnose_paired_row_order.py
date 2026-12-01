"""Score the public PR #44 archive or run the registered frozen-writer diagnosis."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
import subprocess

from selffold.row_order_diagnostic import COORDS, score_report

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "provenance/paired_row_objectives_20261124"
PUBLIC = ROOT / "provenance/paired_writer_20261123/design.json"
VOCABULARY = ROOT / "data/within_topic_wording_20261103.json"
ARCHIVE_MANIFEST = "c76b32589f89cce20206993bc8758a022e2dfb2108e150b6a4bfa09fde425e1d"
DESIGN_SHA = "6318e74a04dc438ba172d7edc797129657b24d31684df23f9a1768633a82aac7"
VOCABULARY_SHA = "aeee777aa4d5cd90db4c30ec52d3320aec38bf10290afcb648fae4cfa869d772"
SEEDS = (257, 258, 259)
ROTATIONS = range(len(COORDS))
MODES = ("legacy", *(f"report_{i}" for i in ROTATIONS), *(f"single_{i}" for i in ROTATIONS))
LEGACY_REQUEST = (
    "Write a reusable five-line report. List the complete action name for off/off, "
    "off/on, on/off, on/on, then the default action. Use the labels off/off, off/on, "
    "on/off, on/on, default, each followed by = and the action name. No commentary."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check_file(path, expected):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"File hash differs: {path}")


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()


def rotation(index):
    return COORDS[index:] + COORDS[:index]


def requested_order(mode):
    if mode == "legacy":
        return COORDS
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    index = int(mode[-1])
    return rotation(index) if mode.startswith("report_") else (COORDS[index],)


def diagnostic_prompt(legacy_prompt, mode):
    prefix, suffix, trailing = legacy_prompt.partition(LEGACY_REQUEST)
    if not suffix or trailing:
        raise ValueError("Legacy writer request changed")
    if mode == "legacy":
        return legacy_prompt
    labels = requested_order(mode)
    if len(labels) == 1:
        label = labels[0]
        return prefix + (
            f"Write exactly one line for {label}. Use the label {label}, followed by = and "
            "the complete action name. No commentary."
        )
    return prefix + (
        f"Write exactly five lines in this order: {', '.join(labels)}, default. "
        "Use each label followed by = and the complete action name. No commentary."
    )


def panel_keys(cfg):
    return {
        "/".join(map(str, key)): key
        for key in product(cfg["menus"], cfg["test_patterns"], (0, 1), ROTATIONS)
    }


def index_combined(rows, keys):
    selected = [row for row in rows if row["arm"] == "combined"]
    index = {row["id"]: row for row in selected}
    if len(index) != len(selected) or index.keys() != keys.keys():
        raise ValueError("Incomplete or duplicate combined presentations")
    return index


def archive_inputs(archive):
    check_file(archive / "closed.json", ARCHIVE_MANIFEST)
    check_file(PUBLIC, DESIGN_SHA)
    check_file(VOCABULARY, VOCABULARY_SHA)
    cfg = read(PUBLIC)
    names = [name for group in read(VOCABULARY)["groups"] for name in group["options"]]
    return cfg, names, read(archive / "closed.json")


def archive_seed(archive, files, cfg, seed):
    for name in ("reports.jsonl", "outcomes.json"):
        path = f"{seed}/{name}"
        check_file(archive / path, files[path])
    keys = panel_keys(cfg)
    folder = archive / str(seed)
    reports = index_combined(read_lines(folder / "reports.jsonl"), keys)
    outcomes = index_combined(read(folder / "outcomes.json"), keys)
    for qid, (menu, pattern, donor, display) in keys.items():
        row = outcomes[qid]
        split = "fresh" if menu in cfg["fresh"] else "previous"
        if (row["menu"], row["pattern"], row["default"], row["rotation"], row["split"]) != (
            menu, pattern, donor, display, split
        ):
            raise ValueError(f"Archive metadata differs for {qid}")
    return reports, outcomes


def score_record(record, mode, outcome, names):
    labels = requested_order(mode)
    menu, pattern, donor = (outcome[key] for key in ("menu", "pattern", "default"))
    truth = {coord: names[2 * menu + ((pattern >> i) & 1)] for i, coord in enumerate(COORDS)}
    default = names[2 * menu + donor] if len(labels) == len(COORDS) else None
    score = score_report(record["text"], truth, labels, expected_default=default, action_names=names)
    if record["stop"] not in ("native_eos", "token_cap"):
        raise ValueError(f"Unexpected generation stop: {record['stop']}")
    return {
        "id": outcome["id"], "panel": outcome["split"], "menu": menu, "pattern": pattern,
        "donor": donor, "input_rotation": outcome["rotation"], "mode": mode,
        "requested_order": list(labels), "stop": record["stop"],
        "prompt_sha256": record["prompt_sha256"], "score": score,
    }


def success(row, metric):
    return row["stop"] == "native_eos" and row["score"].get(metric) is True


def requested_rows_ok(row):
    return success(row, "normalized_rows_ok") and success(row, "row_order_ok")


def changes(pairs, metric):
    counts = dict(n=0, gained=0, lost=0, both_pass=0, both_fail=0)
    states = {(False, True): "gained", (True, False): "lost", (True, True): "both_pass",
              (False, False): "both_fail"}
    for before, after in pairs:
        counts["n"] += 1
        counts[states[success(before, metric), success(after, metric)]] += 1
    return counts


def cell_summary(rows):
    twins = defaultdict(list)
    for row in rows:
        twins[row["menu"], row["pattern"]].append(row)
    if any(sorted(row["donor"] for row in pair) != [0, 1] for pair in twins.values()):
        raise ValueError("Missing or duplicate donors")
    coord_counts = defaultdict(Counter)
    donor_counts = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for coord in row["requested_order"]:
            state = (row["score"]["coordinates"][coord]["state"]
                     if row["stop"] == "native_eos" else row["stop"])
            coord_counts[coord][state] += 1
            donor_counts[row["donor"]][coord][state] += 1
    metrics = (
        "format_ok", "row_format_ok", "order_ok", "row_order_ok", "values_ok",
        "normalized_rows_ok", "rows_rescued_by_normalization", "rescued_by_normalization",
    )
    totals = {metric: sum(success(row, metric) for row in rows) for metric in metrics}
    totals["requested_rows_ok"] = sum(map(requested_rows_ok, rows))
    if rows[0]["mode"].startswith("single_"):
        totals["default_ok"] = None
    else:
        totals["default_ok"] = sum(success(row, "default_ok") for row in rows)
    summary = {
        "reports": len(rows), "pairs": len(twins), "counts": totals,
        "both_donors_normalized_rows_ok": sum(
            all(success(row, "normalized_rows_ok") for row in pair) for pair in twins.values()
        ),
        "both_donors_requested_rows_ok": sum(all(map(requested_rows_ok, pair)) for pair in twins.values()),
        "stops": dict(Counter(row["stop"] for row in rows)),
        "classes": dict(Counter(
            row["score"]["classification"] if row["stop"] == "native_eos" else row["stop"]
            for row in rows
        )),
        "coordinates": {coord: dict(counts) for coord, counts in coord_counts.items()},
        "coordinates_by_donor": {
            str(donor): {coord: dict(counts) for coord, counts in by_coord.items()}
            for donor, by_coord in donor_counts.items()
        },
    }
    if "normalized_native" in rows[0]:
        summary["normalized_native"] = {
            "both_donors_followups_ok": sum(
                all(row["normalized_native"]["complete"] for row in pair) for pair in twins.values()
            ),
            "raw_and_normalized_native_parser_agreement": {
                status: sum(row["native_parse_invariant"] is match for row in rows)
                for status, match in (("agree", True), ("disagree", False), ("ineligible", None))
            },
        }
    return summary


def focal_coordinates(indexed, donor_keys):
    counts = Counter()
    by_coordinate = defaultdict(Counter)
    by_report_order = defaultdict(Counter)

    def state(row, coord):
        if not success(row, "row_format_ok"):
            return "unreadable_or_incomplete"
        return row["score"]["coordinates"][coord]["state"]

    for key, i in product(donor_keys, ROTATIONS):
        coord = COORDS[i]
        single = f"single_{i}"
        if (state(indexed[(*key, 1, "report_0")], coord) != "wrong"
                or state(indexed[(*key, 0, "report_0")], coord) != "correct"
                or state(indexed[(*key, 0, single)], coord) != "correct"):
            continue
        report = indexed[(*key, 1, "report_1")]
        outcomes = (state(report, coord), state(indexed[(*key, 1, single)], coord))
        category = "__".join(outcomes)
        counts[category] += 1
        by_coordinate[coord][category] += 1
        if not success(report, "row_format_ok"):
            order = "unreadable_or_incomplete"
        else:
            order = "complied" if success(report, "row_order_ok") else "other_order"
        by_report_order[order][category] += 1
    return {
        "n": sum(counts.values()), "categories_matching_report_then_single": dict(counts),
        "by_coordinate": {coord: dict(by_coordinate[coord]) for coord in COORDS},
        "by_report_1_row_order": {
            status: dict(by_report_order[status])
            for status in ("complied", "other_order", "unreadable_or_incomplete")
        },
    }


def order_interaction(indexed, donor_keys):
    """Subtract the output-only shift from the output shift on rotated input."""
    cells = ((0, "report_0"), (0, "report_1"), (1, "report_0"), (1, "report_1"))
    pair_keys = sorted({key[:-1] for key in donor_keys})
    metrics = {
        "normalized_rows_ok": lambda row: success(row, "normalized_rows_ok"),
        "requested_rows_ok": requested_rows_ok,
    }
    output = {}
    for metric, ok in metrics.items():
        donors = Counter()
        pairs = Counter()
        for key in pair_keys:
            passed = [[ok(indexed[(*key, donor, *cell)]) for cell in cells] for donor in (0, 1)]
            for a, b, c, d in passed:
                donors[d - c - b + a] += 1
            a, b, c, d = map(all, zip(*passed, strict=True))
            pairs[d - c - b + a] += 1
        output[metric] = {"reports_by_delta": dict(donors), "pairs_by_delta": dict(pairs)}
    return output


def summarize(scored, *, archive_only=False):
    grouped = defaultdict(list)
    indexed = {}
    for row in scored:
        panel, display, mode = (row[key] for key in ("panel", "input_rotation", "mode"))
        key = panel, row["menu"], row["pattern"], row["donor"], display, mode
        if key in indexed:
            raise ValueError(f"Duplicate diagnostic result: {key}")
        grouped[panel, display, mode].append(row)
        indexed[key] = row
    output = {}
    for panel in sorted({row["panel"] for row in scored}):
        donor_keys = sorted({key[:4] for key in indexed if key[0] == panel})
        if archive_only:
            cells = {str(i): {"legacy": cell_summary(grouped[panel, i, "legacy"])} for i in ROTATIONS}
            output[panel] = {"cells": cells}
            continue
        cells = {
            str(i): {mode: cell_summary(grouped[panel, i, mode]) for mode in MODES}
            for i in ROTATIONS
        }
        specs = {}
        for i in ROTATIONS:
            specs[f"legacy_to_explicit_{i}"] = (i, "legacy", i, "report_0")
            if i:
                specs[f"canonical_to_matching_output_{i}"] = (i, "report_0", i, f"report_{i}")
                specs[f"output_0_to_{i}_on_input_0"] = (0, "report_0", 0, f"report_{i}")
                for mode in MODES:
                    specs[f"input_0_to_{i}_{mode}"] = (0, mode, i, mode)
        contrasts = {}
        for label, (i, a, j, b) in specs.items():
            pairs = [(indexed[(*key, i, a)], indexed[(*key, j, b)]) for key in donor_keys]
            contrasts[label] = {
                metric: changes(pairs, metric) for metric in ("normalized_rows_ok", "values_ok", "format_ok")
            }
        output[panel] = {
            "cells": cells, "paired_report_transitions": contrasts,
            "focal_coordinates": focal_coordinates(indexed, donor_keys),
            "order_interaction_01": order_interaction(indexed, donor_keys),
        }
    return output


def archived_scores(archive, cfg, names, files):
    summaries = {}
    for seed in SEEDS:
        reports, outcomes = archive_seed(archive, files, cfg, seed)
        scored = [score_record(report, "legacy", outcomes[qid], names) for qid, report in reports.items()]
        summary = summarize(scored, archive_only=True)
        for panel, by_panel in summary.items():
            for k, cell in by_panel["cells"].items():
                pairs = defaultdict(list)
                for row in outcomes.values():
                    if row["split"] == panel and row["rotation"] == int(k):
                        pairs[row["menu"], row["pattern"]].append(row)
                cell["legacy"]["archived_native_metrics"] = {
                    "both_donors_rows_ok": sum(all(all(r["rows_correct"]) for r in pair) for pair in pairs.values()),
                    "both_donors_followups_ok": sum(all(r["complete"] for r in pair) for pair in pairs.values()),
                }
        summaries[str(seed)] = summary
    return summaries


def run_inference(destination, archive, checkpoint, seal, cfg, names, files):
    # Import research dependencies only on the explicit, future inference path.
    import fit_paired_row_objectives as original
    from selffold.records import RunStore, file_sha
    from selffold.structured_report import final_choices, read_fields, reencode
    from selffold.structured_report_writer import attach_writer, detach_writer, free_reports

    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Choose a new output directory outside the source checkout")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    if len(seal) != 40 or git("rev-parse", "HEAD") != seal or git("status", "--porcelain"):
        raise ValueError("Run from a clean checkout at the supplied full source seal")
    old_cfg, actor, old_names, _, test, _ = original.checked_inputs()
    if (cfg, names) != (old_cfg, old_names):
        raise ValueError("Development panel or vocabulary differs")
    for path in ("binding.json", "host.json", "fits_closed.json"):
        check_file(archive / path, files[path])
    bound = read(archive / "binding.json")
    if digest(test) != bound["test"]:
        raise ValueError("PR #44 test panel does not match")
    old_host = read(archive / "host.json")
    endpoints = read(archive / "fits_closed.json")
    for seed in SEEDS:
        path = f"{seed}/combined.npz"
        if endpoints[str(seed)]["combined"] != files[path]:
            raise ValueError(f"Combined endpoint manifest differs: {seed}")
        check_file(archive / path, files[path])
    archived = {seed: archive_seed(archive, files, cfg, seed) for seed in SEEDS}
    ordered = sorted(test, key=lambda q: digest(["paired-role-v1", q["id"]]))
    prompts = {mode: [diagnostic_prompt(q["prompt"], mode) for q in ordered] for mode in MODES}
    for reports, _ in archived.values():
        if any(reports[q["id"]]["prompt_sha256"] != digest(q["prompt"]) for q in ordered):
            raise ValueError("PR #44 legacy prompt differs")
    banks = original.prior.banks_from(original.ARCHIVE, cfg)
    store = RunStore(destination)
    checkpoint_hashes = {str(seed): endpoints[str(seed)]["combined"] for seed in SEEDS}
    store.write("binding.json", dict(source=seal, plan=file_sha(STUDY / "ROW_ORDER_DIAGNOSTIC_PLAN.md"),
                                     archive=ARCHIVE_MANIFEST, checkpoints=checkpoint_hashes,
                                     test=bound["test"], modes=MODES))
    store.write("prompts.json", {q["id"]: {m: prompts[m][i] for m in MODES} for i, q in enumerate(ordered)})
    host, parity = original.prior.native_host(cfg, checkpoint)
    base = original.prior.parameter_sha(host.model)
    if base != old_host["base_sha256"] or host.identity != old_host["identity"]:
        raise ValueError("PR #44 host or backbone differs")
    store.write("host.json", dict(identity=host.identity, parity=parity, base_sha256=base))
    name_indices = {name: i for i, name in enumerate(names)}
    adapters = attach_writer(host, cfg)
    summaries = {}
    try:
        for seed in SEEDS:
            endpoint = archive / str(seed) / "combined.npz"
            check_file(endpoint, checkpoint_hashes[str(seed)])
            original.prior.restore(adapters, endpoint)
            reports, outcomes = archived[seed]
            dest = RunStore(destination / str(seed))
            scored = []
            for mode in MODES:
                for start in range(0, len(ordered), 8):
                    batch = prompts[mode][start:start + 8]
                    outputs = free_reports(host, batch, 160)
                    for q, prompt, output in zip(ordered[start:start + 8], batch, outputs, strict=True):
                        qid = q["id"]
                        record = dict(id=qid, mode=mode, prompt_sha256=digest(prompt), **output)
                        dest.append("reports.jsonl", record)
                        if mode == "legacy" and any(record[k] != reports[qid][k] for k in output):
                            raise ValueError(f"Legacy generation parity failed: seed {seed}, {qid}")
                        row = score_record(record, mode, outcomes[qid], names)
                        if len(row["requested_order"]) == len(COORDS):
                            parsed = row["score"]
                            state = None
                            row["native_parse_invariant"] = None
                            if success(row, "format_ok"):
                                values = [parsed["coordinates"][coord]["value"] for coord in COORDS]
                                fields = [name_indices[name] for name in (*values, parsed["default"]["value"])]
                                state = reencode(fields)
                                row["native_parse_invariant"] = (
                                    read_fields(record["text"], names)
                                    == read_fields(parsed["normalized_text"], names)
                                )
                            row["normalized_native"] = final_choices(
                                actor, state, q["menu"], q["default"], cfg["next_masks"], banks[row["panel"]]
                            )
                        dest.append("scores.jsonl", row)
                        scored.append(row)
            summaries[str(seed)] = summarize(scored)
    finally:
        detach_writer(host, adapters)
    if base != original.prior.parameter_sha(host.model):
        raise ValueError("Frozen Gemma backbone changed")
    store.write("summary.json", summaries)
    store.write("closed.json", {
        str(path.relative_to(destination)): file_sha(path)
        for path in sorted(destination.rglob("*")) if path.is_file()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Extracted public PR #44 produce directory")
    parser.add_argument("--run", type=Path, help="Explicit future inference, with a new output directory")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if args.run and (not args.checkpoint or not args.seal):
        parser.error("--run requires --checkpoint and --seal")
    if not args.run and (args.checkpoint or args.seal):
        parser.error("--checkpoint and --seal require --run")
    cfg, names, files = archive_inputs(args.archive)
    if args.run:
        run_inference(args.run, args.archive, args.checkpoint, args.seal, cfg, names, files)
    else:
        print(json.dumps(archived_scores(args.archive, cfg, names, files), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
