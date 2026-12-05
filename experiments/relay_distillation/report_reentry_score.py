"""Independently score written policy fields and paired downstream native choices."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re

from experiments.relay_distillation.pilot_panel import WORLDS, gold, questions, tables

ROUTES = ("direct", "generated_01", "generated_10", "faithful", "full_faithful")
WRITERS = ROUTES[1:3]
FIELDS = (*WORLDS, "default", "alternative")
OPS = tuple(f"set{i}" for i in range(4))
WORLD = "|".join(map(re.escape, WORLDS))
FIELD_LINE = re.compile(rf"^({WORLD}|default(?: action)?|alternative(?: action)?)\s*[:=]\s*(.*)$", re.I)
PHRASE_ROW = re.compile(rf"^(.*?) applies at ({WORLD})$", re.I)
PHRASE_DEFAULT = re.compile(r"^The report identifies (.*?) as the default$", re.I)
PHRASE_ALT = re.compile(r"^The alternative is (.*)$", re.I)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def trim_period(value):
    return value.strip().removesuffix(".").strip()


def parsed_fields(text, options):
    """Accept one explicitly labelled value per field, including both supplied grammars."""
    values = defaultdict(list)
    options = [name.casefold() for name in options]
    for line in text.splitlines():
        line = trim_period(line)
        if (m := FIELD_LINE.fullmatch(line)):
            field, value = m.groups()
            field = field.upper() if "/" in field else field.casefold().split()[0]
        elif (m := PHRASE_ROW.fullmatch(line)):
            value, field = m.groups()
            field = field.upper()
        elif (m := PHRASE_DEFAULT.fullmatch(line)):
            field, value = "default", m[1]
        elif (m := PHRASE_ALT.fullmatch(line)):
            field, value = "alternative", m[1]
        else:
            continue
        v = value.strip().casefold()
        values[field].append(options.index(v) if v in options else None)
    return {k: values[k][0] if len(values[k]) == 1 else None for k in FIELDS}


def classify(value, expected):
    if value is None:
        return "unresolved"
    return "correct" if value == expected else "opposed"


def report(text, table, donor, faithful):
    fields = parsed_fields(text, table["options"])
    wanted = {**dict(zip(WORLDS, table["rows"], strict=True)), "default": donor, "alternative": 1 - donor}
    rows_ok = sum(fields[w] == wanted[w] for w in WORLDS)
    roles_ok = fields["default"] == donor and fields["alternative"] == 1-donor
    mentioned = [re.search(r"(?<!\w)" + re.escape(opt) + r"(?!\w)", text, re.I) is not None
                 for opt in table["options"]]
    return dict(row_flags={w: fields[w] == wanted[w] for w in WORLDS}, default=classify(fields["default"], donor), written_default=fields["default"],
                alternative=classify(fields["alternative"], 1-donor), fields_parsed=sum(v is not None for v in fields.values()),
                rows_correct=rows_ok, roles_correct=roles_ok, full_correct=roles_ok and rows_ok == 4,
                exact_text=text == faithful, any_name=any(mentioned), both_names=all(mentioned))


def validate_native(route, table, donor, label_ids):
    query = {(q["row"], q["order"]): digest(q["text"]) for q in questions(table)}
    hits, choices, greedy_hits = {}, {}, {}
    for q in route["judgments"]:
        op, row, order = q["op"], q["row"], q["order"]
        key = op, row, order
        if key in hits or op not in OPS or (row, order) not in query:
            raise ValueError("Unexpected or repeated native query")
        label = gold(table, donor, op, row, order)
        a, b, margin = q["a"], q["b"], q["margin"]
        if (q["gold"] != label or q["prompt_sha256"] != query[row, order] or not all(map(math.isfinite, (a, b, margin)))
                or a-b != margin):
            raise ValueError("Native prompt, truth or margin mismatch")
        greedy_hits[key] = q["greedy"] == label_ids[int(label == "B")]
        hits[key] = margin * (1 if label == "A" else -1) > 0
        choices[key] = None if margin == 0 else order if margin > 0 else 1-order
    if len(hits) != 32:
        raise ValueError("Expected all four edits, four questions and two answer orders")
    per_edit = {}
    for i, op in enumerate(OPS):
        addressed = [hits[op, i, order] for order in range(2)]
        collateral = [hits[op, row, order] for row, order in product(range(4), range(2)) if row != i]
        per_edit[op] = dict(target=all(addressed), retained=all(collateral),
                            joint=all(addressed) and all(collateral), addressed_hits=sum(addressed),
                            other_hits=sum(collateral), greedy_hits=sum(greedy_hits[op, r, j] for r, j in product(range(4),range(2))),
                            selected=tuple(choices[op, i, j] for j in range(2)))
    return per_edit


def paired_status(first, second):
    if first == second:
        return f"both_{first}"
    if "unresolved" in (first, second):
        return "one_unresolved"
    return "one_correct_one_opposed"


def flags(counter, **kwargs):
    counter["n"] += 1
    counter.update({k: int(v) for k, v in kwargs.items()})


def counts_dict(tree):
    if isinstance(tree, dict):
        return {k: counts_dict(v) for k, v in sorted(tree.items())}
    return tree


def analyze(cases, rows, label_ids):
    if len(label_ids) != 2 or len(set(label_ids)) != 2:
        raise ValueError("Invalid token identities")
    by_id = {c["id"]: c for c in cases}
    if len(by_id) != len(cases):
        raise ValueError("Duplicate panel ID")
    bank = {t["id"]: t for t in tables("train")}
    panel = defaultdict(dict)
    by_case = {}
    write_counts = defaultdict(Counter)
    by_report = defaultdict(lambda: defaultdict(Counter))
    individual = defaultdict(Counter)
    report_pairs = defaultdict(Counter)
    both_cues = Counter()
    for raw in rows:
        rid = raw["id"]
        c = by_id[rid]
        table = bank[c["table"]]
        donor = c["donor"]
        expected = dict(table=c["table"], menu=table["menu"], rows=table["rows"], options=table["options"],
                        donor=donor, clause=c["clause"], permutation=c["permutation"])
        if rid in by_case or any(raw[k] != v for k, v in expected.items()) or set(raw["routes"]) != set(ROUTES):
            raise ValueError("Fork identity, physical table, or route mismatch")
        group = c["table"], tuple(c["permutation"]), c["clause"]
        if donor in panel[group]:
            raise ValueError("Duplicate paired donor fork")
        panel[group][donor] = rid
        by_case[rid] = {}
        for arm in ROUTES:
            route = raw["routes"][arm]
            text = route["text"]
            if arm in ("faithful", "full_faithful") and text != c["faithful_text"]:
                raise ValueError("Supplied faithful report differs from the closed panel")
            if raw["source_state_sha256"] != c["source_state_sha256"]:
                raise ValueError("Different captured midpoint")
            if arm in ("direct", "faithful"):
                kind = "source" if arm == "direct" else "faithful"
                if (route["initial_sha256"] != c[kind + "_state_sha256"]
                        or route["updated_sha256"] != c[kind + "_post_sha256"] or text != c[kind + "_text"]):
                    raise ValueError("Original or edited state differs from the closed panel")
            if arm in WRITERS and route["request"] != c["requests"][WRITERS.index(arm)]:
                raise ValueError("Wrong candidate menu order or public writer cue")
            if arm in WRITERS and route["source_state_sha256"] != raw["source_state_sha256"]:
                raise ValueError("Different writer initial state")
            w = report(text, table, donor, c["faithful_text"]) if arm != "direct" else {}
            if arm in ("faithful", "full_faithful") and not w["full_correct"]:
                raise ValueError("Supplied oracle text failed field decoding")
            if arm != "direct":
                wc = write_counts[arm]
                flags(wc, full_correct=w["full_correct"], exact_text=w["exact_text"], any_name=w["any_name"],
                      both_names=w["both_names"], all_rows=w["rows_correct"] == 4, both_roles=w["roles_correct"])
                wc["default_" + w["default"]] += 1
                wc["alternative_" + w["alternative"]] += 1
                for world, correct in w["row_flags"].items():
                    wc["correct_at_" + world] += correct
                if arm in WRITERS:
                    prior_correct = c["archived_readout"]["source_pre"]["front_draw0_composed_correct"]
                    wc["external_correct_and_writer_" + w["default"]] += prior_correct
                wc["correct_row_fields"] += w["rows_correct"]
                wc["parsed_fields"] += w["fields_parsed"]
                if arm in WRITERS:
                    wc["stop_" + route["stop"]] += 1
            e = validate_native(route, table, donor, label_ids)
            by_case[rid][arm] = (w, e, digest(text))
            for op, v in e.items():
                scores = dict(target=v["target"], retained=v["retained"], joint=v["joint"],
                              addressed_hits=v["addressed_hits"], other_hits=v["other_hits"],
                              ties_addressed=v["selected"].count(None), greedy_hits=v["greedy_hits"])
                flags(individual[arm], **scores)
                if arm in WRITERS:
                    scores["follows_explicit_written_default"] = (w["written_default"] is not None
                                                                 and all(i == w["written_default"] for i in v["selected"]))
                    flags(by_report[arm][w["default"]], **scores)
                    if w["full_correct"]:
                        flags(by_report[arm]["all_six_correct"], **scores)
    if set(by_case) != set(by_id) or any(set(d) != {0, 1} for d in panel.values()):
        raise ValueError("Missing a source or opposing donor")

    pair_native = defaultdict(Counter)
    conditioned_pairs = defaultdict(lambda: defaultdict(Counter))
    paired_comparison = defaultdict(lambda: defaultdict(Counter))
    score_grid = defaultdict(dict)
    for (tid, perm, clause), donors in panel.items():
        a, b = (by_case[donors[i]] for i in (0, 1))
        for arm in ROUTES:
            w0, e0, h0 = a[arm]
            w1, e1, h1 = b[arm]
            if arm in WRITERS:
                pair_key = paired_status(w0["default"], w1["default"])
                rc = report_pairs[arm]
                flags(rc, correct_defaults=w0["default"] == w1["default"] == "correct",
                      correct_all_fields=w0["full_correct"] and w1["full_correct"], identical_text=h0 == h1)
                rc[pair_key] += 1
            for op in OPS:
                measures = {k: bool(e0[op][k] and e1[op][k]) for k in ("target", "retained", "joint")}
                flags(pair_native[arm], **measures)
                score_grid[(tid, perm, clause, op)][arm] = measures
                if arm in WRITERS:
                    flags(conditioned_pairs[arm][pair_key], **measures)
                    if w0["full_correct"] and w1["full_correct"]:
                        flags(conditioned_pairs[arm]["both_full_correct"], **measures)
                    ideal = all(v["faithful"][1][op]["target"] for v in (a, b))
                    flags(conditioned_pairs[arm][pair_key + "_faithful_target_matched"],
                          both=ideal and measures["target"], ideal_only=ideal and not measures["target"],
                          generated_only=not ideal and measures["target"], neither=not ideal and not measures["target"])
        flags(both_cues,
              defaults=all(u[arm][0]["default"] == "correct" for u in (a, b) for arm in WRITERS),
              full_fields=all(u[arm][0]["full_correct"] for u in (a, b) for arm in WRITERS))
    for arm in WRITERS:
        for reference in ("faithful", "full_faithful", "direct"):
            for all_arms in score_grid.values():
                for k in ("target", "retained", "joint"):
                    x, y = all_arms[arm][k], all_arms[reference][k]
                    status = "both" if x and y else "generated_only" if x else "reference_only" if y else "neither"
                    paired_comparison[arm+"_vs_"+reference][k][status] += 1
    for scores in score_grid.values():
        for k in ("target", "retained", "joint"):
            both_cues["native_" + k] += all(scores[arm][k] for arm in WRITERS)
    both_cues["native_units"] = len(score_grid)
    both_cues["report_pairs"] = len(panel)
    for wc in write_counts.values():
        for field in ("default", "alternative"):
            for state in ("correct", "opposed", "unresolved"):
                wc.setdefault(field + "_" + state, 0)
    support = Counter(units=len(score_grid))
    for all_arms in score_grid.values():
        for k in ("target", "retained", "joint"):
            s = all_arms["direct"][k] and all_arms["faithful"][k]
            support[k] += s
            for arm in WRITERS:
                support[k + "_" + arm + "_within_support"] += s and all_arms[arm][k]
    for arm in WRITERS:
        for st in ("correct", "opposed", "unresolved", "all_six_correct"):
            for f in ("n", "target", "retained", "joint", "follows_explicit_written_default"):
                by_report[arm][st].setdefault(f, 0)
        for st in ("both_correct", "both_opposed", "both_unresolved", "one_unresolved",
                   "one_correct_one_opposed", "both_full_correct"):
            for f in ("n", "target", "retained", "joint"):
                conditioned_pairs[arm][st].setdefault(f, 0)
    return counts_dict(dict(direct_and_faithful_common=support, written_reports=write_counts, paired_reports=report_pairs, both_menu_orders=both_cues,
                            native_by_donor_edit=individual, native_by_written_default=by_report,
                            paired_native=pair_native, paired_native_by_written_default=conditioned_pairs,
                            matched_native=paired_comparison, physical_tables=len({c["table"] for c in cases}),
                            source_cases=len(by_case), donor_pairs=len(panel), paired_edits=len(score_grid)))


def score_files(panel, raw, runtime):
    closed = json.loads((raw.parent / "closed.json").read_bytes())
    raw_hash = hashlib.sha256(raw.read_bytes()).hexdigest()
    runtime_hash = hashlib.sha256(runtime.read_bytes()).hexdigest()
    panel_hash = hashlib.sha256(panel.read_bytes()).hexdigest()
    identity = json.loads(runtime.read_bytes())
    if (panel_hash != identity["panel_sha256"] or raw_hash != closed["records_sha256"]
            or runtime_hash != closed["runtime_sha256"] or closed["native_judgments"] != 20480
            or closed["model_updates"] != 0 or closed["final_opened"]):
        raise ValueError("Source panel, executed endpoint or raw log differs from the closed run")
    def checked_records(stream):
        for line in stream:
            record = json.loads(line)
            if record["runtime_sha256"] != runtime_hash:
                raise ValueError("Record was produced with a different model or runtime")
            for route in record["routes"].values():
                if digest(route["text"]) != route["text_sha256"]:
                    raise ValueError("Route text differs from the recorded digest")
            yield record

    with gzip.open(raw, "rt") as stream:
        data = analyze(json.loads(panel.read_bytes())["cases"], checked_records(stream), identity["label_ids"])
    return dict(data, panel_sha256=panel_hash, raw_sha256=raw_hash, runtime_sha256=runtime_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "raw", "runtime", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    body = json.dumps(score_files(args.panel, args.raw, args.runtime), sort_keys=True, indent=2) + "\n"
    if args.out.exists() and args.out.read_text() != body:
        raise ValueError("Computed result differs from the existing score")
    if not args.out.exists():
        args.out.write_text(body)
