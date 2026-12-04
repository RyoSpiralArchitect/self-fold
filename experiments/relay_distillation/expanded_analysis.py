"""Verify and summarize the expanded inference on fixed relay weights."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median
import tarfile
from tempfile import TemporaryDirectory

from experiments.relay_distillation import fit_evaluate as base
from experiments.relay_distillation.fit_compatibility import outcome
from experiments.relay_distillation.pilot_panel import tables
from provenance.relay_distillation_20261203.margin_audit.replay import (
    binary_kl,
    log_sigmoid,
)


ROOT = Path(__file__).resolve().parents[2]
CPU_ARCHIVE = (
    ROOT / "provenance/relay_distillation_20261203/fitting/fitting-receipts.tgz"
)
CPU_SHA = "83f6bad7aa71d70914c2373ad0535af0ba12e659e7c1eedfd08341b05fd5bdb6"
ENDPOINT = "6c4711bfe5e30dab3f5248ac624b6463f7761eb443b4aef5ff539723a57f586f"
TENSOR = "63dba1e885cf81f3109509e16ede7261bfc6c7313727aa705fbca05224200947"
ZERO = hashlib.sha256(bytes(28672 * 4)).hexdigest()
LABELS = (235280, 235305)
DISPLAYS = ("fitted", "reversed")
STAGES = ("pre", "noop", "target", "preserved")
KEY_FIELDS = ("table", "form", "donor", "clause", "op", "row", "order")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_fork(rows, route, display):
    """The eight reads after each cut must match the same immutable cache."""
    snapshots = defaultdict(set)
    initials = set()
    for r in rows:
        require(r.get("display", display) == display, "Wrong display in fork")
        require(type(r["greedy"]) is int and r["greedy"] >= 0, "Invalid native token")
        snapshots[r["op"]].add((r["state_sha256"], r["physical"], r["next_position"]))
        initials.add(r["initial_sha256"])
    require(set(snapshots) == set(base.OPS), "Missing cache phase")
    positions = {}
    for op, recordings in snapshots.items():
        require(len(recordings) == 1, "Row question changed its cache")
        state, physical, position = next(iter(recordings))
        require(
            len(bytes.fromhex(state)) == 32
            and (physical > 8 if route == "teacher" else physical == 8),
            "Invalid retained cache",
        )
        if op == "pre":
            require(
                position == 392 and initials == {state},
                "Initial cache differs from retained state",
            )
        else:
            require(position > 392, "Edit failed to advance the next rotary position")
        positions[op] = position
    return positions


def load_routes(directory, *, cpu=False):
    physical = tables("train")[:4] if cpu else tables("train")
    displays = ("fitted",) if cpu else DISPLAYS
    observations = {}
    reference_positions = {}
    for route in base.ROUTES:
        route_dir = directory / route
        closure = read(route_dir / "closed.json")
        hashes = closure if cpu else closure["files"]
        if not cpu:
            require(
                closure["count"] == 12288
                and closure["forks"] == 256
                and closure["route"] == route
                and closure["final_opened"] is False
                and closure["protocol_sha256"] == digest(directory / "protocol.json")
                and closure["offset_tensor_sha256"]
                == (TENSOR if route == "trained" else ZERO),
                f"Unexpected {route} evaluation identity",
            )
        expected_paths = set()
        rows_by_key = {}
        for table, display, kind, donor, clause in product(
            physical, displays, base.TYPES, (0, 1), (0, 1)
        ):
            form = f"{kind}_train{1 + table['menu'] % 2}"
            presented = dict(
                table,
                display=table["display"]
                if display == "fitted"
                else list(reversed(table["display"])),
            )
            name = base.name_of(table, form, donor, clause)
            relative = name if cpu else f"{display}/{name}"
            path = route_dir / relative
            expected_paths.add(relative)
            require(
                relative in hashes and hashes[relative] == digest(path),
                f"Changed receipt {path}",
            )
            rows = base.verified_rows(path, route, presented, form, donor, clause)
            if not cpu:
                require(
                    all(r.get("display") == display for r in rows),
                    "Missing or changed display",
                )
            positions = verify_fork(rows, route, display)
            fork = (display, table["id"], form, donor, clause)
            if route == "teacher":
                reference_positions[fork] = positions
            else:
                require(
                    reference_positions[fork] == positions,
                    "Mismatched rotary positions across routes",
                )
            for r in rows:
                key = (display, *(r[field] for field in KEY_FIELDS))
                require(key not in rows_by_key, "Repeated observation")
                rows_by_key[key] = r
        require(set(hashes) == expected_paths, f"Unexpected sealed forks for {route}")
        require(
            {str(p.relative_to(route_dir)) for p in route_dir.rglob("*.jsonl")}
            == expected_paths,
            f"Unsealed or missing raw file for {route}",
        )
        require(
            len(rows_by_key) == len(physical) * len(displays) * 384,
            "Incorrect observation count",
        )
        observations[route] = rows_by_key
    return observations


def counts(rows):
    rows = list(rows)
    signs = Counter(map(outcome, rows))
    magnitude = [abs(r["margin"]) for r in rows]
    return dict(
        count=len(rows),
        correct=signs["correct"],
        wrong=signs["wrong"],
        ties=signs["tie"],
        greedy_ab=sum(r["greedy"] in LABELS for r in rows),
        greedy_correct=sum(r["greedy"] == LABELS[r["gold"] == "B"] for r in rows),
        mean_abs_margin=mean(magnitude),
        median_abs_margin=median(magnitude),
    )


def paired_tables(rows):
    whole = defaultdict(list)
    targets = defaultdict(list)
    pairs = defaultdict(dict)
    for r in rows:
        good = base.correct(r)
        whole[r["table"]].append(good)
        if base.stage(r) != "target":
            continue
        targets[r["table"], r["row"]].append(good)
        pair = pairs[r["table"], r["form"], r["clause"], r["row"], r["order"]]
        require(r["donor"] not in pair, "Duplicated donor in target pair")
        pair[r["donor"]] = (good, r["gold"])
    require(len(targets) == 4 * len(whole), "Missing target address")
    paired_correct = 0
    for donors in pairs.values():
        require(
            set(donors) == {0, 1} and donors[0][1] != donors[1][1],
            "Unmatched opposed donors",
        )
        paired_correct += donors[0][0] and donors[1][0]
    return dict(
        tables=len(whole),
        strict_tables=sorted(t for t, v in whole.items() if all(v)),
        reversal_tables_by_address={
            f"set{j}": sorted(t for (t, r), v in targets.items() if r == j and all(v))
            for j in range(4)
        },
        correct_opposed_pairs=paired_correct,
        opposed_pairs=len(pairs),
    )


def score_route(rows):
    return dict(
        all=counts(rows),
        binding=paired_tables(rows),
        stages={
            stage: counts(r for r in rows if base.stage(r) == stage) for stage in STAGES
        },
    )


def stage_losses(keys, observations):
    # Compute entropy and KL from the exact two logits retained at the native readout.
    stages = {stage: defaultdict(list) for stage in STAGES}
    for k in keys:
        t = observations["teacher"][k]
        m = t["margin"]
        h = -sum(math.exp(log_sigmoid(s * m)) * log_sigmoid(s * m) for s in (1, -1))
        bucket = stages[base.stage(t)]
        bucket["teacher_entropy"].append(h)
        for route in ("zero", "trained", "constant_half"):
            n = 0.0 if route == "constant_half" else observations[route][k]["margin"]
            bucket[route].append(binary_kl(m, n))
    by_stage = {}
    for s, data in stages.items():
        entropy = mean(data["teacher_entropy"])
        kls = {
            route: mean(data[route]) for route in ("zero", "trained", "constant_half")
        }
        by_stage[s] = dict(
            count=len(data["teacher_entropy"]),
            teacher_entropy=entropy,
            kl=kls,
            cross_entropy={route: entropy + v for route, v in kls.items()},
        )
    return dict(
        stages=by_stage,
        equal_stage_kl={
            route: mean(block["kl"][route] for block in by_stage.values())
            for route in ("zero", "trained", "constant_half")
        },
    )


def score_panel(keys, raw):
    result = {}
    for route in base.ROUTES:
        rows = [raw[route][k] for k in keys]
        result[route] = score_route(rows)
        teacher_margins = [raw["teacher"][k]["margin"] for k in keys]
        result[route]["teacher_sign"] = dict(
            agreements=sum(
                r["margin"] * tm > 0
                for r, tm in zip(rows, teacher_margins, strict=True)
            ),
            eligible=sum(tm != 0 for tm in teacher_margins),
        )
        result[route]["forms"] = {
            kind: score_route([r for r in rows if r["form"].startswith(kind + "_")])
            for kind in base.TYPES
        }
    changes = Counter(
        (outcome(raw["zero"][k]), outcome(raw["trained"][k])) for k in keys
    )
    return dict(
        routes=result,
        teacher_distribution_losses_nats=stage_losses(keys, raw),
        zero_to_trained={
            a: {b: changes[a, b] for b in ("correct", "wrong", "tie")}
            for a in ("correct", "wrong", "tie")
        },
    )


def compare_backend(cpu, current, keys):
    require(set(keys) == set(cpu["teacher"]), "Original physical panel does not align")
    out = {}
    for route in base.ROUTES:
        pairs = [(cpu[route][k], current[route][k]) for k in keys]
        for a, b in pairs:
            require(
                all(
                    a[f] == b[f]
                    for f in (
                        "gold",
                        "prompt_sha256",
                        "text_sha256",
                        "next_position",
                        "physical",
                    )
                ),
                "Question, text or cache coordinates differ between backends",
            )
        deltas = [abs(a["margin"] - b["margin"]) for a, b in pairs]
        transitions = Counter((outcome(a), outcome(b)) for a, b in pairs)
        out[route] = dict(
            cpu=counts(a for a, b in pairs),
            current=counts(b for a, b in pairs),
            count=len(pairs),
            exact_ab_logits=sum(
                a["a"] == b["a"] and a["b"] == b["b"] for a, b in pairs
            ),
            identical_sign_including_ties=sum(
                outcome(a) == outcome(b) for a, b in pairs
            ),
            identical_greedy=sum(a["greedy"] == b["greedy"] for a, b in pairs),
            mean_abs_margin_delta=mean(deltas),
            median_abs_margin_delta=median(deltas),
            max_abs_margin_delta=max(deltas),
            cpu_to_current_sign={
                a: {b: transitions[a, b] for b in ("correct", "wrong", "tie")}
                for a in ("correct", "wrong", "tie")
            },
        )
    return out


def display_contrast(fitted, raw):
    out = {}
    for route in base.ROUTES:
        changes = Counter()
        for key in fitted:
            original = raw[route][key]
            reverse = raw[route][("reversed", *key[1:])]
            require(
                original["prompt_sha256"] == reverse["prompt_sha256"]
                and original["gold"] == reverse["gold"]
                and original["text_sha256"] != reverse["text_sha256"],
                "Failed to isolate row display",
            )
            changes[outcome(original), outcome(reverse)] += 1
        out[route] = {
            a: {b: changes[a, b] for b in ("correct", "wrong", "tie")}
            for a in ("correct", "wrong", "tie")
        }
    return out


def verify_identity(directory, cpu_dir):
    cpu_protocol = read(cpu_dir / "protocol.json")
    protocol = read(directory / "protocol.json")
    start = read(directory / "start.json")
    end = read(directory / "end.json")
    parity = read(directory / "parity.json")
    train = tables("train")
    expected_display = {
        t["id"]: {"fitted": t["display"], "reversed": list(reversed(t["display"]))}
        for t in train
    }
    require(
        protocol["archived_base"] == cpu_protocol["host"]["backbone"]
        and protocol["paired_writer_sha256"] == cpu_protocol["host"]["paired_writer"]
        and protocol["paired_writer_sha256"]
        == "e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534",
        "Model or attached writer differs from archived CPU evaluation",
    )
    require(
        protocol["depth"] == 42
        and protocol["width"] == cpu_protocol["width"] == 384
        and protocol["backend"]["backbone_dtype"] == "torch.bfloat16"
        and protocol["backend"]["tf32"] is False
        and protocol["backend"]["device"].startswith("cuda")
        and protocol["final_opened"] is False,
        "Unexpected backend identity or cache origin",
    )
    require(
        protocol["tables"] == train
        and protocol["rendered_displays"] == expected_display
        and protocol["displays"] == list(DISPLAYS)
        and protocol["routes"] == list(base.ROUTES)
        and protocol["decisions_per_route"] == 12288,
        "Unexpected panel",
    )
    require(
        protocol["protocol_commit"] == "d06378dd389653c6ddda2cddce174ed6a68b16fb"
        and protocol["protocol_text_sha256"]
        == digest(ROOT / "provenance/relay_expansion_20261204/PROTOCOL.md"),
        "Expansion protocol changed",
    )
    require(
        start["seal"] == protocol["seal"] == end["seal"]
        and end["model_parameters_trainable"] == 0
        and end["final_offset_tensor_sha256"] == TENSOR,
        "Inconsistent program or final weights",
    )
    checks = (
        "exact",
        "capture_exact",
        "update_exact",
        "capture_logits_exact",
        "update_logits_exact",
        "capture_greedy_exact",
        "update_greedy_exact",
    )
    require(
        all(parity[k] is True for k in checks)
        and parity["table"] == train[0]["id"]
        and parity["questions"] == 8
        and parity["operation"] == "set0",
        "Native replay parity failed",
    )


def analyze(directory, cpu_archive):
    protocol = read(directory / "protocol.json")
    closed = read(directory / "closed.json")
    require(
        closed["count"] == 36864
        and closed["protocol_sha256"] == digest(directory / "protocol.json")
        and closed["parity_sha256"] == digest(directory / "parity.json")
        and closed["start_sha256"] == digest(directory / "start.json")
        and closed["end_sha256"] == digest(directory / "end.json")
        and closed["final_opened"] is False
        and set(closed["routes"]) == set(base.ROUTES),
        "Incomplete expanded closure",
    )
    require(
        all(
            closed["routes"][r] == digest(directory / r / "closed.json")
            for r in base.ROUTES
        ),
        "Route closures differ from final manifest",
    )
    require(
        protocol["label_ids"] == list(LABELS)
        and protocol["offset_sha256"] == ENDPOINT
        and protocol["offset_tensor_sha256"] == TENSOR,
        "Wrong endpoint or native labels",
    )
    require(digest(cpu_archive) == CPU_SHA, "Historical CPU receipt archive changed")
    raw = load_routes(directory)
    with TemporaryDirectory() as tmp:
        with tarfile.open(cpu_archive) as arc:
            arc.extractall(
                tmp,
                members=[m for m in arc if m.name.startswith("evaluation/")],
                filter="data",
            )
        cpu_dir = Path(tmp) / "evaluation"
        verify_identity(directory, cpu_dir)
        cpu = load_routes(cpu_dir, cpu=True)
    labels = {t["id"]: t for t in tables("train")}
    all_keys = sorted(raw["teacher"])
    fitted = [k for k in all_keys if k[0] == "fitted"]
    reverse = [k for k in all_keys if k[0] == "reversed"]
    old_ids = {t["id"] for t in tables("train")[:4]}
    panels = dict(
        fitted_old_4=[k for k in fitted if k[1] in old_ids],
        fitted_additional_12=[k for k in fitted if k[1] not in old_ids],
        fitted_all_16=fitted,
        reversed_all_16=reverse,
    )
    result = dict(
        count=closed["count"],
        physical_tables=len(labels),
        complement_groups=8,
        cpu_archive_sha256=CPU_SHA,
        evidence_sha256=digest(directory / "closed.json"),
        endpoint_sha256=ENDPOINT,
        panels={name: score_panel(keys, raw) for name, keys in panels.items()},
        backend_overlap=compare_backend(cpu, raw, panels["fitted_old_4"]),
        fitted_to_reversed=display_contrast(fitted, raw),
    )
    result["menu_pairs"] = {}
    for display, keys in (("fitted", fitted), ("reversed", reverse)):
        output = {}
        for menu in range(8):
            subset = [k for k in keys if labels[k[1]]["menu"] == menu]
            output[str(menu)] = dict(
                tables=sorted({k[1] for k in subset}),
                options=labels[subset[0][1]]["options"],
                routes={
                    r: score_route([raw[r][k] for k in subset]) for r in base.ROUTES
                },
                equal_stage_kl=stage_losses(subset, raw)["equal_stage_kl"],
            )
        result["menu_pairs"][display] = output
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpu-archive", type=Path, default=CPU_ARCHIVE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = (
        json.dumps(
            analyze(args.directory, args.cpu_archive),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    if args.out:
        if args.out.exists() and args.out.read_text() != result:
            raise ValueError("An incompatible analysis already exists")
        args.out.write_text(result)
    else:
        print(result, end="")
