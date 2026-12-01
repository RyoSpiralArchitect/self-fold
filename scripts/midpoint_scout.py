"""Inspect saved raw midpoints and hash-reproduce the 9B independent case teachers."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from fit_stage_transitions import StageMap
from run_gemma_scale import STUDY as SCALE, host_for, raw_panels
from selffold.carrier_probe import capture_description
from selffold.records import State, digest, file_sha

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "provenance/stage_grammar_20261104"
STUDY = ROOT / "provenance/midpoint_scout_20261202"
SCALE_SHA = "7c41f6a48cf3747ffad08c7fc01599484903b0e91693e167dfa5b87da9fca96a"
MANIFEST_SHA = "b614ec861b10e2e6d915129bc984fc5234e8b2887b4081f4e171864e461e6182"


def read(path):
    return json.loads(path.read_text())


def coords(key):
    split, topic, pair, _, stage, pole, order = key.split("/")
    if split != "fresh" or stage not in ("cases", "source"):
        raise ValueError(key)
    return topic, int(pair), int(pole), int(order)


def prototype_probe(bank):
    topics = sorted({t for t, *_ in bank})
    expected = {
        (t, f, p, o) for t in topics for f in (0, 1) for p in (0, 1) for o in (0, 1)
    }
    if len(topics) != 8 or bank.keys() != expected:
        raise ValueError("Incomplete crossed tensor bank")
    queries = []
    for t in topics:
        for f in (0, 1):
            refs = [bank[t, 1 - f, p, 0].double() for p in (0, 1)]
            for o in (0, 1):
                margins = []
                for p in (0, 1):
                    query = bank[t, f, p, o].double()
                    d0, d1 = [(query - ref).square().sum().item() for ref in refs]
                    margins.append(d1 - d0)
                queries.append(dict(topic=t, query_names=f, order=o, margins=margins))

    def hits(r):
        return [r["margins"][0] > 0, r["margins"][1] < 0]

    return dict(
        correct=sum(sum(hits(r)) for r in queries),
        both=sum(all(hits(r)) for r in queries),
        pair_rank=sum(r["margins"][0] > r["margins"][1] for r in queries),
        by_order=[
            sum(sum(hits(r)) for r in queries if r["order"] == o) for o in (0, 1)
        ],
        rows=queries,
    )


def native_checks(rows):
    # Each anchor is a single original donor. Its opposed score uses the same question.
    grouped = defaultdict(list)
    hit = reversed_ok = n = 0
    for (key, world, order), pair in rows.items():
        matched, swapped = pair["matched"], pair["opposed"]
        correct = matched[0] == matched[1]
        reverse = (
            correct
            and swapped[1] == {"A": "B", "B": "A"}[matched[0]]
            and matched[2] * swapped[2] < 0
        )
        hit += correct
        reversed_ok += reverse
        n += 1
        grouped[coords(key)[:2]].append(correct)
    if n != 512 or len(grouped) != 16 or any(len(v) != 32 for v in grouped.values()):
        raise ValueError("Incomplete native panel")
    return dict(
        matched=hit,
        correctly_reversed=reversed_ok,
        strict=sum(all(v) for v in grouped.values()),
        n=n,
    )


def saved_chains():
    if file_sha(CHAIN / "SHA256SUMS") != MANIFEST_SHA:
        raise ValueError("Stage-study manifest changed")
    hashes = {
        name.removeprefix("./"): sha
        for sha, name in (
            line.split(maxsplit=1)
            for line in (CHAIN / "SHA256SUMS").read_text().splitlines()
        )
    }
    result = {}
    teachers = None
    for model in ("maps", "guided"):
        folder = CHAIN / model
        for name in (
            "fresh_states.npz",
            "state_index.json",
            "targets.json",
            "maps.npz",
            "decisions.jsonl.gz",
        ):
            if file_sha(folder / name) != hashes[f"{model}/{name}"]:
                raise ValueError(f"Archive changed: {model}/{name}")
        idx, target = read(folder / "state_index.json"), read(folder / "targets.json")
        keys = target["keys"]
        routes = idx["routes"]
        with np.load(folder / "fresh_states.npz", allow_pickle=False) as z:
            states = torch.from_numpy(z["states"]).view(torch.bfloat16)
        for row, sha in zip(states, idx["sha256"], strict=True):
            if State(slots=row).sha() != sha:
                raise ValueError("Saved tensor differs from index")
        with np.load(folder / "maps.npz", allow_pickle=False) as maps:
            g2 = StageMap(
                **{
                    k: torch.from_numpy(maps[f"g2_{k}"])
                    for k in StageMap.__annotations__
                }
            )
        middle = states[routes["g1"]]
        if not torch.equal(g2.slots(middle), states[routes["both"]]):
            raise ValueError("Direct second update differs")
        if not torch.equal(
            states[routes["both"]][target["inverse"]], states[routes["opposed"]]
        ):
            raise ValueError("Swapped direct update differs")
        bank = {coords(k): z for k, z in zip(keys, middle, strict=True)}
        teacher = {
            coords(k): z
            for k, z in zip(keys, states[routes["case_teacher"]], strict=True)
        }
        if teachers is None:
            teachers = teacher
            result["case_teacher_2b"] = dict(probe=prototype_probe(teacher))
        elif teachers.keys() != teacher.keys() or any(
            not torch.equal(teachers[k], teacher[k]) for k in teachers
        ):
            raise ValueError("Case teachers differ across chains")
        labels = {v: k for k, v in read(CHAIN / "literal/labels.json").items()}
        decisions = defaultdict(dict)
        case_native = {}
        with gzip.open(folder / "decisions.jsonl.gz", "rt") as stream:
            for line in stream:
                mode, route, key, world, order, gold, token, a, b, question, address = (
                    json.loads(line)
                )
                if mode != "raw" or route not in ("both", "opposed", "case_teacher"):
                    continue
                if address != routes[route][keys.index(key)]:
                    raise ValueError("Native score uses the wrong state")
                row = gold, labels.get(token), a - b
                if route == "case_teacher":
                    case_native[key, world, order] = row, question
                else:
                    decisions[key, world, order][
                        "matched" if route == "both" else "opposed"
                    ] = row
        reference = {}
        for (key, world, order), (matched, qhash) in case_native.items():
            opp_key = keys[target["inverse"][keys.index(key)]]
            opposed, qhash_opp = case_native[opp_key, world, order]
            if qhash != qhash_opp or matched[0] == opposed[0]:
                raise ValueError(
                    "Case-teacher donors lack a common question and opposed gold"
                )
            reference[key, world, order] = {"matched": matched, "opposed": opposed}
        result["case_teacher_2b"]["direct"] = native_checks(reference)
        result[f"g1_{model}_2b"] = dict(
            probe=prototype_probe(bank), direct=native_checks(decisions)
        )
    return result


def teachers_9b(checkpoint, path):
    archive = SCALE / "scale-run.tgz"
    if file_sha(archive) != SCALE_SHA:
        raise ValueError("Unexpected scale archive")
    with tarfile.open(archive) as ar:

        def lines(name):
            return [
                json.loads(line) for line in ar.extractfile(f"9b-resumed/raw/{name}")
            ]

        bindings = {
            r["key"]: r for r in lines("captures.jsonl") if r["split"] == "test"
        }
        native = defaultdict(dict)
        for r in lines("decisions.jsonl"):
            if (
                r["stage"] == "cases"
                and r["arm"] == "trained"
                and r["route"] in ("matched", "opposed")
            ):
                native[r["key"], r["world"], r["order"]][r["route"]] = (
                    r["gold"],
                    r["greedy_label"],
                    r["A"] - r["B"],
                )
    cases = {c["key"]: c for c in raw_panels()[-1].values() if c["stage"] == "cases"}
    keys = sorted(cases)
    if len(keys) != 64:
        raise ValueError("Incomplete case panel")
    if checkpoint:
        if path.exists():
            raise FileExistsError(path)
        host, _ = host_for("9b", checkpoint)
        states = []
        for k in keys:
            state, _ = capture_description(
                host, cases[k]["source"], "workspace", forward_length=256
            )
            states.append(
                state.slots.detach().cpu().contiguous().view(torch.uint16).numpy()
            )
        values = np.stack(states)
    else:
        with np.load(path, allow_pickle=False) as stored:
            if stored["keys"].tolist() != keys:
                raise ValueError("Unexpected teacher indexing")
            values = stored["states"]
    bank = {}
    for k, row in zip(keys, torch.from_numpy(values).view(torch.bfloat16), strict=True):
        if bindings[k]["state"] != State(slots=row).sha() or bindings[k][
            "source"
        ] != digest(cases[k]["source"]):
            raise ValueError(f"Scale capture differs: {k}")
        bank[coords(k)] = row
    if checkpoint:
        np.savez_compressed(path, states=values, keys=keys)
    return dict(probe=prototype_probe(bank), direct=native_checks(native))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="recapture 9B teachers and save --states"
    )
    parser.add_argument("--states", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = saved_chains()
    results["case_teacher_9b"] = teachers_9b(args.checkpoint, args.states)
    print(json.dumps(results, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
