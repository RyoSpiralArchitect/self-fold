"""Generate six reports independently from each archived order-study midpoint."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import torch
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "role_order_20261202"))
from capture_order import EDIT_INSTRUCTION, HASHES, KVHost, LIMIT, REPORT, REVISION, WIDTH
from capture_order import file_hash, publish, save_mid, sealed_source
from role_capture import load_mid
from sweep_protocol import prompts

ARMS = ("baseline", "default_name", "role_fields", "table_fields", "menu_01", "menu_10")
PREVIOUS_CLOSURE = "a314de410945b0590d2bb06aac42d13cb7aba5490417f9a66741a13335b74edd"
PREVIOUS_RESULT = "fde37f1ab3edb7ad6594d8c2e7b3c82f50aa920dbc05875d5dcd9a5efd0c9de1"


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def archived_inputs(folder):
    check(file_hash(folder / "capture-complete.json") == PREVIOUS_CLOSURE and
          file_hash(folder / "result.json") == PREVIOUS_RESULT, "Wrong preceding experiment")
    closure = read(folder / "capture-complete.json")
    for name in ("index", "lineage"):
        check(file_hash(folder / f"{name}.json") == closure[f"{name}_sha256"],
              f"Changed historical {name}")
    lineage = read(folder / "lineage.json")
    rows = read(folder / "index.json")
    check(len(rows) == closure["records"] == len({r["id"] for r in rows}) == 56,
          "Incomplete original panel")
    check((lineage["report"], lineage["edit"], lineage["width"], lineage["max_report_tokens"]) ==
          (REPORT, EDIT_INSTRUCTION, WIDTH, LIMIT), "Changed native report or update contract")
    return lineage, rows


def prompt_bank(rows):
    menus = sorted({tuple(r["options"]) for r in rows})
    bank = {menu: prompts(list(menu)) for menu in menus}
    check(len(bank) == 4, "Wrong menu inventory")
    for menu, variants in bank.items():
        check(tuple(variants) == ARMS and variants["baseline"] == REPORT,
              "Unexpected arm names or baseline")
        for arm in ARMS[:4]:
            check(len({v[arm] for v in bank.values()}) == 1 and
                  not any(re.search(r"\b" + re.escape(word) + r"\b", variants[arm], re.I)
                          for word in menu), f"Unexpected menu cue in {arm}")
        for arm, names in (("menu_01", menu), ("menu_10", menu[::-1])):
            matches = [re.search(r"\b" + re.escape(n) + r"\b", variants[arm], re.I) for n in names]
            check(all(matches) and matches[0].start() < matches[1].start(), "Menu-order mismatch")
    return bank


def roundtrip(host, text, out):
    encoded = host.capture(text)
    updated = host.update(encoded, EDIT_INSTRUCTION)
    h = updated.sha256()
    relative = Path("states") / (h + ".npz")
    dest = out / relative
    if not dest.exists():
        partial = dest.with_suffix(".partial")
        save_mid(partial, updated)
        os.link(partial, dest)
        partial.unlink()
    return {"encoded_report_sha": encoded.sha256(), "zb2_sha": h, "zb2": str(relative)}


def plan_groups(rows, historical):
    expected = {r["id"]: r for r in historical}
    check(len(rows) == len({r["id"] for r in rows}) == 384, "Wrong bank size or duplicate IDs")
    serial, new = [], []
    for r in rows:
        check(re.fullmatch(r"[A-Za-z0-9_-]+", r["id"]), "Invalid cell ID")
        if r["historical_id"] is None:
            new.append(r)
            continue
        h = expected[r["historical_id"]]
        check(all(r[k] == h[k] for k in ("menu","options","rows","display","order","donor","source","z1_sha")),
              "Historical bank entry changed")
        serial.append(r)
    check(len(serial) == 56 and {r["historical_id"] for r in serial} == set(expected),
          "Historical panel is not bijective")
    groups = [[r] for r in serial]
    calibration = set()
    for menu in range(4):
        members = sorted((r for r in new if r["menu"] == menu),
                         key=lambda r: (r["table_id"], r["donor"], r["order"], r["id"]))
        check(members, "Missing fresh menu")
        calibration.add(members[0]["id"])
        groups.extend(members[i:i + 8] for i in range(0, len(members), 8))
    check(sum(map(len, groups)) == 384 and len(calibration) == 4, "Invalid group schedule")
    return groups, calibration


def batch_reports(host, states, prompt):
    """Concatenate independent eight-position caches along the HF batch dimension."""
    check(1 <= len(states) <= 8 and all(s.next_pos == WIDTH+8 and len(s.layers) == host.depth
                                          for s in states), "Incompatible batched raw states")
    query = host._query(prompt)
    batch = len(states)
    cache = DynamicCache(config=host.model.config)
    for layer_id in range(host.depth):
        keys = [s.layers[layer_id][0] for s in states]
        values = [s.layers[layer_id][1] for s in states]
        check(all(t.shape == (1, 8, 8, 256) for t in keys+values), "Invalid cache shape")
        cache.update(torch.cat(keys).to(host.device), torch.cat(values).to(host.device), layer_id)
    check(cache.get_seq_length() == 8, "Original source positions crossed the cut")
    emitted = [[] for _ in states]
    stops = [None] * batch
    seen, rotary = 8, states[0].next_pos
    ids = [query for _ in states]
    for _ in range(LIMIT):
        logits, cache = host._forward(ids, cache, seen, rotary)
        chosen = logits.argmax(dim=1).tolist()
        for i, token in enumerate(chosen):
            if stops[i] is not None:
                continue
            if token in host.eos:
                stops[i] = token
            else:
                emitted[i].append(token)
        if all(stop is not None for stop in stops):
            break
        length = len(ids[0])
        seen += length
        rotary += length
        # Finished rows keep their physical batch slots. No emitted token after EOS is recorded.
        ids = [[token if stop is None else stop] for token, stop in zip(chosen, stops, strict=True)]
    return [dict(text=host.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                 token_ids=tokens, stop="eos" if stop is not None else "length", stop_token_id=stop)
            for tokens, stop in zip(emitted, stops, strict=True)]


def runs(args):
    head = sealed_source(args.seal)
    subprocess.run(["git", "-C", str(HERE), "ls-files", "--error-unmatch", "--",
                    "capture_sweep.py", "sweep_protocol.py"], check=True, stdout=subprocess.DEVNULL)
    lineage, previous = archived_inputs(args.previous)
    check(file_hash(args.zero_step) == HASHES["zero_step"] == lineage["zero_step_sha256"]
          and args.checkpoint.name == REVISION == lineage["checkpoint"], "Changed checkpoint or adapter")
    bank_rows = read(args.bank / "index.json")
    historical = {r["id"]: r for r in previous}
    groups, selected = plan_groups(bank_rows, previous)
    bank_prompts = prompt_bank(bank_rows)
    out = args.out
    out.mkdir(exist_ok=False)
    (out / "records").mkdir()
    (out / "states").mkdir()
    schedule = [dict(i=i, ids=[r["id"] for r in group], menu=group[0]["menu"],
                     mode="historical_scalar" if group[0]["historical_id"] else "fresh_batch")
                for i, group in enumerate(groups)]
    publish(out / "schedule.json", dict(groups=schedule, scalar_calibration=sorted(selected)))
    host = KVHost(args.checkpoint, width=WIDTH, adapter=args.zero_step)
    check(json.loads(json.dumps(host.identity)) == lineage["host"] and host.depth == 42,
          "Host differs from the original 9B experiment")
    check(not any(p.requires_grad for p in host.model.parameters()), "Unfrozen parameters")
    publish(out / "lineage.json", {
        "source": head, "previous_source": lineage["source"], "previous_result_sha256": PREVIOUS_RESULT,
        "previous_closure_sha256": PREVIOUS_CLOSURE, "previous_index_sha256": file_hash(args.previous / "index.json"),
        "bank_index_sha256":file_hash(args.bank/"index.json"), "schedule_sha256":file_hash(out/"schedule.json"),
        "checkpoint": REVISION, "zero_step_sha256": HASHES["zero_step"], "host": host.identity,
        "width": WIDTH, "edit": EDIT_INSTRUCTION, "max_report_tokens": LIMIT,
        "prompts": [dict(options=menu, arms=variants) for menu, variants in bank_prompts.items()],
    })

    encoded_texts = {}
    records = []
    calibration = []
    n_baseline = 0

    def encode(text):
        reused = text in encoded_texts
        if not reused:
            encoded_texts[text] = roundtrip(host, text, out)
        return encoded_texts[text], reused

    with torch.inference_mode():
        for group_info, rows in zip(schedule, groups, strict=True):
            states = [load_mid(args.bank / row["z1"], host.depth) for row in rows]
            hashes = [s.sha256() for s in states]
            check(hashes == [r["z1_sha"] for r in rows], "Wrong midpoint bytes")
            options = tuple(rows[0]["options"])
            check(all(tuple(r["options"]) == options for r in rows), "Batch crosses menus")
            scalar = group_info["mode"] == "historical_scalar"
            for arm, prompt in bank_prompts[options].items():
                forks = [s.clone() for s in states]
                check([s.sha256() for s in forks] == hashes, "Unequal fork")
                reports = ([host.report(forks[0], prompt, LIMIT)] if scalar
                           else batch_reports(host, forks, prompt))
                for row, state, r_hash, report in zip(rows, states, hashes, reports, strict=True):
                    encoded, reused = encode(report["text"])
                    record = dict(id=row["id"], arm=arm, prompt=prompt, z1_sha=r_hash,
                                  decoder_input_sha=r_hash, report=report, text_result_reused=reused,
                                  schedule_id=group_info["i"], mode=group_info["mode"], **encoded)
                    publish(out / "records" / f"{row['id']}--{arm}.json", record)
                    if scalar and arm == "baseline":
                        h = historical[row["historical_id"]]
                        check(report == h["report"] and encoded["encoded_report_sha"] == h["encoded_report_sha"]
                              and encoded["zb2_sha"] == h["zb2_sha"], "Historical baseline changed")
                        n_baseline += 1
                    records.append(record)
                    if row["id"] in selected:
                        comparison = host.report(state.clone(), prompt, LIMIT)
                        scalar_state, _ = encode(comparison["text"])
                        calibration.append(dict(id=row["id"], arm=arm, exact=report==comparison,
                                                state_equal=encoded["zb2_sha"]==scalar_state["zb2_sha"],
                                                report=comparison, **scalar_state))
                check([s.sha256() for s in forks] == hashes and [s.sha256() for s in states] == hashes,
                      "Mutated decoder input")
            print(f"group {group_info['i']+1}/{len(groups)}: {len(records)} reports; "
                  f"{len(encoded_texts)} distinct text encodings", flush=True)
    check(n_baseline == 56 and len(records) == 2304 and len(calibration) == 24, "Incomplete sweep")
    publish(out / "index.json", records)
    publish(out / "calibration.json", calibration)
    publish(out / "capture-complete.json", {
        "records": len(records), "inputs": len(bank_rows), "arms": list(ARMS), "baseline_matches": n_baseline,
        "unique_texts":len({r["report"]["text"] for r in records}), "all_unique_texts":len(encoded_texts),
        "states":len({r["zb2_sha"] for r in records}), "all_states":len(list((out/"states").glob("*.npz"))),
        "index_sha256": file_hash(out / "index.json"), "lineage_sha256": file_hash(out / "lineage.json"),
        "calibration_sha256": file_hash(out / "calibration.json"), "schedule_sha256":file_hash(out/"schedule.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "bank", "checkpoint", "zero-step", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    runs(parser.parse_args())
