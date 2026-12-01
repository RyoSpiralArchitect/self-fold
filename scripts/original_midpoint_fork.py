"""Branch the archived native-guided G1 at its exact saved bytes."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from fit_stage_transitions import (ACTIONS, BASE, DESIGN, PREVIOUS, StageMap, fixture,
                                   records, tasks_for, model_scores, load_recipient)
from midpoint_scout import CHAIN, MANIFEST_SHA, coords, native_checks, read
from run_gemma_scale import host_for
from selffold.carrier_probe import capture_description
from selffold.records import RunStore, State, digest, file_sha


def sha(row):
    return State(slots=row).sha()


def archived():
    if file_sha(CHAIN / "SHA256SUMS") != MANIFEST_SHA:
        raise ValueError("Study digest mismatch")
    hashes = {f.removeprefix("./"): h for h, f in (
        line.split(maxsplit=1) for line in (CHAIN / "SHA256SUMS").read_text().splitlines()
    )}
    folder = CHAIN / "guided"
    for f in ["literal/focus.npz", *["guided/" + n for n in (
        "fresh_states.npz", "state_index.json", "targets.json", "maps.npz", "decisions.jsonl.gz")]]:
        if file_sha(CHAIN / f) != hashes[f]:
            raise ValueError(f)
    idx, target = read(folder / "state_index.json"), read(folder / "targets.json")
    with np.load(folder / "fresh_states.npz", allow_pickle=False) as z:
        pool = torch.from_numpy(z["states"]).view(torch.bfloat16)
    if [sha(row) for row in pool] != idx["sha256"]:
        raise ValueError("Archive tensor verification failed")
    with np.load(folder / "maps.npz", allow_pickle=False) as z:
        g2 = StageMap(**{k:torch.from_numpy(z["g2_" + k]) for k in StageMap.__annotations__})
    middle = pool[idx["routes"]["g1"]]
    direct = pool[idx["routes"]["both"]]
    if not torch.equal(g2.slots(middle), direct):
        raise ValueError("Direct G2 replay failed")
    return target, middle, direct, g2


def invert_data(rows, keys, inv, eq, route):
    scores, consistent = {}, 0
    for (key, w, o), row in rows[route].items():
        other = rows[route][keys[inv[keys.index(key)]], w, o]
        same = rows[route][keys[eq[keys.index(key)]], w, o]
        if row["q"] != other["q"] or row["q"] != same["q"] or row["gold"] == other["gold"] or row["gold"] != same["gold"]:
            raise ValueError("Donor mismatch")
        def view(a):
            return a["gold"], a["greedy_label"], a["A"] - a["B"]
        scores[key, w, o] = dict(matched=view(row), opposed=view(other))
        consistent += (view(row)[0] == view(row)[1] == view(same)[1])
    answer = native_checks(scores)
    answer["equivalent_both_correct"] = consistent
    answer["by_pair"] = {}
    for pair in (0, 1):
        part = [v for (k, _, _), v in scores.items() if coords(k)[1] == pair]
        answer["by_pair"][pair] = dict(n=len(part), matched=sum(v["matched"][0] == v["matched"][1] for v in part))
    return answer


@torch.inference_mode()
def run(a, store):
    target, middle, direct, g2 = archived()
    keys = target["keys"]
    if len(keys) != 64 or len(set(keys)) != 64:
        raise ValueError("Incomplete panel")
    revision = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    if subprocess.check_output(["git","status","--porcelain"]):
        raise ValueError("Dirty execution source")
    store.write("seal.json", dict(revision=revision, archive=MANIFEST_SHA, reader=file_sha(CHAIN/"literal/focus.npz"),
                                  g2=file_sha(CHAIN/"guided/maps.npz"), keys=keys))
    host, identity = host_for("2b", a.checkpoint)
    host.max_new_tokens = 128
    store.write("host.json", identity)
    reencoded, reports = [], []
    for key, mid in zip(keys, middle, strict=True):
        shared = sha(mid)
        payload = State(slots=mid.to(host.device))
        if payload.sha() != shared:
            raise ValueError("Decoder input differs")
        report = host.decode(payload)
        encoded, meta = capture_description(host, report.text, "workspace", forward_length=256)
        reencoded.append(encoded.slots.cpu())
        reports.append(report.text)
        store.append("reports.jsonl", dict(key=key, shared=shared, direct_input=shared, decoder_input=payload.sha(),
                                          report=report.text, E_sha=meta["state_sha256"], **report.receipt()))
    recovered = torch.stack(reencoded)
    slots = dict(L=direct, B=g2.slots(recovered), zero=g2.slots(torch.zeros_like(middle)))
    np.savez_compressed(store.path/"states.npz", **{k:v.contiguous().view(torch.uint16).numpy() for k,v in {"E_reports":recovered, **slots}.items()})
    groups = read(ACTIONS)["groups"]
    f = fixture(read(BASE), read(PREVIOUS), read(DESIGN), "fresh")
    indexed = {c["key"]:(k,c) for k,c in records(groups,f,"fresh").items() if k[4]=="source"}
    if set(indexed) != set(keys):
        raise ValueError("Unexpected task panel")
    host.max_new_tokens = None
    reader, _, _ = load_recipient(CHAIN/"literal/focus.npz", host)
    rows = {r:{} for r in slots}
    try:
        for i, key in enumerate(keys):
            k,c = indexed[key]
            tasks = [t for w in range(4) for t in tasks_for(c,groups[k[0]],f,w)]
            # Only the actual experimental question and state address cross into this reader.
            safe = [{s:t[s] for s in ("question","key")} for t in tasks]
            for route, bank in slots.items():
                answers = model_scores(host,reader,safe,{key:bank[i].to(host.device)},"matched")
                for t,ans in zip(tasks, answers, strict=True):
                    row = dict(key=key,world=t["world"],order=t["label_order"],q=digest(t["question"]),gold=t["gold"],
                               read_state=sha(bank[i]),**ans)
                    rows[route][key,t["world"],t["label_order"]] = row
                    store.append("decisions.jsonl",row|dict(route=route))
    finally:
        reader.close()
    # Enforce bit-exact reproduction of all earlier raw direct decisions.
    replay = 0
    with gzip.open(CHAIN/"guided/decisions.jsonl.gz","rt") as stream:
        for line in stream:
            mode,rt,k,w,o,g,tok,A,B,q,_ = json.loads(line)
            if (mode,rt) == ("raw","both"):
                got = rows["L"][k,w,o]
                if [got[s] for s in ("gold","greedy_token","A","B","q")] != [g,tok,A,B,q]:
                    raise ValueError("Direct decision replay mismatch")
                replay += 1
    if replay != 512:
        raise ValueError("Missing direct choices")
    result = {r:invert_data(rows, keys, target["inverse"],target["equivalent"], r) for r in slots}
    cats = Counter()
    for k,x in rows["L"].items():
        y = rows["B"][k]
        cats[str((x["gold"]==x["greedy_label"],y["gold"]==y["greedy_label"]))] += 1
    for r in ("L","B"):
        v = result[r]
        v["candidate"] = bool(v["matched"]>=461 and v["correctly_reversed"]>=461 and v["strict"]>=12 and
                              v["matched"]-result["zero"]["matched"]>=128)
    stops = Counter(x["stop"] for x in map(json.loads,(store.path/"reports.jsonl").read_text().splitlines()))
    return dict(routes=result, direct_archive_exact=replay, paired=dict(cats), distinct_reports=len(set(reports)),
                identical_opposed_reports=sum(reports[i]==reports[j] for i,j in enumerate(target["inverse"]) if i<j),
                stops=dict(stops), compute=host.meter.snapshot(), status="diagnostic_complete")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(1)
    store=RunStore(a.out)
    try:
        result=run(a,store)
    except Exception as e:
        store.write("terminal.json",dict(status="technical_stop",reason=str(e)))
        raise
    store.write("terminal.json",result)
