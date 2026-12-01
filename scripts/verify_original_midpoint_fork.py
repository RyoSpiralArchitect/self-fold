"""CPU replay of state paths and decision counts for a completed original midpoint fork."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from original_midpoint_fork import archived, sha
from selffold.records import file_sha


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(folder):
    target, mid, direct, g2 = archived()
    keys = target["keys"]
    idx = {k:i for i,k in enumerate(keys)}
    reports = read_lines(folder / "reports.jsonl")
    assert [r["key"] for r in reports] == keys
    with np.load(folder/"states.npz", allow_pickle=False) as bank:
        values = {k:torch.from_numpy(bank[k]).view(torch.bfloat16) for k in bank.files}
    for i, r in enumerate(reports):
        assert r["decoder_input"] == sha(mid[i]) == r["direct_input"] == r["shared"]
        assert r["E_sha"] == sha(values["E_reports"][i])
    assert torch.equal(direct,values["L"])
    assert torch.equal(g2.slots(values["E_reports"]), values["B"])
    assert torch.equal(g2.slots(torch.zeros_like(mid)),values["zero"])
    raw = read_lines(folder/"decisions.jsonl")
    assert len(raw)==1536
    result = json.loads((folder/"terminal.json").read_text())
    assert result["status"]=="diagnostic_complete"
    common_keys = None
    data = {}
    for route, m in result["routes"].items():
        rows = {(r["key"],r["world"],r["order"]):r for r in raw if r["route"]==route}
        assert len(rows) == 512
        if common_keys is None:
            common_keys = rows.keys()
        assert rows.keys() == common_keys
        groups = defaultdict(list)
        correct = reverse = equiv = 0
        for (k,w,o), ref in rows.items():
            i=idx[k]
            assert sha(values[route][i]) == ref["read_state"]
            opposed=rows[keys[target["inverse"][i]],w,o]
            same=rows[keys[target["equivalent"][i]],w,o]
            assert ref["q"]==opposed["q"]==same["q"]
            hit=ref["gold"]==ref["greedy_label"]
            flipped=opposed["gold"]==opposed["greedy_label"] and ref["gold"]!=opposed["gold"]
            correct+=hit
            reverse+=hit and flipped and (ref["A"]-ref["B"])*(opposed["A"]-opposed["B"])<0
            equiv+=hit and same["gold"]==same["greedy_label"]
            groups[tuple(k.split("/")[1:3])].append(hit)
        assert len(groups)==16 and all(len(v)==32 for v in groups.values())
        assert (correct,reverse,sum(all(v) for v in groups.values()),equiv)==(
            m["matched"],m["correctly_reversed"],m["strict"],m["equivalent_both_correct"])
        data[route]=rows
    counts = Counter()
    for key,x in data["L"].items():
        y=data["B"][key]
        assert x["gold"]==y["gold"] and x["q"]==y["q"]
        counts[str((x["gold"]==x["greedy_label"],y["gold"]==y["greedy_label"]))]+=1
    assert dict(counts)==result["paired"]
    hist=Counter(r["text"] for r in reports)
    assert len(hist)==result["distinct_reports"]
    assert sum(r["text"]==reports[j]["text"] for i,(r,j) in enumerate(zip(reports,target["inverse"])) if i<j)==result["identical_opposed_reports"]
    assert Counter(r["stop"] for r in reports)==result["stops"]
    return dict(status="verified", inputs={p.name:file_sha(p) for p in sorted(folder.iterdir()) if p.is_file()},
                n_states=len(mid), n_paths=3, n_decisions=len(raw), reports=hist)


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
