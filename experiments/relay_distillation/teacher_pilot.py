"""Calibrate the intact-source Gemma 2 9B teacher on two renderings of each policy."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("experiments/kv_midpoint_20261202", "scripts", "src")] + [str(ROOT)]
import torch
from experiments.b_self_learning.fit import from_archive, old, open_host
from kv_host import FullSnapshot, KVHost
from pilot_panel import OPERATIONS, families, gold, questions, render, tables, validate
from selffold.records import digest as canonical_digest, file_sha


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def digest(text):
    return sha256(text.encode()).hexdigest()


def logits_many(host, state, prompts):
    """Use exactly the historical intact host's equal-token-length native read batches."""
    if type(state) is not FullSnapshot:
        raise ValueError("Source-visible teacher requires a complete KV snapshot")
    groups = defaultdict(list)
    for i, prompt in enumerate(prompts):
        ids = host._query(prompt)
        groups[len(ids)].append((i, ids))
    result = [None] * len(prompts)
    for group in groups.values():
        cache, past = host._cache(state, len(group))
        y, _ = host._forward([ids for _, ids in group], cache, past, state.next_pos)
        for (i, _), row in zip(group, y, strict=True):
            a,b = [float(row[j]) for j in host.label_ids]
            result[i] = dict(a=a, b=b, margin=a-b, greedy=int(row.argmax()))
    return result


def parity(host):
    table = tables("train")[0]
    text = render(table, families("train")[0], 0, 0)
    initial = host.full(text)
    qs = [q["text"] for q in questions(table)]
    answer = {}
    for operation, state in (("pre", initial), ("set0", host.update(initial, OPERATIONS["set0"]))):
        original = host.choose_many(state, qs)
        recorded = logits_many(host, state, qs)
        matches = []
        for base, row in zip(original, recorded, strict=True):
            direction = "A" if row["margin"]>0 else "B" if row["margin"]<0 else None
            matches.append(direction==base["label"] and row["greedy"]==base["raw_greedy_id"])
        if not all(matches):
            raise ValueError("Added 2-logit extraction differs from historical native readout")
        answer[operation] = dict(verified=len(matches), state=state.sha256(),
                                 native_margin_roundoff=max(abs(b["margin"]-r["margin"])
                                                       for b,r in zip(original,recorded,strict=True)))
    return answer


def summarize(records):
    by_form={}
    strict_sets=[]
    for form in families("dev"):
        rows=[r for r in records if r["form"]==form]
        grouped=defaultdict(list)
        for r in rows:
            grouped[r["table"]].append(r)
        if set(grouped)!={t["id"] for t in tables("dev")}:
            raise ValueError("Missing or unexpected development table")
        details, paired = {}, defaultdict(int)
        for tbl, block in sorted(grouped.items()):
            expected = {(d,c,op,i,j) for d in (0,1) for c in (0,1) for op in ("pre",*OPERATIONS)
                        for i in range(4) for j in (0,1)}
            if len(block)!=192 or {(r["donor"],r["clause"],r["op"],r["row"],r["order"]) for r in block}!=expected:
                raise ValueError("Missing or duplicated development judgments")
            tests = {op: all(r["correct"] for r in block if r["op"]==op) for op in ("pre", *OPERATIONS)}
            targets={f"set{i}":all(r["correct"] for r in block if r["op"]==f"set{i}" and r["row"]==i)
                     for i in range(4)}
            for op,yes in targets.items(): paired[op]+=yes
            details[tbl]=dict(all_checks=all(tests.values()),stages=tests,opposed_reversals=targets,
                              correct=sum(r["correct"] for r in block))
        def slice_counts(which):
            chosen=[r for r in rows if which(r)]
            return dict(total=len(chosen),correct=sum(r["correct"] for r in chosen),
                        greedy_correct=sum(r["greedy_correct"] for r in chosen),
                        ties=sum(r["margin"]==0 for r in chosen))
        strict={k for k,v in details.items() if v["all_checks"]}
        strict_sets.append(strict)
        by_form[form]=dict(strict=sorted(strict),tables=details,opposed_target_tables=dict(paired),
            parts=dict(pre=slice_counts(lambda r:r["op"]=="pre"),noop=slice_counts(lambda r:r["op"]=="noop"),
                       target=slice_counts(lambda r:r["op"]==f"set{r['row']}"),
                       preserved=slice_counts(lambda r:r["op"].startswith("set") and r["op"]!=f"set{r['row']}")),
            all=slice_counts(lambda r:True),passes=len(strict)>=3 and all(n>=3 for n in paired.values()))
    joint=sorted(set.intersection(*strict_sets))
    return dict(form=by_form,jointly_strict=joint,calibrated=len(joint)>=3 and all(x["passes"] for x in by_form.values()),
                counts=dict(tables=4, renderings_per_table=8, decisions_per_rendering=48, decisions=len(records)),
                final_opened=False)


def run(checkpoint, out, threads, seal, optional_expected_host):
    import subprocess
    if not 1<=threads<=6:
        raise ValueError("Expected at most six CPU threads")
    if subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()!=seal:
        raise ValueError("Source differs from specified seal")
    if subprocess.check_output(["git","-C",str(ROOT),"status","--porcelain","--untracked-files=no"]).strip():
        raise ValueError("Dirty tracked files in teacher checkout")
    if out.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Write outside the sealed source tree")
    out.mkdir(parents=True,exist_ok=False)
    start=monotonic()
    validate()
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise ValueError("Use CUDA_VISIBLE_DEVICES='' for the CPU teacher")
    if file_sha(old.PARENT)!=old.PARENT_SHA:
        raise ValueError("Changed paired writer parent archive")
    host0, ident=open_host(checkpoint, "cpu", threads)
    if optional_expected_host and canonical_digest(ident)!=canonical_digest(json.loads(optional_expected_host.read_text())):
        raise ValueError("Host identity differs from matched 9B B run")
    with TemporaryDirectory() as t:
        adapter=Path(t)/"parent.npz"
        adapter.write_bytes(from_archive(old.PARENT,"run/paired_rows/combined.npz"))
        if file_sha(adapter)!=old.ENDPOINT_SHA:
            raise ValueError("Paired writer checkpoint differs")
        host=KVHost(checkpoint, width=384, model=host0.model, adapter=adapter)
    del host0
    if any(p.requires_grad for p in host.model.parameters()):
        raise ValueError("Teacher must be fully frozen")
    write(out/"host.json",ident)
    write(out/"protocol.json",dict(commit=seal,device="cpu",threads=threads,width=384,
          checkpoint=checkpoint.name,paired_writer=old.ENDPOINT_SHA,labels=host.label_ids,
          operations=OPERATIONS,forms=families("dev"),tables=tables("dev"),expected_count=1536))
    write(out/"parity.json",parity(host))
    recs=[]
    with (out/"predictions.jsonl").open("x") as sink, (out/"states.jsonl").open("x") as ss:
        for table in tables("dev"):
            for form in families("dev"):
                for donor in (0,1):
                    for clause in (0,1):
                        text=render(table,form,donor,clause)
                        initial=host.full(text)
                        # All five updates operate on the same retained initial state.
                        states={"pre":initial, **{op:host.update(initial,ins) for op,ins in OPERATIONS.items()}}
                        sg={op:dict(sha256=state.sha256(),physical=state.layers[0][0].shape[-2],
                                    next_position=state.next_pos) for op,state in states.items()}
                        if any(state["physical"]<=8 for state in sg.values()):
                            raise ValueError("Full-prefix teacher lost the source")
                        identity=dict(table=table["id"],form=form,donor=donor,clause=clause)
                        ss.write(json.dumps(dict(**identity,text_sha256=digest(text),states=sg),sort_keys=True)+"\n")
                        # Only now materialize row questions and answer orders.
                        qs=questions(table)
                        for op,state in states.items():
                            predictions=logits_many(host,state,[q["text"] for q in qs])
                            for q,pred in zip(qs,predictions,strict=True):
                                target=gold(table,donor,op,q["row"],q["order"])
                                answer=dict(**identity,op=op,row=q["row"],order=q["order"],gold=target,
                                    prompt_sha256=digest(q["text"]),**pred,
                                    correct=(pred["margin"]*(1 if target=="A" else -1)>0),
                                    greedy_correct=pred["greedy"]==host.label_ids[0 if target=="A" else 1])
                                recs.append(answer)
                                sink.write(json.dumps(answer,sort_keys=True,allow_nan=False)+"\n")
                        if initial.sha256()!=sg["pre"]["sha256"]:
                            raise ValueError("Readout mutated the teacher's retained state")
                        sink.flush();ss.flush()
                        del states,initial
                print(table["id"],form,"complete",len(recs),round(monotonic()-start,1),flush=True)
    if len(recs)!=1536: raise ValueError("Incomplete calibration")
    result=summarize(recs)
    result.update(wall_seconds=monotonic()-start,predictions_sha256=file_sha(out/"predictions.jsonl"))
    write(out/"result.json",result)
    write(out/"closed.json",{p.name:file_sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print("closed",result["calibrated"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,default=6)
    p.add_argument("--seal",required=True);p.add_argument("--expected-host",type=Path)
    a=p.parse_args();run(a.checkpoint,a.out,a.threads,a.seal,a.expected_host)
