from types import SimpleNamespace
import json

import pytest
import torch

from experiments.relay_distillation import fit_evaluate as ev
from experiments.relay_distillation.pilot_panel import gold, questions, render


class ToyState:
    def __init__(self, record, op, physical):
        self.record, self.op = record, op
        self.next_pos = 400 + (op != "pre")
        part = torch.empty((1, 1, physical, 1), device="cpu")
        self.layers = ((part, part),)

    def sha256(self):
        return ev.sha(repr((self.record, self.op, self.next_pos)).encode())


class ToyHost:
    def __init__(self):
        self.offsets = torch.ones((8, 2), device="cpu")
        self.reference = SimpleNamespace(width=384, label_ids=[11, 22])
        self.bank = {render(t,f,d,c):(t,f,d,c) for t,f,d,c in ev.forks()}
        self.reads = 0

    def capture(self, text):
        return ToyState(self.bank[text], "pre", 8)

    def full(self, text):
        return ToyState(self.bank[text], "pre", 9)

    def update(self, state, instruction):
        op = next(k for k,v in ev.OPERATIONS.items() if v==instruction)
        return ToyState(state.record, op, state.layers[0][0].shape[-2])

    def read(self, state, prompts):
        table, _, donor, _ = state.record
        grid = questions(table)
        assert [q["text"] for q in grid] == prompts
        self.reads += len(prompts)
        zero = state.layers[0][0].shape[-2] == 8 and not self.offsets.any()
        labels = [gold(table,donor,state.op,q["row"],q["order"]) for q in grid]
        ab = [[0., 0.] if zero else [float(g=="A"),float(g=="B")] for g in labels]
        raw = [11 if g=="A" else 22 for g in labels]
        return torch.tensor(ab, device="cpu"), torch.tensor(raw, device="cpu")


def test_fitting_gate_resumes_and_uses_all_paired_decisions(tmp_path):
    host = ToyHost()
    offsets = host.offsets.clone() * 2
    path = tmp_path/"offsets.pt"
    torch.save(offsets, path)
    run = tmp_path/"run"
    assert ev.evaluate(host, None, run, host_identity="toy", routes=["teacher","zero"]) is None
    assert host.reads == 3072
    from experiments.relay_distillation.fit_compatibility import audit
    interim = audit(run)
    assert interim["ideal_independent_signs_can_pass"]
    assert "trained_closed_sha256" not in interim
    result = ev.evaluate(host, path, run, host_identity="toy", routes=["trained"])
    assert host.reads == 4608
    assert torch.equal(host.offsets, torch.ones_like(host.offsets))
    assert result["trained_fitting_pass"]
    final_audit = audit(run)
    assert final_audit["teacher_closed_sha256"] == interim["teacher_closed_sha256"]
    assert final_audit["teacher_to_trained_against_gold"]["source"]["correct"]["correct"] == 768
    assert result["final_opened"] is False
    for route in ("trained", "teacher"):
        info = result["routes"][route]
        assert len(info["jointly_strict"]) == 4
        assert info["count"] == 1536
        source = info["types"]["source"]
        assert source["teacher_sign"]["agreements"] == source["teacher_sign"]["eligible"] == 768
        assert [v["count"] for v in source["stages"].values()] == [128,128,128,384]
        assert all(len(v)==4 for v in source["opposed_reversal_tables"].values())
    assert not result["routes"]["zero"]["fit_screen"]
    assert result["routes"]["zero"]["types"]["faithful"]["ties"] == 768
    assert ev.evaluate(host, path, run, host_identity="toy") == result
    assert host.reads == 4608
    with pytest.raises(ValueError, match="identity changed"):
        ev.evaluate(host, offsets + 1, run, host_identity="toy", routes=["trained"])
    with pytest.raises(ValueError, match="identity changed"):
        ev.evaluate(host, offsets, run, host_identity="other", routes=["trained"])
    # Teacher ties are excluded only from the imitation denominator. A student
    # tie on a non-tied teacher counts as an error, and no eligible examples fails.
    rows = {r:[json.loads(line) for p in (run/r).glob("*.jsonl")
               for line in p.read_text().splitlines()] for r in ev.ROUTES}
    for r in rows["teacher"]:
        if r["form"].startswith("faithful"):
            r["margin"]=0
    judged = ev.reduction(rows, [11,22])
    faithful = judged["routes"]["trained"]["types"]["faithful"]
    assert faithful["teacher_sign"] == dict(agreements=0,eligible=0,teacher_ties=768,
                                           route_ties=0,meets_95pct=False)
    assert not judged["trained_fitting_pass"]
    rows["trained"][0] = rows["trained"][1]
    with pytest.raises(ValueError, match="Incomplete"):
        ev.reduction(rows, [11,22])
    # Truncating an entire valid judgment must never yield a lower denominator.
    file = next((run/"teacher").glob("*.jsonl"))
    data = file.read_bytes().splitlines(keepends=True)
    file.write_bytes(b"".join(data[:-1]))
    with pytest.raises(ValueError, match="Incomplete judgment grid"):
        ev.evaluate(host, path, run, host_identity="toy", routes=["teacher"])


def test_batch_on_real_relayhost_with_tiny_random_weights():
    pytest.importorskip("transformers")
    from test_relay_distillation_host import small_reference
    from experiments.relay_distillation.train_host import RelayHost

    with torch.device("cpu"), torch.no_grad():
        reference = small_reference()
        reference._ids = lambda text: [3 + len(word) % 31 for word in text.split()]
        reference.width = 96
        host = RelayHost(reference)
        fork = next(ev.forks())
        for route in ("teacher", "zero"):
            rows = ev.evaluate_fork(host, route, *fork)
            assert len(rows) == 48
            assert {r["op"] for r in rows} == set(ev.OPS)
            assert len({r["initial_sha256"] for r in rows}) == 1
            assert all((r["physical"] > 8 if route == "teacher" else r["physical"] == 8)
                       for r in rows)
