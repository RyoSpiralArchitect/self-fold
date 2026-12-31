"""Part A. Independent editor, four-position supplier and question-time prefix."""

import torch

from experiments.relay_distillation import edit_learning_native as base
from experiments.relay_distillation import role_sources_cross as cross, role_sources_native as native
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v
from experiments.relay_distillation.active_edit_panel import read, require
from experiments.relay_distillation.address_token_native import exchange
from experiments.relay_distillation.fit_evaluate import check_manifest
from experiments.relay_distillation.report_cut_timing import append, physical, restore_prefix, suffix
from experiments.relay_distillation.role_sources_read import ask
from experiments.relay_distillation.word_transfer_native import intact_cell
from provenance.six_updates_20261222.unit_copy import exact_patch


def check_learned(own, incoming, learned, gain):
    """Test untouched positions and all gain-one slices including the sign bit of zero."""
    others = torch.tensor([t for t in range(30) if t not in cross.SLOTS])
    unit = gain.cpu() == 1
    for layer, tensors in enumerate(zip(own.layers, incoming.layers, learned.layers, strict=True)):
        for kind, (start, end, result) in enumerate(zip(*tensors, strict=True)):
            require(torch.equal(start.index_select(-2, others).view(torch.uint8),
                                result.index_select(-2, others).view(torch.uint8)),
                    "Learned intervention changed an unselected position")
            for slot, fixed in zip(cross.SLOTS, unit[layer, kind].tolist(), strict=True):
                if fixed:
                    require(torch.equal(end[..., slot, :].view(torch.uint8),
                                        result[..., slot, :].view(torch.uint8)),
                            "Unit gain differs from byte copy")


def patches(own, incoming, gain):
    require(physical(own) == physical(incoming) == 30 and base.POSITIONS == cross.POSITIONS,
            "Unexpected intervention boundary")
    copied, slots = exchange(own, incoming, cross.POSITIONS)
    start, selected, indices = base.inputs(own, incoming, gain.device)
    require(slots == indices.tolist() == cross.SLOTS, "Incorrect rotary or physical offset")
    learned = base.as_cpu(exact_patch(start, selected, gain, indices))
    check_learned(own, incoming, learned, gain)
    return dict(copy=copied, four=learned)


def edited_tails(env, state):
    return {op: suffix(append(env.host, state, env.ids[op], 392, False), 30) for op in p.OPS}


def replay(env):
    """Replay the first historical four-update pair under its original conditions."""
    old_cases = {case["id"]: case for case in read(cross.OLD_PANEL)["cases"]}
    expected = cross.control()
    observations = {}
    for rid in expected:
        case = old_cases[rid]
        own = native.capture(env.host, case["text"])
        opposed = native.capture(env.host, old_cases[case["partner_id"]]["text"])
        states = {op: suffix(append(env.host, own, env.ids[op], 392, False), 30) for op in ("set1", "set2")}
        arms = patches(states["set1"], states["set2"], env.gain)
        observations[rid] = {name: intact_cell(env.host, case, restore_prefix(opposed, state), "set1")
                             for name, state in arms.items()}
    require(observations == expected, "Failed archived state, logit or greedy parity on a moved edit")
    check_manifest(env.out / "splice_control.json", observations)


def build_inputs(env, grid, intact):
    texts = cross.material(grid)
    full = {k: native.capture(env.host, text) for k, text in texts.items()}
    tails = {k: edited_tails(env, full[k]) for k in cross.EDITS}
    states = {k: {op: native.identity(s) for op, s in t.items()} for k, t in tails.items()}
    for (c, d), key in cross.ROLE.items():
        opposed = full[cross.ROLE[c, 1-d]]
        for op, tail in tails[key].items():
            states[key][op]["rejoined_sha256"] = restore_prefix(opposed, tail).sha256()
    info = dict(questions=v.prompt_hashes(grid[0, 0]), texts={k: r.sha(s.encode()) for k, s in texts.items()},
                captures={k: native.identity(s) for k, s in full.items()}, updates=states)
    cross.verify_inputs(info, grid, intact)
    return full, tails, info


def reads(env, tail, visible, full, prompts):
    # The same edited suffix is reused at each of these reads. No new relay or edit enters here.
    identity = native.identity(tail)
    decisions = {}
    for prefix in visible:
        state = tail if prefix == "bare" else restore_prefix(full[prefix], tail)
        decisions[prefix] = ask(env.host, state, prompts)
    require(tail.sha256() == identity["sha256"], "Read changed a shared patch")
    return dict(**identity, answers=decisions)


def examine(env, name, i, j, full, tails, info, prompts):
    own_op, source_op = p.OPS[i], p.OPS[j]
    moves = {}
    for a, b in cross.patch_pairs():
        own, incoming = tails[a][own_op], tails[b][source_op]
        states = patches(own, incoming, env.gain)
        choices = cross.prefixes(a, b)
        arms = {key: reads(env, tail, choices, full, prompts) for key, tail in states.items()}
        moves[a+"-"+b] = dict(from_sha256=own.sha256(), incoming_sha256=incoming.sha256(), arms=arms)
    return dict(table=name, i=i, j=j, runtime_sha256=env.signature, inputs=info, moves=moves)


def collect(env, bank, panel):
    intact = v.intact_records(bank)
    for name, grid in p.tables(panel).items():
        full, tails, info = build_inputs(env, grid, intact)
        prompts = v.prompt_list(grid[0, 0])
        for i, j in p.MOVES:
            yield native.unit(env, bank, f"{name}-{i}-{j}",
                              lambda: examine(env, name, i, j, full, tails, info, prompts),
                              lambda row: cross.verify_move(row, env.signature, name, i, j, info))
        require(info["captures"] == {k: native.identity(s) for k, s in full.items()},
                "A prefix was altered during the crossing")


def prepare(panels):
    def bind(env):
        trace = p.old_traces()["layerwise"][3]
        env.gain = torch.tensor(trace["gain"], device=env.host.reference.device, dtype=torch.float32)
        require(tuple(env.gain.shape) == (42, 2, 4) and torch.isfinite(env.gain).all().item(),
                "Wrong archived gains")
        replay(env)
    return cross.settings(), cross.COUNTS, collect, bind
