"""Common question, geometry and native vote checks, independent of model code."""

import math
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.pilot_panel import questions


def prompt_list(case):
    qs = questions(case)
    require([(q["row"], q["order"]) for q in qs] == list(product(range(4), p.ORDERS)),
            "Question order changed")
    return [q["text"] for q in qs]


def prompt_hashes(case):
    return [r.sha(text.encode()) for text in prompt_list(case)]


def check_state(state, width, end=414):
    require(state["next_position"] == end and state["physical"] == width
            and r.DIGEST.fullmatch(state["sha256"]), "Bad cache geometry or hash")


def validate_votes(votes):
    require(len(votes) == 8 and all(type(a) is float and type(b) is float and math.isfinite(a)
            and math.isfinite(b) and type(greedy) is int and greedy >= 0 for a, b, greedy in votes),
            "Need eight pairs of finite logits and eight native greedy IDs")


def answers(votes):
    """Physical actions for OFF/OFF through ON/ON, in A-first then B-first menu order."""
    validate_votes(votes)
    return tuple(None if a == b else ((k % 2) ^ int(a < b)) for k, (a, b, _) in enumerate(votes))


def intact_records(block):
    rows = r.records(p.HERE / block / "qualification", "records")
    result = {row["id"]: row["cells"] for row in rows}
    require(len(result) == 96, "Incomplete intact endpoints")
    return result


def same(mapping, key, value, message):
    require(mapping.setdefault(key, value) == value, message)
