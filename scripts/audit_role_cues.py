"""Check an ambiguity in the task design. No answer logits or gains enter either rule.

Run from the repository root with PYTHONPATH=src:scripts:.
The eligible moves use both directed edits. A donor input counts just once
per direction, before expanding over fits, checkpoints, rows or answer orders.
"""

from collections import Counter
from pathlib import Path

from provenance.active_edit_20261217.audit import check, hashed, policy, read, records

ROOT = Path(__file__).resolve().parents[1] / "provenance"
PANELS = (
    ("active_edit_20261217", "replicate", "rep", 4),
    ("early_allocation_20261221", "evaluate", "field", 6),
    ("six_updates_20261222", "evaluate", "field", 6),
    ("eight_updates_20261222", "evaluate", "field", 6),
    ("inspection_timing_20261222", "evaluate", "field", 12),
    ("within_pool_20261224", "evaluate", "vale", 12),
    ("reciprocal_loss_20261224", "cove", "cove", 12),
    ("reciprocal_loss_20261224", "reef", "reef", 12),
)


def edit(rows, j, action):
    return tuple(action if r == j else old for r, old in enumerate(rows))


def compare(own, other, j):
    """Given the destination, can the other report alone specify all four targets?"""
    initial, default = policy(own)
    visible, _ = policy(other)
    alternative, = (line.removesuffix(" is the alternative.")
                    for line in other["text"].splitlines() if line.endswith(" is the alternative."))
    return edit(initial, j, default) == edit(visible, j, alternative)


def panel(study, stage, prefix, blocks):
    root = ROOT / study
    inputs = {}
    tables = set()
    for b in range(1, blocks + 1):
        bank = f"{prefix}{b}"
        folder = root / bank
        manifest = read(folder / "qualified.json")
        source = folder / "candidates.json"
        check(hashed(source) == manifest["candidates_sha256"], folder)
        cases = {c["id"]: c for c in read(source)["cases"]}
        for move in manifest["units"]:
            i, j = move["recipient_op"], move["source_op"]
            ops = [f"set{r}" for r in range(4)]
            check(i != j and i in ops and j in ops, move)
            pair = [cases[rid] for rid in move["donor_ids"]]
            check([c["donor"] for c in pair] == [0, 1], move)
            tables.add(move["table"])
            for donor, own in enumerate(pair):
                other = pair[1 - donor]
                check(own["partner_id"] == other["id"] and own["table"] == move["table"]
                      and own["clause"] == move["clause"] and own["menu_order"] == move["menu_order"], move)
                key = bank, own["id"], move["menu_order"], i, j
                check(key not in inputs, key)
                inputs[key] = (own["text_sha256"], compare(own, other, ops.index(j)))
    # Join to the actually evaluated records once. Ignore all model predictions.
    outcomes = Counter()
    for row in records(root / stage):
        key = tuple(row[k] for k in ("bank", "id", "menu_order", "recipient_op", "source_op"))
        digest, equivalent = inputs.pop(key)
        check(row["text_sha256"] == digest, key)
        outcomes[equivalent] += 1
    check(not inputs and outcomes.total() > 0, (study, stage))
    return len(tables), outcomes.total() // 2, outcomes[True], outcomes.total()


if __name__ == "__main__":
    print("study,stage,tables,moves,equal_targets,donor_inputs")
    for args in PANELS:
        print(*args[:2], *panel(*args), sep=",")
