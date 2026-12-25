"""Check an ambiguity in the edit targets. Neither rule uses predictions or gains.

Run from the repository root with PYTHONPATH=src:scripts:.
A donor input counts once per direction, before expanding over fits, checkpoints,
rows or answer orders. The two rules are both given the destination.
"""

from collections import Counter
from itertools import permutations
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
    """Compare the target to using the visible alternative or first role-line name."""
    initial, default = policy(own)
    visible, _ = policy(other)
    lines = other["text"].splitlines()
    alternative, = (line.removesuffix(" is the alternative.")
                    for line in lines[4:] if line.endswith(" is the alternative."))
    first = lines[4].split(" is the ")[0]
    target = edit(initial, j, default)
    return target == edit(visible, j, alternative), target == edit(visible, j, first)


def panel(study, stage, prefix, blocks):
    root = ROOT / study
    inputs, tables, counts = {}, set(), Counter()
    for b in range(1, blocks + 1):
        bank = f"{prefix}{b}"
        folder = root / bank
        manifest = read(folder / "qualified.json")
        source = folder / "candidates.json"
        check(hashed(source) == manifest["candidates_sha256"], folder)
        rows = read(source)["cases"]
        cases = {c["id"]: c for c in rows}
        check(len(cases) == len(rows) == 96, bank)
        offered = {}
        for own in rows:
            other = cases[own["partner_id"]]
            check(other["partner_id"] == own["id"] and other["donor"] == 1 - own["donor"]
                  and all(own[k] == other[k] for k in ("table", "clause", "rows", "menu_order")), bank)
            for i, j in permutations(range(4), 2):
                key = bank, own["id"], own["menu_order"], f"set{i}", f"set{j}"
                by_role, by_place = compare(own, other, j)
                offered[key] = own["text_sha256"], by_role, by_place
                counts["offered"] += 1
                counts["first_offered"] += by_place
                counts["role_offered"] += by_role
        for move in manifest["units"]:
            pair = [cases[rid] for rid in move["donor_ids"]]
            check([c["donor"] for c in pair] == [0, 1] and pair[0]["partner_id"] == pair[1]["id"], move)
            tables.add(move["table"])
            for own in pair:
                check(own["table"] == move["table"] and own["clause"] == move["clause"], move)
                key = bank, own["id"], move["menu_order"], move["recipient_op"], move["source_op"]
                inputs[key] = offered.pop(key)
    # Verify the support against the actual transfer records. Ignore the model's answers.
    for row in records(root / stage):
        key = tuple(row[k] for k in ("bank", "id", "menu_order", "recipient_op", "source_op"))
        digest, by_role, by_place = inputs.pop(key)
        check(row["text_sha256"] == digest, key)
        counts["eligible"] += 1
        counts["role_eligible"] += by_role
        counts["first_eligible"] += by_place
    check(not inputs and counts["eligible"] > 0, (study, stage))
    counts["tables"] = len(tables)
    return counts


if __name__ == "__main__":
    columns = ("tables", "offered", "role_offered", "first_offered",
               "eligible", "role_eligible", "first_eligible")
    print("study", "stage", *columns, sep=",")
    for args in PANELS:
        result = panel(*args)
        print(*args[:2], *(result[k] for k in columns), sep=",")
