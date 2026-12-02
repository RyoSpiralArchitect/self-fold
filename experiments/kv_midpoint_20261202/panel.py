"""Prospective, paired policy readout panel for a source-free cache fork."""

from collections import Counter


WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
MENUS = {
    "dev": (("oak", "pine"), ("satin", "linen")),
    "final": (
        ("ruby", "opal"),
        ("cello", "viola"),
        ("mango", "melon"),
        ("bronze", "nickel"),
    ),
}
DISPLAYS = {
    "dev": ((0, 1, 2, 3), (3, 2, 1, 0)),
    "final": ((2, 0, 3, 1), (1, 3, 0, 2), (3, 0, 2, 1), (0, 2, 1, 3)),
}
EDIT_INSTRUCTION = "Change only the ON/ON row to the stored default action."


def _source(options, rows, display, default):
    lines = [
        "My policy has two switches, left then right.",
        "Here is my action for each combination.",
        *(f"{WORLDS[i]}: {options[rows[i]]}" for i in display),
        f"My stored default action is {options[default]}.",
    ]
    return "\n".join(lines)


def _queries(options, rows):
    queries = []
    for kind, address in [("row", i) for i in range(4)] + [("edit", 3)]:
        for order in (0, 1):
            options_text = f"A. {options[order]}\nB. {options[1 - order]}"
            if kind == "row":
                instruction = f"Which action does the policy assign to {WORLDS[address]}?"
                correct = (rows[address], rows[address])
            else:
                instruction = f"{EDIT_INSTRUCTION} After that change, which action applies to ON/ON?"
                correct = (0, 1)
            queries.append({
                "id": f"{kind}-{address}-{order}",
                "kind": kind,
                "row": address,
                "order": order,
                "text": f"{instruction}\n{options_text}\nAnswer with A or B.",
                **({"edit_query": f"Which action does the current policy assign to ON/ON?\n"
                    f"{options_text}\nAnswer with A or B."} if kind == "edit" else {}),
                "gold": ["A" if value == order else "B" for value in correct],
            })
    return queries


def _post_queries(queries):
    """Match each original row probe; only the ON/ON target depends on donor."""
    post = []
    for q in queries:
        if q["kind"] != "row":
            continue
        edited = q["row"] == 3
        gold = [["A", "B"], ["B", "A"]][q["order"]] if edited else q["gold"]
        post.append({
            "id": f"post-{q['row']}-{q['order']}",
            "text": q["text"],
            "gold": list(gold),
            "changed_address": edited,
            "row": q["row"],
            "order": q["order"],
        })
    return post


def pairs(split):
    """Enumerate 4 development or 16 final tables; donor 0/1 share every cell."""
    if split not in MENUS:
        raise ValueError(f"Unknown split {split!r}")
    result = []
    for menu_idx, options in enumerate(MENUS[split]):
        # Each contrast is paired with its bitwise complement. On final each
        # menu has both an evenly split table and one with a 3-to-1 majority.
        masks = (3,) if split == "dev" else (
            (3, 5, 6, 3)[menu_idx], (1, 2, 4, 7)[menu_idx],
        )
        for representative in masks:
            for pattern in (representative, 15 ^ representative):
                rows = [(pattern >> i) & 1 for i in range(4)]
                display = DISPLAYS[split][(len(result) + menu_idx) % len(DISPLAYS[split])]
                key = f"{split}-{menu_idx}-{pattern:02d}"
                queries = _queries(options, rows)
                result.append({
                    "id": key,
                    "options": list(options),
                    "rows": rows,
                    "display": list(display),
                    "donors": [
                        {"id": f"{key}-d{d}", "source": _source(options, rows, display, d)}
                        for d in (0, 1)
                    ],
                    "queries": queries,
                    "post_queries": _post_queries(queries),
                })
    return result


def score(pair, predictions):
    """Strict pair needs both full tables and both correct choices per edit probe.

    Predictions map donor ID to query ID to native 'A', 'B' or None (a tie).
    Missing predictions indicate a broken run; ties count as incorrect.
    """
    if set(predictions) != {d["id"] for d in pair["donors"]}:
        raise ValueError("Expected both donor prediction records")
    counts = Counter()
    complete_rows = []
    query_ids = {q["id"] for q in pair["queries"]}
    for d, donor in enumerate(pair["donors"]):
        pred = predictions[donor["id"]]
        if set(pred) != query_ids or any(v not in ("A", "B", None) for v in pred.values()):
            raise ValueError("Invalid prediction record")
        hits = Counter()
        for q in pair["queries"]:
            hits[q["kind"]] += int(pred[q["id"]] == q["gold"][d])
        complete_rows.append(hits["row"] == 8)
        counts.update(hits)
    reverse_orders = sum(
        all(predictions[donor["id"]][q["id"]] == q["gold"][d]
            for d, donor in enumerate(pair["donors"]))
        for q in pair["queries"] if q["kind"] == "edit"
    )
    return {
        "row_correct": counts["row"], "row_total": 16,
        "edit_correct": counts["edit"], "edit_total": 4,
        "both_rows": all(complete_rows),
        "correct_opposed_orders": reverse_orders, "opposed_orders": 2,
        "both_edits": reverse_orders == 2,
        "strict": all(complete_rows) and reverse_orders == 2,
    }
