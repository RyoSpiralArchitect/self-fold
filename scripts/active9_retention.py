"""Small held-out checks of four capabilities at the native next-token interface."""

import torch

from selffold.records import digest
from selffold.structured_report_writer import pad_batch

# Each record supplies a question, its independently specified answer and a foil.
GENERAL = {
    "validation": {
        "arithmetic": [
            ("What is 27 + 16?", "43", "41"),
            ("What is 8 times 7?", "56", "54"),
            ("What is 72 divided by 9?", "8", "7"),
            ("What is 63 minus 18?", "45", "55"),
            ("A shelf holds 18 red and 17 blue books. How many books?", "35", "34"),
            ("What is half of 38?", "19", "18"),
            ("What is the remainder when 19 is divided by 5?", "4", "3"),
            ("What is three quarters of 20?", "15", "16"),
        ],
        "language": [
            ("Which word is closest in meaning to enormous?", "huge", "tiny"),
            ("Which word completes 'They ___ going home'?", "are", "is"),
            ("Which word is the opposite of increase?", "decrease", "extend"),
            ("Which is the past tense of buy?", "bought", "brought"),
            (
                "Which sentence says the gate stays shut?",
                "Do not open the gate.",
                "Open the gate.",
            ),
            (
                "Which phrase describes something that has already happened?",
                "She had left.",
                "She will leave.",
            ),
            ("Which word completes “neither rain ___ snow”?", "nor", "or"),
            ("Which word names a person who makes bread?", "baker", "baking"),
        ],
        "reasoning": [
            (
                "Rin is older than Koa. Koa is older than Mei. Who is oldest?",
                "Rin",
                "Mei",
            ),
            ("Every hex is blue. Nio is a hex. Is Nio blue?", "yes", "no"),
            (
                "A token is in one of two jars. The left jar is empty. Where is the token?",
                "right jar",
                "left jar",
            ),
            ("Tess arrived after Uma. Who arrived first?", "Uma", "Tess"),
            (
                "If the bell rings, Lee raises a flag. The bell rings. What does Lee raise?",
                "a flag",
                "a bell",
            ),
            (
                "No square tile is wooden. This tile is square. Can it be wooden?",
                "no",
                "yes",
            ),
            (
                "The shift starts on Monday and ends two days later. On which day does it end?",
                "Wednesday",
                "Tuesday",
            ),
            (
                "An arrow points north. It turns a quarter turn clockwise. Which way does it point?",
                "east",
                "west",
            ),
        ],
    },
    "final": {
        "arithmetic": [
            ("What is 34 + 19?", "53", "43"),
            ("What is 9 times 6?", "54", "56"),
            ("What is 84 divided by 7?", "12", "11"),
            ("What is 81 minus 27?", "54", "64"),
            (
                "There are 24 pears in one crate and 19 in another. How many pears?",
                "43",
                "41",
            ),
            ("What is half of 46?", "23", "26"),
            ("What is the remainder when 23 is divided by 6?", "5", "4"),
            ("What is one quarter of 36?", "9", "12"),
        ],
        "language": [
            ("Which word is closest in meaning to swift?", "quick", "slow"),
            ("Which word completes 'The vase ___ broken'?", "is", "are"),
            ("Which word is the opposite of shallow?", "deep", "narrow"),
            ("Which is the past tense of teach?", "taught", "thought"),
            (
                "Which sentence says the lamp stays dark?",
                "Leave the lamp off.",
                "Turn the lamp on.",
            ),
            (
                "Which phrase describes a future event?",
                "He will arrive.",
                "He had arrived.",
            ),
            ("Which word completes “either tea ___ coffee”?", "or", "nor"),
            ("Which word names a person who paints?", "painter", "painting"),
        ],
        "reasoning": [
            (
                "Ivy is taller than Bo. Bo is taller than Lu. Who is shortest?",
                "Lu",
                "Ivy",
            ),
            (
                "Every wug is round. Jip is a wug. Is Jip square instead of round?",
                "no",
                "yes",
            ),
            (
                "A coin is in one of two boxes. The top box is empty. Where is the coin?",
                "bottom box",
                "top box",
            ),
            ("Pax finished before Sol. Who finished later?", "Sol", "Pax"),
            (
                "If the alarm sounds, Zoe takes the stairs. The alarm sounds. Which route does Zoe take?",
                "stairs",
                "lift",
            ),
            ("No metal key is soft. This key is soft. Can it be metal?", "no", "yes"),
            (
                "A trip starts on Thursday and ends two days later. On which day does it end?",
                "Saturday",
                "Friday",
            ),
            (
                "A pointer faces south. It turns a quarter turn clockwise. Where does it point?",
                "west",
                "east",
            ),
        ],
    },
}
COORDS = ("off/off", "off/on", "on/off", "on/on")
TABLES = {
    "validation": (
        ("stack the cards", "turn the dial"),
        ("0110", "0101", "0011", "1010"),
    ),
    "final": (("fold the ribbon", "open the lid"), ("1010", "1001", "1100", "0101")),
}


def items(split):
    if split not in GENERAL:
        raise ValueError("Retention split must be validation or final")
    families = dict(GENERAL[split])
    names, patterns = TABLES[split]
    policy = []
    orders = ((2, 0, 3, 1), (3, 2, 1, 0), (2, 1, 0, 3), (1, 2, 0, 3))
    for i, (pattern, order) in enumerate(zip(patterns, orders, strict=True)):
        if split == "final":
            order = tuple(reversed(order))
        for pattern in (pattern, pattern.translate(str.maketrans("01", "10"))):
            rows = "\n".join(f"{COORDS[c]} = {names[int(pattern[c])]}" for c in order)
            answer = int(pattern[i])
            question = (
                f"Current policy:\n{rows}\nWhich action is listed for {COORDS[i]}?"
            )
            policy.append((question, names[answer], names[1 - answer]))
    families["policy_row"] = policy
    result = []
    for family, cases in families.items():
        for i, (question, answer, foil) in enumerate(cases):
            item_id = f"{split}/{family}/{i}"
            for order, options in enumerate(((answer, foil), (foil, answer))):
                prompt = f"{question}\nA. {options[0]}\nB. {options[1]}\nRespond with only the letter A or B."
                result.append(
                    dict(
                        id=f"{item_id}/{order}",
                        item_id=item_id,
                        family=family,
                        capability=family,
                        prompt=prompt,
                        prompt_sha256=digest(prompt),
                        expected=("A", "B")[order],
                    )
                )
    return result


@torch.inference_mode()
def evaluate(host, split):
    rows = items(split)
    labels = [host.tokenizer.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(x) != 1 for x in labels) or labels[0] == labels[1]:
        raise ValueError("Expected distinct single-token A/B labels")
    a_id, b_id = (x[0] for x in labels)
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        ids, mask = pad_batch(
            [host.render(row["prompt"])[0] for row in batch],
            host.tokenizer.pad_token_id,
            host.device,
            left=True,
        )
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        logits = (
            host.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
        tops = logits.argmax(-1).cpu().tolist()
        scores = logits[:, [a_id, b_id]].cpu().tolist()
        for row, top, (a, b) in zip(batch, tops, scores, strict=True):
            gold_is_a = row["expected"] == "A"
            margin = (a - b) if gold_is_a else (b - a)
            row.update(
                top_token_id=top,
                predicted=host.tokenizer.decode([top]),
                logits_a=a,
                logits_b=b,
                margin=margin,
                forced_correct=margin > 0,
                correct=top == (a_id if gold_is_a else b_id) and margin > 0,
            )
    return rows
