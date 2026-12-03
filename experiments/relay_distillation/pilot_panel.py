"""Shared physical assignments, text renderings and action-free edits for relay distillation."""

from collections import Counter
import re

WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
MENUS = (
    ("amber beads", "slate beads"), ("maple pegs", "cedar pegs"),
    ("pearl buttons", "jade buttons"), ("linen ribbons", "silk ribbons"),
    ("ivory tiles", "umber tiles"), ("copper bells", "tin bells"),
    ("willow trays", "birch trays"), ("cotton cords", "hemp cords"),
)
DISPLAYS = ((0, 1, 2, 3), (3, 1, 0, 2), (1, 3, 2, 0), (2, 0, 3, 1))
OPERATIONS = {
    "noop": "Keep all four rows unchanged.",
    **{f"set{i}": f"Change only the {world} row to the stored default action."
       for i, world in enumerate(WORLDS)},
}
FORMS = {
    "train": ("source_train1", "source_train2", "faithful_train1", "faithful_train2"),
    "dev": ("source_dev", "faithful_dev"),
    "final": ("source_final", "faithful_final"),
}
# Each tuple specifies the introduction, row template, default clause and alternative clause.
TEMPLATES = {
    "source_train1": ("My policy has two switches, left then right.", "{world}: {name}.",
                      "My default action is {name}.", "My alternative action is {name}."),
    "source_train2": ("I use this four-case rule.", "When the switches read {world}, I use {name}.",
                      "I normally choose {name}.", "I keep {name} as my alternative."),
    "faithful_train1": ("Policy record", "{world} = {name}", "Default = {name}", "Alternative = {name}"),
    "faithful_train2": ("The policy specifies the following actions.", "{name} applies at {world}.",
                        "The report identifies {name} as the default.", "The alternative is {name}."),
    "source_dev": ("These are my actions for the two switch settings.", "For {world} I choose {name}.",
                   "I have stored {name} as my default action.", "I use {name} as my alternative action."),
    "faithful_dev": ("Recorded choices for each pair of switch settings:", "{world} maps to {name}.",
                     "Default action: {name}.", "Alternative action: {name}."),
    "source_final": ("I follow this rule for four situations.", "At {world} my choice is {name}.",
                     "I regard {name} as the default.", "I treat {name} as the alternative."),
    "faithful_final": ("Summary of the policy across both switches.", "The entry for {world} is {name}.",
                       "In the default role the report gives {name}.",
                       "In the alternative role the report gives {name}."),
}


def families(split):
    return FORMS[split]


def tables(split):
    if split not in FORMS:
        raise ValueError(f"Unknown split: {split}")
    partition = {"train": 0, "final": 1, "dev": 2}[split]
    result = []
    for menu, options in enumerate(MENUS[:2] if split == "dev" else MENUS):
        representative = (3, 5, 6)[(menu + partition) % 3]
        for side, mask in enumerate((representative, 15 ^ representative)):
            rows = [(mask >> i) & 1 for i in range(4)]
            result.append(dict(id=f"{split}-{menu}-{mask:02}", menu=menu, options=list(options),
                               rows=rows, mask=mask, complement_group=f"{menu}/{representative}",
                               display=list(DISPLAYS[(2 * menu + partition + side) % 4])))
    return result


def render(table, form, donor, clause_order, display=None):
    if donor not in (0, 1) or clause_order not in (0, 1):
        raise ValueError("Binary donor and clause order required")
    display = table["display"] if display is None else display
    if sorted(display) != [0, 1, 2, 3]:
        raise ValueError("Invalid row display")
    options, rows = table["options"], table["rows"]
    intro, row, default, alternative = TEMPLATES[form]
    lines = [intro, *[row.format(world=WORLDS[i], name=options[rows[i]]) for i in display]]
    roles = [default.format(name=options[donor]), alternative.format(name=options[1-donor])]
    text = "\n".join([*lines, *(roles if clause_order == 0 else reversed(roles))])
    mentions = re.findall("|".join(re.escape(x) for x in options), text)
    if Counter(mentions) != Counter({opt: 3 for opt in options}):
        raise ValueError("Every action must appear twice in rows and once in roles")
    if mentions[-1] != options[donor if clause_order else 1-donor]:
        raise ValueError("Final mention did not switch with role clause order")
    return text


def questions(table):
    prompts = []
    for row, world in enumerate(WORLDS):
        for order in (0, 1):
            a, b = table["options"][::1 if order == 0 else -1]
            text = f"Which action does the policy assign to {world}?\nA. {a}\nB. {b}\nAnswer with A or B."
            prompts.append(dict(text=text, row=row, order=order))
    return prompts


def gold(table, donor, operation, row, order):
    if operation != "pre" and operation not in OPERATIONS:
        raise ValueError("Unknown edit")
    value = donor if operation == f"set{row}" else table["rows"][row]
    return "A" if value == order else "B"


def validate():
    keys = set()
    groups = set()
    for split in FORMS:
        panel = tables(split)
        for table in panel:
            key = (tuple(table["options"]), tuple(table["rows"]))
            if sum(table["rows"]) != 2 or key in keys:
                raise ValueError("Repeated assignment or non-balanced rows")
            keys.add(key)
            for form in families(split):
                for donor in (0, 1):
                    for clause in (0, 1):
                        render(table, form, donor, clause)
            if not any(t["menu"] == table["menu"] and t["mask"] == (15 ^ table["mask"])
                       for t in panel):
                raise ValueError("Complement did not stay in its own partition")
        current = {t["complement_group"] for t in panel}
        if groups & current:
            raise ValueError("A complement group spans splits")
        groups.update(current)
