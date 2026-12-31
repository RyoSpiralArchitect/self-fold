"""A frozen two-report check. No table, owner, clause, command or identity enters decide()."""
from dataclasses import dataclass

LAYOUT = ("ON/OFF", "OFF/OFF", "OFF/ON", "ON/ON")


def parse(names, text, shift):
    """Only recognize exact public forms. A malformed candidate stays untouched."""
    order = LAYOUT[shift:] + LAYOUT[:shift]
    lines = text.split("\n")
    if len(lines) != 4:
        return None
    values = {}
    for address, line in zip(order, lines, strict=True):
        choices = [f"{name} applies at {address}." for name in names]
        if line not in choices:
            return None
        values[address] = choices.index(line)
    return values


@dataclass(frozen=True)
class Decision:
    # 0 chooses the original, 1 chooses the report requested one row later.
    cue: int
    syntax: int
    mirror: int
    reasons: str


def decide(names, original, shifted):
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("Expected two public action names")
    a = parse(names, original, 0)
    b = parse(names, shifted, 1)
    if a is None:
        return Decision(1, 1, 1, "both_invalid" if b is None else "original_invalid")
    if b is None:
        return Decision(0, 0, 0, "shifted_invalid")

    def suspects(i):
        # A report is suspect when it starts with name i and the other
        # report gives a different action at this very address.
        return (a[LAYOUT[0]] == i and b[LAYOUT[0]] != i,
                b[LAYOUT[1]] == i and a[LAYOUT[1]] != i)

    def choose(flags):
        return 0 if flags == (False, True) else 1

    first = suspects(0)
    tag = {(True, False): "original", (False, True): "shifted", (True, True): "both",
           (False, False): "neither"}[first]
    return Decision(choose(first), 1, choose(suspects(1)), tag)
