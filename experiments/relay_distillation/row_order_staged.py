"""Lazy evaluation of the existing two-report choice from public text."""
from experiments.relay_distillation.row_order_selector import LAYOUT, decide, parse


def choose(names, shifted, get_original):
    """Return (index, unmodified report). Fetch another report only if needed."""
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("Expected two public action names")
    parsed = parse(names, shifted, 1)
    if parsed is not None and parsed[LAYOUT[1]] == 1:
        return 1, shifted
    original = get_original()
    index = decide(names, original, shifted).cue
    return index, (original, shifted)[index]
