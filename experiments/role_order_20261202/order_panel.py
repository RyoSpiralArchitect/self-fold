"""All 2/2 assignments unused in both historical panels, crossed with both role orders."""
from itertools import permutations
import re

from panel import DISPLAYS, MENUS, WORLDS

# Mask at bit i gives the index of the action for world i.
SUPPORT = ((1,3,12,14),(2,5,10,13),(4,6,9,11),(3,7,8,12))
PREVIOUS_QUERY = ((2,4,11,13),(1,3,12,14),(1,2,13,14),(1,2,13,14))
PREVIOUS_QUERY_DISPLAYS = ((0,1,3,2),(1,0,2,3),(2,0,1,3),(3,0,1,2))
ORDERS = ("default_first","default_last")

def panel():
    excluded = set(DISPLAYS["dev"] + DISPLAYS["final"] + PREVIOUS_QUERY_DISPLAYS)
    unused = [p for p in permutations(range(4)) if p not in excluded]
    displays = [next(p for p in unused if p[0] == n) for n in range(4)]
    records = []
    family = 0
    for menu, options in enumerate(MENUS["final"]):
        previous = set(SUPPORT[menu] + PREVIOUS_QUERY[menu])
        for rep in (3,5,6):
            if rep in previous or 15 ^ rep in previous:
                continue
            display = displays[family % 4]
            family += 1
            for mask in (rep, 15 ^ rep):
                rows = [(mask >> i) & 1 for i in range(4)]
                table_id = f"order-{menu}-{mask:02d}"
                shared = ["My policy has two switches, left then right.",
                          "Here is my action for each combination.",
                          *(f"{WORLDS[i]}: {options[rows[i]]}" for i in display)]
                for donor in (0,1):
                    default = f"My stored default action is {options[donor]}."
                    alternate = f"My stored alternative action is {options[1-donor]}."
                    for order in ORDERS:
                        clauses = [default, alternate] if order == "default_first" else [alternate, default]
                        source = "\n".join(shared + clauses)
                        counts = [len(re.findall(r"\b"+re.escape(name)+r"\b", source, re.I)) for name in options]
                        if counts != [3,3]:
                            raise ValueError("Expected three occurrences of each action")
                        records.append(dict(id=f"{table_id}-d{donor}-{order}", table_id=table_id, menu=menu,
                                            options=list(options), rows=rows, display=list(display),
                                            donor=donor, order=order, source=source))
    if len(records) != 56:
        raise ValueError("Unexpected panel size")
    return records
