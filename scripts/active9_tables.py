"""Table-level splits and the frozen native next-edit scorer for the 9B acquisition study."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from fit_structured_report import GROUPS, ROOT, read
from fit_writer_order_tags import CANONICAL, WITHHELD_ORDERS, variant
from role_memory_native import score_rows
from run_gemma_scale import host_for
from selffold.records import RunStore, digest, file_sha
from selffold.structured_report import (
    Midpoint,
    controller,
    final_choices,
    first_update,
    read_fields,
    reencode,
    report_text,
)

MENUS = (
    ("red ink", "blue ink"),
    ("green tea", "black tea"),
    ("paper tickets", "mobile tickets"),
    ("front door", "back door"),
    ("cotton cloth", "wool cloth"),
    ("fresh bread", "fresh fruit"),
    ("brass keys", "steel keys"),
    ("light mode", "dark mode"),
)
NAMES = tuple(name for menu in MENUS for name in menu)
MASKS = tuple(range(1, 15))


@lru_cache(maxsize=1)
def actor():
    return controller(ROOT, 17)


def dataset():
    prior_names = {n for g in read(GROUPS)["groups"] for n in g["options"]}
    if len(set(NAMES)) != 16 or set(NAMES) & prior_names:
        raise ValueError("Names must be distinct and outside the original writer menus")
    panels = {s: [] for s in ("pool", "validation", "final")}
    for menu, options in enumerate(MENUS):
        # Each representative is paired with its bitwise complement. Rotate strata
        # by menu, so each split contains both balanced and asymmetric tables.
        bal = (3, 5, 6)
        skew = (1, 2, 4, 7)
        bal = bal[menu % 3 :] + bal[: menu % 3]
        skew = skew[menu % 4 :] + skew[: menu % 4]
        representatives = {
            "pool": (bal[0], *skew[:2]),
            "validation": (bal[1], skew[2]),
            "final": (bal[2], skew[3]),
        }
        for split, group in representatives.items():
            for rep in group:
                for pattern in (rep, 15 ^ rep):
                    table_id = f"{menu}/{pattern}"
                    target_order = 2 + ((menu + int(pattern > 7)) % 2)
                    if split == "pool":
                        displays = (
                            ("acquire", WITHHELD_ORDERS[0]),
                            ("acquire", WITHHELD_ORDERS[1]),
                        )
                    else:
                        displays = (
                            ("target", WITHHELD_ORDERS[target_order]),
                            ("neighbor", CANONICAL),
                        )
                    for rot, (panel, display) in enumerate(displays):
                        for default in (0, 1):
                            state = first_update(actor(), menu, pattern, default)
                            q = dict(
                                menu=menu,
                                options=list(options),
                                table_id=table_id,
                                pattern=pattern,
                                bit=state.bit,
                                rows=list(state.rows),
                                default=default,
                                panel=panel,
                                rotation=rot,
                                id=f"{split}/{table_id}/{rot}/{default}",
                            )
                            panels[split].append(
                                variant(q, display, CANONICAL, False, NAMES)
                            )
    tables = {s: {tuple(q["rows"]) for q in panel} for s, panel in panels.items()}
    if [len(tables[s]) for s in panels] != [48, 32, 32] or len(
        set.union(*tables.values())
    ) != 112:
        raise ValueError("Overlapping or incomplete physical tables")
    return panels


def capture_bank(checkpoint, folder):
    """Score new lexical rows against the ordinary frozen 2B native A/B logits once."""
    host, identity = host_for("2b", Path(checkpoint))
    store = RunStore(folder)
    store.write("host.json", identity)
    actions = torch.eye(16).reshape(8, 2, 16)
    score_rows(
        host,
        MENUS,
        actions.repeat(8, 1, 1),
        [menu for menu in range(8) for _ in range(8)],
        store,
    )
    store.write(
        "bank_binding.json",
        dict(
            menus=MENUS,
            sha256={
                name: file_sha(store.path / name)
                for name in ("scores.npz", "native.json", "calls.json", "host.json")
            },
        ),
    )
    return load_bank(folder)


def load_bank(folder):
    folder = Path(folder)
    binding = read(folder / "bank_binding.json")
    if binding["menus"] != [list(m) for m in MENUS] or any(
        file_sha(folder / name) != sha for name, sha in binding["sha256"].items()
    ):
        raise ValueError("Native bank binding differs")
    native = read(folder / "native.json")
    with np.load(folder / "scores.npz", allow_pickle=False) as scores:
        idx = scores["dispatch"].reshape(8, 16, 2)
        if native["unique"] != 256 or sorted(idx.ravel()) != list(range(256)):
            raise ValueError("Missing native calls")
        return dict(
            top=scores["top"][idx],
            ab=scores["ab"][idx],
            labels=np.array(native["labels"]),
        )


def score(q, text, bank):
    """The editor sees only the emitted fields and the new mask."""
    fields = read_fields(text, NAMES)
    state = reencode(fields)
    gold = Midpoint(tuple(q["rows"]), q["bit"]).fields()
    downstream = final_choices(actor(), state, q["menu"], q["default"], MASKS, bank)
    return dict(
        fields=fields,
        rows_correct=[a == b for a, b in zip(fields[:4], gold[:4], strict=True)],
        role=fields[4] == gold[4],
        encodable=state is not None,
        **{k: downstream[k] for k in ("correct", "total", "complete")},
    )


def anchor_check(panels, bank):
    results = {}
    for split, panel in panels.items():
        direct = exact = 0
        for q in panel:
            z = Midpoint(tuple(q["rows"]), q["bit"])
            direct += int(
                final_choices(actor(), z, q["menu"], q["default"], MASKS, bank)[
                    "complete"
                ]
            )
            oracle = score(q, report_text(q["values"]), bank)
            exact += int(
                oracle["complete"] and all(oracle["rows_correct"]) and oracle["role"]
            )
        results[split] = dict(direct=direct, exact_text=exact, total=len(panel))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-bank", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bank", type=Path)
    args = parser.parse_args()
    data = dataset()
    if args.capture_bank is not None:
        if args.checkpoint is None:
            parser.error("--capture-bank needs --checkpoint")
        bank = capture_bank(args.checkpoint, args.capture_bank)
    elif args.bank is not None:
        bank = load_bank(args.bank)
    else:
        bank = None
    print(
        json.dumps(
            dict(
                panel_sha=digest(data),
                presentations={k: len(v) for k, v in data.items()},
                anchors=anchor_check(data, bank) if bank is not None else None,
            )
        )
    )
