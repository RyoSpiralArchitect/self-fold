"""Check report identities against raw 9B capture records and complementary reader fits."""

from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import permutations
import json
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "row_order_20261204"
NEW = HERE.parent / "front_pair_20261204"
WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    panel = (HERE / "panel.json").read_bytes()
    assert digest(panel) == "ff4c8662e36d9446080257f6c6cd0c7bc945557df047355b617bfc8cb48eafee"
    cases = json.loads(panel)["cases"]
    with tarfile.open(OLD / "capture/capture-receipts.tgz", "r:gz") as tf:
        menus = [json.load(tf.extractfile(f"capture/menu-{i}/states.json")) for i in range(8)]
    with gzip.open(NEW / "fitted-heads.json.gz", "rt") as f:
        heads = [h for h in json.load(f) if h["arm"] == "front" and h["draw"] == 0 and h["stage"] in ("pre", "set")]
    assert len(heads) == 32
    for h in heads:
        for i in h["train_indices"]:
            r = menus[h["menu"]][i]
            assert r["table"] == h["fit_table"] and h["gamma"] == 1
            assert int(h["held_table"][-2:]) ^ int(r["table"][-2:]) == 15
    folds = {(h["held_table"], h["stage"]) for h in heads}
    seen, donors, counts = set(), defaultdict(list), Counter()
    for c in cases:
        table, d, clause, order, options = c["table"], c["donor"], c["clause"], c["permutation"], c["options"]
        key = (table, c["display"], clause)
        donors[key].append(c)
        assert (*key, d) not in seen
        seen.add((*key, d))
        rows = [int(table[-2:]) >> i & 1 for i in range(4)]
        first = min(x for x in permutations(range(4)) if [rows[x[0]], rows[x[1]]] == [0, 1])
        assert order == list(first if not c["display"] else (first[1], first[0], *first[2:]))
        assert rows == c["rows"] and c["worlds"] == list(WORLDS)
        ordered_values = [options[rows[i]] for i in order] + [options[d], options[1-d]][::(-1 if clause else 1)]
        for kind in ("source", "faithful"):
            text = c[kind+"_text"]
            pattern = "|".join(map(re.escape, options))
            assert re.findall(pattern, text) == ordered_values
            for op in ("pre", "set0", "set1", "set2", "set3"):
                k = kind+"_"+op
                reader = c["archived_readout"][k]
                state = menus[c["menu"]][reader["native_state_index"]]
                assert (table, d, clause, order, c[kind+"_form"], op) == tuple(
                    state[s] for s in ("table", "donor", "clause", "permutation", "form", "op"))
                assert digest(text.encode()) == state["text_sha256"] == c[kind+"_sha256"]
                assert c[kind+"_state_sha256"] == state["initial_sha256"] and state["physical"] == 8
                assert state["state_sha256"] == (c[kind+"_state_sha256"] if op == "pre" else c[kind+"_post_sha256"][op])
                assert (table, "pre" if op == "pre" else "set") in folds
                counts[k+"_correct"] += reader["front_draw0_composed_correct"]
                counts[k+"_total"] += 1
            if kind == "faithful":
                assert re.sub(pattern, "[NAME]", text) == c["skeleton"]
        assert all(c["request_sha256"][i] == digest(p.encode()) and p.endswith(c["skeleton"])
                   and re.findall(pattern, p) == options[::(-1 if i else 1)] for i, p in enumerate(c["requests"]))
        for edit in range(4):
            op = f"set{edit}"
            edited = [d if r == edit else rows[r] for r in range(4)]
            assert c["edited_rows"][op] == edited
            assert c["expected_ab"][op] == [ab for bit in edited for ab in (("B", "A") if bit else ("A", "B"))]
    assert len(donors) == 64 and len(seen) == 128
    cue_contexts = defaultdict(set)
    for c in cases:
        for cue in c["requests"]:
            cue_contexts[cue].add((tuple(c["rows"]), c["donor"]))
    assert len(cue_contexts) == 64
    for configurations in cue_contexts.values():
        row_patterns = sorted({rows for rows, _ in configurations})
        assert len(row_patterns) == 2 and all(a != b for a, b in zip(*row_patterns, strict=True))
        assert configurations == {(rows, d) for d in (0, 1) for rows in row_patterns}
    for a, b in donors.values():
        assert a["requests"] == b["requests"] and a["rows"] == b["rows"] and a["donor"] != b["donor"]
    return dict(panel_sha256=digest(panel), cases=len(seen), paired_donor_contexts=len(donors),
                archived_state_checks=sum(v for k, v in counts.items() if k.endswith("_total")),
                audited_draw0_complementary_heads=len(heads),
                unique_requests_shared_across_both_donors_and_complementary_tables=len(cue_contexts),
                external_default_correct=counts)


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, indent=2))
