"""Cross-fit a decision threshold on the archived single-coordinate scores of ideal reports."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


INPUTS = {
    "bank": ("bank/index.json", "c410ca29d7771c0acbe9ff7f3801ea264663784079abed528826cb87ad982d7e"),
    "controls": ("controls.json", "69b7bdaed6b7cc9de7971bb3fff55dd01f684ced6af79d2bd1d2acec9948e79f"),
    "ideal_stage": ("self-fold-report-sweep-ideal-stage-20261202.json", "af1284449db59cbbcc706a42021a91a71bbaeeabb42188eeaf5339c89284fdc1"),
}
WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
STAGES = ("after_reencoding", "after_edit")
METHODS = ("original", "cross_fitted")
FIELD = "ideal_table_fields"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def receipts(folder):
    data = {}
    for key, (name, expected) in INPUTS.items():
        raw = (folder / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, "Receipt hash differs: " + name)
        data[key] = json.loads(raw)
    return data


def keyed(rows):
    index = {r["id"]: r for r in rows}
    require(len(rows) == len(index) == 384, "Expected 384 distinct presentations")
    return index


def classify(value):
    return None if value == 0 else int(value > 0)


def distinct_texts(data):
    bank = keyed(data["bank"])
    after = keyed(data["controls"]["cells"][FIELD])
    before = keyed(data["ideal_stage"]["cells"][FIELD])
    require(bank.keys() == after.keys() == before.keys(), "Presentation IDs differ between receipts")
    unique = {}
    repeats = {}
    for index, r in bank.items():
        x, y = before[index], after[index]
        donor, table, menu = r["donor"], r["table_id"], r["menu"]
        bits = tuple(r["rows"])
        require(len(bits) == 4 and set(bits) == {0, 1} and sum(bits) == 2, "Invalid balanced assignment")
        require(donor in (0, 1) and len(set(r["options"])) == 2, "Invalid donor or options")
        names = r["options"]
        lines = [f"{world}: {names[b]}" for world, b in zip(WORLDS, bits, strict=True)]
        text = "\n".join([*lines, f"Default: {names[donor]}"])
        require(text == y["text"] and x["encoded_sha"] == y["encoded_sha"], "Ideal input differs")
        for stage in (x, y):
            require((stage["table"], stage["group"], stage["gold"]) == (table, r["group_id"], donor),
                    "Control row and source disagree")
            require(math.isfinite(stage["margin"]) and classify(stage["margin"]) == stage["prediction"],
                    "Original decision does not follow the signed score")
        key = (menu, table, donor)
        record = dict(menu=menu, table=table, mask="".join(map(str, bits)), donor=donor,
                      text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                      encoded_sha=x["encoded_sha"], post_edit_sha=y["zb2_sha"],
                      after_reencoding=x["margin"], after_edit=y["margin"])
        require(unique.setdefault(key, record) == record, "Identical report varies by presentation")
        repeats.setdefault(key, []).append((tuple(r["display"]), r["order"]))
    require(len(unique) == len({r["text"] for r in unique.values()}) == 48, "Expected 48 unique reports")
    for presentations in repeats.values():
        require(len(presentations) == len(set(presentations)) == 8, "Duplicate or missing repeat")
        counts = Counter(d for d, _ in presentations)
        orders = Counter(o for _, o in presentations)
        require(sorted(counts.values()) == [2] * 4 and sorted(orders.values()) == [4, 4],
                "Incorrect display/order crossing")
    return list(unique.values())


def complement(mask):
    return "".join("0" if bit == "1" else "1" for bit in mask)


def fold_predictions(records):
    predictions, fits = [], []
    for menu in range(4):
        rows = sorted((r for r in records if r["menu"] == menu), key=lambda r: (r["mask"], r["donor"]))
        masks = {r["mask"] for r in rows}
        require(len(masks) == 6 and len(rows) == 12, "Expected six assignments per menu")
        require(all(complement(mask) in masks for mask in masks), "Missing complementary assignment")
        for mask in sorted(m for m in masks if m < complement(m)):
            pair = (mask, complement(mask))
            train = [r for r in rows if r["mask"] not in pair]
            test = [r for r in rows if r["mask"] in pair]
            require(len(test) == 4 and len(train) == 8, "Incorrect complement holdout")
            for field in ("text_sha256", "table", "encoded_sha", "post_edit_sha"):
                require({r[field] for r in train}.isdisjoint(r[field] for r in test),
                        "Holdout overlaps support on " + field)
            for stage in STAGES:
                means = [fmean(r[stage] for r in train if r["donor"] == i) for i in (0, 1)]
                midpoint = fmean(means)
                sign = (means[1] > means[0]) - (means[1] < means[0])
                fits.append(dict(menu=menu, held_masks=pair, stage=stage, donor_means=means,
                                 midpoint=midpoint, orientation=sign,
                                 support_texts=[r["text_sha256"] for r in train]))
                for r in test:
                    direct = r[stage]
                    predictions.append(dict(menu=menu, table=r["table"], donor=r["donor"],
                                            text_sha256=r["text_sha256"], stage=stage, held_masks=pair,
                                            margin=direct, original=classify(direct),
                                            cross_fitted=classify(sign * (direct - midpoint))))
    return fits, predictions


def tally(rows, method):
    require(len({(r["table"], r["donor"]) for r in rows}) == len(rows), "Repeated cross-fit predictions")
    tables = {}
    for r in rows:
        tables.setdefault(r["table"], {})[r["donor"]] = r[method] == r["donor"]
    require(all(set(d) == {0, 1} for d in tables.values()), "Unpaired donors")
    return dict(correct_texts=sum(sum(d.values()) for d in tables.values()), texts=len(rows),
                correct_pairs=sum(all(d.values()) for d in tables.values()), pairs=len(tables),
                ties=sum(r[method] is None for r in rows))


def run(folder):
    records = distinct_texts(receipts(folder))
    fits, predictions = fold_predictions(records)
    summary = {}
    for stage in STAGES:
        rows = [r for r in predictions if r["stage"] == stage]
        summary[stage] = {method: dict(total=tally(rows, method),
                                       menus=[tally([r for r in rows if r["menu"] == m], method)
                                              for m in range(4)]) for method in METHODS}
    return dict(inputs={name: sha for name, sha in INPUTS.values()}, format=FIELD,
                fits=fits, summary=summary, predictions=predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, help="Directory containing the extracted text-and-score receipts")
    args = parser.parse_args()
    print(json.dumps(run(args.receipts), indent=2, sort_keys=True, allow_nan=False))
