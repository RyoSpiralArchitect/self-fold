"""Export training and query dot products from the original sealed BF16 caches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


OLD_INDEX = "661804bbceb96597bfe1387ae4ae13d8477334f93af970ca9a3807a2aaa933a4"
ORDER_INDEX = "4767ecaa968e980c548e8c1c23362e179eac472e676dc900d34681b9047f9cf6"
OLD_SCORES = "831115fdc53b10dbb9f5c1c3e032c4e069dcb95d3b69be006bc957690eb5b881"
ORDER_SCORES = "fde37f1ab3edb7ad6594d8c2e7b3c82f50aa920dbc05875d5dcd9a5efd0c9de1"


def read_verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Wrong receipt: {path}")
    return json.loads(data)


def tensor(folder, row, field):
    path = folder / "states" / Path(row[field]).name
    layers = [f"{kind}{layer}" for layer in range(42) for kind in "kv"]
    parts = []
    with np.load(path, allow_pickle=False) as bank:
        if set(bank.files) != {*layers, "pos"}:
            raise ValueError(f"Unexpected cache inventory: {path}")
        digest = hashlib.sha256(str(int(bank["pos"].item())).encode())
        for name in layers:
            data = bank[name]
            if data.shape != (1, 8, 8, 256) or data.dtype != np.dtype("<u2"):
                raise ValueError(f"Unexpected BF16 tensor: {name}")
            digest.update(f"(torch.bfloat16, {data.shape})".encode())
            digest.update(data.tobytes(order="C"))
            parts.append((data.astype(np.uint32) << 16).view(np.float32).ravel())
    if digest.hexdigest() != row[field + "_sha"]:
        raise ValueError(f"Corrupt tensor: {path}")
    return np.concatenate(parts).astype(np.float64)


def family(row):
    mask = sum(a << i for i, a in enumerate(row["rows"]))
    return row["menu"], min(mask, mask ^ 15)


def export(old, crossed):
    prior = read_verified(old / "index.json", OLD_INDEX)
    test = read_verified(crossed / "index.json", ORDER_INDEX)
    check_old = read_verified(old / "role_result.json", OLD_SCORES)
    check_crossed = read_verified(crossed / "result.json", ORDER_SCORES)
    panels = [prior["support"], prior["fresh"], test]
    families = [set(map(family, rows)) for rows in panels]
    if any(x & y for i, x in enumerate(families) for y in families[:i]):
        raise ValueError("An assignment or its complement crosses splits")
    if [len(r) for r in panels] != [32, 32, 56]:
        raise ValueError("Unexpected number of presentations")
    references = {}
    for field in ("z2", "zb2"):
        for row in check_old["routes"][field]["detail"]:
            for donor, score in enumerate(row["margins"]):
                references[row["table_id"], donor, "default_last", field] = score
        for row in check_crossed["predictions"]:
            references[row["table_id"], row["donor"], row["order"], field] = row[field]["margin"]
    menus = []
    for menu in range(4):
        train = sorted((r for r in panels[0] if r["menu"] == menu),
                       key=lambda r: (r["table_id"], r["donor"]))
        if len(train) != 8 or [r["donor"] for r in train] != [0, 1] * 4:
            raise ValueError("Expected four opposed support pairs per menu")
        states = np.stack([tensor(old, r, "z2") for r in train])
        center = states.mean(axis=0)
        states -= center
        queries = []
        for name, folder, rows in (("last", old, panels[1]), ("crossed", crossed, test)):
            for row in (r for r in rows if r["menu"] == menu):
                order = row.get("order", "default_last")
                for route, field in (("direct", "z2"), ("report", "zb2")):
                    vector = tensor(folder, row, field) - center
                    reference = references[row["table_id"], row["donor"], order, field]
                    queries.append(dict(panel=name, table_id=row["table_id"], donor=row["donor"],
                                        order=order, route=route, state_sha256=row[field + "_sha"],
                                        train_dots=(states @ vector).tolist(),
                                        norm_sq=float(vector @ vector), centroid_reference=reference))
        menus.append(dict(menu=menu, support=[{k:r[k] for k in ("table_id","rows","donor","z2_sha")}
                                               for r in train],
                          gram=(states @ states.T).tolist(), queries=queries))
    return dict(old_index_sha256=OLD_INDEX, order_index_sha256=ORDER_INDEX,
                historical_score_sha256=[OLD_SCORES, ORDER_SCORES], menus=menus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-bank", required=True, type=Path)
    parser.add_argument("--crossed-bank", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    geometry = export(args.old_bank, args.crossed_bank)
    with args.out.open("x") as stream:
        json.dump(geometry, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
