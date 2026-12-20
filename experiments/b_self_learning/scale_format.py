"""Audit the literal five-line reporting format separately from the registered parser."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

LABELS = ("off/off", "off/on", "on/off", "on/on", "default")
OPTIONS = (("red ink", "blue ink"), ("green tea", "black tea"),
           ("paper tickets", "mobile tickets"), ("front door", "back door"))


def exact_format(text, names):
    lines = text.strip().splitlines()
    if len(lines) != len(LABELS):
        return False
    for expected, line in zip(LABELS, lines, strict=True):
        parts = line.split("=")
        if len(parts) != 2:
            return False
        label, value = [part.strip().casefold() for part in parts]
        if label != expected or value not in names:
            return False
    return True


def audit(folder):
    result = json.loads((folder / "result.json").read_text())
    out = {}
    for model, arm in result["models"].items():
        raw = (folder / model / "reports.jsonl").read_bytes()
        if sha256(raw).hexdigest() != arm["receipt"]["reports_sha256"]:
            raise ValueError("Wrong report bytes")
        tables, ids = {}, []
        format_and_joint = 0
        for row in map(json.loads, raw.splitlines()):
            r = arm["records"][len(ids)]
            if sha256(row["text"].encode()).hexdigest() != r["text_sha256"] or row["id"] != r["id"]:
                raise ValueError("Unmatched scored record")
            menu = int(r["table"].split("/")[0])
            literal = exact_format(row["text"], OPTIONS[menu])
            ids.append([r["id"], literal])
            format_and_joint += literal and r["joint"]
            tables.setdefault(r["table"], []).append(literal and r["joint"])
        out[model] = dict(reports=len(ids), exact_format=sum(v for _,v in ids),
                          registered_joint_reports=arm["summary"]["joint_reports"],
                          exact_and_joint_reports=format_and_joint,
                          exact_and_joint_tables=sorted(t for t,flags in tables.items() if all(flags)),
                          stop=arm["summary"]["stop"], report_ids_and_format=ids)
    return {"supplement_plan":"50a89e06dc4606714e2c6103123365f47e9e5449","models":out}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with args.out.open("x") as stream:
        json.dump(audit(args.run), stream, sort_keys=True, indent=2)
        stream.write("\n")
