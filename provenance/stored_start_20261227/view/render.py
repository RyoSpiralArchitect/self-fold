"""Build the Japanese inspection page without network resources or model access."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from experiments.relay_distillation import stored_start_panel as plan, stored_start_summary as summary
from experiments.relay_distillation.active_edit_panel import read, require

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
TYPES = ("written", "given")


def csv_rows(name):
    with (DATA/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def sources(banks, reports):
    result = {}
    for panel in banks.values():
        for case in panel["cases"]:
            if case["donor"] or case["mask"] > 7:
                continue
            table, c, m = case["table"], case["clause"], case["mask"]
            prefix = table.rsplit("-", 1)[0]
            key = f"{table}-c{c}"
            ids = [f"{prefix}-{mask:02}-c{c}-d{d}" for mask in (m, 15-m) for d in (0, 1)]
            lines = [[reports[rid]["reports"][str(s)]["text"] for rid in ids] for s in plan.STARTS]
            result[key] = dict(noun=case["menu"], names=case["options"], clause=c, mask=m, text=lines)
    require(len(result) == 288, "Incomplete writer panel")
    return result


def pack():
    banks = plan.panels()
    cases = sources(banks, plan.written(banks))
    indices = {k: [None]*4 for k in cases}
    for x in csv_rows("copy_reports.csv"):
        key, s = x["key"], int(x["s"])
        require(indices[key][s] is None, "Duplicate quartet")
        indices[key][s] = int(x["outlier"])
    require(all(i in range(-1, 4) for values in indices.values() for i in values), "Incorrect outlier")
    return dict(cases=cases, writer=read(DATA/"writing.json"), replacements=indices,
                copy=read(DATA/"copy_reports.json"))


def readings(data):
    groups = {k: [] for k in plan.cohorts()}
    grid = summary.from_disk()
    for name in TYPES:
        for s in plan.STARTS:
            for r in plan.STARTS:
                for key, x in grid[name, s, r].items():
                    groups[key].append(x["answers"]+str(x["controls"])+str(x["greedy"]))
    require(all(len(t) == 32 and all(len(code) == 66 for code in t) for t in groups.values()), "Missing choices")
    expected = {f"{x['kind']}{x['s']}{x['r']}": [int(x[k]) for k in
                ("n", "passed", "target", "kept", "follow", "any_follow", "coherent", "wrong")]
                for x in csv_rows("cells.csv") if x["group"] == "all"}
    require(len(expected) == 32, "Missing aggregate")
    data.update(grid=groups, expected=expected, prior=plan.cohorts(), effects=read(DATA/"effects.json"),
                decisions=read(DATA/"decisions.json"), reuse=read(DATA/"reuse.json"),
                reach=read(DATA/"reach.json"), consistency=csv_rows("consistency.csv"),
                copyRead=csv_rows("copy_replay.csv"), reassigned=read(DATA/"reassigned.json"),
                balance=read(DATA/"balance_check.json"))


def render(mode, out):
    payload = pack()
    if mode == "all":
        readings(payload)
    values = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = (HERE/"page.html").read_text()
    script = (HERE/"page.js").read_text()
    require("</script" not in script.lower(), "Inline script boundary")
    result = html.replace("/* SCRIPT */", script).replace("/* DATA */", values).encode()
    if out.exists():
        require(out.read_bytes() == result, "Will not replace a different page")
    else:
        out.write_bytes(result)
    print(out.name, sha256(result).hexdigest(), len(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("write", "all"))
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    render(args.mode, args.out)
