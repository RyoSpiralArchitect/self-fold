"""Export forced choices by donor and world. Recompute the target after transfer to j."""

import argparse
import csv
import sys

from audit import ROOT, STAGES, WORLDS, actions, check, policy, read, records


def decisions(stage, label=None, table=None, errors_only=False):
    prefix, count = STAGES[stage]
    cases = {c["id"]: c for n in range(1, count+1)
             for c in read(ROOT / f"{prefix}{n}/candidates.json")["cases"]}
    if label is not None and label not in read(ROOT / stage / "result.json")["arms"]:
        raise ValueError(f"No {label} arm in {stage}")
    for record in records(ROOT / stage):
        case = cases[record["id"]]
        if table and table != case["table"]:
            continue
        i, j = int(record["recipient_op"][-1]), int(record["source_op"][-1])
        initial, default = policy(case)
        for arm, cache in record["cells"].items():
            if label and arm != label:
                continue
            choices = actions(case, cache)
            for q in cache["judgments"]:
                row, order = q["row"], q["order"]
                correct = default if row == j else initial[row]
                answer = choices[row][order]
                if errors_only and answer == correct:
                    continue
                names = case["options"][::1 if order == 0 else -1]
                signed = (q["a"]-q["b"]) * (1 if names[0] == correct else -1)
                check((signed > 0) == (answer == correct), "choice sign")
                yield dict(block=record["bank"], table=case["table"], clause=case["clause"],
                           donor=case["donor"], default=default, old=WORLDS[i], destination=WORLDS[j],
                           arm=arm, question=WORLDS[row], initial=initial[row], target=correct,
                           order=order, A=names[0], B=names[1], selected=answer or "TIE",
                           correct=int(signed > 0), target_margin=signed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("--arm")
    cli.add_argument("--table")
    cli.add_argument("--errors-only", action="store_true")
    args = cli.parse_args()
    writer = None
    for choice in decisions(args.stage, args.arm, args.table, args.errors_only):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=choice.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(choice)
