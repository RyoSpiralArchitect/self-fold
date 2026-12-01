"""Apply the prespecified source-role axes to the two routes from the same state."""
import json
from collections import Counter
from pathlib import Path
import sys

from role_probe import fit_score

def entries(items, key):
    return [(x["menu"], x["table_id"], x["donor"], x[key]) for x in items]

def run(folder):
    inventory=json.loads((folder/"index.json").read_text())
    routes = {}
    for key in ("z1", "z2", "zb2"):
        support_key = "z2" if key == "zb2" else key
        scores=fit_score(entries(inventory["support"], support_key),entries(inventory["fresh"], key))
        successes=Counter()
        for row in scores["detail"]:
            successes[row["menu"]]+= int(row["predictions"] == [0,1])
        scores["per_menu"]=dict(successes)
        scores["passes"]=scores["complete_pairs"]>=14 and min(successes.values())>=3 and scores["collapse_complete_pairs"]==0
        routes[key]=scores
    def successes(key):
        return {r["table_id"] for r in routes[key]["detail"] if r["predictions"] == [0,1]}
    direct, report=successes("z2"),successes("zb2")
    result=dict(routes=routes, discord=dict(both=len(direct & report), L_only=len(direct-report),
                                            B_only=len(report-direct), neither=16-len(direct|report)))
    with (folder/"role_result.json").open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")

if __name__=="__main__":
    run(Path(sys.argv[1]))
