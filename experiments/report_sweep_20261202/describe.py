"""Cross-tabulate literal reporting, downstream decisions, and zero-cache comparisons."""
import json
from collections import Counter
from pathlib import Path
import sys

def read(p):
    return json.loads(p.read_text())

def describe(folder):
    result=read(folder/"run"/"result.json")
    controls=read(folder/"controls.json")
    zero={a:{row["id"]:row for row in v} for a,v in controls["cells"].items() if a.startswith("zero_")}
    cross={}
    single_named={}
    for arm in result["arms"]:
        v=Counter()
        single_named[arm]={}
        for row in (c for c in result["cells"] if c["arm"]==arm):
            label=row["donor"]
            pred=row["reader"]
            parsed=row["report_default"]
            explicit=parsed==label
            hit=pred==label
            v["joint"]+=int(explicit and hit)
            v["report_only"]+=int(explicit and not hit)
            v["reader_only"]+=int(not explicit and hit)
            v["neither"]+=int(not explicit and not hit)
            v["reader_differs_from_zero"]+=int(pred!=zero["zero_"+arm][row["id"]]["prediction"])
            if row["names"].count(True)==1:
                action=row["names"].index(True)
                v["only_one_menu_name_present"]+=1
                v["only_one_name_is_default"]+=int(action==label)
                single_named[arm][row["id"]]=action
        cross[arm]=dict(v)
    rids={row["id"]:row["donor"] for row in result["cells"]}
    return dict(report_and_reader=cross, unique_name_default_both_menu_orders=sum(
        single_named['menu_01'].get(i)==d==single_named['menu_10'].get(i) for i,d in rids.items()))

if __name__=="__main__":
    folder=Path(sys.argv[1])
    with (folder/"diagnostics.json").open("x") as f:
        json.dump(describe(folder),f,indent=2,sort_keys=True)
        f.write("\n")
