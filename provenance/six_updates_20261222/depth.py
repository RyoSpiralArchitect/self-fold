"""What do the last two updates fix or break? Reconcile the answer-level accounting."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SEEDS = tuple(str(i) for i in range(121711, 121719))
POOLS = ("cedar", "birch", "pine")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def directions(rows, n):
    grid = defaultdict(dict)
    for r in rows:
        key, model = r["direction"], r["fit"]
        target = int(r["destination"][-1])
        hits = [int(r[f"row{k}"]) for k in range(4)]
        require(model not in grid[key] and all(0 <= v <= 4 for v in hits), "Incorrect direction")
        full, dst, kept = (sum(hits) == 16, hits[target] == 4, sum(hits) - hits[target] == 12)
        require((full, dst, kept) == tuple(bool(int(r[k])) for k in ("full", "target", "kept")), key)
        grid[key][model] = (full, dst, kept)
    require(len(grid) == n and all(len(g) == 49 for g in grid.values()), "Partial direction grid")
    return grid


def changes(grid, candidates):
    counts = Counter()
    damaged = set()
    for model in candidates:
        for key, cells in grid.items():
            copy, _, protected = cells["copy"]
            a, t4, k4 = cells[model + "_s4"]
            b, t6, k6 = cells[model + "_s6"]
            counts.update(observations=1, complete4=a, complete6=b, fixed=not a and b, regressed=a and not b,
                          destination_fixed=not t4 and t6, destination_lost=t4 and not t6,
                          lost4=protected and not k4, lost6=protected and not k6,
                          first_lost6=protected and k4 and not k6,
                          recovered6=protected and not k4 and k6,
                          persistent=protected and not k4 and not k6,
                          protected_at_copy=protected,
                          already_incomplete_at_copy4=protected and not k4 and not copy,
                          already_incomplete_at_copy6=protected and not k6 and not copy,
                          already_incomplete_at_four=protected and k4 and not k6 and not a)
            if protected and not (k4 and k6):
                damaged.add(key)
    require(counts["fixed"] - counts["regressed"] == counts["complete6"] - counts["complete4"], "moves")
    require(counts["first_lost6"] - counts["recovered6"] == counts["lost6"] - counts["lost4"], "guards")
    return dict(candidates=len(candidates), affected_directions=len(damaged), **counts)


def compare_pairs(results, decisions, step):
    tallies = Counter(lower_flags_won=0, equal_full=0, lower_flags_lost=0, tied_flags=0)
    gaps = []
    for seed in SEEDS:
        flags = decisions[seed]["alerts"]
        for a, b in combinations(POOLS, 2):
            if flags[a] == flags[b]:
                tallies["tied_flags"] += 1
                continue
            left, right = sorted((a, b), key=flags.get)
            full = [results["candidates"][f"{pool}_{seed}_uniform_s{step}"]["full"]
                    for pool in (left, right)]
            gap = full[0] - full[1]
            gaps.append(gap)
            tallies["lower_flags_won" if gap > 0 else "lower_flags_lost" if gap < 0 else "equal_full"] += 1
    require(sum(tallies.values()) == 24, "pair count")
    return dict(**tallies, mean_difference=mean(map(Q, gaps)) if gaps else None)


def analyze(grid, result, decisions):
    chosen = {v["fit"] for v in decisions.values()}
    names = {p+"_"+seed+"_uniform" for seed in SEEDS for p in POOLS}
    require(len(chosen) == 8 and chosen <= names, "Missing fit")
    groups = {"all": names, "selected": chosen, "others": names - chosen}
    stats = {k: changes(grid, models) for k, models in groups.items()}
    for key in ("all", "selected"):
        for step in (4, 6):
            label = ("blind" if key == "all" else "selected") + str(step)
            for total, column in (("complete", "full"), ("lost", "losses")):
                require(Q(stats[key][total+str(step)], len(groups[key])) == Q(result["means"][label][column]),
                        f"{label} {column}")
    for key, value in stats["all"].items():
        if key != "affected_directions":
            require(value == stats["selected"][key] + stats["others"][key], key)
    return dict(changes=stats, pairs={str(i): compare_pairs(result, decisions, i) for i in (4, 6)})


if __name__ == "__main__":
    result = json.loads((HERE / "result.json").read_bytes())
    choices = json.loads((HERE / "look1/decision.json").read_bytes())["choices"]
    grid = directions(read_csv(HERE / "directions.csv"), result["coverage"]["test"]["directions"])
    raw = (json.dumps(analyze(grid, result, choices), default=str, sort_keys=True, indent=2) + "\n").encode()
    dest = HERE / "depth.json"
    if dest.exists():
        require(dest.read_bytes() == raw, "Depth accounting changed")
    else:
        dest.write_bytes(raw)
    print(raw.decode().strip())
