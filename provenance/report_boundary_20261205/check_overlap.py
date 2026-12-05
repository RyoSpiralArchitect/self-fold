"""Check every overlapping native choice against earlier archived evaluations."""
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
PREVIOUS = {
    "paired": SOURCE / "paired_relay_20261204/evaluation/paired-evaluation-receipts.tgz",
    "teacher": SOURCE / "relay_expansion_20261204/expanded-receipts.tgz",
}


def load_previous(path, route, wanted_text):
    result = {}
    with tarfile.open(path) as tgz:
        for member in tgz:
            if not member.name.endswith(".jsonl") or f"/{route}/" not in member.name:
                continue
            for line in tgz.extractfile(member):
                r = json.loads(line)
                if r["text_sha256"] not in wanted_text or not r["op"].startswith("set"):
                    continue
                key = (r["text_sha256"], r["op"], r["row"], r["order"])
                if key in result and r != result[key]:
                    raise ValueError("Ambiguous historical choice")
                result[key] = r
    return result


def main():
    with gzip.open(HERE / "native/records.jsonl.gz", "rt") as f:
        cases = [json.loads(line) for line in f]
    if len(cases) != 128:
        raise ValueError("Expected full panel")
    result = {}
    for name, origin in [("direct","paired"), ("faithful","paired"), ("full_faithful","teacher")]:
        wanted = {r["routes"][name]["text_sha256"] for r in cases}
        previous = load_previous(PREVIOUS[origin], origin, wanted)
        checked = 0
        texts = set()
        for r in cases:
            route = r["routes"][name]
            for new in route["judgments"]:
                op = new["op"]
                key = (route["text_sha256"], op, new["row"], new["order"])
                old = previous.get(key)
                if old is None:
                    continue
                if (old["initial_sha256"] != route["initial_sha256"]
                        or old["state_sha256"] != route["updated_sha256"][op]
                        or any(old[k] != new[k] for k in ("a","b","margin","greedy","gold","prompt_sha256"))):
                    raise ValueError(f"Historical mismatch: {name} {r['id']} {key}")
                checked += 1
                texts.add(key[0])
        if len(texts) != 16 or checked != len(previous) or checked != 512:
            raise ValueError("Incomplete native overlap")
        result[name] = dict(texts=len(texts), exact_choices=checked, reference=PREVIOUS[origin].name,
                            reference_sha256=hashlib.sha256(PREVIOUS[origin].read_bytes()).hexdigest())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
