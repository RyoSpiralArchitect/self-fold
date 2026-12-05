"""Replay source case checksums and compare overlapping judgments to the prior 9B run."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import tables


def digest(raw):
    return sha256(raw).hexdigest()


def verify():
    panel_bytes = (HERE.parent / "panel.json").read_bytes()
    cases = json.loads(panel_bytes)["cases"]
    runtime_bytes = (HERE / "runtime.json").read_bytes()
    runtime = json.loads(runtime_bytes)
    closed = json.loads((HERE / "closed.json").read_text())
    raw_path = HERE / "records.jsonl.gz"
    if not (digest(panel_bytes) == runtime["panel_sha256"] and digest(runtime_bytes) == closed["runtime_sha256"]
            and digest(raw_path.read_bytes()) == closed["records_sha256"]):
        raise ValueError("Boundary receipts differ from checked inputs")
    historical = ROOT / "provenance/paired_relay_20261204/evaluation/paired-evaluation-receipts.tgz"
    records = {t["id"]: t for t in tables("train")}
    counts = Counter()
    common_text = {}
    with tarfile.open(historical) as archive, gzip.open(raw_path, 'rb') as incoming:
        manifest_bytes = archive.extractfile('evaluation/closed.json').read()
        archive_files = archive.extractfile('evaluation/paired/closed.json').read()
        if digest(manifest_bytes) != runtime['evaluation_sha256'] or digest(archive_files) != json.loads(manifest_bytes)['routes']['paired']:
            raise ValueError("Unrecognized historical endpoint archive")
        files = json.loads(archive_files)['files']
        for index, (case, raw) in enumerate(zip(cases, incoming, strict=True)):
            r = json.loads(raw)
            if digest(raw) != closed['files'][str(index)] or r['id'] != case['id']:
                raise ValueError('Source case checksum mismatch')
            counts['cases'] += 1
            order = records[case['table']]['display']
            for arm, prefix in [('direct', 'source'), ('faithful', 'faithful')]:
                route = r['routes'][arm]
                if (route['initial_sha256'] != case[prefix+'_state_sha256']
                        or route['updated_sha256'] != case[prefix+'_post_sha256']):
                    raise ValueError('Native states differ from preceding permutation capture')
                counts['overlapping_initial_states'] += 1
                counts['overlapping_post_states'] += 4
                if case['permutation'] not in (order, order[::-1]):
                    continue
                display = 'fitted' if case['permutation'] == order else 'reversed'
                path = f"{display}/{case['table']}-{case[prefix+'_form']}-d{case['donor']}-c{case['clause']}.jsonl"
                data = archive.extractfile('evaluation/paired/'+path).read()
                if digest(data) != files[path]:
                    raise ValueError('Historical row hash mismatch')
                prior = {tuple(row[k] for k in ('op', 'row', 'order')): row for row in map(json.loads, data.splitlines())}
                counts['historical_control_inputs'] += 1
                for q in route['judgments']:
                    anchor = prior[tuple(q[k] for k in ('op','row','order'))]
                    if (any(anchor[k] != value for k, value in q.items())
                            or anchor['state_sha256'] != route['updated_sha256'][q['op']]):
                        raise ValueError('Fresh judgment or native cache disagrees with sealed archive')
                    counts['exact_historical_judgments'] += 1
            for arm, cue in [('generated_01', 0), ('generated_10', 1)]:
                route = r['routes'][arm]
                if (route['source_state_sha256'] != case['source_state_sha256'] or route['request'] != case['requests'][cue]
                        or digest(route['text'].encode()) != route['text_sha256']):
                    raise ValueError('Writer origin, request or reported text mismatch')
                counts['written_reports'] += 1
                # The same written bytes, menu and public edits must produce the same
                # native outputs regardless of donor, source wording or writer prompt.
                key = (case['menu'], route['text'])
                values = (route['initial_sha256'], route['updated_sha256'],
                          [(q['op'], q['row'], q['order'], q['a'], q['b'], q['greedy']) for q in route['judgments']])
                if common_text.setdefault(key, values) != values:
                    raise ValueError('Equal generated text and action menu produced different receiver outputs')
    expected = dict(cases=128, overlapping_initial_states=256, overlapping_post_states=1024,
                    historical_control_inputs=32, exact_historical_judgments=1024, written_reports=256)
    if counts != expected:
        raise ValueError(f'Missing native replay anchors: {counts}')
    return dict(**counts, unique_generated_menu_text_inputs=len(common_text),
                repeat_generated_inputs_equal=counts["written_reports"]-len(common_text),
                historical_archive_sha256=digest(historical.read_bytes()), records_sha256=closed['records_sha256'])


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2, sort_keys=True))
