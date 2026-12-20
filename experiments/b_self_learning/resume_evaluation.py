"""Continue the three unmeasured evaluations after the terminal pipe closed.

Existing generations, probes and all optimizer updates are immutable inputs.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

import torch

from experiments.b_self_learning import fit
from selffold.records import RunStore, digest, file_sha


def read(path):
    return json.loads(path.read_bytes())


def check_population(path, panel, expected_endpoints):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    labels = Counter((row['arm'], row['step']) for row in rows)
    if labels != {key: len(panel) for key in expected_endpoints}:
        raise ValueError('Unexpected completed population')
    for key in expected_endpoints:
        group = [r for r in rows if (r['arm'], r['step']) == key]
        if {r['id'] for r in group} != set(panel) or any(
                r['split'] != 'final' or r['prompt_sha256'] != panel[r['id']] for r in group):
            raise ValueError('Incomplete original endpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'interrupted', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    src = args.interrupted
    store = RunStore(args.out)
    torch.set_num_interop_threads(1)
    try:
        binding = read(src / 'binding.json')
        head = subprocess.check_output(['git', '-C', str(fit.old.prior.ROOT),
                                        'rev-parse', 'HEAD'], text=True).strip()
        if (head != binding['seal'] or binding['script'] != file_sha(Path(fit.__file__))
                or (binding['threads'], binding['device']) != (8, 'cpu')):
            raise ValueError('Original source or host plan changed')
        failure = read(src / 'failure.json')
        if failure['error'] != '[Errno 32] Broken pipe' or (src / 'closed.json').exists():
            raise ValueError('Expected the preserved interrupted run')
        training = [json.loads(line) for line in (src/'training.jsonl').read_bytes().splitlines()]
        if len(training) != 8 or len({(r['arm'], r['step']) for r in training}) != 8:
            raise ValueError('All eight fitted endpoints are required')
        for arm in ('active', 'random'):
            prev = fit.old.ENDPOINT_SHA
            for step in (1, 2, 3, 4):
                row = next(r for r in training if (r['arm'],r['step']) == (arm,step))
                path = src/f'{arm}_{step}.npz'
                if row['previous'] != prev or row['endpoint'] != file_sha(path):
                    raise ValueError(f'Snapshot chain failed at {arm}/{step}')
                prev = row['endpoint']
        queries = fit.active9_tables.dataset()['final']
        panel = {q['id']: digest(q['prompt']) for q in queries}
        skill_panel = {r['id']:r['prompt_sha256'] for r in fit.old.active9_retention.items('final')}
        check_population(src/'reports.jsonl', panel, [('baseline',0),('active',2),('random',2)])
        check_population(src/'retention.jsonl', skill_panel, [('baseline',0),('active',2)])
        original = fit.old.manifest(src)
        for name, sha in original.items():
            if name != 'failure.json':
                shutil.copyfile(src/name, store.path/name)
                if file_sha(store.path/name) != sha:
                    raise ValueError(f'Copy differs for {name}')
        store.write('interruption.json', dict(failure=failure, original_manifest=original,
                    prefix_records={'reports.jsonl':384, 'retention.jsonl':128},
                    resumed=['random/2 retention','active/4 reports and retention',
                             'random/4 reports and retention'], extra_optimizer_updates=0,
                    script_sha256=file_sha(Path(__file__))))
        print('Authenticated interrupted fit and all eight snapshots', flush=True)
        host, ident = fit.open_host(args.checkpoint, 'cpu', 8)
        if ident != read(src/'host.json'):
            if digest(ident) != digest(read(src/'host.json')):
                raise ValueError('Recovery host identity differs')
        adapters = fit.attach_writer(host, fit.old.prior.read(fit.old.prior.CFG))
        try:
            fit.old.prior.restore(adapters, store.path/'random_2.npz')
            for item in fit.old.active9_retention.evaluate(host, 'final'):
                store.append('retention.jsonl', dict(item, arm='random', step=2, split='final'))
            print('Completed random/2 retention', flush=True)
            for arm in ('active','random'):
                fit.old.prior.restore(adapters, store.path/f'{arm}_4.npz')
                fit.old.eval_endpoint(host, queries, arm, 4, 'final', store)
        finally:
            fit.detach_writer(host, adapters)
        after = fit.old.prior.parameter_sha(host.model)
        if after != ident['base']:
            raise ValueError('Recovery backbone changed')
        for name in ('reports.jsonl','retention.jsonl'):
            if not (store.path / name).read_bytes().startswith((src / name).read_bytes()):
                raise ValueError(f'Original prefix changed in {name}')
        if original != fit.old.manifest(src):
            raise ValueError('Interrupted run was modified')
        store.write('backbone.json', dict(before=ident['base'], after=after,
                    scope='Recovery process, before and after evaluation. The interrupted '
                          'training process did not reach its final backbone hash check.'))
        store.write('closed.json', fit.old.manifest(store.path))
    except Exception as err:
        store.write('failure.json', dict(error=str(err)))
        raise


if __name__ == '__main__':
    main()
