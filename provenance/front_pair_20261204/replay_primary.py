"""Independent replay of the three prespecified decisions using only saved margins."""

from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
from itertools import permutations, product
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
BANK = HERE.parent / 'row_order_20261204' / 'predictions.jsonl.gz'
ARMS = ('front', 'random')
ORDERS = tuple(permutations(range(4)))
CELLS = tuple(product(range(2), repeat=2))


def direction(margin):
    if not math.isfinite(margin):
        raise ValueError('Nonfinite margin')
    return (margin > 0) - (margin < 0)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_panels(predictions):
    panels = defaultdict(dict)
    seen = set()
    fit_schedule = json.loads((HERE / 'assignments.json').read_text())['assignments']
    expected = {(x['draw'], x['menu'], x['held_table']) for x in fit_schedule}
    menus = set()
    for x in fit_schedule:
        menu = x['menu']
        _, fit_menu, fit_mask = x['fit_table'].split('-')
        _, held_menu, held_mask = x['held_table'].split('-')
        assert int(fit_menu) == menu == int(held_menu) and int(fit_mask) ^ int(held_mask) == 15
    with gzip.open(BANK, 'rt') as prior, gzip.open(predictions, 'rt') as new:
        for old_line, new_line in zip(prior, new, strict=True):
            old, new_row = json.loads(old_line), json.loads(new_line)
            assert all(new_row[k] == old[k] for k in ('menu', 'index', 'state_sha256'))
            key = (old['menu'], old['index'])
            assert key not in seen
            seen.add(key)
            menus.add((old['menu'], old['table']))
            margins = {arm: tuple(map(direction, new_row[arm])) for arm in ARMS}
            assert all(len(m) == 8 for m in margins.values())
            if old['op'] not in ('set0', 'set1', 'set2', 'set3'):
                assert old['op'] in ('pre', 'noop')
                continue
            unit = (old['table'], old['form'], old['op'])
            cell = (tuple(old['permutation']), old['clause'], old['donor'])
            assert cell not in panels[unit]
            panels[unit][cell] = (direction(old['last_default']), margins)
    assert len(seen) == 18432 and len(panels) == 128 and len(menus) == 16
    assert expected == {(draw, m, t) for m, t in menus for draw in range(8)}
    assert all(set(panel) == {(o, c, d) for o in ORDERS for c, d in CELLS} for panel in panels.values())
    return panels


def score_arm(panels, draw, arm):
    flips = strict = individual = all24 = 0
    exchange_instances = strict_units = states = 0
    for (table, _, _), panel in panels.items():
        mask = int(table.split('-')[-1])
        orders_ok = {}
        for order in ORDERS:
            cell_status = []
            for clause, donor in CELLS:
                role, names = panel[order, clause, donor]
                default_correct = names[arm][draw] * role == (1 if donor else -1)
                individual += default_correct
                cell_status.append(default_correct)
                states += 1
            orders_ok[order] = all(cell_status)
        all24 += all(orders_ok.values())
        for a, b, c, d in ORDERS:
            if a >= b or (mask >> a & 1) == (mask >> b & 1):
                continue
            left, right = (a, b, c, d), (b, a, c, d)
            strict += orders_ok[left] and orders_ok[right]
            strict_units += 1
            for clause, donor in CELLS:
                x = panel[left, clause, donor][1][arm][draw]
                y = panel[right, clause, donor][1][arm][draw]
                flips += x != y
                exchange_instances += 1
    assert (states, strict_units, exchange_instances) == (12288, 1024, 4096)
    return dict(changed=flips, strict=strict, individual=individual, all24=all24)


def verify_endpoints(heads):
    schedule = json.loads((HERE / 'assignments.json').read_text())['assignments']
    folds = {(a['draw'], a['held_table']): a for a in schedule}
    with gzip.open(BANK, 'rt') as stream:
        bank = {(r['menu'], r['index']): r for r in map(json.loads, stream)}
    with gzip.open(heads, 'rt') as stream:
        fitted = json.load(stream)
    seen = set()
    for h in fitted:
        arm = h['arm']
        design = arm.removesuffix('_unpaired')
        assert h['gamma'] == int(arm == design)
        fold = folds[h['draw'], h['held_table']]
        assert (h['menu'], h['fit_table']) == (fold['menu'], fold['fit_table'])
        key = (h['draw'], h['held_table'], arm, h['stage'])
        assert key not in seen
        seen.add(key)
        rows = [bank[h['menu'], i] for i in h['train_indices']]
        ops = ['set0', 'set1', 'set2', 'set3'] if h['stage'] == 'set' else [h['stage']]
        forms = [f"{family}_train{1+h['menu']%2}" for family in ('faithful', 'source')]
        expected = {(tuple(a), tuple(b), f, c, d, op) for a, b in fold[design]
                    for f, (c, d), op in product(forms, CELLS, ops)}
        observed = set()
        assert len(h['dual_coefficients']) == len(rows) == 2 * h['pairs'] == 2 * len(expected)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a['table'] == b['table'] == fold['fit_table'] != fold['held_table']
            assert all(a[k] == b[k] for k in ('form','clause','donor','op'))
            observed.add((tuple(a['permutation']), tuple(b['permutation']), a['form'], a['clause'], a['donor'], a['op']))
        assert observed == expected
    assert seen == {(d, held, arm, stage) for d, held in folds for arm in (*ARMS, 'front_unpaired', 'random_unpaired')
                    for stage in ('pre', 'noop', 'set')}
    return len(seen)


def audit(predictions, heads):
    panels = load_panels(predictions)
    draws = [{arm: score_arm(panels, d, arm) for arm in ARMS} for d in range(8)]
    stability = [Fraction(r['random']['changed'] - r['front']['changed'], 4096) for r in draws]
    reversal = [Fraction(r['front']['strict'] - r['random']['strict'], 1024) for r in draws]
    accuracy = sum(r['front']['individual'] - r['random']['individual'] for r in draws)
    gates = dict(stability=median(stability) >= Fraction(1, 10) and sum(v > 0 for v in stability) >= 6,
                 reversal=median(reversal) >= Fraction(1, 20) and sum(v > 0 for v in reversal) >= 6,
                 individual=accuracy >= 0)
    return dict(draws=draws, median_stability_reduction=str(median(stability)),
                median_strict_gain=str(median(reversal)), draws_with_stability_gain=sum(v > 0 for v in stability),
                draws_with_strict_gain=sum(v > 0 for v in reversal), pooled_individual_gain=accuracy,
                gates=gates, combined=all(gates.values()),
                denominator=dict(changed=4096, strict=1024, individual=12288, all24=128),
                verified_fold_arm_stage_fits=verify_endpoints(heads),
                files={path.name: digest(path) for path in (HERE / 'assignments.json', predictions, heads)},
                fixed_margins_sha256=digest(BANK))


def compare_report(audited, report):
    original = json.loads(report.read_bytes())
    aliases = dict(changed='name_flips', strict='strict_composed', individual='composed_correct', all24='strict_all24')
    for i, (observed, reported) in enumerate(zip(audited['draws'], original['draws'], strict=True)):
        assert reported['draw'] == i
        for arm in ARMS:
            values = reported['arms'][arm]['set']['overall']
            assert all(observed[arm][k] == values[v] for k, v in aliases.items())
    d = original['decision']
    for ours, theirs in [('stability','flip_reduction'), ('reversal','strict_gain'), ('individual','accuracy_adequate')]:
        assert audited['gates'][ours] == d[theirs]['passed']
    assert audited['combined'] == d['passed']
    assert Fraction(audited['median_stability_reduction']) * 100 == d['flip_reduction']['median_pp']
    assert Fraction(audited['median_strict_gain']) * 100 == d['strict_gain']['median_pp']
    assert audited['pooled_individual_gain'] == d['accuracy_adequate']['sum_gain']
    assert audited['draws_with_stability_gain'] == d['flip_reduction']['positive_draws']
    assert audited['draws_with_strict_gain'] == d['strict_gain']['positive_draws']
    audited['agrees_with_primary_report_sha256'] = digest(report)


if __name__ == '__main__':
    predictions = HERE / 'predictions.jsonl.gz' if len(sys.argv) == 1 else Path(sys.argv[1])
    result = audit(predictions, HERE / 'fitted-heads.json.gz')
    compare_report(result, HERE / 'result.json')
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
