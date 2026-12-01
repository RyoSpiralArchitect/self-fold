"""Secondary within-question contrast after the update; never used to admit a route."""
import json
from pathlib import Path
import statistics
import sys

def contrast(folder):
    panel = json.loads((folder / 'panel.json').read_text())['final']
    result = {}
    for arm in ('L', 'B', 'zero', 'source_text', 'report_text'):
        paired = []
        for item in panel:
            r = json.loads((folder / (item['id'] + '.json')).read_text())
            margins = []
            for q in item['post_queries']:
                if not q['changed_address']:
                    continue
                # The expected labels are opposite for both donor directions.
                assert set(q['gold']) == {'A', 'B'}
                values = [d['routes'][arm]['post'][q['id']]['margin'] for d in r['donors']]
                sign = 1 if q['gold'][0] == 'A' else -1
                margins.append(sign * (values[0] - values[1]))
            assert len(margins) == 2
            paired.append(margins)
        flat = [x for order in paired for x in order]
        result[arm] = dict(positive=sum(v > 0 for v in flat), ties=flat.count(0),
                           negative=sum(v < 0 for v in flat), median=statistics.median(flat),
                           both_orders_positive=sum(min(v) > 0 for v in paired), paired=paired)
    return result

if __name__ == '__main__':
    folder=Path(sys.argv[1])
    with (folder/'donor_contrast.json').open('x') as f:
        json.dump(contrast(folder), f, indent=2, sort_keys=True)
        f.write('\n')
