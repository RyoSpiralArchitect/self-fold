"""Hash all raw inputs and post-report tensors retained on the compute host."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

bank,sweep,previous,output=map(Path,sys.argv[1:5])
inputs=json.loads((bank/'index.json').read_text())
paths=set()
for sample in inputs:
    for key in ('z1','z2'):
        path=Path(sample[key])
        if path.is_relative_to(bank):
            rel=Path('bank')/path.relative_to(bank)
        elif path.is_relative_to(previous):
            rel=Path('previous')/path.relative_to(previous)
        else:
            raise ValueError('Unknown state location')
        paths.add((str(rel),path))
for path in (sweep/'states').glob('*.npz'):
    paths.add((str(Path('run')/path.relative_to(sweep)),path))
with output.open('x') as report:
    for rel,path in sorted(paths):
        with path.open('rb') as f:
            report.write(file_digest(f,'sha256').hexdigest()+'  '+rel+'\n')
