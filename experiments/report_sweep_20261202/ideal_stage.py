"""Post-hoc stage localization for the three ideal report formats already measured."""
import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from controls import KVHost, WIDTH, HASHES, REVISION, EDIT_INSTRUCTION, load_axes, margin, save_mid, metrics, read, file_hash, publish
from controls import ideal

def run(args):
    if file_hash(args.zero_step)!=HASHES['zero_step'] or args.checkpoint.name!=REVISION:
        raise ValueError("Model changed")
    host=KVHost(args.checkpoint,width=WIDTH,adapter=args.zero_step)
    axes=load_axes(args.axes)
    existing={k:{r['id']:r for r in v} for k,v in read(args.controls)['cells'].items() if k.startswith('ideal_')}
    cache={}
    runs=defaultdict(list)
    with TemporaryDirectory() as tmp:
        for r in read(args.bank/'index.json'):
            for name,text in ideal(r).items():
                k='ideal_'+name
                old=existing[k][r['id']]
                if text!=old['text']:
                    raise ValueError("Ideal report changed")
                if (text,r['menu']) not in cache:
                    first=host.capture(text)
                    h=first.sha256()
                    path=Path(tmp)/(h+'.npz')
                    if not path.exists():
                        save_mid(path,first)
                    m=margin(axes,r['menu'],'z1',path)
                    cache[text,r['menu']]=dict(margin=m,prediction=None if m==0 else int(m>0),encoded_sha=h)
                new=cache[text,r['menu']]
                if new['encoded_sha']!=old['encoded_sha']:
                    raise ValueError("Recoded state failed exact replay")
                runs[k].append(dict(id=r['id'],gold=r['donor'],table=r['table_id'],group=r['group_id'],**new))
    publish(args.out,dict(cells=runs,metrics={k:metrics(v) for k,v in runs.items()},unique=len(cache),
                          exact_encodings=sum(map(len,runs.values()))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('checkpoint','zero-step','axes','bank','controls','out'):
        p.add_argument('--'+key,required=True,type=Path)
    run(p.parse_args())
