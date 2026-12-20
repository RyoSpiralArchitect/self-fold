"""Qualify a zero-offset relay on a fixed fitting donor, including both physical cuts."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from experiments.b_self_learning.fit import from_archive, old, open_host
from experiments.kv_midpoint_20261202.kv_host import KVHost
from experiments.relay_distillation.pilot_panel import OPERATIONS, questions, render, tables
from experiments.relay_distillation.train_host import RelayHost, binary_kl
from selffold.records import canonical, digest, file_sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expected-host', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seal', required=True)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != args.seal or args.out.exists() or not 1 <= args.threads <= 8:
        raise ValueError('Unexpected source revision, destination or thread count')
    args.out.mkdir(parents=True)
    start = monotonic()
    try:
        torch.set_num_interop_threads(1)
        if file_sha(old.PARENT) != old.PARENT_SHA:
            raise ValueError('Paired writer archive hash differs')
        base, ident = open_host(args.checkpoint, 'cpu', args.threads)
        if digest(ident) != digest(json.loads(args.expected_host.read_bytes())):
            raise ValueError('Backbone identity differs from the corresponding writer')
        with TemporaryDirectory() as tmp:
            adapter = Path(tmp) / 'parent.npz'
            adapter.write_bytes(from_archive(old.PARENT, 'run/paired_rows/combined.npz'))
            if file_sha(adapter) != old.ENDPOINT_SHA:
                raise ValueError('Writer adapter differs')
            ref = KVHost(args.checkpoint, width=384, model=base.model, adapter=adapter)
        host = RelayHost(ref)
        table = tables('train')[0]
        text = render(table, 'source_train1', 0, 0)
        prompts = [q['text'] for q in questions(table)]
        op = OPERATIONS['set0']
        result = dict(seal=head, table=table['id'], form='source_train1', donor=0,
                      clause_order=0, operation='set0', source_sha256=digest(text),
                      host=ident, writer=old.ENDPOINT_SHA, threads=args.threads,
                      width=ref.width, trainable_shape=list(host.offsets.shape),
                      trainable_dtype=str(host.offsets.dtype), reader_questions=len(prompts))
        result['parity'] = host.parity(text, op, prompts)
        print('Zero-offset parity', result['parity'], flush=True)
        if not result['parity']['exact']:
            raise RuntimeError('Initial relay differs from the frozen inference path')
        initial = host.capture(text)
        edited = host.update(initial, op)
        student, _ = host.read(edited, prompts[:2])
        teacher, _ = host.read(host.update(host.full(text), op), prompts[:2])
        loss = binary_kl(student, teacher)
        gradients = torch.autograd.grad(loss, (initial.layers[0][0], host.offsets))
        result['physical_cache_positions'] = [
            sorted({t.size(-2) for layer in state.layers for t in layer}) for state in (initial, edited)]
        result['gradient_l2'] = {name: float(g.detach().float().norm())
                                 for name, g in zip(('first_cut_layer0_keys', 'shared_offsets'), gradients)}
        result['zero_step_kl'] = float(loss.detach())
        result['teacher_frozen'] = not teacher.requires_grad
        result['frozen_parameter_gradients'] = sum(p.grad is not None for p in ref.model.parameters())
        if (result['physical_cache_positions'] != [[8], [8]] or not result['teacher_frozen']
                or result['frozen_parameter_gradients'] or not torch.isfinite(loss)
                or any(not torch.isfinite(g).all() or not g.any() for g in gradients)):
            raise RuntimeError('Physical cache or gradient qualification failed')
        result['seconds'] = monotonic() - start
        (args.out / 'result.json').write_text(canonical(result) + '\n')
        (args.out / 'closed.json').write_text(canonical({'result.json': file_sha(args.out / 'result.json')}) + '\n')
        print('Qualified', result['gradient_l2'], flush=True)
    except Exception as err:
        (args.out / 'failure.json').write_text(canonical({'error': str(err), 'seconds': monotonic()-start})+'\n')
        raise


if __name__ == '__main__':
    main()
