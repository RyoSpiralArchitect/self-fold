from types import SimpleNamespace

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

from experiments.kv_midpoint_20261202.kv_host import KVHost
from experiments.relay_distillation.train_host import RelayHost, binary_kl


def small_reference():
    cfg = Gemma2Config(vocab_size=128, hidden_size=32, intermediate_size=48,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                       head_dim=8, sliding_window=128, max_position_embeddings=256)
    ref = KVHost.__new__(KVHost)
    ref.device = torch.device('cpu')
    with torch.device('cpu'):
        ref.model = Gemma2ForCausalLM(cfg).eval().requires_grad_(False)
    ref.tokenizer = SimpleNamespace(bos_token_id=2)
    ref.relay = list(range(40, 48))
    ref._ids = lambda text: [3 + ord(c) % 31 for c in text]
    ref.width, ref.depth, ref.label_ids = 64, 2, [70, 71]
    return ref


def test_two_physical_cuts_retain_a_gradient_from_the_readout():
    with torch.device('cpu'):
        torch.manual_seed(703)
        host = RelayHost(small_reference())
        questions = ['edit?', 'new row?']
        assert host.parity('source', 'operation', questions)['exact']
        start = host.capture('source')
        sha = start.sha256()
        state = host.update(start, 'operation')
        assert state.next_pos == start.next_pos + len(host.reference._ids('\noperation')) + 8
        for branch in (start, state):
            for pair in branch.layers:
                for t in pair:
                    assert t.shape[-2] == 8
                    assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
                    assert t.requires_grad
        scores, _ = host.read(state, questions)
        full = host.update(host.full('source'), 'operation')
        teacher, _ = host.read(full, questions)
        assert teacher.grad_fn is None and not teacher.requires_grad
        loss = binary_kl(scores, teacher)
        # A gradient must propagate into the captured state across the subsequent
        # instruction and read, as well as into the shared offsets.
        source_grad, offsets_grad = torch.autograd.grad(loss, (start.layers[0][0], host.offsets))
        for g in (source_grad, offsets_grad):
            assert torch.isfinite(g).all() and g.abs().sum() > 0
        assert start.sha256() == sha and start.zero().sha256() != sha
        assert all(p.grad is None for p in host.reference.model.parameters())
