"""Differentiable, physically sliced relay states for the frozen Gemma cache host."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from experiments.kv_midpoint_20261202.kv_host import FullSnapshot, Snapshot


@dataclass(frozen=True)
class RelayState(Snapshot):
    """Only the retained tensors can be read downstream. Autograd tracks their origin."""

    def sha256(self):
        cpu = tuple(tuple(t.detach().to('cpu').contiguous() for t in pair) for pair in self.layers)
        return Snapshot(cpu, self.next_pos).sha256()


class RelayHost:
    def __init__(self, reference):
        self.reference = reference
        model = reference.model
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('The model and attached writer must be frozen in evaluation mode')
        self.offsets = torch.nn.Parameter(torch.zeros(
            (len(reference.relay), model.config.hidden_size), dtype=torch.float32, device=reference.device
        ))
        if self.offsets.shape[0] != 8:
            raise ValueError('Expected eight shared trainable relay positions')

    def _forward(self, state, batch_ids, rotary_start, relay_tail):
        ref = self.reference
        cache, past = ref._cache(state, len(batch_ids))
        ids = torch.tensor(batch_ids, device=ref.device, dtype=torch.long)
        length = ids.size(1)
        args = {'input_ids': ids}
        if relay_tail:
            if ids.size(0) != 1 or batch_ids[0][-8:] != ref.relay:
                raise ValueError('Offsets apply only to the final eight relay tokens of a single capture or edit')
            emb = ref.model.get_input_embeddings()(ids)
            tail = (emb[:, -8:].float() + self.offsets).to(emb.dtype)
            args = {'inputs_embeds': torch.cat((emb[:, :-8], tail), dim=1)}
        physical = torch.arange(past, past + length, device=ref.device)
        rotary = torch.arange(rotary_start, rotary_start + length, device=ref.device)[None, :]
        out = ref.model(**args, past_key_values=cache, cache_position=physical,
                        position_ids=rotary, use_cache=True, logits_to_keep=1, return_dict=True)
        scores = out.logits[:, -1, :]
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Non-finite native logits')
        return scores, out.past_key_values

    def _retain(self, cache, next_pos):
        layers = []
        for k, v in cache:
            if any(t.ndim != 4 or t.size(0) != 1 or t.size(-2) < 8 for t in (k, v)):
                raise ValueError('Unexpected tensors at a relay cut')
            # A compact clone releases the original prefix storage for the next
            # forward pass; retain the gradient edge to the prefix computation.
            layers.append(tuple(t[..., -8:, :].clone(memory_format=torch.contiguous_format) for t in (k, v)))
        if len(layers) != self.reference.depth:
            raise ValueError('Missing layers at a relay cut')
        return RelayState(tuple(layers), next_pos)

    def capture(self, source):
        ref = self.reference
        prefix = [ref.tokenizer.bos_token_id] + ref._ids('<start_of_turn>user\n' + source)
        if len(prefix) > ref.width:
            raise ValueError(f'Input length {len(prefix)} exceeds pinned width {ref.width}')
        _, cache = self._forward(None, [prefix + ref.relay], ref.width - len(prefix), True)
        return self._retain(cache, ref.width + 8)

    def full(self, source):
        return self.reference.full(source)

    def update(self, state, instruction):
        if not isinstance(state, RelayState):
            self._check_teacher(state)
            return self.reference.update(state, instruction)
        ref = self.reference
        ids = ref._ids('\n' + instruction) + ref.relay
        _, cache = self._forward(state, [ids], state.next_pos, True)
        return self._retain(cache, state.next_pos + len(ids))

    @staticmethod
    def _check_teacher(state):
        if type(state) is not FullSnapshot:
            raise TypeError('Expected a relay state or the frozen host’s full-prefix state')

    def read(self, state, questions):
        """Return per-question live A/B logits and the full-vocabulary greedy token."""
        ref = self.reference
        if not questions:
            raise ValueError('Empty readout batch')
        groups = defaultdict(list)
        for i, question in enumerate(questions):
            ids = ref._query(question)
            groups[len(ids)].append((i, ids))
        pairs = [None] * len(questions)
        greedy = [None] * len(questions)
        for group in groups.values():
            sequences = [ids for _, ids in group]
            if isinstance(state, RelayState):
                scores, _ = self._forward(state, sequences, state.next_pos, False)
            else:
                self._check_teacher(state)
                cache, seen = ref._cache(state, len(group))
                scores, _ = ref._forward(sequences, cache, seen, state.next_pos)
            ab = scores[:, ref.label_ids].float()
            top = scores.argmax(-1)
            for (i, _), values, token in zip(group, ab, top, strict=True):
                pairs[i] = values
                greedy[i] = token
        return torch.stack(pairs), torch.stack(greedy)

    def generate(self, state, request, max_new_tokens=128):
        if not isinstance(state, RelayState):
            raise TypeError('The generated report must start from the cut relay state')
        return self.reference.report(state, request, max_new_tokens)

    @torch.enable_grad()
    def parity(self, text, instruction, questions):
        """Check actual CPU bytes, absolute rotary positions, logits and greedy IDs."""
        if torch.count_nonzero(self.offsets):
            raise ValueError('Zero-offset qualification requires an untrained relay')
        if torch.is_inference_mode_enabled():
            raise ValueError('Qualification requires a gradient-enabled student path')
        ref = self.reference
        fixed = ref.capture(text)
        live = self.capture(text)
        after = self.update(live, instruction)
        expected_after = ref.update(fixed, instruction)
        checks = dict(capture_exact=live.sha256() == fixed.sha256(),
                      update_exact=after.sha256() == expected_after.sha256())
        for phase, state, expected in [('capture', live, fixed), ('update', after, expected_after)]:
            pairs, greedy = self.read(state, questions)
            # Read the detached, physically cropped caches using the archive's own
            # forward calls and matching no-padding query groups, retaining both logits.
            groups = defaultdict(list)
            for i, q in enumerate(questions):
                ids = ref._query(q)
                groups[len(ids)].append((i, ids))
            direct = torch.empty_like(pairs)
            tops = torch.empty_like(greedy)
            for group in groups.values():
                cache, seen = ref._cache(expected, len(group))
                scores, _ = ref._forward([ids for _, ids in group], cache, seen, expected.next_pos)
                indices = [i for i, _ in group]
                direct[indices] = scores[:, ref.label_ids].float()
                tops[indices] = scores.argmax(-1)
            checks[phase + '_logits_exact'] = torch.equal(pairs, direct)
            checks[phase + '_greedy_exact'] = torch.equal(greedy, tops)
        return {'exact': all(checks.values()), **checks}


def binary_kl(student, teacher):
    """Batch mean KL(teacher || student), temperature one, in FP32."""
    if student.ndim != 2 or student.shape != teacher.shape or student.shape[1] != 2:
        raise ValueError('Expected matched Q-by-two logits')
    target = teacher.detach().float().softmax(-1)
    return F.kl_div(student.float().log_softmax(-1), target, reduction='batchmean')
