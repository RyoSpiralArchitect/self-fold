"""Fork eight retained Gemma-2 KV positions. No prompt history crosses a cut."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache

REVISION = "11c9b309abf73637e4b6f9a3fa1e92e615547819"
RELAY = " Keep this policy in mind for later."
RELAY_IDS = [13130, 736, 5075, 575, 3403, 604, 3416, 235265]
END_USER = "<end_of_turn>\n<start_of_turn>model\n"


@dataclass(frozen=True)
class Snapshot:
    """CPU-owned contiguous 8-position tensors and their next rotary coordinate."""

    layers: tuple
    next_pos: int

    def sha256(self):
        h = hashlib.sha256()
        h.update(str(self.next_pos).encode())
        for k, v in self.layers:
            for tensor in (k, v):
                h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
                h.update(tensor.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def zero(self):
        return type(self)(tuple((torch.zeros_like(k), torch.zeros_like(v))
                              for k, v in self.layers), self.next_pos)

    def clone(self):
        return type(self)(tuple((k.clone(), v.clone()) for k, v in self.layers), self.next_pos)

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for layer in self.layers for t in layer)


class FullSnapshot(Snapshot):
    """Positive control only. Preserve every source position across updates."""


class KVHost:
    def __init__(self, checkpoint, width=192, relay_tokens=8, *, model=None, adapter=None):
        checkpoint = Path(checkpoint)
        if checkpoint.name != REVISION or relay_tokens != 8:
            raise ValueError("Wrong pinned Gemma-2-9B snapshot or relay width")
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        if model is None:
            from run_gemma_scale import host_for
            reference, self.identity = host_for("9b", checkpoint)
            model = reference.model
        else:
            self.identity = {"test_model": True}
        self.model = model.eval().requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.width = width
        self.relay = self._ids(RELAY)
        self.labels = [self._ids(word) for word in ("A", "B")]
        if self.relay != RELAY_IDS or any(len(id_list) != 1 for id_list in self.labels):
            raise ValueError("Tokenizer changed")
        self.label_ids = [x[0] for x in self.labels]
        self.eos = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<end_of_turn>")}

        self.layers = self.model.model.layers
        self.depth = len(self.layers)
        self.adapters = None
        if adapter is not None:
            self.set_adapter(adapter)

    def set_adapter(self, path):
        import fit_paired_role_writer as prior
        from selffold.structured_report_writer import attach_writer
        if self.adapters is None:
            self.adapters = attach_writer(self, prior.read(prior.CFG))
        prior.restore(self.adapters, path)
        self.model.eval().requires_grad_(False)

    def _ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def _save(cache, next_pos, full):
        def retained(tensor):
            if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[-2] < 8:
                raise ValueError("Unexpected attention cache shape")
            # New storage, including when the host is already on CPU.
            retained_tensor = tensor if full else tensor[..., -8:, :]
            return retained_tensor.detach().to("cpu", copy=True).contiguous()
        cls = FullSnapshot if full else Snapshot
        return cls(tuple((retained(k), retained(v)) for k, v in cache), next_pos)

    def _cache(self, state, count):
        cache = DynamicCache(config=self.model.config)
        if state is None:
            return cache, 0
        if len(state.layers) != self.model.config.num_hidden_layers:
            raise ValueError("Snapshot layer count changed")
        permitted = state.layers[0][0].shape[-2] if type(state) is FullSnapshot else 8
        for i, layer in enumerate(state.layers):
            if any(t.ndim != 4 or t.shape[0] != 1 or t.shape[-2] != permitted for t in layer):
                raise ValueError("Only eight KV positions may cross the boundary")
            k, v = (t.to(self.device, copy=True).expand(count, -1, -1, -1) for t in layer)
            cache.update(k, v, i)
        if cache.get_seq_length() != permitted:
            raise ValueError("Cache past has an unexpected physical length")
        return cache, permitted

    @torch.inference_mode()
    def _forward(self, batch_ids, cache, seen, rotary_start):
        ids = torch.tensor(batch_ids, dtype=torch.long, device=self.device)
        length = ids.size(1)
        physical = torch.arange(seen, seen + length, device=self.device)
        # RoPE offsets stay fixed across policies and both fork arms, independent
        # of the discarded prefix length. Causal masks see only compact positions.
        rotary = torch.arange(rotary_start, rotary_start + length, device=self.device)[None, :]
        output = self.model(
            input_ids=ids, past_key_values=cache, position_ids=rotary,
            cache_position=physical, use_cache=True, logits_to_keep=1, return_dict=True,
        )
        scores = output.logits[:, -1, :]
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite Gemma logits")
        return scores, output.past_key_values

    def capture(self, text):
        return self._capture(text, full=False)

    def full(self, text):
        return self._capture(text, full=True)

    def _capture(self, text, full):
        prefix = [self.tokenizer.bos_token_id] + self._ids("<start_of_turn>user\n" + text)
        if len(prefix) > self.width:
            raise ValueError(f"Text occupies {len(prefix)} positions, preset width is {self.width}")
        ids = prefix + self.relay
        cache, seen = self._cache(None, 1)
        _, cache = self._forward([ids], cache, seen, self.width - len(prefix))
        return self._save(cache, self.width + len(self.relay), full)

    def update(self, state, instruction):
        ids = self._ids("\n" + instruction) + self.relay
        cache, seen = self._cache(state, 1)
        _, cache = self._forward([ids], cache, seen, state.next_pos)
        return self._save(cache, state.next_pos + len(ids), type(state) is FullSnapshot)

    def _query(self, text):
        return self._ids("\n" + text + END_USER)

    def choose_many(self, state, questions):
        results = [None] * len(questions)
        # Group by token count to avoid injecting padding into the readout.
        groups = defaultdict(list)
        for index, question in enumerate(questions):
            ids = self._query(question)
            groups[len(ids)].append((index, ids))
        for group in groups.values():
            cache, seen = self._cache(state, len(group))
            scores, _ = self._forward([ids for _, ids in group], cache, seen, state.next_pos)
            for (index, _), row in zip(group, scores, strict=True):
                margin = float(row[self.label_ids[0]] - row[self.label_ids[1]])
                greedy = int(row.argmax())
                results[index] = dict(
                    label="A" if margin > 0 else ("B" if margin < 0 else None),
                    margin=margin,
                    raw_greedy=self.tokenizer.decode([greedy], skip_special_tokens=False),
                    raw_greedy_id=greedy,
                )
        return results

    def choose(self, state, question):
        return self.choose_many(state, [question])[0]

    def report(self, state, prompt, max_new_tokens=48):
        if max_new_tokens <= 0:
            raise ValueError("Expected a positive report token limit")
        ids = self._query(prompt)
        cache, seen = self._cache(state, 1)
        rotary = state.next_pos
        emitted = []
        stop_id = None
        for _ in range(max_new_tokens):
            scores, cache = self._forward([ids], cache, seen, rotary)
            token = int(scores[0].argmax())
            if token in self.eos:
                stop_id = token
                break
            emitted.append(token)
            seen += len(ids)
            rotary += len(ids)
            ids = [token]
        return dict(
            text=self.tokenizer.decode(emitted, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False),
            token_ids=emitted, stop="eos" if stop_id is not None else "length",
            stop_token_id=stop_id,
        )
