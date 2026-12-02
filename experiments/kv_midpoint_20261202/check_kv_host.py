"""Structural regression for native cache forking, using a tiny CPU Gemma backbone."""
import json
import sys

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

from kv_host import KVHost, RELAY


def main(checkpoint):
    torch.manual_seed(2301)
    torch.set_num_threads(1)
    config = Gemma2Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
        sliding_window=512, vocab_size=256000, attn_implementation="eager",
    )
    host = KVHost(checkpoint, width=192, model=Gemma2ForCausalLM(config).eval())
    source = "When the flag is on, take the footbridge."
    instruction = "Re-express the policy for the next decision."
    questions = ["Which action?\nA. footbridge\nB. stairs\nReturn the letter.",
                 "Which action?\nB. footbridge\nA. stairs\nReturn the letter."]
    initial = host.capture(source)
    initial_sha = initial.sha256()
    full = host.full(source)
    common = host.update(initial, instruction)
    full_common = host.update(full, instruction)
    other = host.capture("Take the stairs.")
    assert initial.next_pos == other.next_pos == full.next_pos == 200
    assert common.next_pos == full_common.next_pos
    assert initial_sha != other.sha256()
    assert initial.clone().sha256() == initial_sha
    for snapshot in (common, initial, other, initial.zero()):
        for k, v in snapshot.layers:
            for t in (k, v):
                assert t.shape[-2] == 8
                assert t.untyped_storage().nbytes() == t.element_size() * t.numel()
    for (k, v), (all_k, all_v) in zip(initial.layers, full.layers, strict=True):
        assert all_k.shape[-2] > 8
        assert torch.equal(k, all_k[..., -8:, :])
        assert torch.equal(v, all_v[..., -8:, :])
    assert initial.zero().sha256() == other.zero().sha256()
    for q, score in zip(questions, host.choose_many(full_common, questions), strict=True):
        text = source + RELAY + "\n" + instruction + RELAY + "\n" + q
        ids = host.tokenizer.apply_chat_template([dict(role="user", content=text)],
                                                tokenize=True, add_generation_prompt=True)
        assert len(ids) == full_common.layers[0][0].shape[-2] + len(host._query(q))
        rotary = host.width - (len(full.layers[0][0][0, 0]) - 8)
        direct, _ = host._forward([ids], host._cache(None, 1)[0], 0, rotary)
        native_margin = float(direct[0, host.label_ids[0]] - direct[0, host.label_ids[1]])
        assert abs(native_margin - score["margin"]) <= 1e-5
        assert direct[0].argmax() == score["raw_greedy_id"]
    outcomes = host.choose_many(common, questions)
    report = host.report(initial, "Write the policy.", 4)
    assert len(report["token_ids"]) <= 4 and report["stop"] in ("eos", "length")
    assert len(host.choose_many(host.update(host.capture(report["text"]), instruction), questions)) == 2
    assert initial.sha256() == initial_sha
    assert all(host.choose(common, q)["label"] == score["label"]
               for q, score in zip(questions, outcomes, strict=True))
    print(json.dumps(dict(fixture="tiny_random_cpu", tokens_per_layer=8,
                          tests=["isolated_storage", "identical_relay_coordinates",
                                 "identical_full_tail", "matched_null_hashes",
                                 "batch_vs_serial_labels", "native_full_prompt_parity",
                                 "free_report_loop", "postfork_hash_immutable"]), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
