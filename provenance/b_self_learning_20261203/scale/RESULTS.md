# Does a larger writer preserve the role as well as the four rows?

We ran the official Gemma 3 4B IT and 12B IT checkpoints on the same 32 visible-table prompts. The larger writer reproduced all 128 row fields. It gave the correct default on only eight reports and never assigned both opposed donors their correct defaults at the same display. The smaller writer recovered fewer row fields and correctly distinguished the donors on one display. Neither writer passed a complete physical table.

## Matched writer screen

We used eight existing validation tables in four menus. Each had two opposed donors whose four action rows agreed, and two row displays. Each checkpoint received the same user messages, chat template and input token IDs. Both ran in BF16 on four CPU threads, with no adapters or training and a fixed 160-token generation limit. All 64 responses reached the native end-of-turn token. The original evaluator parses the report, reconstructs its state and evaluates 112 decisions using the frozen editor and stored native Gemma 2 2B scores. It can make correct later decisions despite a mistaken row in the report. The table and role cue were visible to the writer. [Frozen protocol](../../../experiments/b_self_learning/SCALE_PLAN.md)

| Endpoint | Gemma 3 4B IT | Gemma 3 12B IT |
| --- | ---: | ---: |
| Individual row fields correct | 108/128 | 128/128 |
| Both donors report all rows correctly, at one display | 13/16 | 16/16 |
| Correct default name | 12/32 | 8/32 |
| Both donors report their correct, opposite defaults, at one display | 1/16 | 0/16 |
| All 112 archived later choices correct for a report | 12/32 | 8/32 |
| All rows, default and all 112 choices correct for a report | 11/32 | 8/32 |
| All requirements for both donors in both displays | 0/8 | 0/8 |
| Identical parsed fields across the two displays of a donor | 9/16 | 12/16 |
| Identical parsed fields and complete joint success on both displays | 4/16 | 3/16 |
| Exactly five ordered lines with one complete action name each | 25/32 | 14/32 |
| Exactly five ordered lines and complete joint success | 11/32 | 8/32 |

The matched strict-table result was neither model on all eight tables. The 4B writer supported 1,344/3,584 individual downstream decisions and the 12B writer supported 896/3,584. These are repeated choices on the same eight tables. The literal formatting check was set before inspecting outputs and leaves these registered metrics intact. Row displays were retained within the same physical-table unit. Copying the four visible actions, assigning the default, and preserving both after a display change give different answers to the scale question on this small panel. This design does not estimate forgetting or the effect of parameter count in isolation.

The [4B checkpoint](https://huggingface.co/google/gemma-3-4b-it/tree/093f9f388b31de276ce2de164bdc2081324b9767) has 4,300,079,472 parameters including its vision tower; the [12B checkpoint](https://huggingface.co/google/gemma-3-12b-it/tree/96b6f1eccf38110c56df3a15bffe176da04bfd80) has 12,187,325,040. Only text was supplied. Four-thread inference with host checks took 153 s and 456 s respectively. We hashed every model-weight shard against its pinned LFS identity and checked exact equality of the generation configuration, tokenizer, chat template and all 32 prompt-token digests. The raw token sequences, UTF-8 texts and stop IDs were retained separately. The tracked [score receipt](result.json) and [format audit](format.json) retain the sample-by-sample results, digests and source identities. The study used existing local weights.

## Reproduce the writer scores

The [writer receipt archive](scale-writer-receipts.tgz) (SHA-256 `380c5c1ea9043fc04cfe587ddbda38617e6b35e22350e0f237e69fcd30358c93`) contains all raw texts, emitted token IDs, stop IDs, host manifests, closure receipts and Gemma notices. The following commands replay the native score lookup, learned editor and literal audit from the repository root without loading the writers. The same procedure on a second CPU host matched both score files byte for byte.

```sh
evidence=provenance/b_self_learning_20261203/scale
stage=$(mktemp -d)
tar -xzf "$evidence/scale-writer-receipts.tgz" -C "$stage"
tar -xzf provenance/active9_20261202/active9-evidence.tgz -C "$stage" self-fold-active9-bank-20261202
mv "$stage/run/result.json" "$stage/first-result.json"
python3 experiments/b_self_learning/scale.py score --repo "$PWD" --out "$stage/run" --bank "$stage/self-fold-active9-bank-20261202"
python3 experiments/b_self_learning/scale_format.py "$stage/run" "$stage/replay-format.json"
cmp "$stage/run/result.json" "$evidence/result.json"
cmp "$stage/replay-format.json" "$evidence/format.json"
```

The same checkpoints subsequently applied an edit in fresh chats using either these generated reports or supplied faithful reports. [Native receiver results](RECEIVER.md)
