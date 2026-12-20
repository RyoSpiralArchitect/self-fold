# Can the same frozen model edit a policy from its five-line report?

The writer produced its report from a visible table. In a fresh chat, the same checkpoint received that text, an instruction to replace the ON/ON action with the stored default, and one question about a row. No original table, role cue, writer cache or previous answer crossed into this chat. In a paired control, the same question followed a supplied report with all five fields correct. One display per physical table was fixed in advance. These eight previously studied tables span four menus and four complementary pairs. Each model scored both donors in both answer orders, 128 judgments per report condition. [Frozen receiver protocol](../../../experiments/b_self_learning/SCALE_RECEIVER_PLAN.md)

## Native choices

The primary score requires a positive margin for the correct bare A or B token. The full-vocabulary score requires that token to have the highest logit among all tokens. Reversal requires both donors to receive their correct, opposite target answers in both label orders. Preservation requires all three untouched rows correct across both donors and orders. A complete table requires all 16 answers.

| Model | Text supplied | Scoring | All answers /128 | Edited-row answers /32 | Untouched-row answers /96 | Reversal /8 | Preservation /8 | Complete /8 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B | Generated | A/B margin | 85 | 14 | 71 | 0 | 3 | 0 |
| 4B | Generated | Full vocabulary | 85 | 14 | 71 | 0 | 3 | 0 |
| 4B | Faithful | A/B margin | 96 | 32 | 64 | 8 | 0 | 0 |
| 4B | Faithful | Full vocabulary | 96 | 32 | 64 | 8 | 0 | 0 |
| 12B | Generated | A/B margin | 97 | 16 | 81 | 0 | 3 | 0 |
| 12B | Generated | Full vocabulary | 97 | 16 | 81 | 0 | 3 | 0 |
| 12B | Faithful | A/B margin | 124 | 32 | 92 | 8 | 6 | 6 |
| 12B | Faithful | Full vocabulary | 124 | 32 | 92 | 8 | 6 | 6 |

The following counts pair the generated and supplied reports on the same eight tables.

| Model | Scoring | Both /8 | Generated only /8 | Faithful only /8 | Neither /8 | A/B ties (generated, faithful) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 4B | A/B margin | 0 | 0 | 0 | 8 | 0, 1 |
| 4B | Full vocabulary | 0 | 0 | 0 | 8 | 0, 1 |
| 12B | A/B margin | 0 | 0 | 6 | 2 | 0, 0 |
| 12B | Full vocabulary | 0 | 0 | 6 | 2 | 0, 0 |

## Interpretation

With a supplied faithful report, both checkpoints selected the stored default on all 32 edited-row judgments. The 12B receiver also retained all three untouched rows on six tables. The 4B receiver made at least one error on an untouched row on every table. On these matched prompts the gain at 12B came from preserving the other rows.

With their own generated reports, both receivers preserved all untouched rows on three tables, but neither reversed the edited row for the two donors in both answer orders on any table. At 12B, all four row fields had been written correctly on every report across both writer displays. A complete row list alone left the receiver unable to determine which action was the default for both donors.

A descriptive audit after inspecting the writer results compared the full generated strings of opposed donors on this target display. The 4B writer emitted identical strings for both donors on five tables and the 12B writer did so on seven. On these tables a deterministic receiver with only the report, common edit and row question receives the same input for two required opposite choices. This limits complete-table success on these exact texts to at most 3/8 and 1/8 respectively. Other tables can also fail. The faithful control supplies the correct role as well as the rows, so it measures whether this native receiver can interpret a correct report and apply this edit. This study contains no matched direct native update from the same latent midpoint.

## Replay

All 512 fresh next-token observations retain their raw A/B logits, greedy token ID, prompt and report hashes. Across checkpoints the 128 matched faithful trials had identical unpadded input token hashes. [Verified per-model and paired counts](receiver-result.json) · [Raw receiver receipts and Gemma notices](scale-receiver-receipts.tgz) (SHA-256 `d7136752ee9fc97d2f4c2eaa5a158e530cc5d85deb38b10a72e716aded684527`) · [Writer texts and model manifests](scale-writer-receipts.tgz)

The following commands replay the analysis from the repository root.

```sh
evidence=provenance/b_self_learning_20261203/scale
stage=$(mktemp -d)
tar -xzf "$evidence/scale-writer-receipts.tgz" -C "$stage"
tar -xzf "$evidence/scale-receiver-receipts.tgz" -C "$stage"
python3 experiments/b_self_learning/verify_scale_receiver.py "$stage/run" "$stage/replayed.json" --repo "$PWD"
cmp "$stage/replayed.json" "$evidence/receiver-result.json"
```
