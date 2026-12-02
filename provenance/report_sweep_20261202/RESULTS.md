# Verbalizing the same frozen Gemma 2 9B midpoint

None of the six report prompts supported both donor defaults across every source order and display of any table. Without candidate spellings, all four prompts produced zero reports naming either action. With candidate spellings, every generation gave a valid action name; 173 of 384 sources yielded the correct name under both candidate orders. Even ideal, gold-generated reports led the frozen final reader to select a single action within each menu for every source. These results isolate a downstream format-compatibility problem in addition to the uncued writer's lexical retrieval failure.

Can a change to the report prompt preserve a policy's stored default through subsequent re-encoding and a second update? In each comparison the writer received the identical eight-position KV cache after removal of the original text. Only the prompt used to elicit the report changed. Gemma generated freely; all reports, including those that reached the 128-token limit, were re-encoded verbatim. The original frozen edit changed ON/ON to the stored default. The original frozen external reader received the resulting cache and the known action menu.

## A common panel for all six arms

Each arm contains 384 presentations across all 24 balanced four-row tables in four known menus (six assignments per menu). Each table has four row displays with distinct first addresses, two opposed donors and both orders of the default and alternative clauses. The source names each action three times. With six arms the sweep generated 2,304 primary reports. There are 96 table/display groups and 24 distinct semantic tables. The four donor/order observations per group and the four displays per table are repeated measurements. The 24-table unit requires all 16 judgments to be correct. No model or reader weights were updated.

## From report to choice

| Report prompt | Any menu name in report /384 | Explicit default correct /384 | Reader correct /384 | Reader: both donors, both source orders /96 groups | Reader: all displays /24 tables | Reached EOS or end of turn /384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original short narrative | 0 | 0 | 186 | 2 | 0 | 99 |
| Default name alone | 0 | 0 | 192 | 0 | 0 | 384 |
| Alternative and default fields | 0 | 0 | 196 | 1 | 0 | 0 |
| Four row fields and default | 0 | 0 | 190 | 3 | 0 | 0 |
| Name alone, menu in stored order | 384 | 200 | 192 | 0 | 0 | 384 |
| Name alone, menu in reversed order | 384 | 191 | 192 | 0 | 0 | 384 |

For the one-name prompts, explicit correctness requires that the output consist of the named action, ignoring case and surrounding whitespace. For the field prompts it requires a single unambiguous Default line. The original narrative is scored by the same field parser, which can miss paraphrases. Exact whole-word presence of either action gives a separate, more permissive measure. The final two prompts supply the candidate spellings to the writer. Their name-mention counts measure use of these supplied words.

### Did the report and the reader agree?

| Report prompt | Both report and reader correct /384 | Correct explicit report, reader wrong /384 | Only one of the two action names mentioned and it was the default /384 | Reader choice changed when given a real cache instead of the zero cache /384 |
| --- | ---: | ---: | ---: | ---: |
| Original short narrative | 0 | 0 | 0 | 110 |
| Default name alone | 0 | 0 | 0 | 0 |
| Alternative and default fields | 0 | 0 | 0 | 90 |
| Four row fields and default | 0 | 0 | 0 | 82 |
| Name alone, menu in stored order | 74 | 126 | 200 | 0 |
| Name alone, menu in reversed order | 48 | 143 | 191 | 0 |

Across both candidate-list orders, the explicit report was correct twice on 173/384 inputs and the final reader was correct twice on 192/384. Explicit reports followed the first-listed action in both orders on 1/384, the last-listed action on 44/384, and yielded an unparseable answer in at least one order on 0/384. The counts for complete tables across both candidate orders were 0/24 for explicit reports and 0/24 for the reader.

### Archived and additional presentations

| Report prompt | Reader correct, archived /56 | Reader correct, additional /328 | Both donors & source orders, archived /14 groups | Both donors & source orders, additional /82 groups |
| --- | ---: | ---: | ---: | ---: |
| Original short narrative | 25 | 161 | 0 | 2 |
| Default name alone | 28 | 164 | 0 | 0 |
| Alternative and default fields | 28 | 168 | 0 | 1 |
| Four row fields and default | 28 | 162 | 0 | 3 |
| Name alone, menu in stored order | 28 | 164 | 0 | 0 |
| Name alone, menu in reversed order | 28 | 164 | 0 | 0 |

All 56 archived narrative reports reproduced their tokens, re-encoded states and post-update states exactly. The 56 archived presentations were generated individually for every arm. All 328 additional presentations used identical batches of eight within menu for every arm. Four additional presentations (one per menu) were also run individually under all six prompts: 15/24 had identical text, tokens and stop; 15/24 had identical post-update tensors; 24/24 had the same frozen reader choice. This small calibration does not establish full scalar/batch parity.

## Ideal text and zero-cache controls

| Text fed to the original encoder and updater | Single defaults /384 | Complete display groups /96 | Complete tables /24 |
| --- | ---: | ---: | ---: |
| Correct default name | 192 | 0 | 0 |
| Correct alternative and default fields | 192 | 0 | 0 |
| Correct row and default fields | 192 | 0 | 0 |

The unchanged direct route answered 186/384 single defaults correctly and passed 0/96 display groups and 0/24 complete tables. The ideal texts are constructed from the correct policy. These controls calibrate how the frozen downstream path treats specific formats. Their results exclude the difficulty of generating a report from the midpoint. For prompt-only controls we removed all KV values, preserving cache shape and coordinates, and generated the same prompts before applying the same encoder, updater and reader. These diagnostic executions are outside the 2,304-arm count.

A post-hoc stage check repeated the 64 distinct ideal text encodings and applied the frozen first-stage reader immediately after re-encoding. All three ideal formats already scored 192/384 singles and 0/96 complete groups at that point. The encoded-state hashes matched the original control for all 1,152 indexed presentations. The direct-stage and post-edit readers have different coefficients, so these scores locate where this readout chain first fails; they do not establish that the representations contain no decodable role information. The two structured generation arms always reached the 128-token budget. The uncued name-only arm reached a natural stop on every presentation and still failed to emit either action name.

## Evidence and interpretation

Readers were fitted on support from the earlier study. Eight of the 24 physical assignments had appeared on that support in a different grammar. This sweep exhausts the balanced assignments of the four known menus and measures a development panel. Differences between its six arms are paired observations on that panel. Candidate-order counterbalancing distinguishes a choice that survives the hint's reversal from a preference for list position. These observations apply to one frozen model, report budget and downstream reader.

The immutable plan and panel builder are in experiments/report_sweep_20261202. The input panel was sealed at `58c1e2445eb13f92d01810c59277001b405f81c1`; the generation code was sealed at `ce0c5f2046c8ceeba97d6fdb6efdea219018c93b`. The independent CPU verifier loaded the stored BF16 states, reconstructed class distances, and recomputed the source-stratified and counterbalanced counts. The local run index contains every generated report and token sequence; the result file contains every final reader margin. Raw input and post-report tensors are retained on Furnace. Their file digests are listed in the raw-state manifest.

## Replay the text controls

From the repository root, extract the [text and score receipts](text-and-score-receipts.tgz) into an empty directory. The archive includes every primary report and token sequence, the reader margins, the control cells, and the original bank index. This standard-library Python check verifies the recorded text, state identifiers, and aggregate scores for all 3,456 control cells.

```sh
replay_dir=$(mktemp -d)
tar -xzf provenance/report_sweep_20261202/text-and-score-receipts.tgz -C "$replay_dir"
python3 experiments/report_sweep_20261202/verify_controls.py \
  --controls "$replay_dir/controls.json" --bank "$replay_dir/bank" --run "$replay_dir/run" \
  > "$replay_dir/replayed.json"
cmp "$replay_dir/replayed.json" "$replay_dir/control-verification.json"
```

The bank index preserves the original Furnace paths to the BF16 tensors because the run lineage binds the exact index bytes. The text verifier reads the index locally. Recomputing tensor fingerprints and reader margins from BF16 values requires the retained tensors listed in the [raw-state manifest](report-sweep-raw-sha256-20261202.txt).
