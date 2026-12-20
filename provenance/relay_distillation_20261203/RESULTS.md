# Can eight learned positions retain a policy for its next edit?

Two donors have the same four initial actions and opposite defaults. The initial questions cannot distinguish them. Each training source or supplied faithful report was therefore captured once and used for all five possible instructions: keep the table, or set one of the four rows to its donor's default. The intact Gemma 2 9B IT model supplies A/B logits for these decisions. The student uses the same frozen weights and an eight-position cache. Only 28,672 embedding offsets are trainable. [Protocol and budgets](PROTOCOL.md)

All 64 updates were completed. On the four fitting tables the eight-position student reduced its divergence from the teacher but selected the correct action less often under the registered positive-margin rule. A constant 50:50 prediction gave a slightly lower divergence on this panel. We found no address at which both opposed donors were correctly distinguished across clause and answer orders on any complete table.

## What the teacher can demonstrate

| Input on four development tables | Initial /128 | No-op /128 | Edited row /128 | Untouched rows /384 | All /768 | All 192 decisions on a table /4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Policy description | 121 | 121 | 128 | 375 | 745 | 1 |
| Faithful report | 128 | 127 | 127 | 379 | 761 | 1 |

All four target addresses met the required opposed-donor reversal floor in both forms. Yet the form-specific strict successes occurred on different tables. In all, 29 of the 30 incorrect A/B choices involved the initial table, the no-op, or a row the edit should have left untouched. On this development panel a high average and successful target reversal did not supply three common error-free tables. The resulting phase decision permits a fitting diagnostic. The 16 final assignments remain sealed. [Calibrated teacher, table identities and replay](teacher/RESULTS.md)

## Can the student receive a learning signal through both cuts?

At zero offsets we matched the archived 9B cache bytes and both A/B logits at capture and after one edit of a fixed training donor, using eight row questions at each stage. Each layer retained eight physical positions after each cut. Differentiating a two-question post-edit imitation loss gave a gradient of norm 0.0470 on the first layer's initially retained keys and 14.394 on the shared offsets. All backbone and attached writer parameters stayed frozen. This qualifies the learning path on the test input. The separate fitting comparison measures what the offsets actually learn. [Real-model boundary and gradient receipt](zero_offset_qualification/result.json)

## Are the two fitting requirements compatible?

On the four prespecified fitting tables the intact teacher answered 692/768 questions correctly from descriptions and 730/768 from supplied reports. Each form had zero strict tables. The fitting screen requires the student to be correct on the same three entire tables and to match at least 95% of the teacher's non-tied signs in each form. We checked all four possible triples after the full fitting-teacher observations were sealed. In the easiest triple for descriptions, gold answers require correcting 47 non-tied teacher errors. The agreement criterion permits at most 38 disagreements among 767 non-tied questions. Even a reader that could assign each answer independently reaches at most 720/767 (93.87%) on descriptions while satisfying the three-table condition. This upper bound applies to the conjunction of these two criteria on this panel. Movement in teacher imitation, true choices and opposed reversals still answers distinct questions about the learned offsets. [Compatibility computation](../../experiments/relay_distillation/fit_compatibility.py)


## What changed after 64 updates?

The student saw 2,560 binary teacher distributions over 16 tables, with both donors represented in every update. We compared the full teacher, the initial relay and the final relay on the very same 1,536 questions from four fitting tables. All 4,608 raw judgments refer to the same physical assignments, edits and answer orders. The network received only its retained state, the public edit and the row question after the source cut. [Training endpoint, actual inputs and replay](training/REPLAY.md) · [Complete fitting evaluation](fitting/RESULTS.md)

| Measurement on the four fitting tables | Full teacher | Initial relay | Step-64 relay |
| --- | ---: | ---: | ---: |
| Correct A/B sign, policy descriptions /768 | 692 | 371 | 245 |
| Correct A/B sign, supplied reports /768 | 730 | 376 | 255 |
| Correct edited-row answers, both forms /256 | 207 | 121 | 81 |
| Correct untouched-row answers after a targeted edit /768 | 732 | 372 | 234 |
| A and B exactly tied /1,536 | 1 | 37 | 542 |
| Correct first token across the full vocabulary /1,536 | 1,421 | 403 | 658 |
| Strict tables common to both forms /4 | 0 | 0 | 0 |

On the 640 questions whose exact training cells had supplied a target, formal sign accuracy fell from 306 to 204. On the 896 other questions about the same trained states it fell from 441 to 296. For each target address both relays had zero tables with all the required donor reversals. Splitting these questions by exposure helps distinguish two kinds of fitting performance. Neither subset estimates transfer to unseen physical tables.

The model became more likely to begin with an A or B token (809 to 1,320 of 1,536). Its median absolute A/B logit difference fell from 1.125 to 0.125. With ties excluded, the proportion of correct signs was 747/1,499 before learning and 500/994 afterward. With ties counted as failures, as specified in advance, the denominators stay at 1,536 and the fall in positive-margin choices is visible. Giving each of the four kinds of decision the same weight as in training, binary KL from the teacher fell from 0.95654 to 0.65379 nats. Giving A and B probability 0.5 on every question yields 0.65060. Weighting each question equally gives the same ordering (0.93854, 0.65862 and 0.65593). The nearer fit to the teacher's scores thus offered no evidence that the two donors' decisions had become distinguishable. [Paired logit and constant-prediction audit](margin_audit/RESULTS.md)

## Implications for a subsequent study

A source-visible writer improved on several tables after only two updates, and a 12B receiver often executed the edit when given the correct report. In this compact-state run, learning to produce an answer token and reducing binary KL went together with weaker margins between the candidate actions. Generating a report from that state would not yet measure a cost attributable to verbalization.

A next development test could hold the checkpoint, 64-update budget and data split fixed and compare independent A/B distillation with a loss computed on the two donors together. At each edited target the recipient must give the donors opposite, correct actions in both A/B orders while leaving the other three rows intact. Before fitting, check which donor pairs the teacher itself gets right and whether the imitation and formal criteria are jointly attainable. Retain the complete panel for scoring and use a fresh development split if the task or gate changes. Whether this supervision helps the eight positions carry the default remains open.
