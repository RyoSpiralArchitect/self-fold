# Can eight learned positions retain a policy for its next edit?

Two donors have the same four initial actions and opposite defaults. The initial questions cannot distinguish them. Each training source or supplied faithful report was therefore captured once and used for all five possible instructions: keep the table, or set one of the four rows to its donor's default. The intact Gemma 2 9B IT model supplies A/B logits for these decisions. The student uses the same frozen weights and an eight-position cache. Only 28,672 embedding offsets are trainable. [Protocol and budgets](PROTOCOL.md)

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
