# Can a model's reports supply the missing role bit?

Two prompts asked the same frozen Gemma 2 9B cache to name the default, listing the same two candidate names in opposite orders. On 339/384 source presentations the two answers agreed. Only 173/339 agreements (51.0%) named the true default. Agreement survived changes in the list and often the clause order, yet it never supplied two different, stable names for opposed policies on the same four rows.

This is a new CPU analysis of recorded model outputs. Each B branch started from the same eight-position cache as its direct counterpart. Gemma wrote its report, the host re-encoded its words and applied the common instruction to set ON/ON to the stored default. The archived margin came from an external frozen reader of that updated state. No new Gemma generations or weight updates were run. The [analysis plan](../../../experiments/b_self_learning/NATIVE_PLAN.md) was committed at `97cbd2d04f52bcaedf7e507edf605502a2509617` before computing the new intersections. The six original prompt results on this panel were already public. [Archived same-midpoint experiment](../../report_sweep_20261202/RESULTS.md)

## Where agreement stopped

There were 24 known physical tables, each in four row displays, with two donors and two source clause orders. In 159/192 matched pairs, both donors had a name that survived reversing the candidate list. In all 159, the two donors gave **the same** name. Across whole table/display groups, 72/96 had consensuses for both donors in both clause orders and retained them when the clauses were swapped. None of these 72 exchanged names under donor substitution. The stable name therefore could not label which of the two opposed roles to use. The single-prompt replies did change names for 20/192 donor pairs in one listing order and 1/192 in the other.

| Complement-group partition | Cache presentations | Candidate orders agree | Correct among agreements | Both donors stable across clauses | Admissible opposed groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 128 | 110 | 57 | 24/32 | 0/32 |
| Acquisition | 128 | 113 | 57 | 23/32 | 0/32 |
| Held out of fitting | 128 | 116 | 59 | 25/32 | 0/32 |

The protocol stopped before the first reader update. The archive supplies no qualifying self-labels for either acquisition strategy. There is consequently no active-versus-random or retention estimate. For reference, on the eight held-out tables the unchanged external narrative reader recovered 58/128 single defaults, 8/64 opposed pairs, 1/32 complete display groups and 0/8 complete tables. No truth label entered acquisition or training.

## Which report routes made opposites identical?

For each row display and clause order, we compared the two opposed donors' exact emitted strings, cache fingerprints after re-encoding, and fingerprints after the edit. Each fingerprint covers the rotary position, dtype, shape and BF16 bytes of all key and value tensors. For every prompt in the table, the same pairs collided at all three stages. The capture code reused the re-encoding and update for an identical report string. The observed donor pairs that emitted identical words therefore also shared that stored computation. The bound counts tables with at least one opposed pair sharing a post-edit input. For such a pair any deterministic reader given only the updated state and common menu must return the same prediction twice, while the two required defaults differ. Each strict table requires all eight donor pairs to pass.

| Information available to the receiver | Opposed pairs with identical post-edit input /192 | Maximum possible strict tables /24 |
| --- | ---: | ---: |
| Short narrative | 6 | 18 |
| Default name, no candidate hint | 93 | 0 |
| Two role fields | 15 | 11 |
| Four rows and the default | 4 | 20 |
| Name with candidates in stored order | 172 | 0 |
| Name with candidates in reversed order | 191 | 0 |
| Both candidate queries' states together | 171 | 0 |

The value 171 counts pairs for which both updated states, considered as an ordered tuple, matched across donors. At least one such collision occurred on **every** physical table. Replacing the receiver with a more capable deterministic reader of these same inputs can therefore recover at most 0/24 complete tables for this two-query channel. Collision-free pairs can still be unreadable. For example, the narrative channel leaves room for at most 18 complete tables and its original reader recovered zero. As a descriptive check, the initial source-cache and direct post-edit fingerprints differed in all 192 opposed pairs, even though the direct reader gave the same choice within 178 pairs. These bounds concern the recorded channels, edit and panel. They allow the writer or the information it emits to change in a future study.

## Replay

From the repository root, run the following standard-library program and compare the complete receipt. It verifies the v1.2.1 Git blob and archive SHA-256, the internal capture and scoring hashes, equality of all 2,304 decoder input fingerprints with their bank source, and the 2,304 post-edit fingerprints against the scoring receipts. An independent recount from the raw report texts reproduced 159 identical agreements and the 171 two-query collisions. As a local spot check of the underlying tensor payloads, 56 historical sources and their direct and narrative post-edit states were rehashed from retained BF16 arrays (168 files); the remaining stages use the original verified archive. The primary training fit and both proposed acquisition fits all remained unrun.

```sh
python3 experiments/b_self_learning/native.py \
  provenance/report_sweep_20261202/text-and-score-receipts.tgz /tmp/b-native-self-labels.json
cmp /tmp/b-native-self-labels.json provenance/b_self_learning_20261203/native/result.json
```

[Complete scores, split IDs and per-stage colliding pair IDs](result.json)
