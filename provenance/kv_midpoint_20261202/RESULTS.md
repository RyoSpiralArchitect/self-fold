# Two continuations from the same Gemma 2 9B cache

Can a second edit use a policy once the original four-row table has disappeared? Each source states its four switch-to-action assignments and its stored default. Its opposed donor changes only the default. The new instruction changes a single row (ON/ON) to the stored default. Correct use of the donor therefore requires changing the answer for that row while preserving the other three rows.

Gemma read each source once. We removed its entire prefix and saved the keys and values for the same eight fixed relay-token positions in all 42 layers. One such BF16 state occupies 2,752,512 bytes. The raw- and language-route inputs reproduced the same bytes for all 32 final donors. The language route generated a free report, encoded only its text with the same relay and then received the same question-free update as the direct route. The updater produced a second eight-position cache. A frozen Gemma reader received only the new cache, a question and the two action names. Pre-edit row probes used the first cache. The source-text control preserved the original prefix through the same update. The report-text control preserved the entire generated report. The fixed report prompt lists the four row addresses, and the update always names ON/ON. These are public task constants. No table-specific binding, donor label or default name enters either instruction. This clarifies the wording about row addresses in the sealed plan.

## Native decisions on unseen tables

The original paired writer and its active one-step descendant each gave 63/128 correct development choices, zero complete tables and zero complete edited-address reversals on four development tables. The sealed tiebreak selected the writer at zero additional updates. Sixteen fresh tables used four further menus and four display orders absent from this development panel. Each table unit requires both donors to answer all four questions in both A/B orders before and after the edit (32 choices).

| Input | Pre-edit rows /256 | Edited row /64 | Untouched rows /192 | Correct choices /512 | Edited row, both donors and orders /16 | Complete tables /16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original text retained | 250 | 64 | 187 | 501 | 16 | 12 |
| Direct raw cache (L) | 129 | 32 | 96 | 257 | 0 | 0 |
| Free report re-encoded (B) | 127 | 31 | 96 | 254 | 0 | 0 |
| Zero cache | 120 | 32 | 92 | 244 | 0 | 0 |
| Generated report retained in full | 125 | 31 | 95 | 251 | 0 | 0 |

The table uses forced next-token A/B comparisons with ties counted as failures. Full-vocabulary top-token scores were 501, 102, 133, 136 and 85, in table order. The source-text control met the minimum 12 complete tables and 14 correct edited-address reversals. The direct and language routes each missed both floors. They had no discordant strict tables. The native comparison cannot estimate the cost of verbalization relative to a successfully used raw state.

Free generation produced 31 distinct reports across 32 donors. Thirteen reached EOS or end of turn, and nineteen used their full 128-token allowance. All reports were scored. Whole-word, case-insensitive matching found the supplied action names in zero reports. Keeping each generated report available in full yielded 251/512. At the edited address the median change in signed A-minus-B margin for a donor exchange was 0 on the raw path, −0.125 on the language path and +18.03125 with the source retained (32 order-specific exchanges per path).

## Evidence

The primary code and panel were sealed at `a78b4bd6f30305378590810937e3827762ea86c6`. The standalone verifier rederived the gold from the policy cells, reconstructed the original BF16 fingerprints, checked both fork inputs against each stored midpoint and recomputed the five route totals, development selection and paired comparison. The archived 2B experiment in the neighboring original2 directory uses the earlier learned eight-row residual workspace. It has different semantics, dimensionality and score denominators from the 9B cache experiment.

## Which action can an external reader recover from the same fork?

The native comparison left an upstream question open. Does the frozen cache contain enough information to distinguish the two defaults when the action menu is supplied? We used the previous 16 final tables as labeled support and fixed the external readout before acquiring 16 further tables. For each of four familiar menus we used four new row assignments and four previously unused display orders. Each donor was classified on its own by distance to the two support class means. Each stage used its own direct-path means. The direct and language routes shared exactly the same post-edit means and the same Gemma update. There were no new model updates.

| State read by the external classifier | Correct single defaults /32 | Both opposed defaults /16 | Complete pairs in each menu /4 |
| --- | ---: | ---: | --- |
| Eight positions immediately after reading the policy | 25 | 12 | 3, 3, 3, 3 |
| Eight positions after the direct native update | 27 | 12 | 2, 3, 3, 4 |
| Eight positions after verbalization, re-encoding and the same update | 17 | 2 | 1, 1, 0, 0 |

On one table both second-stage routes yielded both defaults, on eleven only the direct path did, on one only the language path did, and on three neither did. Giving the reader the same average tensor for both donors produced zero complete pairs in every condition. The prespecified role criterion required 14/16 complete pairs with at least 3/4 in each menu. The direct path reached 12/16 at both stages.

The default can often be recovered by a supplied-menu reader through the direct update, even where the frozen native A/B readout failed its test on the preceding panel. This result concerns the identity of one action, on a grammar that explicitly names the default last. Sensitivity to the last action token or its frequency can explain part of the effect. The language-derived states were evaluated with centroids trained on direct states; they may encode the default differently. We have yet to demonstrate a source-free native edit that changes just one row while keeping the other three correct.

The next discriminating test would name both actions equally often, independently reverse the order in which the default and alternative are mentioned, and freeze the reader before testing the new order. If the readout follows the default across this intervention, it would justify training a small interface from the raw state into Gemma's native action decision.

## Reproduction

The supplemental capture, choice of menus and assignments, and centroid rule were sealed at `f271088`. The run used the prior zero-step writer and the public Gemma 2 9B IT snapshot recorded in the manifest. Every one of the 32 support updates reproduced the post-edit raw hash in the previous run. All 32 new donor states passed through both branches from byte-identical copies. An independent verifier recomputed the three readouts as squared distances to class means. It checked the donor pairing, dataset split, full BF16 state hashes, per-menu counts and direct-versus-language comparison.

The local evidence folders are `raw` (native fork) and `roles` (new role probe). Run `python verify9.py raw` and `python verify_roles.py roles` from this directory with NumPy installed to verify the saved outputs on CPU.
