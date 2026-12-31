# Which answers can supervise the next edit?

Two policies prescribe the same actions in four situations. They differ in which action is the default. After an instruction to restore one row to its default, that row must give opposite answers across the two policies. The other three rows must stay unchanged. A *donor* is one of these policies.

These development studies follow the [v1.2.1 paper](../paper/working.md). Each entry links to the original protocol or results, including the failed checks. A table can contribute multiple displays, edits, questions and answer orders. Counts on those views do not represent independent tables. Compare methods within the same panel and use each study’s stated denominator.

[Which default survives an edit?](EDIT_EVIDENCE.md) · [日本語](EDIT_EVIDENCE.ja.md) — A reading of the results through study 33, a check of which answers the report makes available and a proposed control.

**A place to start.** [The four-update replication](../provenance/active_edit_20261217/REPLICATION.md) tests whether learned edits transfer to new tables. [The later selection analysis](../provenance/row_priority_20261220/CHOICE.md) asks whether the model’s own answers can help choose among several trained candidates. The first comparison was specified in advance. The second used existing results. A [prospective follow-up](../provenance/early_allocation_20261221/RESULTS.md) reserved a separate set of tables for scoring and tested whether to spend the next update on the candidate with the most consistent answers.

## Which self-generated labels can a writer use?

1. **[Do stable answers identify opposite policies?](../provenance/b_self_learning_20261203/native/RESULTS.md)** On 339 of 384 cached inputs the same name survived a change in candidate order. Whenever both donors were stable, they named the same action (159/159). None of the 96 table displays supplied a usable training pair.

2. **[Can a role bit learned from reports support the next edit?](../provenance/b_self_learning_20261203/STRUCTURED.md)** With the table and role cue visible, 34/48 tables supplied coherent labels. A student with a supplied row copier learned the two familiar cue words. Both selection methods passed 32/32 held-out assignments. Erasing or inverting the bit left 0/32.

3. **[Did the 9B writer keep what it learned?](../provenance/b_self_learning_20261203/RESULTS.md)** Starting from 17/32 complete tables on CPU, four updates reached 24 with disagreement selection and 26 with random selection. Unchanged totals on the first wave concealed losses on individual tables. Neither trajectory passed the retention criterion.

4. **[Does a larger writer recover both opposite defaults?](../provenance/b_self_learning_20261203/scale/RESULTS.md)** On eight tables the 12B writer copied 128/128 row fields but recovered the pair of opposite defaults on 0/16 displays. The 4B writer copied 108/128 and recovered 1/16. Supplying a correct report restored the edited row on 8/8 tables at both sizes.

## What survives a compact state?

5. **[Did matching teacher logits preserve the choice?](../provenance/relay_distillation_20261203/RESULTS.md)** Positive-margin answers fell from 747 to 500 of 1,536 on four fitting tables. Ties rose from 37 to 542. The trained relay’s divergence from the teacher fell, but equal probabilities scored slightly better still.

6. **[Was the margin loss confined to the first four tables?](../provenance/relay_expansion_20261204/RESULTS.md)** On the other 12 fitting tables, correct choices fell from 2,251 to 1,410 of 4,608. Across all 16 tables the learned relay reversed 0/512 donor pairs in fitted order and 1/512 in reverse order. That one success disappeared when the answer labels swapped.

7. **[Did training on the difference between donors recover their choices?](../provenance/paired_relay_20261204/RESULTS.md)** Both objectives trained on the same eligible pairs for 64 more updates. With the paired loss, margins moved in the expected direction in both answer orders on 10/256 units in fitted order. Correct reversal still scored 0/256 in each display.

8. **[When did display order start to matter?](../provenance/role_stages_20261204/RESULTS.md)** A separate probe for each stage recovered both defaults in both clause orders on 23/32 units immediately after compression and 12/32 with the display reversed. After targeted edits the counts were 77/128 and 45/128. None of the three stages met the registered criterion.

9. **[Which part of the role did the probe miss?](../provenance/factor_default_20261204/RESULTS.md)** The final clause’s role was correct in 1,536/1,536 states. All 444 composition errors involved the final action name. After edits, factoring raised the strict score from 77 to 96 of 128 in the fitted display and changed 45 to 44 in reverse.

## Can the same state be read across row orders?

10. **[Was the last table row driving the name error?](../provenance/row_order_20261204/RESULTS.md)** Swapping the last row changed the probe’s answer on 173/6,144 exchanges that kept its action name and 2,820/12,288 that changed it. The largest differences involved the first position. All 16 tables contributed to both conditions.

11. **[Did targeting the front swap beat random partners?](../provenance/front_pair_20261204/RESULTS.md)** On 1,024 strict swap pairs the previous single-display probe passed 22. Four displays gave 1,008–1,021 with targeted swaps and 995–1,021 with random partners over eight draws. The targeted advantage missed both prespecified thresholds.

## When must the report remain available?

12. **[Could the 9B model write and then use the role?](../provenance/report_boundary_20261205/RESULTS.md)** The external probe read all 128 selected states, but the model emitted an action name in 0/256 reports. A supplied correct report supported 118/256 complete edits when retained in full and 0/256 when compressed to eight positions.

13. **[When did the model need the report?](../provenance/cut_timing_20261205/RESULTS.md)** With the original embeddings, 94/128 pairs reversed correctly when the report remained visible at both stages. Of those, 92 failed under either single-stage exposure. Restoring the report just before the question preserved the other rows in 108/128 pairs but reversed only 2/128.

## Can an edit be moved to a different row?

For these exchanges we can compute two edits independently on the same table. We take part of one edit’s internal state and put it into the other just before asking about the rows. A *direction* specifies the original edit and the destination. A complete move requires restoring the old row, setting the new one to the donor’s default and preserving the other two. Checking four rows for two donors in both answer orders gives 16 judgments. Later studies restrict evaluation to cases where both edits first work on their own. That screening uses the answer key.

14. **[Whose default did the edited row follow?](../provenance/cross_donor_20261208/RESULTS.md)** Among 75 pairs that passed intact, swapping reports just before the question preserved the other three rows on all 75. The target followed the edit-time donor on 21, the question-time donor on two and its original action on 37. In two more pairs both donors took the other action. In 13, the answer depended on option order.

15. **[Did the last eight positions carry the edit to a new row?](../provenance/edit_tail_20261208/RESULTS.md)** Across 63 exchanges based on the 21 edit-following pairs, none moved the complete edit. The original edit survived 48 times. The other two rows stayed correct in all 63.

16. **[Could the row address undo the old edit and install the new one?](../provenance/address_token_20261208/RESULTS.md)** On 16 directions whose endpoints both worked alone, the address tokens restored the original row on 13. Adding the last eight positions raised this to 14. Neither condition installed the new default in both answer orders on any direction.

17. **[Did a neighboring word help install the new default?](../provenance/instruction_word_20261208/RESULTS.md)** Complete transfers rose from 0/16 with the address alone to 2/16 with `row` and 1/16 with `default`. Both successes with `row` ended at OFF/ON on the same ribbon table.

18. **[Did the instruction-word result extend to new destinations?](../provenance/word_transfer_20261208/RESULTS.md)** Only eight directed moves on five tables had two working endpoints. Each restored the old row and preserved the two untouched rows. None installed the destination default across answer orders with any of the three exchanges.

19. **[Did transfer depend on the direction?](../provenance/reverse_transfer_20261212/RESULTS.md)** Reversing the six qualified moves that originally started at OFF/ON gave 1/6 complete transfers with address tokens alone and 2/6 for each extra word. The additional successes came from different tables, flags for `row` and pens for `default`.

## How much should the model learn from a successful edit?

20. **[Would learning the copy strength move the edit?](../provenance/edit_learning_20261212/RESULTS.md)** On 26 qualified directions across seven new tables, exact transfers rose from 7 with plain copying to 21 after 16 updates of 336 gains. The registered endpoint broke one original-row check. The intermediate four-update checkpoint reached 23/26 and kept all original and untouched rows.

21. **[Did the saved four-update checkpoint replicate?](../provenance/active_edit_20261217/REPLICATION.md)** On 46 prespecified directions from 17 of 96 new tables, complete transfers rose from 13 to 41. All 13 prior successes survived and all 46 directions preserved the three other rows. This replication passed its registered criterion.

## Which answers should determine the training set?

22. **[Did prioritizing answer-order disagreement improve learning?](../provenance/active_edit_20261217/RESULTS.md)** Across 36 fits on two pools, active selection gained slightly over uniform sampling on the same 92 directions. Matching random samples by origin and destination did better in both pools. The registered selection criterion failed.

23. **[Were failures with two stable, identical answers better training examples?](../provenance/donor_selection_20261217/RESULTS.md)** On 224 directions, prioritizing identical answers averaged 182.29 complete transfers against 177.42 for uniform sampling. Random sampling with matched move counts reached 181.83. New retention failures increased from 1.54 to 3.13 compared with uniform sampling.

24. **[Does training in both directions protect earlier rows?](../provenance/reciprocal_selection_20261218/RESULTS.md)** With same-answer prioritization, reciprocal training reduced ON/OFF retention failures from 32 to 20 across draws. Within reciprocal training, prioritization and random selection averaged 222.25 and 221.67 complete transfers on 278 directions. There were eight wins, eight ties and eight losses.

25. **[Were the most persistently confused pairs better training examples?](../provenance/double_selection_20261218/RESULTS.md)** On 314 directions the two-direction priority rule averaged 250.29 complete transfers, below both uniform sampling (254.25) and prioritizing a failure in at least one direction (254.13). Copying passed 95. All six registered pool-by-control comparisons failed.

26. **[Did a stable reverse move identify better examples?](../provenance/reverse_selection_20261219/RESULTS.md)** On 306 directions, reverse-stability priority averaged 248.42 complete transfers versus 247.25 with uniform sampling and 248.83 with the earlier rule. A separate retrospective comparison detected all 1,064 new preservation failures across five studies. They came from 44 distinct directions.

27. **[Could the answers help choose which fit to keep?](../provenance/row_priority_20261220/RESULTS.md)** On 332 directions, uniform weighting averaged 268.17 complete transfers against 267.88 with each table’s own priorities and 267.79 with exchanged priorities. Only one of six registered contrasts passed. A later analysis used relationships among answers on one panel to choose a whole fit for another.

## What can the model check for itself?

Suppose the two donors give the same answer on the edited row. At least one must be wrong because their defaults are opposite. If they disagree on a protected row, at least one must again be wrong. The [four-row check](../provenance/row_priority_20261220/CHOICE.md) also flags ties and instability when A and B exchange places. Consistent answers can still be wrong. Across six archives, the check caught 27,903 of 27,948 failed transfers. The 45 misses were repeated observations of two directions where both donors made the same mistake on the row to restore.

We then used these relations to select one **whole fitted candidate** on one set of tables and scored it on a second set. Both panels were already known to the analysts. Each candidate used four updates on six reciprocal training pairs. The selector saw only the pattern of answers, the pairing and which row should change. The comparison averages eight candidate triplets, with uniform choice among tied candidates.

| Inspection → scoring | Scored directions | Uniform choice among three | Selected by answers | Difference in new retention failures |
| --- | ---: | ---: | ---: | ---: |
| Glen → Delta | 186 | 149.92 | 159.50 | 0 |
| Delta → Glen | 146 | 118.25 | 123.00 | +0.042 |

Both rows reuse the same fits. A control that matched how often each training pool was chosen reduced the gains to 4.94 and 2.44 complete directions. Selecting among three finished fits costs 12 updates plus inspection. This led to a [proposal](../provenance/row_priority_20261220/NEXT.md) to choose earlier and train only the selected candidate further.

## Can the first update tell us where to spend the fourth?

28. **[Can early inspection guide training?](../provenance/early_allocation_20261221/RESULTS.md)** We fixed both sets of choices on 188 inspection directions before opening the scoring panel. On 260 directions across 53 eligible scoring tables, early selection improved on uniform choice after the same exploration (145.375 versus 141.333 complete transfers). Spending all four updates on one candidate reached 191.125. Even choosing the best two-step candidate after seeing the scoring answers could reach only 146.125.

With twelve updates, selecting after all three candidates trained for four steps met both prespecified comparisons. The selected candidate averaged 196.500 complete transfers against 191.125 for uniform choice and 191.625 after matching how often each pool was chosen. The contrast was sensitive to a few preservation errors. All eligible scoring directions came from reports that stated the default last.

Choosing at step one and continuing the winner to step four used six updates and reached 198.875 complete transfers. The [six-update diagnostic](../provenance/early_allocation_20261221/CONTINUATION.md) was sensitive to how ties were resolved. The study did not test six updates on a single candidate. Each selection also cost 9,024 inspection judgments per draw. Only the selector operated without answer keys. Eligibility was checked against the keys.

## Can selection repay the two updates spent trying other candidates?

29. **[Six updates, three candidates or one?](../provenance/six_updates_20261222/RESULTS.md)** On 188 eligible moves across 46 new tables, trying three candidates for one step each and continuing one for three more averaged 154.000 complete transfers. Concentrating six updates on one uniformly chosen candidate reached 157.417. Concentration caused more new failures on the other three rows (1.125 versus 0.625 among 185 initially protected moves). Neither approach dominated. Against uniform continuation at the same depth, selection gained 1.667 complete transfers but also increased new losses. Averaging over tied minima reduced the gain to 0.042.

Even choosing after seeing the final scores, the best possible four-step destination count averaged 157.75, below 158.50 for concentration. All 6,561 whole-candidate assignments missed that criterion. The first-step check distinguished candidates solely by the destination. At scoring, new violations on protected rows detected 40 new losses across eight distinct moves, with no false alarms. Only two eligible moves had the default clause first.

The [eight-update diagnostic](../provenance/six_updates_20261222/CONTINUATION.md) continued the same winners for two more updates and improved complete transfers in all eight draws. Across all 24 candidates, those two updates increased complete transfers to ON/OFF and decreased them to OFF/ON. Only eight of 888 paired observations on these two rows switched which direction alone succeeded. The diagnostic has no eight-update concentration control. The selector also used 8,160 extra inspection judgments per draw. A [signed-zero mismatch](../provenance/six_updates_20261222/COPY.md) interrupted the initial screen before the draw. Preserving the source zero sign restored byte parity without replacing any table.

30. **[Can the first inspection pay for itself at eight updates?](../provenance/eight_updates_20261222/RESULTS.md)** On 214 eligible moves, trying three candidates for one update each and continuing one for five more averaged 173.688 complete moves. Concentrating all eight updates on one uniformly chosen candidate reached 175.167. Selection led on four draws and trailed on four. It caused fewer new retention failures on average (4.750 versus 7.125 among 210 originally protected moves), but this advantage disappeared on removing one noun. All 49 eligible tables stated the default last. Inspection cost an additional 9,600 judgments per draw.

Continuing a random candidate after the same exploration reached 175.333 with 4.583 new losses. The first-step rule therefore fell short even at equal depth. In a [hindsight enumeration](../provenance/eight_updates_20261222/CONTINUATION.md), 326 of 6,561 assignments met all four criteria against all three controls. None used only first-step minima. We measured the choices on the same panel and cannot use this enumeration as a selection result.

The new-disagreement check found 327 of 328 new retention failures across 19 distinct moves. In [one missed case](../provenance/eight_updates_20261222/POSTHOC.md), both donors switched to the same wrong answer on a protected row. A retrospective comparison with the previously unanimous answer caught this change. On the separate inspection panel, **none** of the 24 candidates had such a change after one update.

## When does an answer check predict further improvement?

31. **[One inspection after one or two updates](../provenance/inspection_timing_20261222/RESULTS.md)**. We trained two candidates for two updates each and gave one four more updates. With the candidates, inspection moves and eight-update budget held fixed, delaying the check changed seven of twelve choices. In all seven, the later choice both started ahead at step two and improved more over the next four updates. Across 274 eligible moves, the mean lead grew from 2.833 to 8.917 complete moves. The two-step check reached 234.333, compared with 225.417 for the one-step check, 229.542 for uniform continuation and 233.292 for concentrating all eight updates on one uniformly chosen batch.

**The joint criterion failed.** The later check chose Cedar in all twelve draws. It beat three controls and tied the control matching its pool frequencies. [Training exposure](../provenance/inspection_timing_20261222/ACQUISITION.md) differed across pools. Each inspection cost 12,160 judgments per draw. Concentration won on the second half of the scoring tables, and all eligible moves stated the default last.

[Concurrent detection and prediction](../provenance/inspection_timing_20261222/CONTINUATION.md) came apart. Comparing answers with the unanimous copy detected 66/66 new retention failures across just six distinct moves. Here every unanimous baseline on the protected rows was correct. In separate inspection data, fewer such changes at step two agreed with greater subsequent improvement in one draw, disagreed in six and tied in five. The broader relation check, which includes the target row, agreed in nine of twelve draws. Its constant pool choice leaves within-pool prediction open.

32. **[Can the answer check choose within a training pool?](../provenance/within_pool_20261224/RESULTS.md)** We matched the two batches in each draw on row assignment, clause order and directed move. They used disjoint nouns. At step two, the candidate with fewer violations on a separate inspection panel improved more over the next four updates in five of twelve draws. It tied once and improved less in six. Compared with uniform continuation, it repaired 20.5 more shared failures but lost 21.5 more shared successes in expectation. Two additional successes where the candidates started apart left a net lead of one complete move across the twelve draws.

On 320 moves from 90 eligible tables, mean complete moves were 261.833 for inspection at step one, 260.167 at step two, 260.083 for uniform continuation and 264.458 for concentrating all eight updates on one candidate. Even choosing a six-step candidate after seeing the results could reach only 262.750. Neither registered decision passed. Concentration also caused two new three-row failures across the 24 measured fits, both on the same move. Each inspection cost 12,352 extra judgments per draw. All eligible scoring moves stated the default last.

In a [post-result comparison](../provenance/within_pool_20261224/ROUNDTRIPS.md), both candidates at step two passed the same single direction between OFF/ON and ON/ON in 320 paired observations across 30 tables. The late choice and its alternative each repaired the missing direction 317 times. They finished with both directions correct 210 and 273 times, respectively. All 107 reversals for the selected candidate involved a failure at OFF/ON for the donor whose original action there already matched the default. These observations reuse tables and the subset was examined after scoring. [Protocol](../provenance/within_pool_20261224/PROTOCOL.md) · [Reproduction](../provenance/within_pool_20261224/REPLAY.md)

## Can a new direction be learned while its reverse still works?

33. **[Reweight the harder direction in each round trip](../provenance/reciprocal_loss_20261224/RESULTS.md)** We continued each of the same 24 fits from its two-update checkpoint for six more updates. One arm kept both directions equally weighted. The other gave the direction with higher training loss three quarters of the pair's weight, recomputed before each update. On [new noun spellings](../provenance/reciprocal_loss_20261224/SUPPORT.md), 363 round trips on 186 of 576 tables qualified. The default was stated last on 361. Each round trip was evaluated for all 24 fits.

Between OFF/ON and ON/ON, exactly one direction worked at step two in 1,157 observations. Both arms subsequently learned the missing direction in the **same 1,154**. With equal weights the original direction also worked at step eight in 945 of those observations. Reweighting raised this to 966. Of the net gain of 21, seven came from paths where the original direction also worked at step six and 14 from paths that recovered after a loss there. Neither arm missed any non-destination choice on this row pair at step eight.

**The full criterion failed.** Across all row pairs, complete round trips rose from 5,704 to 5,749 out of 8,712. On the 4,503 one-way starts, the number that learned the missing direction fell from 3,044 to 3,030. Of 17,232 directions with all three other rows correct under direct copy, 80 lost that protection under equal weighting and 81 under reweighting. In the one-way cohort, the net increase of ten complete round trips at step eight combined one fewer case with the original direction intact at step six and eleven more recoveries. At step six the pooled counts met the inequalities. Neither panel did so alone. The endpoint was fixed at eight. A separate replay of the 107 previously identified reversals raised complete round trips at step eight from 42 to 54. This outcome-selected subset did not enter the primary counts. [Protocol](../provenance/reciprocal_loss_20261224/PROTOCOL.md) · [Training](../provenance/reciprocal_loss_20261224/TRAINING.md) · [Exploratory comparison of starting rows](../provenance/reciprocal_loss_20261224/ORIGINS.md) · [Reproduction](../provenance/reciprocal_loss_20261224/REPLAY.md)

## Which default does an edited state carry?

34. **[Change the editor, the supplier and the visible report independently](../provenance/role_sources_20261226/RESULTS.md)**. We kept both the full panel of 2,304 directions and the 114 whose endpoints passed the intact screen. With four rows visible and neither role sentence present, switching the supplier of four cache positions reversed both people's destination answers and preserved their other rows in 69 directions with copy and 954 with the saved four-update coefficients. Protection alone fell from 2,153 to 2,114. The supplier had already edited the destination. Across both the original and complementary tables, 115 directions passed with the saved coefficients. Only seven nouns contributed a pass. Requiring both clause orders left 33 of 1,152 matched moves across six nouns. [Counts for all 16 nouns and the state-only control](../provenance/role_sources_review_20261231/README.md)

Without a transplant, the model wrote four rows before the command. Joining them to the last 30 positions of a full edit just before the questions gave 287 of 768 units with identical correct reports and complete success only on the joint read. Two of 384 complementary pairs also passed when we swapped the reports both ways. Neither passed at both clause orders. Protection declined against text alone, and the direct and verbal eight-position routes both scored zero. [Three sources](../provenance/role_sources_20261226/EXCHANGE.md) · [Generated reports](../provenance/role_sources_20261226/REPORTS.md) · [Same examples](../provenance/role_sources_20261226/EXAMPLES.md) · [Reproduction](../provenance/role_sources_20261226/REPLAY.md)

## Which order should the model use to write and to read?

35. **[Change the first requested row](../provenance/row_order_20261226/RESULTS.md)** · [日本語](../provenance/row_order_20261226/RESULTS.ja.md). All 58 earlier wrong reports included ON/OFF, which was also first. When the stored and requested order rotated together, all 203 incorrect reports across the four rotations had a wrong first line. A new request kept the stored order fixed and began one line later.

On eight new nouns crossed with six pairs of names, exact four-report sets rose from 90 to 275 of 288. With the last 30 positions of a full edit, both internal origins and both visible tables had to work in both answer orders. Original reports passed 12 of 1,152 tests, the later request read verbatim passed 24, and putting its lines back in the original order passed 98. Correct supplied rows in that order passed 102. Of 87 new passes, 77 already had every destination answer right. Destination-only success fell from 117 to 114. Of 589,824 scheduled judgments, 280,800 were measured and 309,024 reused a read for an identical input and operation. [Reading budget and literal writing checks](../provenance/row_order_review_20261231/README.md) The prespecified choice between two reports missed its writing criterion and added one complete exchange over restoring the order alone. All weights stayed frozen.

[Why the first line failed](../provenance/row_order_20261226/WRITER.md) · [Shared display and its limits](../provenance/row_order_20261226/READER.md) · [New words and failed checks](../provenance/row_order_20261226/NEW_WRITING.md) · [Reproduction](../provenance/row_order_20261226/REPLAY.md)

36. **[Cross stored and displayed row orders](../provenance/stored_start_20261227/RESULTS.md)** · [日本語](../provenance/stored_start_20261227/RESULTS.ja.md). With correct supplied reports, putting the edited row first at question time increased following of the visible table by 23.5 percentage points. The effect of storing that row first was smaller and changed sign across addresses. On the original 252 failures, changing both starts to OFF/ON recovered 12 full exchanges but lost protection on 35.

At the original storage order, putting ON/OFF second only when editing it gave six new passes and 17 more protected pairs on balance. Across three other stored starts, reading each report in its stored order reduced complete exchanges from 143 to 84 of 3,456 against fixed ON/OFF. In a separate replay, using one clause order to choose a display for the other gave 273 complete exchanges in 4,608 cases. Matching gave 182 and fixed ON/OFF gave 241. This required 272,432 inspections, with no training and no independent sample.

Five of the six gains came from 42 pairs that previously answered the edited row correctly on the original table and failed on its complement. All 42 retained the other three rows. The edited row passed with the original table in 14 of 42 pairs and with the complement in 18. Only five passed both. In the [retrospective check for training candidates](../provenance/stored_start_20261227/NEXT.md), 27 of 30 extra selections across all orders were already correct on the complement and wrong on the starting table. A disagreement can flag a pair while leaving the direction of correction unresolved.

[Writing errors and an exploratory repair](../provenance/stored_start_20261227/WRITING.md) · [Checks and missed errors](../provenance/stored_start_20261227/CHECKS.md) · [Limits of changing order](../provenance/stored_start_20261227/REACH.md) · [Reproduction](../provenance/stored_start_20261227/REPLAY.md)
