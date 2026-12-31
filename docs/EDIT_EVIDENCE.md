# Which default survives an edit?

[日本語](EDIT_EVIDENCE.ja.md) · [Study index](EXPERIMENTS_DECEMBER.md) · [Preprint v1.2.1](../paper/working.md)

*Development note after study 33. The last section preserves the original proposal.*

Since then, [study 34](../provenance/role_sources_20261226/RESULTS.md) separated the three sources of a default and tested self-written reports without a transplant. Changing [how the model wrote and read those reports](../provenance/row_order_20261226/RESULTS.md) mostly restored the three unedited answers. [Changing which row appeared first](../provenance/stored_start_20261227/RESULTS.md) exposed a remaining problem. The model could recover the edited answer on a replacement table while losing it on the original. Its own answers can flag a discrepancy, but deciding which answer to teach still needs a separate check.

Two walkers take the same route in each of four situations. For one, the river is the default. For the other, it is the alternative. Ask both to use their default in a particular situation and their answers must diverge there. What must pass from one computation to the next for both to answer correctly?

**A learned intervention moved the edit to new rows on held-out tables. The current test leaves several ways to identify the right action.** This matters for the [original question](PROTOCOL.md). We want to know what a state carries into its next update and what changes if we put that state into words.

## From a role bit to an edit that moves

In [section 3](../paper/working.md#3-learning-the-missing-role-from-the-next-choice) a controller could pass one bit alongside four action rows. Erasing it made the two walkers indistinguishable to the next editor. Correct final choices could still conceal mistakes. The control finished correctly on 36 of 36 sequences and was right throughout on only nine.

The [native 9B comparison](../paper/working.md#51-can-the-model-use-the-state-itself) began both routes at the same eight cache positions. Neither direct use nor writing and re-encoding a report reversed both donors' choices correctly on any of 16 tables. That result leaves the cost of verbalization unknown. [Fitting the eight positions](../provenance/relay_distillation_20261203/RESULTS.md) reduced divergence from the teacher while losing correct choices. In a [separate test](../provenance/report_boundary_20261205/RESULTS.md), keeping a supplied faithful report available yielded 118 complete edits out of 256. Compressing it to eight positions yielded zero.

The later experiments keep a report available. They compute two edits separately for the same walker, one at row *i* and one at row *j*. They transfer four positions from the second edit into the first, then ask about every row. The old row must return to its original action. Row *j* must now give the walker's default. The remaining rows must stay intact. A move passes only with 16 correct answers across two walkers, four rows and both A/B orders.

In the [four-update replication](../provenance/active_edit_20261217/REPLICATION.md), 17 of 96 tables supplied two independently successful edits. Only 46 of 2,304 possible directions qualified. Transfer on the remainder was unmeasured. Copying the four positions passed 13 of the 46. The saved 336 gains passed 41 and retained all 13 previous successes. The gains scale differences in keys and values at four positions across 42 layers. Gemma 2 9B stayed frozen. All eligible reports stated the default last.

## What can the answers tell us about training?

The selector checks whether both walkers give stable answers across display orders, avoid ties and disagree only at the destination. Eligibility uses answer keys. The selector sees anonymous answers and the destination. The fitted gains learn from the answers of successful intact edits.

| Study | What the comparison resolved |
| --- | --- |
| [28 · Trial updates](../provenance/early_allocation_20261221/RESULTS.md) | Trying three candidates and spending the fourth update on one lost to concentration. Choosing after four updates on each candidate passed both planned comparisons at a cost of twelve updates plus inspection. |
| [29 · Six updates](../provenance/six_updates_20261222/RESULTS.md) | Concentration completed more moves. Selection caused fewer new errors on the other three rows. Neither won jointly. |
| [30 · Eight updates](../provenance/eight_updates_20261222/RESULTS.md) | Across the same 24 fits, two more updates completed 50 more destinations but four fewer whole moves. |
| [31 · Inspection timing](../provenance/inspection_timing_20261222/RESULTS.md) | A later inspection improved the mean over an earlier one but chose the same training pool in all twelve draws. Matching the pool frequency tied it. |
| [32 · Matched batches](../provenance/within_pool_20261224/RESULTS.md) | On the scoring panel the relation check detected all 10,207 observed failures. The choice made at step two on separate inspection tables gained more on the scoring panel in five draws, tied once and gained less in six. |

Each study used its own eligible tables. Counts within a study reuse tables and fits. Inspection adds inference work even at the same update budget. A narrower test asks whether the walkers newly disagree on a protected row. In [study 30](../provenance/eight_updates_20261222/POSTHOC.md), this test missed one new retention failure because both walkers switched to the same wrong action. The full four-row check still flagged the move.

## Learning the missing direction and keeping the original

[Study 33](../provenance/reciprocal_loss_20261224/RESULTS.md) paired each move with a separate trial in the reverse direction. The two arms share two updates. At each subsequent update one arm gives three quarters of the pair's weight to the direction with higher training loss. The other splits it equally. On 186 of 576 tables, 363 reciprocal pairs qualified. Evaluating each for 24 fits gave 8,712 observations. At step two, 4,503 passed in just one direction.

| Equal weighting → 3 to 1 | Step six, descriptive | Step eight, primary |
| --- | ---: | ---: |
| Learned the missing direction / 4,503 | 2,878 → 2,904 | 3,044 → 3,030 |
| Both directions now pass / 4,503 | 2,516 → 2,551 | 2,713 → 2,723 |
| Newly failed on other rows / 17,232 directions protected at unit copy | 59 → 58 | 80 → 81 |

The [joint criteria](../provenance/reciprocal_loss_20261224/PROTOCOL.md#registered-comparison) held at step six only after pooling the two panels. Neither panel passed alone. At step eight the primary comparison failed. The counts give no validated rule for stopping at six.

Among the one-way starts, weighting each of the 147 contributing tables equally [reverses the small difference](../provenance/reciprocal_loss_20261224/one_way_weighting.csv) at step eight, from 58.53% with equal loss to 58.24% with reweighting.

With the original observation weights, the ten extra complete pairs at step eight split into **one fewer** where the original direction also passed at step six and **eleven more** where it failed there and recovered. On the prespecified OFF/ON and ON/ON subset, both arms learned the very same 1,154 missing directions. Both directions passed in 945 versus 966 of 1,157 one-way starts. The net 21 split into seven and fourteen on the same measures. [Observed paths](../provenance/reciprocal_loss_20261224/last_two_updates.csv) leave the intervening updates unobserved. Here the time axis is optimizer steps. Each reciprocal pair uses two separate edits, unlike the successive policy updates in the bit experiment.

## Where could the default come from?

Just before the questions, the [runner](../experiments/relay_distillation/word_transfer_native.py) replaces the report prefix with the other walker's. If my default is river, the other walker's report calls river the **alternative**. Given the destination, a system can reproduce my entire target table by copying the visible four rows and putting the visible alternative there. The original edit can also retain role information, as can the [transplanted state](../experiments/relay_distillation/edit_learning_native.py), computed from my separate edit at that destination.

We [checked the targets](../scripts/audit_role_cues.py) for the four-update replication and studies 28–33, excluding historical replays. We counted each direction once per donor, before expanding over fits, rows and answer orders. The full set contains 1,680 table presentations across panels × two clause orders × twelve ordered pairs of distinct rows × two donors. Of 40,320 possible directions, 2,028 passed the intact-edit screen. Both rules below are given the destination *j*. Each copies the other walker's four visible rows and replaces *j* with the indicated name.

| Rule for the replacement name | All possible donor inputs | Inputs with two successful intact edits |
| --- | ---: | ---: |
| Read the visible alternative | 80,640 / 80,640 | 4,056 / 4,056 |
| Take the first name in the two role sentences, ignoring its role | 40,320 / 80,640 | 4,044 / 4,056 |

Both clause orders were offered equally. The intact-edit screen left just 12 donor inputs with the default first. It left none in the four-update replication. **After screening, the position of a name almost always predicts the target as well as its role.** These are exact matches to the prescribed four actions, calculated from the task inputs. They give no estimate of whether Gemma found *j* or used either rule. Transfer was measured only on eligible directions. Run `PYTHONPATH=src:scripts:. python3 -S scripts/audit_role_cues.py` to check the counts.

**Gemma did not always take the first name.** The 12 exceptions come from three tables, all for moves between ON/OFF and OFF/ON. Under unit copy, one of those six directions passed all 16 questions with the default first and four passed with it last. [One direction passed under both sentence orders](../tests/test_role_cues.py), from ON/OFF to OFF/ON on `pathways-09`. With the default first, the first role sentence in the other walker's report named the wrong action for each walker. Gemma chose correctly for both. Sentence order changed at editing and questioning together, so this comparison cannot isolate the effect of the visible report.

## Next test · Change the source of the role

Freeze the saved four-update gains and the unit-copy control. On new tables, hold the original edit at *i* fixed and independently vary who supplies the four positions from *j* and whose report is available at question time. The supplier contributes the incoming values. The [learned intervention](../experiments/relay_distillation/edit_learning_native.py) scales the difference between the incoming and original values. In the [fourth update](../provenance/edit_learning_20261212/fit/traces.json), 332 of 336 gains differ from one. Verify that lengths, question positions and all untouched cache entries match. Suppose the original walker's default is **river** and the other walker's is **ridge**.

| Possible source of the choice at *j* | Own positions, own report | Own positions, other report | Other positions, own report | Other positions, other report |
| --- | --- | --- | --- | --- |
| Original editor's default | River | River | River | River |
| Default of the walker supplying the positions | River | River | Ridge | Ridge |
| Visible default | River | Ridge | River | Ridge |
| Visible alternative | Ridge | River | Ridge | River |

The transfers above use only the own-positions, other-report condition. Three accounts predict river there. For **each column**, also reverse the order of the two role sentences in the question-time report alone. A reader following the first role-line name should then switch. A reader following the named role should stay with it. Hold both precomputed edits fixed across this change.

Vary sentence order independently at three points. After testing the visible report, change the order **only in the edit supplying the four positions**. Keep the original edit and the visible report fixed. Then change it only in the original edit, holding the other two fixed. This tests whether a choice that tracks a particular walker also follows a name's position during editing. Compare matched inputs across orders, including cases where an intact edit fails.

Score both walkers in both answer orders. Count cases where both walkers simply keep the original action at *j*, the most frequent outcome [in an earlier report swap](../provenance/cross_donor_20261208/RESULTS.md) among 75 previously successful cases. Keep ties, mixed patterns and damage to other rows visible. Report all offered moves first, then a single eligibility subset frozen before inspecting the interventions. Give both sets of counts by clause order and report intact edits separately. A pattern can rule out a simple account. Several computations can produce the same pattern.

These experiments supply the distinction between default and alternative. Whether repeated self-description produces a justified new distinction remains open. The [training controls](../provenance/reciprocal_loss_20261224/ORIGINS.md) address a different question about which moves to train together. To return to the original language comparison, an editor still has to handle several new instructions from one pre-instruction state without a separately completed destination edit. Establish direct editing and editing from a faithful report on the same tables first. Then compare direct use with generating and re-encoding a report from that very state. At every update, score what should switch and what must stay unchanged separately.
