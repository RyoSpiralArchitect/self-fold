# Is it worth trying three candidates if we have six updates?

This is a prospective development comparison. In the [previous study](../early_allocation_20261221/CONTINUATION.md)
we tried three candidate batches for one update each and continued the
winner for three more. Its fourth checkpoint beat the average fourth
checkpoint. We did not know how far a single batch could go in six updates.
We will now test that opportunity cost on new nouns.

**Prediction.** At the same depth we expect the winner to outperform blind
continuation. We predict that training two steps longer will still give the
single batch more complete moves. It may also cause more failures on rows
that should stay intact. The direction count alone cannot decide the match.
The selection rule, timing, controls and thresholds below are fixed before
qualifying any new table.

## Fixed inputs

Start from SELF-FOLD revision `120d894536a40eb68ca09772d58dcc8eebdabcb3`.
Use the frozen Gemma 2 9B IT snapshot
`11c9b309abf73637e4b6f9a3fa1e92e615547819`, the archived paired reader,
zero offset, BF16 cache, paired A/B presentations and four K/V positions
396, 398, 399 and 403. Require the previous [native calibration](../../experiments/relay_distillation/word_transfer_native.py)
including state hash, all eight logits pairs and greedy token IDs. Replay
every required intact endpoint against its recorded cell. A different
backend that cannot reproduce these checks cannot enter this comparison.

The [bank](../../experiments/relay_distillation/six_panel.py) fixes
108 new noun heads. Cedar, Birch and Pine supply 20 each. Brook supplies
24 for inspection. Field supplies 24 for scoring. Check exact noun disjointness
against earlier edit panels. Each noun has the two familiar modifiers, six
balanced tables, both clause orders, the same display (2, 0, 1, 3) and two
donors sharing all four rows with opposite defaults. Reports are supplied.
Before asking a question, replace the report prefix with the opposed donor's.
An intact endpoint passes with 16/16 correct answers (two donors, four rows,
two answer orders). This screen uses the answer key. Within each table and
clause retain all ordered pairs of distinct passing endpoints. Record failed
endpoints, empty blocks and coverage as well. A direction i → j starts in
the i edit and receives four K/V slices from the same donor's separate j edit.
There is no suffix recomputation or generated report.

## Order of operations

Each native stage runs on a clean Git revision. Commit its records and the
next inputs before continuing. All menus are fixed before any new inference.
Opening a panel means running or receiving its native outputs. The two
panels never exchange roles.

1. Qualify only the three training pools. Seal eligibility. Screen exact
   copy on every eligible training direction. Reuse the [previous draw](../reverse_selection_20261219/priority_check.py)
   with seeds 121711 through 121718. For each pool and seed take three
   matches of two reciprocal pairs with the same layout, edited addresses
   and clause order, distinct noun heads across all six pairs and a difference
   in initial protected-row priorities in at least one direction per match.
   Use the first feasible combination in the same seed-hashed order. Keep
   sorted directions, the same 12 examples and uniform weights throughout
   each trajectory. Do not select or weight by held-out answers. This baseline
   samples from the same enriched set as the last study. Report overlap.
2. Commit all 24 draws before fitting. Train each candidate for **one** step
   and save gains, gradient and both Adam moments. Commit all first steps.
3. Qualify Brook, then measure copy and the 24 first-step candidates on every
   eligible Brook direction. Commit the early choices **before any second
   step**. Resume just the eight winners through step four. Save their
   trajectories before doing further training for the controls.
4. Resume the 16 remaining candidates at step one and the eight winners
   at step four. Finish all 24 at step six. Check their entire histories
   and replay the recorded gradients with uninterrupted Adam on the same
   device. Each candidate has exactly one trajectory. Its evolution depends
   on its own full batch alone. There is no second inspection or reselection.
5. Only now qualify Field. Commit eligibility before measuring copy and the
   48 candidates at steps four and six on all eligible Field directions.
   Do not use any Field record to choose a candidate. Do not switch panels,
   replace menus, tune a threshold, select a different step, or repeat a
   completed fit. The independent six-check challenge stays closed.

## Learner and choice rule

Each candidate starts from 336 FP32 gains of one (42 layers × key/value ×
four positions). A full-batch update minimizes the mean of
`softplus(1 − teacher_sign × (A − B))` on 192 choices. The frozen intact
j endpoint supplies each sign. Adam uses learning rate 0.1, betas 0.9 and
0.999, epsilon 1e-8, no weight decay, no foreach, and a clamp to [0, 3]
after each update. Check differentiable copy logits against native and
screened logits before fitting. Resume from full precision stored gains and
optimizer tensors, with no reset. Frozen model parameters never get updates.

For each eligible inspection direction, convert the 16 A/B choices to
physical actions, marking ties. Pass only the destination index and the two
anonymized donor answer arrays to the relation check. Flag the direction
once if any choice ties, either donor changes its action with answer order,
the donors agree at j, or the donors disagree on another row. Use the
unweighted count of flagged directions for each fit. No gold labels,
original row values, default identities, loss values, margin sizes, scoring
examples or copy-correctness flags enter the choice. This is a necessary
condition for correctness. Two donors can agree on the same wrong answer.

Within each seed take the **whole candidate** with the fewest flags.
Break ties by the smallest SHA-256 digest of the ASCII string
`allocation-v1/{seed}/{pool}` among the tied names. One winner makes the primary decision. Also report the expectation
over a uniform draw among tied winners. No selection per table or answer.
Store per-seed counts, ranks, ties and decisions. Keep labels and downstream
metrics out of the selection function.

## Decisions fixed in advance

Count a complete direction only with 16/16 strictly correct judgments,
restoring i, setting j to each donor's default, and preserving the other
two rows. Count the destination only with 4/4. The table metric averages
the fraction of complete directions within each eligible table, then
weights tables equally. Count one new retention loss per direction that
went from 12/12 non-destination choices correct at copy to fewer than 12.
Ties fail. All contrasts average the eight paired seeds on one common
scoring panel. Blind choice is the exact expectation over three candidates,
not a single extra random sample.

The selected policy **selected4** takes one step on each batch, checks their
answers, picks one fit per seed and spends its three remaining updates there.
The selected fit has had four updates. Compare it to all three controls.

| Control | How it spends six updates | What the comparison measures |
| --- | --- | --- |
| blind4 | Try all three, choose uniformly, continue for three | Benefit of inspecting answers at the same depth |
| mix4 | Same schedule, draw independently of seed with the observed pool frequencies of the eight winners | Benefit beyond favoring one pool |
| blind6 | Choose one of the three uniformly in advance, spend six on it | Net benefit after paying for exploration |

**Primary decision.** Against each control require strictly more complete
directions and a strictly higher table mean, with no reduction in perfect
destinations and no increase in new retention losses. Use exact rational
means. Selection passes the joint test only if all three comparisons pass.
In the head-to-head with blind6, also check whether concentration satisfies
the same rule with sides reversed. Call equality on all four metrics a tie,
and any remaining outcome a tradeoff. Report all four metrics and each
contrast regardless of the verdict. A win on complete counts within a seed
is descriptive. It does not substitute for this rule. No significance or
independence claim from the eight draws, which reuse examples and a panel.

If any pool cannot supply all eight draws, Brook or Field has no eligible
directions, or Field has no copy-protected directions, record the missing
support and mark the joint test unmeasured. Keep prior stages and stop when
a shortfall makes the remaining comparison impossible.

## Diagnostics that cannot change the decision

- Repeat the comparison as an expectation over a uniform choice among
  tied minima, matching the corresponding expected pool frequencies for
  its mix control. Enumerate all assignments among the tied minima and
  separately all 3^8 possible whole-candidate assignments at step four.
  Recompute the frequency control for every assignment. Report the upper
  bound for complete moves and the count satisfying all criteria. This is
  a retrospective bound using Field labels, never an operational selector.
- Decompose selected4 minus blind6 into the benefit over blind4 minus
  improvement from blind4 to blind6. Also follow the same selected
  candidates to six steps each (selected6, eight total updates per draw).
  This last comparison exceeds the operational budget.
- Report paired changes, leave-one-seed and leave-one-scoring-noun checks,
  training overlap, coverage by clause, layout and destination. Identify
  losses where a direction already failed at copy, which rows failed,
  and any errors that satisfy the relation check. Keep these questions
  separate from model-wide retention.

## Budget and stopping

At most 24 trajectories × 6 updates = **144** actual updates, comprising 24
first steps, 24 additional steps on the winners and 96 for measurement of
all counterfactuals. This is 27,648 training choices. Each six-update policy
uses 1,152 such choices per draw. Selection sees three different training
batches and pays 48 × eligible Brook directions in inspection judgments per
seed. A single six-step fit uses one batch and no inspection. Equal update
counts do not imply equal data or compute. The mix control uses aggregate
choice frequencies and is a diagnostic comparison.

The full study has at most 82,944 qualification judgments across 648
candidate tables, 16 per eligible training direction for copy, 25 × 16 per
eligible Brook direction at the single inspection (including copy), and
49 × 16 per eligible Field direction (including copy). Qualification, replay,
calibration, parity and training costs are reported separately. Preserve
failures. Any infrastructure recovery must retain the inputs and prior
outputs, compare prior bytes and avoid a second completed update or a new
draw. Never weaken a failed criterion. This is one controlled editing task,
with no test of unrelated skills or long-term continual learning.
