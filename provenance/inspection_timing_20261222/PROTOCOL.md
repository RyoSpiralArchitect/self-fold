# When does an answer check predict the outcome of further training?

An edit can spoil a previously correct row. Detecting the damage now,
ranking two candidates by how well they will work at step six, and
predicting which will improve more between steps two and six are three
different achievements. We measure each on frozen Gemma 2 9B IT.

In the [last trial](../eight_updates_20261222/CONTINUATION.md), inspecting
three one-step fits did not repay the two exploratory updates. The
[retrospective check](../eight_updates_20261222/POSTHOC.md) found new
damage relative to a unanimous copy, yet there were no such first-step
alerts to distinguish the candidates. One noun supplied 60 of 214 scored
moves. This trial doubles the inspection and scoring noun banks, shortens
the list to two candidates, and varies the inspection time **within the
same pair**. Between-study differences cannot identify a timing effect.

## Predictions locked before any new qualification

We expect more draws with distinct flag counts at step two, a small
advantage in complete moves over first-step selection at equal depth, and
some of that lead already present by step two. We are less confident
about incremental improvement or a win on every criterion against eight
concentrated updates. We expect few protected-row alerts early despite
high concurrent detection once rows start to fail. The competing
explanations are that the second check selects one broadly stronger pool,
captures a transient advantage that washes out, or genuinely identifies
the better continuation within draws.

## Inputs and unit

Start from `b77d242eecf5cc35d90c5722acebf96f78bab2b9`.
The [panel code](../../experiments/relay_distillation/timing_panel.py) fixes
144 new noun heads. Cedar and Birch supply 24 each for acquisition.
Brook supplies 48 for inspection and Field 48 for scoring. Each split
has two copies of the six modifier blocks with disjoint head words.
Each noun has the two familiar modifiers, six balanced
four-row tables, both clause orders, the same display (2, 0, 1, 3) and two
donors sharing all four rows with opposite defaults. The role and action
sentences are provided. No report is generated.

Use the frozen Gemma snapshot `11c9b309abf73637e4b6f9a3fa1e92e615547819`,
archived paired reader, zero offset, BF16 cache, paired A/B presentations
and positions 396, 398, 399 and 403. Reproduce the archived native state
hash, all eight pairs of logits and greedy token IDs before each native
run. Verify intact endpoints against their recorded cells. Preserve the
sign of a negative source zero at exact unit gain with the previous
[verified splice](../six_updates_20261222/COPY.md), including in the
differentiable path. Require exact copy hashes and equality of screened,
native and differentiable logits on every first update.

For each donor separately edit row i or row j to the donor's default.
Just before asking a question, replace the report prefix with the opposed
donor's. Screen intact edits with the key. A passing endpoint answers
16/16 correctly across two donors, four rows and two answer orders.
Within a table and clause keep every ordered pair of distinct passing
endpoints. A move i → j takes the i edit and receives four K/V slices
from the same donor's separate j edit. Do not recompute the suffix.
Use the same eligibility rule in every split. Keep failed endpoints and
empty blocks. The independent six-check challenge remains closed.

## Sequence and safeguards

Seal this protocol, source modules, tests and 36 candidate banks before
collecting outputs. Each native stage uses a clean Git revision. Commit
its raw records and derived inputs before launching the next stage.
No Field answers enter fitting or allocation. The independent challenge
does not enter this study.

1. Qualify 288 acquisition tables. Commit eligibility, then measure
   copy on every eligible move. Use the [prior matching rule](../reverse_selection_20261219/priority_check.py)
   and twelve seed orders 121711 through 121722. In each pool draw three
   matches of two reciprocal pairs with the same layout, edited addresses
   and clause, six distinct noun heads and differing protected-row
   priorities in at least one direction per match. Take the first feasible
   combination in seed-hashed order. Keep the 12 sorted moves and uniform
   weights for the full trajectory. All controls use this enriched set.
2. Commit 24 batches, do one update per fit and save all first steps.
3. Qualify 288 Brook tables. Compare copy and all step-one fits on every
   eligible Brook move. Commit the early choice with its tie probabilities
   and fixed realization before the second update of any fit.
4. Resume **every** fit for one more step regardless of the early choice.
   Score copy and all step-two fits on the identical Brook moves. Require
   identical copy records including logits and state hashes. Seal a new
   decision from step two alone. The time-one scores and choices have
   no weight in this decision.
5. Continue the 12 fixed step-two selections for four updates each.
   Commit these 48 updates. Resume those 12 from step six and the other
   12 from step two through step eight (96 more updates). This measures
   all controls and tied alternatives without changing the selections.
   Check the 192 updates and replay the gradients with one uninterrupted
   Adam per fit on the same device before qualifying Field.
6. Qualify 288 Field tables. Seal all eligible moves before measuring
   copy and all 96 snapshots from steps one, two, six and eight. The
   early snapshots measure concurrent success and subsequent gains.
   Only step six after exploration and step eight without exploration
   enter the primary budget comparison.

A missing complete draw or no eligible inspection or scoring moves leaves
the comparison unmeasured. No copy-protected Field moves leaves the joint
test unmeasured. Retain the first failed check and its inputs. An
infrastructure recovery must preserve prior bytes and avoid repeating
any completed update or replacing a table, seed or batch.

## Training and choice

Only 336 FP32 gain coefficients start at one and train (42 layers × key
or value × four positions). For each full batch minimize the mean of
`softplus(1 − teacher_sign × (A − B))` on 192 judgments. Use the frozen
intact j endpoint to supply each sign. Adam uses learning rate 0.1, betas
0.9 and 0.999, epsilon 1e-8, no weight decay, no foreach and a clamp to
[0, 3] after each update. Save and resume gains, Adam step and both
moments without rounding. Save each gradient for replay. The model
parameters and offset stay frozen.

Use the [previous choice rule](../../experiments/relay_distillation/allocation_choice.py).
For each inspection move convert choices to physical actions, marking
ties. Supply only j and the two anonymous answer patterns. Count one flag
per move if any logit pair ties, either donor changes its action with
option order, the two donors agree at j, or they disagree anywhere else.
Two donors can still agree on a wrong answer. No key, original row,
default identity, magnitude, loss, copy success or Field data enters
the count. Eligibility uses labels and fitting uses intact teacher signs.

Choose the whole fit with fewer flagged directions. For a tie give one
of two probability tickets to each fit. Otherwise both tickets go to the
winner. Average the measured outcomes using these probabilities. For a
secondary fixed realization, break ties with the smallest SHA-256 digest
of ASCII `allocation-v1/{seed}/{pool}`. A selected fit supplies all its
own answers. We never average two candidates' weights or switch between
them by move.

## Decision fixed in advance

Per fit count complete moves (16/16), table mean (average the complete
fraction within each eligible table, then average tables equally),
perfect destinations (4/4) and new retention losses. Count a loss once
when a move with all 12 non-destination choices correct at copy now has
fewer than 12, even if its destination was already wrong. Ties fail.
A complete move restores i, sets j to each donor's default and preserves
the other two rows. All comparisons use exact rational averages over
twelve draws on the same Field panel.

| Policy | Total updates | Steps on the deployed fit | Choice |
| --- | ---: | ---: | --- |
| late6 | 8 | 6 | Check after two steps |
| early6 | 8 | 6 | Check after one step, still give both fits two |
| blind6 | 8 | 6 | Uniform continuation after two steps each |
| mix2_6 | 8 | 6 | Use the mean late choice probabilities at every draw |
| mix1_6 | 8 | 6 | Use the mean early choice probabilities at every draw |
| blind8 | 8 | 8 | Uniform choice of one batch before fitting |

Against **each** of early6, blind6, mix2_6 and blind8, late6 must raise
both complete moves and table mean, keep perfect destinations at least as
high, and incur no more new losses. All four contrasts must pass for joint
success. Report each contrast, its per-draw wins, ties and losses on
complete moves, and the reverse four-criterion check for concentration.
Evaluate early6 separately against blind6, its own mix and blind8.
A mixed outcome is a tradeoff. Equality across all four measures is a tie.
Neither a fixed tie realization nor any diagnostic can rescue the decision.

## Distinguishing detection, prediction and growth

- **Detection.** Audit direction-level violations and protected-row
  disagreement. Separately count any change or tie on the three other
  rows relative to a copy unanimous within each such row across orders
  and donors. Require unanimity on all three at copy. Compare to actual
  new losses and disclose false alarms, missed damage, alert-free fits
  and tied counts. A unanimous copy may itself be wrong. These extra
  signals never enter either decision.
- **Prediction.** For each check compare its chosen candidate with the
  other at step six and report choices that differ, including ties. Use
  the blind and frequency controls above. Compare each rule on its
  current step as well. If the check never separates a pair, report
  absence of ranking information. Break down by destination and disclose
  noun concentration, eligible layout and clause coverage, and training
  overlap. Repeat the comparisons on each fixed half of Field (blocks
  1–6, 7–12), omitting one eligible noun or draw at a time. Recompute
  frequency controls when dropping a draw.
- **Further learning.** For each metric split the step-six advantage
  over each equal-depth control into the lead already present at step two
  and its change from two to six. Call an advantage in *additional*
  complete moves only when that change is positive. Report gains and
  regressions separately. Also count fresh failures at six among moves
  protected at copy and step two for both fits, using the same denominator
  within each pair. A gain in counts alone cannot establish safe
  continuation. Shared draws and repeated tables do not constitute
  independent replications or identify a universal onset time.
- **Budget.** Reconcile each timing policy minus blind8 as selection
  over blind6 minus the gain from concentrating two more steps. Enumerate
  all 4,096 deterministic step-six assignments. Recompute each assignment's
  marginal pool control and count feasible assignments against blind6,
  that mix and blind8, with and without the early6 comparison. These are
  hindsight bounds on the bank, never a new choice.

## Cost

Eight operational updates mean 1,536 training judgments per draw. Each
timing rule uses one inspection costing 32 times the number of eligible
Brook moves in judgments per draw. It sees two training batches.
Concentration sees one. Matched updates can differ in data and compute.
The full measurement uses at most 24 × 8 = 192 actual updates or 36,864
training judgments, 110,592 qualification judgments, 16 per eligible
training move at copy, 25 × 16 per Brook move **at each inspection**
and 97 × 16 per Field move (including copy). Account separately for
replays, calibration, copy parity and stage time. No unrelated capability
or long-term continual learning test is included.
