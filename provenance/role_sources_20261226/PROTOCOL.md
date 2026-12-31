# Which state supplies the default, and when can a report help?

Development study 34, fixed before the first new model call. Parent
`91a51feb3647cdd0163ceaf11daf0a3844c6257c`. See the [motivation](../../docs/EDIT_EVIDENCE.md).
The [original comparison](../../docs/FUNCTIONAL_CONTINUITY.md) inserts a
verbal roundtrip into an update. A branch retaining information alongside
the text has more capacity. Here we test this design explicitly and keep
a separate eight-position roundtrip. No independent challenge data,
weight updates, candidate choice, new adapter, report correction or
retry for a more favorable result.

## Questions and predictions

1. Previously the original editor, the editor supplying four positions
   and the alternative in the question-time report all predicted the
   same answer. If the learned gains improve use of an internal default,
   some complete moves should persist when the visible roles disappear,
   and answer changes should track the donor of an internal input. If
   they amplify a visible cue instead, switching just the visible report
   can switch the choice. If position matters, switching just the order
   of two role sentences can also change the answer.
2. A report that states only the four rows can support preservation
   without assigning a default. A hidden edit can support the default.
   Can both work on the same examples? If so, changing the internal donor
   alone should switch the requested row and changing the four visible
   rows alone should switch the other three. We test this prediction on
   supplied and self-written reports, including edits made without any
   independently completed destination state.
3. Full agreement may also be redundant. A correct answer with both
   channels cannot by itself establish use of both.

## Inputs, fixed reader and order of evidence

Use the archived Gemma 2 9B IT snapshot, paired writer, frozen model,
zero relay offsets, BF16, answer tokens and checks from
[study 33](../reciprocal_loss_20261224/PROTOCOL.md). Verify an archived
intact edit with its cache, logits and greedy tokens before each run.
Use the [stored layerwise gains at step four](../edit_learning_20261212/fit/traces.json)
and unit copy, with the archived exact unit splice convention. No fitting.
Keep the input revisions, failures, complete records, model identity and
counts. Restart only at verified complete unit boundaries after a technical
failure. Report any duplicate work. Separate replay checks from new cells.

The [bank builder](../../experiments/relay_distillation/role_sources_panel.py)
fixes 16 previously unused noun strings in the transfer series. Each has
six two-against-two assignments, giving 96 tables. The same four rows
appear in both donor reports. The donors have opposite defaults. Keep the
display fixed, using both orders of the two role sentences (0 means default
first, 1 means default last). Offer all four edits and all twelve ordered
pairs of distinct edits. Rows 0 to 3 denote OFF/OFF, OFF/ON, ON/OFF, ON/ON.
Pairing always keeps names, display and queries fixed. Reed and Fern form
the first half, Moss and Pine the second. Half, noun and table are descriptive
breakdowns. No result from either half changes the other.

First run the archived intact-edit qualification. Replace the visible report
with the other donor's at the same clause order immediately before questions.
Freeze the directions with both edits individually perfect under this condition
before measuring any intervention. Count **all** offered moves first, then
the exact same fixed subset for every arm, keyed by table, original clause
order and ordered row pair. Empty subsets stay empty. Qualification uses gold
answers and is never an input to inference. All later analyses include both
clause orders even if only one qualified. The two parts below use the same
tables and are not independent replications.

## A. Separate three potential sources

Make separate full updates at row i and row j. The eight pre-edit relay
positions start at rotary coordinate 384. The 22 edit positions start at
392. Questions begin at 414. The report prefix ends before position 384.
Keep the original editor's 30 trailing positions except for four edit
positions (396, 398, 399, 403). In each layer and channel copy those
positions from the supplying edit at j, or apply the saved gains to their
difference from the original values. Verify untouched bytes, unit copies,
positions and unchanged question order. The visible prefix is set only
after editing. It contributes no new relay positions. All full-report
swaps on a table must have the same physical length.

For every table, original clause order and direction, cross the following
factors independently under each intervention.

- Original donor 0 or 1, always scored as the policy owner.
- Supplying donor same or opposite, with either clause order.
- Visible report donor same or opposite, with either clause order.

This is 2,304 paired directions × 16 settings × 2 interventions × 16
questions. The previous condition used the same supplying donor and the
opposite visible report, both at the original order. Compare it to agreement,
to flipping only the supplier and to flipping only the visible report.
Hold the other two orders fixed when flipping one order. Evaluate the four
donor combinations together, with and without requiring both values of
every clause order. Classify exact destination patterns as original,
supplier, visible default, visible alternative, their remaining opposites,
unchanged initial row, ties or mixed. Check all three protected rows as a
separate requirement. Report switches with both answer orders. No one
pattern uniquely identifies an algorithm.

At the original clause order for the supplier, test both supplying donors
with three further readouts. Re-encode just the four initial rows without
role clauses, use the four complementary rows under the same menu, or
remove the prefix entirely. A shorter prefix preserves rotary coordinates
of the 30 positions and the question. These ablations change physical
length. Comparisons to the complementary table retain the same text format
and token count. A successful role-free move must restore i, set j to the
original default and preserve the other two rows. Under complementary rows,
also score the counterfactual prescription of using the visible table on all
three protected rows while keeping the same internal default at j.

As a report-side control, form both edits from the same donor-independent
four-row text. Apply the same intervention. At read time show the owner's
full report, the opposite full report or only the four rows. With only rows
on both sides the two donors have identical inputs. Score those repeated
inputs once and bind the result to both. The four conditions (full internal
and full visible, internal with rows, rows with full visible, rows on both
sides) separate access to the role. Compare full agreement against each
one-sided condition on matched directions and list joint-only successes,
losses and failures with either source alone. All primary choices are
relative to the original donor even when another donor supplies a state.

## B. A report and a retained state from the same policy

Start with one full capture P for each table, donor and order, before
any edit. Take its last eight positions Z without re-encoding. Independently
ask for four lines (rows) or six (rows and both roles) from P and from Z,
using the two fixed [requests](../../experiments/relay_distillation/role_sources_panel.py).
The request contains both available names in a fixed order and no assignment,
role answer, instruction or question. Use greedy native generation to EOS
or 128 tokens. Store verbatim text, tokens, stop token and censoring. Keep
empty, malformed and capped outputs in every denominator. Re-encode the
actual text without parsing or repair. Check the generated record separately
for correct rows, roles when requested and identical text across donors.
Seal all generations before using them for questions.

For each of four commands j independently from the same pre-edit state,
use the same frozen respondent, query and scoring. No i edit, incoming
destination cache or four-position gain is available here.

- Measure the intact full route. For the compact direct route update Z and
  keep only the final eight positions. Compare with generating from Z,
  re-encoding the text to eight positions and applying the same update.
  Include a supplied full six-line report compressed in the same way.
- For each generated text, also re-encode it as a full report, edit and
  read with that report alone. Compare using the original Z alongside
  the new prefix **before** editing, and replacing only the visible prefix
  **after** editing P, retaining its 30 positions. Include the same late
  state with no prefix. These are hybrid interventions. Writing from P
  allows the writer to see the source. Writing from Z does not.
- For four-line reports, also test the late read with the complementary
  table's report (same names, donor and order), and with the last eight
  positions alone in place of the 30. Include supplied four-row controls.
  As a stricter separation, compute the 30 positions by editing **only
  the two role sentences** with no table rows at any stage of that edit.
  Pair these identical hidden states with either table's four rows.
  Score the role-only state without a prefix as well. A donor-independent
  writer input can be tested by showing donor 0's four-line output to both.
  This last control need not be the current donor's own emission.

The principal cooperation test uses the self-written four-line report from
P with the 30 positions of its own completed edit at read time. For each
table, clause order and j, require the same generated four-line text for
both donors and an exact role-free description of the correct rows. Require
all 16 choices to follow the prescription. Also require failure of each
separate input on that same unit (report-only editing and no visible prefix
after editing P). For a stronger matched test require this on *both*
complementary assignments and their crossed reports. The same hidden state
must answer j by donor and the other rows by the visible table even when
those rows change. Count crossings in unordered complementary pairs,
including the number that pass at both clause orders. A role-only edit
tests whether the two sources can cooperate by construction. Separate
that from the single-P result. Report corresponding counts from Z and
from supplied rows regardless of outcome.

## Scoring and limits

Use A/B logit signs in physical action space, reversing the answer order
mapping. Ties fail. Record full-vocabulary greedy IDs. A complete direction
requires the four destination judgments and all twelve protected judgments
(two donors × four rows × two orders). Keep separate totals for destination,
protected, restored and remaining rows, and transitions in both directions.
For B the main denominator is 96 × 2 × 4 = 768 units, or 384 unordered
complement pairs and 192 pairs across both clause orders. Score even
malformed reports on actual downstream responses. The stricter text
criterion requires exactly four assignment lines and no additional content.
No donor substitution or omission can change the denominator.

Report counts of matched successes and losses as well as mean differences.
The 16 nouns are the sampling units for sensitivity checks. Show variation
by noun, the two halves, and leave-one-noun-out changes. Repeated decisions
are dependent. Claim a consistent improvement over both single inputs
only if complete counts strictly increase against each, protected counts
do not decrease against either, and the same inequalities hold within
both clause orders and after omitting any one noun. Report the existence
of local complementary cases separately. A failed gate does not erase
them. No post-hoc checkpoint, alternative text format or selected subset
can rescue a primary failure. A compact direct failure leaves language cost
unidentified. These are tests of externally specified roles and one update.
Open-ended self-improvement remains outside their scope.
