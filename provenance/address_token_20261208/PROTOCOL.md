# Can the two address positions move a policy edit to a different row?

Fixed before collecting new model judgments. In the [last-eight-position exchange](../edit_tail_20261208/RESULTS.md), 16 directed comparisons had independently working edits at both ends. Swapping the final eight positions transferred the entire edited table in 0/16. Here we test whether the two ON/OFF positions in the edit instruction can change the addressed row, by themselves or together with the final eight positions.

## Eligibility and cache geometry

Reuse all 16 comparisons for which each intact edit had previously produced the correct four-row map under the opposed report at query time. Both donors had to choose the right action on every row in both answer orders. The two edits of each donor start independently from the same full unedited report. Selection uses the two intact endpoint results only. The [panel](panel.json) includes all directed swaps on these criteria. Its SHA-256 is `6227cb5a48d29ffaadb0d187e4199cab4f7d584ce61d02626a32054bfd3c1205`. To reproduce it, run `python3 -S -m experiments.relay_distillation.address_token_panel` from the repository root.

The 16 directed comparisons cover four known tables and six paired report presentations. The sole represented clause order is 1. On collapsing presentations with the identical table, ordered pair of reports and ordered pair of edit addresses, 12 distinct inputs remain. The first ON/OFF switch changes alone for 8 comparisons, the second alone for 6, and both change for 2. A comparison and its reverse share data.

Use the same frozen Gemma 2 9B IT receiver, original embeddings and model-written reports as in the preceding experiment. The leading eight intake positions and edit instruction came from the editing donor. The report prefix at question time belongs to the opposing donor. Hold that prefix fixed in all arms. Let i be the original instruction's row and j the row of the other edit of the same donor. Immediately before querying, transplant the source edit's cached keys and values at the specified positions in every layer. The token IDs and rotary coordinates of the four edits have the same layout. The first and second switch words occupy offsets 4 and 6 within the appended edit sequence, at absolute positions 396 and 398. Their physical indices equal the initial physical cache width plus 4 and 6, respectively. Check the live tokenizer against the archived IDs and ON/OFF words for both positions; the slash remains in the recipient. Exchange both word positions even when one of the words is the same in both instructions. Cached values at the second position can depend on earlier words. The final eight positions span 406–413, and all questions start at 414.

## Paired intervention

| Arm | Address positions | Final eight positions |
| --- | --- | --- |
| Original edit (sham) | i | i |
| Tail only (tail8) | i | j |
| Address only (address2) | j | i |
| Address and tail (address2_tail8) | j | j |

All unselected positions retain the original bytes from i, including the instruction positions between the address and tail. No downstream positions are recomputed after a splice. Check the copied entries and the unchanged complement for every key and value tensor, as well as query start and width. Run both editing donors, all four row questions, and both A/B menu orders in every arm. Each arm has 16 × 2 × 4 × 2 = 256 native judgments. Across the four arms the budget is 1,024 judgments, with zero model updates. Both the sham and tail-only conditions must reproduce their corresponding stored native cache hashes, A/B logits and greedy tokens before interpreting the new arms.

## Scoring and comparisons

A unit transfers the edit completely when its 16 choices reproduce the source-j four-row map. Each donor's row j must take that donor's default (4/4 decisions); row i must return to its initial action (4/4); the two other rows must preserve their original actions (8/8). Also report all three rows other than j together (12/12). Classify complete matches to the original-i instruction, the unedited map, and the map with both edits. Keep mixed responses separately. Convert each A/B pair back to the named action in its actual answer order; equal logits fail the corresponding strict choice.

Exactly four decisions per unit distinguish the i and j maps. On each of the two addressed rows, one donor has a default that differs from the initial value, and both answer orders distinguish the edits. Count the two new-row choices and two old-row choices separately, successes in both orders, and ties. This reveals whether an intervention merely cancels the old row edit, creates an edit at j as well as i, or transfers the full edit. Report per-arm counts, and compare the same directed units for gains and losses of complete transfer when switching from tail8 to address2, tail8 to address2_tail8, and address2 to address2_tail8. Repeat descriptive counts by table, by switch-change type, and once per distinct input. These splits are descriptive and do not change the primary criterion.

As a secondary readout, orient the A-minus-B margin toward the source-j map on the four discriminating choices. Compare paired margins for address2 minus sham, address2_tail8 minus address2, and address2_tail8 minus tail8. Separate the contributions from returning row i and changing row j. Report movements and actual choices, including ties, without selecting cases by their margins.

The interventions test whether cached positions can direct the frozen reader under the fixed opposed report and surrounding original instruction. Complete transfer would establish that effect in this context. Partial transfer or a zero count remains a result on these previously functional endpoints. Keep the same panel, arms and scoring rules in every outcome.
