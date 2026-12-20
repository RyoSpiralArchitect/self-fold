# Does the step-64 relay distinguish opposed donors across the full fitting bank?

Frozen-checkpoint inference extension, 4 December 2026. This is a follow-up to the [four-table fitting result](../relay_distillation_20261203/RESULTS.md). The earlier CPU study found that the learned relay frequently tied A and B. This panel tests how that observation varies across physical assignments, action menus and row display. The eight fitted input positions and the paired writer stay fixed. The 16 reserved final assignments remain sealed.

## Panel and numerical reference

Use all 16 training assignments from the existing generator, grouped into eight menus with two complementary tables per menu. The earlier four-table evaluation covered menus 0 and 1. The other 12 were used in optimization but have not received the exhaustive endpoint evaluation. Within each table use its fitted description and supplied faithful-report grammar. For each rendering, use the training display and its exact four-row reverse, keeping the row-to-action relation, role clauses, questions and gold labels unchanged. Cross both donors, both orders of the default and alternative clauses, and both A/B answer orders. Each donor shares one initial state across five independent edits, a no-op and four single-row assignments to its default. Read all four rows of the initial state and of each of the five resulting states. Use one fresh cache copy per read. No generated reports enter this panel.

| Evidence unit | Count |
| --- | ---: |
| Physical assignment / complementary menu pair | 16 / 8 |
| Decisions per assignment, display, input form and route | 192 |
| Decisions per route and display | 6,144 |
| Decisions across two displays per route | 12,288 |
| Total judgments from three routes | 36,864 |
| Of these, earlier questions repeated on a new backend | 4,608 |
| Previously unscored combinations of route, assignment, display and question | 32,256 |

The three routes are the full-prefix teacher, the original eight-position relay with zero added offsets, and the identical relay with the saved step-64 offsets from 64 Adam updates. Check the serialized FP32 tensor against SHA-256 `6c4711bfe5e30dab3f5248ac624b6463f7761eb443b4aef5ff539723a57f586f`. The frozen Gemma 2 9B IT snapshot is `11c9b309abf73637e4b6f9a3fa1e92e615547819`; its paired writer SHA-256 is `e40d37936a338f16814e643fdb8a5d55e31da4d6b9bef11482c8f631aeaac534`. Use the available RTX 5090 in BF16 for all three routes. Verify a zero-offset capture, edit and read against the native implementation on the same device before opening the panel. Re-evaluate every original fitting question on CUDA to compare with the archived CPU scores. Report hardware-specific discrepancies explicitly and compare routes using the same backend.

## Analysis fixed before this run

Score a decision correct only for a strictly positive gold margin. Report ties and full-vocabulary greedy answers separately. For each target address, count physical tables where both donors give the correct opposite actions across both clause and answer orders in each input form. A strict table passes all 192 choices per form and display. Report edited-row decisions and preservation of untouched rows. Compare full-teacher binary KL for zero and trained offsets to the constant equal-probability reference, including equal weighting of pre-edit, no-op, edited targets and untouched rows.

The primary expansion contrast uses the previously unscored 12 fitting assignments at their fitted display. Also report all 16 separately at each display and show the eight menu pairs. Each table counts once per panel. Displays, input forms, donors and repeated row questions are paired observations of the same assignment. Query-level proportions describe this finite panel.

To detect donor differences smaller than an actual decision reversal, orient the A/B logit margin toward the first physical action name, regardless of its answer letter. At the edited row subtract the margin for the donor whose default is the second name from that of the donor whose default is the first. Report positive, zero and negative differences in both A/B orders, together with actual paired reversals. Within the same edited state, compare the donor difference at the addressed row with its mean on the other three rows, averaging the two answer orders first. These are logit diagnostics, with no additional model calls. An effect on relative margins alone cannot qualify a successful edit.

Retain all rows, including ties, non-A/B greedy outputs and failures. The original gate and its failed result stand. This extension describes use of a single checkpoint on the fitting assignments, including a changed presentation.
