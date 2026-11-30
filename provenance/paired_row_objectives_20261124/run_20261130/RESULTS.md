# Can the writer preserve four rows while reversing its default?

On November 30, 2026, we ran the four Gemma writer objectives and all three batch orders specified in the [plan](../PLAN.md). Extra supervision on the four rows plus agreement between opposed donors improved the joint result in two of three runs on the primary development panel. All three runs fell short of the registered four-row floor of 164/192. The combined objective did not pass the registered criterion.

In each pair, the writer sees the same four coordinate–action assignments and opposite roles for the default action. It freely emits four named rows and one default, without seeing the next edit or question. Route B reads those five lines and applies the frozen next edit. We trained on one-against-three assignments and evaluated two-against-two assignments. The primary and secondary panels were both examined in PR #42. Each contains 24 distinct assignments presented in four orders, for 96 opposed pairs or 192 individual reports. The three seeds change the batch order on the same data.

## Primary panel

Each cell compares the mean-loss control to the combined objective. A joint success requires both reports to preserve all four rows, name their respective correct defaults and produce the correct native answer for each of 112 follow-up judgments per donor.

| Batch order | Four correct rows per report /192 | Both defaults correct /96 | Both sets of downstream judgments perfect /96 | Joint /96 | Joint in all four orders /24 |
|---|---:|---:|---:|---:|---:|
| 257 | 155 → 160 | 87 → 92 | 87 → 92 | 64 → 69 | 4 → 7 |
| 258 | 156 → 161 | 93 → 91 | 93 → 91 | 68 → 73 | 6 → 8 |
| 259 | 160 → 160 | 90 → 86 | 90 → 86 | 71 → 71 | 7 → 8 |

Paired joint gains and losses were 6 and 1, 6 and 1, and 4 and 4, respectively. The combined objective met the joint-improvement requirement at seeds 257 and 258. At 258 and 259, fewer pairs correctly reversed the default and answered every follow-up than under the mean-loss control. Direct state and exact text each reached 96/96 joint pairs in every run. The frozen parent writer reached 1/96 on this panel.

### What did each training signal contribute?

The entries show joint successes out of 96 in batch orders 257, 258 and 259, respectively. The row supervision adds weight to the correct action for each of the four coordinates. Agreement penalizes differences between the two donors' predicted action distributions at each coordinate. Every condition retains the original supervision on the default.

| Training objective | Primary panel | Secondary panel |
|---|---|---|
| Mean-loss control | 64, 68, 71 | 75, 75, 76 |
| Extra row supervision | 66, 69, 72 | 76, 75, 70 |
| Donor agreement | 71, 69, 72 | 75, 78, 77 |
| Both additions | 69, 73, 71 | 74, 73, 74 |

The two single additions each exceeded the control's joint count in all three primary runs. Agreement alone produced at least one identical wrong row in 8, 7 and 10 pairs, compared with 7, 7 and 8 under the control. Agreement therefore needs a separate correctness check. The combined objective was below the control on the secondary panel in every run. The primary improvement did not transfer consistently even across these two development panels.

## Where does the report lose information?

For the combined writer, both donors preserved all four rows on **24/24 assignments in canonical display order** at every seed. Moving the first input row to the end puts off/on first while the writer still has to report off/off first. Under that order, both donors preserved the rows on only **8, 9 and 9 of 24** assignments. The second edit and native reader still produced every correct follow-up choice for both donors on **21, 20 and 17 of 24**. For a parseable mixed table, the frozen editor rebuilds the output rows from the reported default, its alternative and the supplied mask. Changing the location of an action can therefore leave every final choice intact. Across all four orders, 23, 18 and 15 pairs had perfect downstream judgments alongside a row error. These are matched presentations of the same tables.

One example is the route menu, assignment 3. Its correct report lists ridge, ridge, river, river. Starting the display at off/off gave a fully correct pair under all three seeds. Starting it at off/on made the river-default donor report ridge, **river**, river, river. Its opposed donor retained all four rows. Both named their defaults correctly, and the frozen recipient still scored 112/112 for each donor. Such a pair counts as a joint failure. The observed order effect localizes the next question to reading the displayed coordinates and emitting them in canonical order. It leaves open which of those two operations introduces the error.

## Execution and verification

All 12 fits started from the same registered 245,760-parameter adapter on frozen Gemma-2-2B-IT. Each received 256 updates. The run saved all endpoints before generating the parent and trained reports, and all 5,760 reports reached a native end token. The fit with the original batch order reproduced the previous mean-loss writer's tokens on 384/384 presentations. The frozen reader's native scores came from PR #42. Replaying the emitted text through the frozen second edit reproduced every outcome. A separate text parser and edit truth table reproduced the native judgment counts for every free report.

The [replay summary](summary.json) includes every gate, matched gain and loss, and the order breakdown for each arm. The [run archive](produce.tar.gz) contains weights, training traces, generated tokens, raw text, outcomes and the per-assignment audit. See the [reproduction instructions and model terms](REPRODUCE.md). This experiment tests a structured midpoint with a supplied role bit on reused development panels. The independent qualification remains unopened.
