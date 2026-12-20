# Do the eight learned relay positions carry the donor's default across more tables?

We ran the saved step-64 Gemma 2 9B IT relay on every physical assignment used in fitting. On the 12 tables outside the previous four-table analysis, correct decisions fell from 2,251/4,608 with the original relay to 1,410/4,608 after distillation. Exact A/B ties rose from 113 to 1,761. On each of the eight action menus in the full panel, the trained relay gave fewer correct choices and more ties under both row displays. The same intact model with access to the source got 4,341/4,608 of the additional decisions right. [Fixed protocol](PROTOCOL.md) · [Machine-readable counts](result.json)

## What was added

Six previously unscored menu pairs brought the panel from four physical tables to 16. A pair has two complementary assignments of the same actions to the four worlds. Both donors of a table prescribe the same initial rows and exchange the role of default. We evaluated both donors on a policy description and a supplied faithful report, in both role-clause orders. Questions covered all rows before an edit, after a no-op, and after each of four edits setting a single row to its stored default. Both A/B answer orders were tested. The second display reversed the order of the four source rows before encoding.

The full teacher, initial relay and trained relay each produced 12,288 judgments on the same RTX 5090. Of 36,864 total judgments, 4,608 repeat the original CPU inputs on CUDA to measure backend differences. The other 32,256 route-specific judgments cover previously unscored combinations. The table-level sample is 16 assignments in eight complementary menu pairs. Both displays and all three routes use those same assignments. The 16 reserved final assignments remain sealed. [Archive with native logits, greedy token IDs, frozen offsets, hashes and replay](REPLAY.md)

## Positive-margin decisions and actual donor reversals

A decision is correct when the gold A/B logit is strictly higher. The initial and step-64 relays retain the same eight physical positions with identical cache cuts. A donor reversal requires both donors to receive their correct, opposite actions for one edited-row question in a specified answer order.

| Panel | Route | Correct A/B choices | A/B ties | Correct first token across vocabulary | Correct donor reversals |
| --- | --- | ---: | ---: | ---: | ---: |
| Additional 12, fitted display | Full teacher | 4,341/4,608 | 4 | 4,340/4,608 | 237/384 |
| | Initial relay | 2,251/4,608 | 113 | 1,441/4,608 | 2/384 |
| | Step-64 relay | 1,410/4,608 | 1,761 | 1,962/4,608 | 0/384 |
| All 16, fitted display | Full teacher | 5,763/6,144 | 6 | 5,762/6,144 | 317/512 |
| | Initial relay | 3,000/6,144 | 159 | 1,844/6,144 | 3/512 |
| | Step-64 relay | 1,900/6,144 | 2,321 | 2,614/6,144 | 0/512 |
| All 16, reversed display | Full teacher | 5,834/6,144 | 9 | 5,834/6,144 | 308/512 |
| | Initial relay | 2,997/6,144 | 126 | 1,845/6,144 | 1/512 |
| | Step-64 relay | 1,879/6,144 | 2,387 | 2,633/6,144 | 1/512 |

The single trained reversal under the reversed display came from the supplied report for the ivory/umber tiles table `train-4-05`, with the alternative clause first and ON/ON edited. In the original A/B order the two donors had A-minus-B logits of +0.125 and −0.125. Exchanging the candidates gave +0.25 and +0.375, so both donors selected A. Across all 16 tables neither display yielded a trained reversal that passed both answer orders for the same form, clause and target (0/256 in each display).

![Change in correct and tied A/B choices on each menu](menu-comparison.png)

## Is there a donor signal below the decision boundary?

For each matched donor pair, measure the A/B margin favoring the first physical action, swapping its sign when the two answer labels exchange. Compare donors whose defaults are respectively the first and second action. A positive difference means the logits moved toward the new donor's default even if the top choice stayed the same.

On the additional 12 tables in fitted order the teacher's difference at the edited row pointed in the expected direction on 373 of 384 pairs. The initial relay gave 129 expected, 111 zero and 144 opposite differences. With the learned offsets these counts were 69, 249 and 66. Subtracting the same donor contrast averaged across the three untouched rows and averaging both answer orders gave positive, zero and negative differences on 76, 40 and 76 of 192 units for the trained relay (teacher 186, 0 and 6). We observed no consistent shift toward the donor specifically on the instructed row. These are comparisons of measured output logits. [Donor contrasts by form, display and menu](donor-contrast.json)

The median absolute A/B margin on the additional tables fell from 1.5 to 0.125. Giving equal weight to initial rows, no-op rows, edited targets and preserved rows, KL from the teacher fell from 1.04960 to 0.65380 nats. A fixed equal-probability prediction scores 0.65229 on the same teacher distributions. This reproduces the low contrast between the two answers on the original four tables. Both the description and the supplied report pass through the compact relay. This experiment leaves open the effect of generating a report from a working intermediate state.

## What the hardware comparison supports

On the original four tables, CPU and CUDA agreed on which A/B margin was positive, negative or tied for 1,528/1,536 teacher judgments, 1,467/1,536 initial-relay judgments and 1,225/1,536 trained-relay judgments. The CPU and CUDA positive-margin counts for the trained checkpoint were 500 and 490, respectively. Working within CUDA preserves a matched comparison for every cell in the expansion. The added tables belong to different menu pairs from the first four and were seen during optimization. The observations therefore describe this checkpoint's fitting behavior and its response to a change of display.

The [donor contrast script](../../experiments/relay_distillation/expanded_donor_contrast.py) reads the extracted `expansion/` directory and checks the saved per-fork file digests. The [figure script](../../experiments/relay_distillation/plot_expanded_menus.py) reads the primary reducer output.

```sh
d=provenance/relay_expansion_20261204
python3 experiments/relay_distillation/expanded_donor_contrast.py "$stage/expansion" "$stage/donor-contrast.json"
cmp "$stage/donor-contrast.json" "$d/donor-contrast.json"
python3 experiments/relay_distillation/plot_expanded_menus.py "$d/result.json" "$stage/menu-comparison.png"
```
