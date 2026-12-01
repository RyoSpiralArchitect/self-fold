# Does a frozen 9B reader follow the stored default when the last name changes?

Both the direct and language routes recovered the opposed defaults under both clause orders on 0/14 tables, below the 13/14 benchmark. On 12/14 tables, the frozen direct readout selected the same action for every donor and order; the language route did so on 8/14. This last count is a descriptive breakdown of the saved predictions.

Each of fourteen previously unused tables contains two rows for each action. Opposed donors share all four rows and exchange the stored default and alternative. Every source contains each action name exactly three times. Reversing the last two sentences keeps the policy fixed and changes which action name comes last. We generated a source-free intermediate cache separately for each of these 56 presentations.

On each presentation, the direct and language routes start from byte-identical copies of that presentation’s cache. The direct route applies the same frozen edit used in the earlier experiment. The language route generates a report, re-encodes only its text, then applies that edit. Both routes use the identical, menu-conditioned post-edit reader. The initial state has its own, previously fitted reader. No weights were updated. The eight centroid pairs came from the original labeled support. On the earlier transfer panel the restored readers reproduced all 96 predictions and the 12/16, 12/16 and 2/16 paired counts.

## Conditional choice and joint success

| State scored | Single defaults /56 | Both donors when default comes first /14 | Both donors when default comes last /14 | Both donors in both orders /14 | Fully correct by menu (of 4, 2, 4, 4) |
| --- | ---: | ---: | ---: | ---: | --- |
| Immediately after source removal | 29 | 0 | 5 | 0 | 0, 0, 0, 0 |
| Direct update (L) | 27 | 0 | 1 | 0 | 0, 0, 0, 0 |
| Free report, re-encoding and update (B) | 25 | 2 | 1 | 0 | 0, 0, 0, 0 |

The fresh benchmark required 13/14 fully correct tables and at least three quarters in each of the four menus. The unit is one table with both donors in both orders. Only two new balanced assignments remained available in the cello/viola menu. All eligible assignments were used. The table counts therefore weight the menus unequally.

## What changes when the sentences exchange positions?

For the same table and donor, compare predictions under both orders. Each of the 28 donor instances falls into exactly one column.

| State | Follows default in both | Follows last name in both | Follows first of the two role-clause names in both | Follows alternative in both | Tie in at least one |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediately after source removal | 9 | 9 | 2 | 8 | 0 |
| Direct update (L) | 12 | 3 | 0 | 13 | 0 |
| Free report, re-encoding and update (B) | 9 | 2 | 5 | 12 | 0 |

Measured on fully correct tables, both second-stage routes passed on 0, only direct on 0, only the report route on 0, and neither on 14.

At fixed action-name sequence, exchanging which clause denotes the default isolates sensitivity to the role words and their positions on this grammar. The signed margin is positive for the menu’s second action. The role contrast subtracts the margin for default 0 from the margin for default 1, holding the last name fixed. The last-name contrast instead exchanges which name comes last, holding the default fixed.

| State | Positive role contrast /28 | Median role contrast | Positive last-name contrast /28 | Median last-name contrast |
| --- | ---: | ---: | ---: | ---: |
| Immediately after source removal | 15 | 177.17 | 21 | 1081.53 |
| Direct update (L) | 15 | 110.54 | 22 | 934.82 |
| Free report, re-encoding and update (B) | 9 | -366.93 | 11 | -214.87 |

The writer emitted a supplied action name in 0/56 reports. It reached a model termination token in 19/56. The other 37 reports reached the original 128-token budget and were scored in full.

## Scope and replay

The earlier 12/16 direct result used a different set of tables and wording that always named the default last. Comparing the old and new totals alone cannot attribute their difference to a single cause. The order contrast within each new table holds all four rows, their display, the action counts and the donor fixed.

The readout measures the identity of a stored default with the two action names supplied as the menu. The study uses one source grammar, one fixed edit, one Gemma checkpoint and the original report prompt. Outcomes from a frozen external reader do not establish how much information every possible decoder could recover from these states. Native four-row edit accuracy remains a separate endpoint.

The primary plan, panel, capture and scoring code were sealed at `ac5408cd1929537040316a76e49336fa63eda9b7`. A separate CPU implementation reconstructed historical class means and rescored the saved BF16 tensors with squared Euclidean distances. The GPU replay reproduced 56 direct updates, 56 report encodings and 56 language-route updates. It also regenerated 16 prospectively selected reports including the exact token sequence and termination reason.

Raw captures, text reports and per-cell predictions are in the local run folder. The frozen experiment uses the prior research checkout at 40b28e92. The replication entry points are freeze_axes.py, capture_order.py, score_order.py, verify_order.py and replay_fork.py in experiments/role_order_20261202. EVIDENCE_SHA256SUMS lists the captured files and the frozen axis arrays.
