# Paired row supervision and opposed defaults in the 9B writer

On four unseen input orders, the paired objective reduced joint success from 81 to 79 of 96 opposed-donor presentations. Both donors gave the correct opposed defaults and all downstream choices in 91/96 presentations, up from 90/96. Exact four-row reports fell from 173 to 170 of 192. The candidate missed the improvement criterion in the [sealed plan](PLAN.md).

Both 9B writers used 12 input display orders and canonical reports. The control used the original report and branch supervision. The candidate added cross-entropy on each correct row action and Jensen–Shannon agreement between opposed donors at the same four coordinates. Both fits kept the original supervision on each donor's own default. The control already arranged opposed donors together in each batch. The test compares the two loss additions jointly.

| Evaluation order | Objective | Exact reports /192 | Both donors' four rows /96 | Both defaults /96 | All next choices /96 | Joint /96 | Joint in all four orders /24 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unseen | Original | 173 | 83 | 90 | 90 | 81 | 12 |
| Unseen | Paired rows | 170 | 82 | 91 | 91 | 79 | 11 |
| Cyclic | Original | 171 | 83 | 93 | 93 | 82 | 13 |
| Cyclic | Paired rows | 173 | 84 | 93 | 93 | 82 | 14 |

A joint success requires both donors to preserve the four coordinate–action assignments, produce their respective opposed default names, and answer all 112 downstream checks correctly per donor. Direct state and exact text each passed 96/96 on both panels. On unseen orders the paired objective recovered four joint successes and lost six. The four menu counts changed by +1, −1, −1 and −1. The candidate passed the anchor, exact-report floor and default and downstream retention checks. It missed the minimum joint gain of five and the improvement on at least three menus. Cyclic orders had four joint recoveries and four losses.

On unseen orders the two donors agreed on the same wrong four-row table in 8/96 candidate presentations versus 6/96 control. Twelve candidate pairs had complete downstream success despite a row error, versus nine control pairs. In all 768 writer reports across both panels, a correct parsed default coincided with 112/112 correct downstream checks. A wrong or missing default coincided with 0/112. The four-row endpoint therefore measures information that the downstream check alone does not distinguish on these panels. The 9B model wrote the reports. Both arms used the same parser, frozen second edit and stored Gemma 2 2B native scores.

## Execution and scope

The candidate began from the [original 9B run](../input_order_only_20261202/RESULTS.md)'s saved initialization. Each arm used the same 256 updates, 2,048 exposures, 404,736 non-padding tokens, 440,096 padding-inclusive tokens, 84,224 supervised tokens and 425,984 trainable parameters. Both panels reuse 24 development assignments across four familiar menus. The primary orders were held out from both fits. This test uses one training schedule.

The real 9B run emitted 384 new reports. All reached native EOS. Saved token IDs reproduce all texts and stop classifications. The original run stopped during the final summary check because JSON uses string menu keys. The reduction serialized both sides equivalently and closed the archive from the original fit and outputs. The adapter, training trace and reports are byte-identical to the first run. The fit source was `1b31241766f450b3a86889708df929d5ab8e7a5b`. The reduction correction was `9f56be5790f697752a186a038a00452b63e51be1`. CPU replay reproduced all 1,536 route presentations, including the archived control and both anchors.

For subsequent fits the runner records both backbone hashes and the digests of the generated files after verifying the frozen backbone. Recovery accepts the historical run by its exact raw-file hashes. It checks any completed reduction against the recomputed values before filling missing files in a new directory.

The [closed archive](run.tgz) includes the original training trace and adapter, new greedy reports, scored outcomes and Gemma notices. The [summary](summary.json) reports per-order and per-menu counts and paired changes. Replay uses the prior 9B archive at the path bound in the script.

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dest="$(mktemp -d)"
tar -xzf provenance/paired_default_9b_20261202/run.tgz -C "$dest"
python scripts/fit_paired_default_9b.py --reduce "$dest/run"
```
