# Why did fewer questions have a positive correct-answer margin?

This post-hoc comparison matches the same 1,536 fitting questions across the full-prefix teacher, the initial relay and the relay after 64 updates. It uses the recorded A and B logits of both donors and both answer orders. Each question receives equal weight in the table. The optimizer gave equal total weight to each of four probe categories. The fitting panel comprises four physical tables.

| Route | Correct | Wrong | Exact ties | Correct among non-ties | Mean absolute A/B logit difference | Mean binary KL from teacher (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full teacher | 1,422 | 113 | 1 | 1,422/1,535 | 8.5981 | 0 |
| Initial relay | 747 | 752 | 37 | 747/1,499 (49.8%) | 1.3518 | 0.93854 |
| Step-64 relay | 500 | 494 | 542 | 500/994 (50.3%) | 0.1027 | 0.65862 |

Of the 747 questions initially answered correctly, 199 stayed correct, 262 became ties and 286 became wrong. In the other direction, 289 previously wrong answers and 12 previous ties became correct. The increase in ties accounts for the decline in the number of correct and incorrect decisions together. The sign on the remaining non-tied comparisons agreed with the formal answer about half the time at both checkpoints.

For a fixed reference that assigns each answer probability 0.5, the same teacher logits give a mean KL of 0.65593 nats. Giving pre-edit, no-op, target and preserved-row questions one quarter of the weight each yields 0.95654 nats for the initial relay, 0.65379 for the trained relay and 0.65060 for equal probabilities. This reweighting uses the entire four-table fitting panel. Both weighting schemes place the trained relay near the equal-probability reference, which also has a slightly lower KL within every probe category. These measurements locate a contraction of the recorded choice margins. The experiment did not vary numerical precision or the learning rate, so their individual contributions remain open.

[Counts, transitions and KL by input type](result.json) · [Standalone replay](replay.py)

Pass the directory containing the three extracted route directories to the replay script. It checks every closed observation file and matches the question and text hashes and formal answers.

```sh
python3 provenance/relay_distillation_20261203/margin_audit/replay.py "$evaluation"
```
