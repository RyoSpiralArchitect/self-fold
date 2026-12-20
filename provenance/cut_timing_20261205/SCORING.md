# Scoring the same edited row with different report access

Each score uses the 64 model-written reports already checked for all four row assignments and both named roles. The 64 reports come from 8 physical tables × 2 clause orders × 2 opposed donors × 2 writing-cue orders. The four edits fork independently from each report. A target reversal requires the native A/B choice to select the correct action for both donors in both answer orders. Untouched-row preservation requires all 12 choices on the other three rows to be correct. A joint success requires all 16 choices. Zero logit margins fail. The primary panel contains 128 paired edit units. Both reports satisfy the earlier fixed report grammar in 96 of those units.

The scorer recomputes expected answers from the original table and donor, verifies question hashes and margins, and compares every scored report with its archived bytes. For the corresponding historical receivers it also checks the stored updated-state hashes and all native judgments, including greedy tokens. The six routes run once with the learned relay offsets and once with zero offsets. Each of the 12 conditions contributes 2,048 choices.

- `strata.all` gives the main counts. `addressed_hits` and `untouched_hits` are individual choices. `single_donor_target` counts single-donor edits correct in both answer orders. `target`, `retained`, and `joint` require both donors to succeed. `greedy_hits` uses each question's unrestricted top token. Labels `full_target_correct`, `full_retained_correct`, and `full_joint_correct` select exactly the units meeting the named outcome on the full route at that same offset setting. Empty support is counted as zero units.
- `donor_gaps` in the calculation are the physical second-action margin under donor 1 minus that under donor 0, after reversing the sign of the physical A/B margin when needed. A positive gap means the score moved toward donor 1's action when its source replaced donor 0. Both labels may still be wrong or tied. `positive_shift_both` requires a positive gap in each answer order. The median in a stratum includes its two order-specific gaps per unit.
- In `paired_changes`, `B-vs-A` records which of the same units passed only B (gain), only A (loss), both, or neither. `offset_changes` compares learned versus zero on the same route. `collapsed` requires all eligible conditions of both writing cues, both source-clause orders, both together, or a full physical table to pass.
- In `factorial`, four binary digits describe the success of one matched edit under `early_suffix`, `late_suffix`, `restored`, and `full`, in that order. The edited suffix, including the first eight relay positions and the literal edit tokens, is available for querying in all four. The restored route appends an early-computed suffix to the original prefix. Its query has access to report content which the edit did not see. For an outcome, the reported difference-in-differences count is the sum of full + early_suffix − late_suffix − restored. The matched patterns distinguish simultaneous requirements from different subsets benefitting under different conditions.

All 128 units reuse eight existing tables, and counts across cue orders can repeat the same text. These are paired descriptive comparisons. `result.json` contains decimal margins and integer counts without rounding to whole percentages.

From the repository root, replay with standard Python.

```sh
python3 -S -m experiments.relay_distillation.cut_timing_score | cmp - provenance/cut_timing_20261205/result.json
```
