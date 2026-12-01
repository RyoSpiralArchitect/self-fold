# Matched active and random selection for a 9B report writer

One optimizer step met the registered improvement and retention criteria in validation and in a separate final panel. On the 32 final tables, the starting writer succeeded on 18, active selection on 23 and matched random selection on 20. All 32 tables had exact rows under all three endpoints. Correct opposed defaults and their downstream choices account for the gain.

Both groups began at the paired-row writer endpoint from PR 48. A shared acquisition run generated 192 reports across 48 tables, two input orders and two opposed donors. The instability score counts coordinates whose emitted actions change between the two displays for the same donor. Each arm queried 16 tables, two per menu. Four of the active slots used random exploration. The supplied table verified the target labels. Each fit then took 16 updates, eight reports per update and 264 supervised tokens per update.

Across the pool, 7/48 tables exhibited an unstable coordinate. Active selection captured 6, random selection captured 1, and the arms shared 11/16 selected tables. On retrospective scoring, 24/48 tables had at least one failed donor presentation. Active selection acquired 10 such tables, and random selection acquired eight. At the selected first step each fit consumed eight reports from four tables. The arms shared two of those four tables. One of the four active tables and none of the four random tables had a cross-display row disagreement.

## Validation on held-out assignments

Each target and canonical display panel has 32 physical tables. A target success requires exact coordinate–action bindings for both donors, both opposed defaults, and all 112 next choices correct per donor. The adapted 9B writers produce the reports. The second edit and the 2B native score bank are frozen. Other-skill items require correct 9B full-vocabulary next tokens in both A/B orders. There are eight strict items in each skill family.

| Selection / updates | Both donors’ rows | Both defaults | Both complete next choices | Joint | Joint gained / lost vs zero | Canonical joint (lost) | Strict items lost in arithmetic / language / reasoning / row lookup |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline/0 | 32 | 17 | 17 | 17 | 0 / 0 | 22 (0) | 0 / 0 / 0 / 0 |
| active/1 | 32 | 20 | 20 | 20 | 4 / 1 | 25 (0) | 0 / 0 / 0 / 0 |
| random/1 | 32 | 19 | 19 | 19 | 3 / 1 | 24 (0) | 0 / 0 / 0 / 0 |
| active/4 | 29 | 22 | 22 | 19 | 6 / 4 | 24 (6) | 0 / 0 / 0 / 0 |
| random/4 | 31 | 26 | 26 | 25 | 10 / 2 | 28 (2) | 0 / 0 / 0 / 0 |
| active/16 | 30 | 27 | 27 | 25 | 9 / 1 | 26 (1) | 0 / 0 / 0 / 0 |
| random/16 | 31 | 26 | 26 | 25 | 9 / 1 | 29 (1) | 0 / 0 / 0 / 0 |

Zero-update strict retention scores were arithmetic 3/8, language 8/8, policy_row 7/8, reasoning 8/8. Direct state and exact text each passed all 32 target tables.

## Locked checkpoint decision

The plan required a gain of at least two joint tables over step zero, zero losses among originally correct canonical tables and other-skill items, and informative starting scores. Superiority to random selection additionally required at least one more joint table than random selection at matched steps. The first passing checkpoints at validation were active = 1, active_advantage = 1, random = 1.

Both arms and the starting writer were evaluated once on the final holdout at one update.

## Final holdout

The final panel comprised 32 further assignments from the same eight menus.

| Selection / updates | Both donors’ rows | Both defaults | Both complete next choices | Joint | Joint gained / lost vs zero | Canonical joint (lost) | Strict items lost in arithmetic / language / reasoning / row lookup |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline/0 | 32 | 18 | 18 | 18 | 0 / 0 | 26 (0) | 0 / 0 / 0 / 0 |
| active/1 | 32 | 23 | 23 | 23 | 6 / 1 | 31 (0) | 0 / 0 / 0 / 0 |
| random/1 | 32 | 20 | 20 | 20 | 3 / 1 | 32 (0) | 0 / 0 / 0 / 0 |

Zero-update strict retention scores were arithmetic 6/8, language 8/8, policy_row 8/8, reasoning 7/8. Direct state and exact text each passed all 32 target tables.

Both fits again met the prespecified gain over zero and retained every previously correct canonical table and strict ability item. Against matched random selection, active selection recovered three final successes and lost zero. Two of those three tables used the front/back door menu and one used the brass/steel keys menu. Against the starting writer, active selection gained six tables and lost one on the target display. Both fits lost that same target table. These counts support a one-step active advantage on this panel and schedule. The four and sixteen update validation checkpoints failed retention on the canonical panel.

## Scope and replay

The eight menus contain 16 action names unseen in the writer’s previous training. The pool, validation and final splits share those menus and have disjoint table assignments, including complementary patterns as a group. The experiment measures one initialization, acquisition lottery and training schedule. Retention describes these finite probes.

The CPU check validated 192 acquisition and 1280 evaluation reports and their stop records, checkpoint hashes, exposure counts and the development-to-final lock. Both reductions reproduced the saved summaries exactly. The source seal is 4e1d4435941b3568c77ae0f6acf74dd7198c9e5c.

After extracting the run archive, the reduction can be repeated from the sealed source, using the experiment's Torch environment. For validation give `--lock` a fresh path. The final reduction reads the saved decision.

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/score_active9.py --run "$EXTRACTED/development" --bank "$EXTRACTED/self-fold-active9-bank-20261202" --out "$NEW/validation.json" --lock "$NEW/selection.json" --split validation
python scripts/score_active9.py --run "$EXTRACTED/final" --bank "$EXTRACTED/self-fold-active9-bank-20261202" --out "$NEW/final.json" --lock "$NEW/selection.json" --split final
```

[Sealed protocol](PLAN.md) · [Table design](TABLES.md) · [Validation scores](validation.json) · [Checkpoint decision](selection.json) · [Final scores](final.json) · [Raw run and scoring bank](active9-evidence.tgz)
