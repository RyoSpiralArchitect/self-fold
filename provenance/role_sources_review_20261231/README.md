# Which supplier switches survive a second table?

[Study 34](../role_sources_20261226/RESULTS.md) changed the person supplying four cache
positions. A pass requires the destination to follow that person while the other
three answers stay faithful to the visible table. Requiring the same switch on
the complementary table cuts 954 passes to **115 of 2,304**. These 115 come from
only **7 of 16 nouns**. Radios (28), satellites (27) and tablets (24) account
for 79. Asking for both clause orders leaves **33 of 1,152** matched moves across
six nouns. Each matched move consumes two directions.

| Visible prefix | Copy | Saved gains | Nouns with a pass | Both orders | Nouns with a pass at both orders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original four rows | 69 | 954 | 16 | 375 | 16 |
| Complementary four rows | 49 | 222 | 7 | 73 | 6 |
| Both tables | 7 | 115 | 7 | 33 | 6 |
| Original editor's full report | 0 | 223 | 16 | 5 | 4 |
| Opposite editor's full report | 46 | 231 | 16 | 12 | 6 |
| Both full reports | 0 | 124 | 16 | 1 | 1 |

The first two count columns use 2,304 directions each. The last three refer to
the saved gains. Each noun contributes 144 directions or 72 matched moves.
The two intersections were added after seeing the first half, as recorded in
[the original note](../role_sources_20261226/REVERSAL.md).
Across both tables the saved gains added 112 complete successes and lost four.
Preservation of the other three rows alone fell from 2,083 to 2,028
(41 gained, 96 lost). The supplier had already computed a destination edit.
These counts give no estimate of generalization to an unseen noun.

## Separate check without a transplant

The [archived report analysis](../role_sources_20261226/crossed_reports.py)
uses the field `signed_strict_ids` for pairs that passed the two crossed reads.
The [scoring rule](../../experiments/relay_distillation/role_sources_score_b.py)
adds a condition for strict success. The state alone must fail against the
swapped table in **both** directions. [The recount](signed.json) names the
first list `signed_crossed_ids` and reserves `signed_strict_ids` for the
filtered list. The state alone passed 0 of 768 units, so the two lists agree
here. Two of 384 pairs passed with the self-written four rows. Neither worked
in both clause orders.

## Verification

[All 96 cells](nouns.csv) include zeros, gained and lost directions, menu ties,
top-token counts and matched-order denominators. From the repository root run

```bash
PYTHONPATH=src:scripts:. python3 -S -m provenance.role_sources_review_20261231.audit
```

The check replays the archived decisions, reconciles every metric against
both halves and the full panel, and tests the additional state-only condition.
The original [replay](../role_sources_20261226/REPLAY.md) remains unchanged.

## 日本語

元の表で成功した954方向を、4行の割り当てをすべて反転した表でも検査した。
両方で通るのは115方向で、16名詞中7名詞に限られる。うち79方向をラジオ、
人工衛星、タブレットが占めた。節順も両方で通るのは1,152通り中33通り、
6名詞だった。供給側はすでに指定行を編集している。他の3行の保持は、
両表を要求すると単純コピーの2,083方向から2,028方向に減った。

移植を使わない別の検査では、報告を交換しても両方向が通る対から、
交換後の表に内部状態だけで正答できた向きのある対を除いた。
該当は768組中0組だったため、自作報告で通った384対中2対はそのまま残った。
いずれも両方の節順では通らなかった。
