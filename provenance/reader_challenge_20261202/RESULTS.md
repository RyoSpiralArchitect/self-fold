# Which defaults can another reader recover?

Two analyses revisit existing Gemma 2 9B measurements. Both change the external reader. The first fits new readouts to full direct-route caches. The second calibrates a single recorded score on faithful reports. The latter recovered both defaults for 15/24 tables just after report encoding and 12/24 after the edit. These are external predictions on complete, correct reports supplied by the experimenter. The native Gemma choices in [Table 3 of v1.2.0](https://github.com/RyoSpiralArchitect/self-fold/blob/v1.2.0/paper/working.md#51-can-the-model-use-the-state-itself) are unchanged.

We fixed the data, hyperparameters, scoring and decision rules in [the development protocol](../../experiments/reader_challenge_20261202/PLAN.md) at commit `eb431ddab57c4b6a60b1b98dbabd32e1a777effd`. Earlier results on these panels were known. No new model inference, optimization of Gemma weights, or selection among alternative layers or hyperparameters was performed.

## A fixed support bank, three readouts

Within each of four known menus, we used eight labeled direct post-edit caches (four assignments, both donors). Each cache contains the keys and values from all 42 layers at eight positions. Each reader receives one cache plus its menu. The nearest-mean rule asks whether the class centers learned on direct states also read states reached through language. Linear ridge and Gaussian kernel ridge used exactly the same support and fixed regularization. The Gaussian bandwidth used only support distances. Support and the two evaluation panels share no assignments or complements within menu. The second panel also changes the balance and order of mentions.

Cells give correct single predictions and, in parentheses, complete physical tables. A table requires both donors; on the order-crossed panel it additionally requires both clause orders.

| Evaluation and route | Nearest mean | Linear ridge | Gaussian kernel ridge |
| --- | ---: | ---: | ---: |
| Default always last, direct (32 presentations, 16 tables) | 27 (12) | 29 (13) | 29 (13) |
| Default always last, report | 17 (2) | 17 (2) | 16 (0) |
| Both clause orders, direct (56 presentations, 14 tables) | 27 (0) | 27 (0) | 28 (0) |
| Both clause orders, report | 25 (0) | 26 (0) | 28 (0) |

Each alternative gained one complete default-last direct table over the centroid and lost none. All three direct readers fell short of the original 14/16 floor. The two report tables recovered by linear ridge and the two recovered by nearest mean were disjoint. All three readers missed the 13/14 order-crossed floor on both routes. These tests establish the behavior of specified direct-trained readouts under a shift in source wording and assignments. They leave open what a reader trained on order-balanced examples might recover.

The nearest-mean margins and decisions reproduced the archive for all 176 held-out caches. Independently swapping labels within the four support pairs of each menu gave expected strict counts on the crossed panel of 0, 0, 0 for the direct route and 0.125, 0.125, 0 for the report route in column order. Giving both donors the same cache gave zero complete tables throughout. The [per-presentation predictions, per-menu and per-order totals, matched gains and losses, and label controls](result.json) accompany the [raw-state verification](state_verification.json).

## Faithful text on its own score scale

The existing controls supplied the correct default alone, two role fields, or all four rows plus the default. We used the third format only. Its 384 presentations reduce to 48 distinct texts: 24 tables in four known menus, two opposed donors per table. All eight repetitions of a text had exactly the same score and state fingerprint within stage. The score is the signed margin along the original direct-trained classifier’s axis. We used one axis just after encoding and the corresponding post-edit axis after the update.

In each menu we held out one four-row assignment and its complement. Using the four remaining assignments (eight labeled texts), we estimated a score mean for each donor and assigned a held-out score to the nearer mean. The two means determine both the threshold and its orientation. Three folds per menu cover its six assignments. Texts, assignments and state fingerprints were disjoint across training and testing in each fold. Both stages used their own fits. No additional dimensions of the cache entered this calibration.

| Stage and reader | Correct texts /48 | Opposed tables /24 | Complete tables by menu (six per menu) |
| --- | ---: | ---: | --- |
| Immediately after encoding, original boundary | 24 | 0 | 0, 0, 0, 0 |
| Immediately after encoding, recalibrated | 34 | 15 | 4, 5, 3, 3 |
| After the edit, original boundary | 24 | 0 | 0, 0, 0, 0 |
| After the edit, recalibrated | 31 | 12 | 3, 3, 3, 3 |

Eight of the 24 physical tables had contributed direct-route states under earlier wording to the original score axis. Within each calibration fold, the threshold and its orientation were fitted on other assignments. Each faithful report named both actions twice in the four rows, then named the default a third time in the final field. The scores can therefore reflect the identity of the last or most frequent action. [Faithful report construction](../../experiments/reader_challenge_20261202/faithful_report_calibration.py)

| Physical tables | Both donors correct after encoding | Both donors correct after edit | Individual texts correct after encoding | Individual texts correct after edit |
| --- | ---: | ---: | ---: | ---: |
| Used to fit the original score axis | 5/8 | 4/8 | 11/16 | 11/16 |
| Outside that support | 10/16 | 8/16 | 23/32 | 20/32 |

To reproduce the split, match the menu and decimal mask in each `final-<menu>-<mask>` support ID (`menus[].support[].table_id`) to the corresponding `order-<menu>-<mask>` prediction ID (`predictions[].table`). The shared masks in menus 0, 1, 2 and 3 were respectively (03, 12), (05, 10), (06, 09) and (03, 12). At each stage, an individual text passes when `cross_fitted` equals `donor`. A table passes when both donor texts pass. [Original support IDs](geometry.json) · [Held-out predictions](faithful_report.json)

All 96 unique stage/text predictions were scored without ties. On this report format, some role information remained accessible in the original scalar score even where the original decision boundary always chose one name within a menu. The counts come from overlapping training folds on a previously studied finite bank. The two stages have different scoring axes and fits. The difference between 15 and 12 does not measure how much information the edit erased. This test does not assess a generated report, a new report grammar, an unknown menu or a native decision. [Folds, thresholds, individual text predictions and input digests](faithful_report.json)

## Reproducing the scores

From the repository root, NumPy is required for the full-cache readout replay. The faithful-text replay uses only Python’s standard library.

```sh
study=experiments/reader_challenge_20261202
evidence=provenance/reader_challenge_20261202
out=$(mktemp -d)
python3 "$study/fit_readers.py" "$evidence/geometry.json" "$out/result.json"
tar -xzf provenance/report_sweep_20261202/text-and-score-receipts.tgz -C "$out"
python3 "$study/faithful_report_calibration.py" "$out" > "$out/faithful.json"
cmp "$evidence/faithful_report.json" "$out/faithful.json"
```

The [portable geometry](geometry.json) stores training Gram matrices, held-out dot products and norms, state hashes and original reference margins. It suffices to refit all three readers without the model. Re-extraction requires the two previously retained tensor banks. With their locations supplied, the following commands verify payload hashes, reconstruct the geometry and independently check all 528 reader predictions and margins.

```sh
python3 "$study/export_geometry.py" --old-bank "$ORIGINAL_ROLE_BANK" --crossed-bank "$ORDER_BANK" --out "$out/geometry.json"
python3 "$study/verify_from_states.py" --old-bank "$ORIGINAL_ROLE_BANK" --crossed-bank "$ORDER_BANK" --result "$evidence/result.json"
```

Tensor and model-output provenance follows the [Gemma artifact notice](../report_sweep_20261202/ARTIFACT_LICENSE.md). The new scripts and research documentation use the repository’s Apache-2.0 license.
