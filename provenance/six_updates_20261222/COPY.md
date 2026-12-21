# Native execution amendment before the first draw

The initial training-pool screen failed at revision `d6ff8a2` after 93
complete donor journals (720 donor records). No training batch had been
drawn. There were no updates. The inspection and scoring panels had not been
opened. We kept [the failure](copy-failure/interruption.json), its
[runtime](copy-failure/runtime.json), [trace with machine paths removed](copy-failure/trace.txt)
and [complete original journal bytes](copy-failure/journals.jsonl.gz).
The compressed stream contains the original JSON arrays, one per journal.

## What differed

[Replaying just the affected table](inspect_copy.py) at `94fe540` compared
all 12 gain-one states with direct CPU splices, without querying a
transferred state. The [diagnosis](copy-failure/diagnosis.json) located one
differing BF16 element. For donor 1 of `word-transfer-eyedroppers-09`,
moving set3 to set1, key layer 18 (zero based), index [0, 6, 80, 143],
the direct splice held negative zero (0x8000). The arithmetic splice held
positive zero (0x0000). A unit gain leaves a zero residual. Adding that
residual can change the sign of a negative source zero. The two numbers
compare equal but their serialized states have different hashes.

## What changes for the rerun

Use [unit_copy.py](unit_copy.py) as the study-local entry point for the
screen and all later gain measurements and training. It explicitly binds
the same correction in the measurement, training-example and optimizer
paths for the duration of one invocation. It calls the original splice
and only restores the sign when the gain is exactly one, the incoming
value is negative zero and the output is numerically zero. The expression
`−(+0 − x)` preserves a derivative of one at the affected element.
The [tests](../../tests/test_six_updates_copy.py) cover exact bytes, all-unit
and mixed gains, untouched non-unit values and gain gradients.

The original modules, precommitted [protocol](PROTOCOL.md), eligibility,
candidate inputs, stage order, selection, training budget and outcomes
are unchanged. The original byte check remains mandatory on every copy.
No table may be removed. Preserve the interrupted screen separately.
Repeat the unclosed screen, which did not produce the replay manifest or
the compressed measurement file. Require all 93 journal arrays to match
the earlier bytes and the affected donor to match the direct hash before
drawing any batches. Bind the correction and this note to each later gain
stage. Do not repeat any training update.

## Additional cost

Keep recovery work outside the successful-stage ledger. The original
screen saved 5,760 transfer judgments. The first failing state in the
reconstruction followed nine further donor measurements in the same
unfinished journal. Its 72 earlier judgments are inferred from execution
order and were never archived as observations. The same reconstruction
implies 3,712 intact replay judgments in the interrupted screen. The
diagnosis used 48 intact replay judgments. Add eight calibration judgments
per invocation. No recovery measurement can enter a decision twice.
