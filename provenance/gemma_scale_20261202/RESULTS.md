# Gemma 2 scale screen for new grammar and report order

Gemma-2-2B-IT and Gemma-2-9B-IT ran in BF16 on the same RTX 5090 with the same prompts, training budget and scoring rules. Both backbones were frozen. The 9B checkpoint is the official Gemma-2-9B-IT snapshot, revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`.

## Raw conditional teacher readout

The experiment reused the previously scored conditional teacher development panel, including new grammar and flag names, three representations and both answer orders. Each model used its midpoint as the capture and injection layer. The last four layers received a rank-16 reader adapter trained from a zero residual for 192 steps. The previously published 2B reader started from a literal-trained adapter. That historical result and the Section 4 lexical map are separate comparisons.

| Size | Stage | Fitting audit | Matched on fresh panel | Correct opposed reversal | Zero state | Literal text with fitted reader | Strict units |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2b | source | 64/128 | 259/512 | 0/512 | 256/512 | 265/512 | 0/16 |
| 2b | cases | 61/128 | 256/512 | 2/512 | 256/512 | 377/512 | 0/16 |
| 2b | rule | 64/128 | 134/256 | 0/256 | 128/256 | 134/256 | 0/16 |
| 9b | source | 64/128 | 256/512 | 0/512 | 256/512 | 491/512 | 0/16 |
| 9b | cases | 65/128 | 252/512 | 0/512 | 256/512 | 496/512 | 0/16 |
| 9b | rule | 63/128 | 129/256 | 0/256 | 128/256 | 228/256 | 0/16 |

Neither reader passed the gate. Both were also close to half correct on the fixed diagnostic subset of the fitting panel. The 9B model usually solved the same fresh decision from literal text. Under this initialization and budget, the contrast localizes difficulty to learning or using this raw-slot interface. The training check leaves the isolated effect of fresh wording unresolved.

## Report writing under display-order changes

Each model's rank-8 writer saw the same 512 unbalanced table presentations twice. The two writers used the same objective and 128 updates. The held-out assignments were balanced. Each display order in the table below represents the same 24 physical tables with two opposed defaults per table. Both exact report and direct state controls completed every subsequent choice. Reports were scored through the same frozen 2B recipient and second edit.

| Size | Writer | Both donors preserved four rows by input rotation (/24 each) | Exact four-row reports /192 | Correct defaults in both reports /96 | Complete next-edit judgments /96 | Joint with four rows (/96 pairs) | EOS or cap |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 2b | base | 11, 0, 0, 1 | 25 | 0 | 0 | 0 | 192 EOS, 0 cap |
| 2b | trained | 24, 9, 17, 21 | 146 | 14 | 14 | 12 | 192 EOS, 0 cap |
| 9b | base | 21, 8, 18, 19 | 138 | 6 | 6 | 6 | 192 EOS, 0 cap |
| 9b | trained | 22, 18, 19, 20 | 164 | 87 | 87 | 73 | 192 EOS, 0 cap |

Display order varies within the same physical table. Report fidelity and the next edit's success are scored separately because the fixed editor can use the reported default even when a reported coordinate is wrong. Each fit uses a single schedule. After fitting, the harder shift cost 15 of 24 exact both-donor tables in 2B and four in 9B. The 9B writer reached 164/192 exact reports, the numerical floor used in the separate four-objective study. The writer size and fit comparison uses one training schedule and the same previously scored development tables. The independent qualification bank stays sealed.

## Execution and replay

The first 2B attempt stopped at entry to the raw phase because the source seal was omitted from the call. The corrected run started both fits from scratch. The first 9B attempt completed all raw training and evaluation, then stopped before writer fitting because its deployment configuration lists only generic EOS. The resumed run verified the raw phase and explicitly added the Gemma chat-template turn terminator (107) to the stop set. Both writer fits used the same effective stop IDs (1 and 107) and cap (160).

CPU replay checked all 20,480 raw decision records and 768 generated writer reports, including each report's parsed fields, updated rows and native outcomes. The two arms match in training and evaluation panel hashes. [Full run archive](scale-run.tgz) · [Machine-readable verified summary](verified-summary.json) · [Pre-run protocol](PLAN.md)

## Reproduce

Use the revisions in the runner and a clean checkout of each source commit recorded in the archive. Replay requires no model and continues to use the hash-checked frozen 2B native reader bank.

```sh
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/run_gemma_scale.py --check
tar -xzf provenance/gemma_scale_20261202/scale-run.tgz -C "$UNUSED_OR_EMPTY_DIRECTORY"
python scripts/verify_gemma_scale.py "$UNUSED_OR_EMPTY_DIRECTORY/2b" "$UNUSED_OR_EMPTY_DIRECTORY/9b-resumed"
```

Train a fresh arm with `python scripts/run_gemma_scale.py --size 2b --checkpoint "$GEMMA_2B_SNAPSHOT" --out "$NEW_OUTPUT"` and substitute the 9B size and snapshot to repeat the other arm. Recorded parameter and file hashes come from the actual execution.

The two completed phases and the reuse receipt are in the public archive. The original terminal logs are retained with the local run.
