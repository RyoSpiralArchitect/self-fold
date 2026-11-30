# Reproducing the four-arm donor experiment

The [registered plan](../PLAN.md) fixes the base adapter, four objectives, three batch schedules, generation order and gate. Each fit starts from the structured-report adapter that preceded PR #42. The original paired-writer run supplies the frozen recipient logits. The final reader receives one hard action row and a question, so its saved full-vocabulary winner and A/B logits can be reused for each identical input.

## Replay the reports

Run the following from the repository root in its Python environment. The replay uses the reports, model weights recorded by hash, stored recipient scores and the frozen second edit. It regenerates the parsed fields, outcomes, paired comparisons and gate decision. It also checks the 256 batch indices for each of the twelve fits.

```sh
study=provenance/paired_row_objectives_20261124/run_20261130
run_data=$(mktemp -d)
tar -xzf "$study/produce.tar.gz" -C "$run_data"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$study/verify_row_study.py" "$run_data" > "$run_data/replay.json"
cmp "$run_data/replay.json" "$study/summary.json"
```

Each numbered directory in the archive corresponds to one batch-order seed. Its four `.npz` files are trained writer adapters. The training logs include example indices and component losses. Each line of `reports.jsonl` contains a prompt hash, generated tokens, free text and stopping reason. The outcomes include the second edit's four output rows for every mask and each donor's count of correct decisions. The audit includes the four display orders for each physical assignment and identifies pairs where both donors share a wrong row.

## Repeat the GPU run

Use the clean scientific-source commit `2df358113b60c5fc638124f7c1043237a7a76220`, the Gemma-2-2B-IT snapshot `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`, and the recipient environment recorded in `host.json` (Torch 2.13.0+cu132, Transformers 4.57.1). The original training ran on an RTX 5090. The stored-report replay checks exact outcomes from the archive. Numerical identity on a new GPU fit depends on the execution environment. Set `NEW_OUTPUT` to an unused path outside the checkout and `GEMMA_CHECKPOINT` to the local snapshot.

```sh
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/fit_paired_row_objectives.py --run "$NEW_OUTPUT" \
  --checkpoint "$GEMMA_CHECKPOINT" --seal 2df358113b60c5fc638124f7c1043237a7a76220
```

The learned adapters and model-derived records carry the [Gemma terms, notice and use policy](../../structured_report_20261122/ARTIFACT_LICENSE.md). The study code and documentation use [Apache-2.0](../../../LICENSE).
