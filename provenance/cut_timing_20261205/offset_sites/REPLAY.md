# Replaying the full-context offset-site comparison

Use the [same configuration, endpoint, repository and CUDA runtime](../native/REPLAY.md) as the primary experiment. The [runner](../../../experiments/relay_distillation/report_offset_sites.py) requires its original 64 written reports and the frozen [primary output](../native/records.jsonl.gz). The report prefix stays attached through the question for every cell. Apply the learned offsets to the eight report-capture positions only, or to the eight edit positions only. At the other site, use the base token embeddings. Start all four instructions independently from the correct captured report. Check both new captures against the primary full captures at their respective offsets, giving 128 exact initial-state checks. All native answers use the original question text, option order, positions and read function. [Supplementary protocol](PROTOCOL.md)

From the revision in the [runtime receipt](runtime.json), use the same environment variables and source directories as the primary native run:

```sh
python -u -m experiments.relay_distillation.report_offset_sites \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

[Raw per-report A/B outputs](records.jsonl.gz) · [Closure and state verification](closed.json) · [Execution transcript](run.log)
