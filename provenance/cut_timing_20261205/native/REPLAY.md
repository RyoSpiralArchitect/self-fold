# Replaying the report-removal experiment on Gemma 2 9B IT

The [runner](../../../experiments/relay_distillation/report_cut_timing.py) uses the paired step-64 endpoint from the [previous study](../../report_boundary_20261205/native/REPLAY.md). It verifies all 64 reports against the previously frozen [written text and token IDs](../../report_boundary_20261205/prefix/prefix-reports.jsonl.gz). The physical report prefix includes the beginning-of-sequence token, user wrapper and report words. Its length is the difference between the full pre-edit cache and its eight learned relay positions. Every query is a row question with both candidate spellings. Absolute rotary positions continue from the same boundary across all six views. [Fixed comparison](../PROTOCOL.md) · [Query-only restoration](../QUERY_RESTORATION.md)

At each offset setting, each edit runs twice. One update sees only the first eight retained positions. The other sees the complete report encoding. Both produce the identical sequence of edit tokens followed by the same eight relay tokens at the same absolute positions. After either update the experiment can retain the final eight positions alone or the eight original relay positions plus all newly encoded positions. The complete-cache option keeps the report visible through the question. A final option restores the saved report prefix only after the update with the report removed. Its tail bytes come entirely from that early-cut update. The implementation checks both parts of the joined key/value tensors and the width of the restored view. A query receives only the chosen cache, its next position and the question.

The learned setting applies the archived embedding offsets at both relay boundaries. For zero-offset calibration, the runner feeds the native token embeddings with no offsets at either boundary. Under learned offsets, the early-eight condition reproduces the [previous compact receiver](../../report_boundary_20261205/reuse/records.jsonl.gz). With zero offsets the complete-cache condition reproduces the full receiver in that same archive. The runner compares each initial state hash, four updated hashes and all 32 native question records on every report, including both logits and the greedy token.

Run with the preceding experiment's offline Python environment and local pinned model. Restore the corresponding paired training and evaluation directories. Use the clean revision in the [runtime receipt](runtime.json), with the preceding study's tracked reports and read-back archive present. Set the output to a separate directory. The runner writes each completed report atomically and verifies both calibration routes on resume. The output includes all 64 report presentations, including repeated text.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src:scripts:.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u -m experiments.relay_distillation.report_cut_timing \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

[Native records](records.jsonl.gz) contain the text, candidate cue order, route-specific physical lengths and native state hashes, eight judgment records per each of four edits, and the exact logits. The [closure](closed.json) identifies the raw file by SHA-256. [Execution transcript](run.log).
