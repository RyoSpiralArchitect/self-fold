# Re-reading all 64 reports that the writer generated with its source visible

The [addendum](../prefix/READ_BACK.md) fixes the 64 report texts and two receiver paths. The [native runner](../../../experiments/relay_distillation/report_written_reuse.py) verifies the report archive and original token sequences, encodes the exact same text in the eight-position relay and full-prefix host, then independently applies each of the four edits to each initial state. Each updated state answers four row questions in both candidate orders. All 4,096 native judgments are retained in [the compressed records](records.jsonl.gz), one line per source and writing-cue order. Each line preserves the original report text, its hash and initial/updated state hashes for each path. The same paired endpoint and native read function were used in the [primary experiment](../native/REPLAY.md).

From the clean checkout at the revision in [the runtime record](runtime.json), activate the pinned 9B environment described in the primary and restore the paired training, evaluation and full-prefix writer output directories. The latter needs the intact [report archive](../prefix/prefix-reports.jsonl.gz), [runtime](../prefix/runtime.json) and [closure](../prefix/closed.json). Use the local pinned model and a separate output directory.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=src:scripts:.
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python -u -m experiments.relay_distillation.report_written_reuse \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --writer "$writer" --protocol provenance/report_boundary_20261205/prefix/READ_BACK.md \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

[Execution transcript](run.log) · [Closure](closed.json)
