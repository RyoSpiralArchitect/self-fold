# Replaying the source-visible writer control

Use the [same frozen host and training archives as the primary run](../native/REPLAY.md). The [runtime record](runtime.json) pins the executable revision, host and study-plan hash. The [runner](../../../experiments/relay_distillation/report_prefix_writer.py) uses the entire source cache including the eight original learned ending slots. Before generating any report, it checks that cropping those same positions reproduces the archived compact midpoint. Each selected source is used for both candidate prompts. Generation ends at the first EOS/turn-end token or at 128 new tokens. The [compressed archive](prefix-reports.jsonl.gz) stores the actual text and token IDs along with the full and cropped state fingerprints. The [closure](closed.json) binds the output to the runtime.

For native regeneration, use the revision in the runtime record and the existing native environment. Set the paths below to the frozen artifacts and an empty output directory. The replay has no optimizer or training phase.

```sh
export PYTHONPATH=src:scripts:. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python -u -m experiments.relay_distillation.report_prefix_writer \
  --checkpoint "$checkpoint" --training "$training" --evaluation "$evaluation" \
  --out "$output" --seal "$(git rev-parse HEAD)"
```

For CPU scoring on the current research revision, run from the repository root. The first command uses the initial template parser. The second independently checks the meaning of all six fields including the 16 reports worded outside that grammar.

```sh
p=provenance/report_boundary_20261205
python3 -S "$p/score_prefix.py" | cmp - "$p/prefix/result.json"
python3 -S "$p/prefix/audit_semantics.py" | cmp - "$p/prefix/semantic-audit.json"
```

The [subsequent read-back](../reuse/REPLAY.md) uses unchanged emitted reports, including all cases outside the original scoring grammar.
