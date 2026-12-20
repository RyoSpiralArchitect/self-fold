# Replaying the paired-answer endpoint measurements

The endpoint grids use the same 16 fitting assignments, two input forms, two display orders, opposed donors, two clause orders, and two answer orders as the [expanded CUDA reference](../../relay_expansion_20261204/RESULTS.md). After reloading the frozen model, the evaluator first checks 192 reference decisions, comparing each raw logit, greedy token, cache hash, rotary position and query identity against the earlier teacher and zero-offset routes. It then evaluates only the two terminal checkpoints.

The [evaluation archive](paired-evaluation-receipts.tgz) contains two sets of 256 source forks, with 48 decisions per fork. Each decision records the two native logits, greedy token, gold action, state fingerprints, physical cache size, next position and the source and question hashes. The two arm closures bind each raw file to its endpoint tensor. The package also contains the executed evaluator, sealed protocol and execution transcript. Use the following commands from the repository root with Python and CPU PyTorch.

```sh
stage=$(mktemp -d)
tar -xzf provenance/paired_relay_20261204/evaluation/paired-evaluation-receipts.tgz -C "$stage"
tar -xzf provenance/paired_relay_20261204/training/paired-training-receipts.tgz -C "$stage"
tar -xzf provenance/relay_expansion_20261204/expanded-receipts.tgz -C "$stage"
export PYTHONPATH=src:scripts:.
python -m experiments.relay_distillation.paired_endpoint_score \
  --evaluation "$stage/evaluation" --reference "$stage/expansion" \
  --training "$stage/training" --out "$stage/paired-results.json"
cmp "$stage/paired-results.json" provenance/paired_relay_20261204/evaluation/result.json
```

One scored edit unit includes 16 decisions on one displayed table, input form, clause order and edited address. Target reversal requires all four target decisions (two donors × two answer orders). Preservation requires all 12 readings of the three untouched rows. Joint success requires both. The same 136 target units for which the fitting teacher reverses both donors in both answer orders define the descriptive supported subgroup on each display. All 256 units enter the primary scoring on each display. The raw output is local development evidence.

At 02:56:52 UTC on 4 December 2026, the evaluator passed its 192-decision reference check. At 03:00:30 UTC, it closed the second terminal grid. The executed checkout was `c929927447708eb1b94c9e5aa962ca9e819a706c`. The GPU and local copies of the 445,700-byte archive have SHA-256 `a42231c7e31f33047ddb3b79128327d791632852c4712d6446066dabc173ce6e`. The local [replayed counts](result.json) have SHA-256 `6ab5a164e06c99e63901d49e403724c3f5d02bf57f28f2f4c80b9e7be78ca1a3`. The reducer reports counts for the original four and additional twelve tables, both input forms, each menu, each clause order, both answer orders and the 136 teacher-eligible and 120 remaining edit units.
