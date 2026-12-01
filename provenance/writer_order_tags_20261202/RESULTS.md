# Order augmentation improves flexible output and impairs canonical reporting

Four matched continuations of Gemma-2-2B-IT tested an order curriculum and explicit role tags. The [sealed plan](PLAN.md) fixed the comparison before fitting. Augmentation reduced performance on the primary panel, where the input order was unseen and the requested output order was canonical. On the same inputs, asking for an unseen output order gave a descriptive benefit from augmentation. The joint endpoint requires exact rows, the correct default, and the expected next choices in both donors.

| Evaluation task | Training and report format | Exact four-row reports /192 | Both defaults correct /96 | All next choices correct /96 | Joint /96 | Requested line order /192 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cyclic input, canonical output | Cyclic, plain | 155 | 87 | 87 | 64 | 192 |
| Cyclic input, canonical output | Augmented, plain | 118 | 40 | 35 | 25 | 192 |
| Cyclic input, canonical output | Cyclic, tags | 155 | 92 | 92 | 69 | 192 |
| Cyclic input, canonical output | Augmented, tags | 122 | 29 | 29 | 25 | 192 |
| Unseen input, canonical output | Cyclic, plain | 126 | 80 | 80 | 50 | 192 |
| Unseen input, canonical output | Augmented, plain | 110 | 30 | 29 | 16 | 192 |
| Unseen input, canonical output | Cyclic, tags | 129 | 83 | 83 | 52 | 192 |
| Unseen input, canonical output | Augmented, tags | 123 | 31 | 31 | 22 | 192 |
| Unseen input and output orders | Cyclic, plain | 98 | 43 | 43 | 21 | 149 |
| Unseen input and output orders | Augmented, plain | 122 | 57 | 56 | 38 | 162 |
| Unseen input and output orders | Cyclic, tags | 105 | 39 | 36 | 22 | 192 |
| Unseen input and output orders | Augmented, tags | 130 | 47 | 47 | 32 | 192 |

Each panel repeats the same 24 assignments four times. The editor reads the generated table and default, then tests all 112 downstream choices per donor using the frozen native scores from the paired-writer study. Direct state and exact reports passed all 96 joint pairs in each panel. Exact row counts read labeled values irrespective of output order. Format and order adherence were audited separately. For unaugmented and augmented tagged writers, both role lines named the correct actions on 181 and 95 canonical/cyclic inputs, 168 and 96 unseen/canonical inputs, and 103 and 115 unseen/unseen inputs, respectively, out of 192 each.

On the primary panel, plain augmentation recovered 4 joint pairs and lost 38. It missed the row floor of 164/192, the joint gain, the menu gain, and retention of correct opposed defaults and next choices. On the secondary panel with the same unfamiliar displays and unfamiliar output orders, it recovered 28 and lost 11 joint pairs. Tags helped match the required order on that panel. Complete row and role transfer remained limited. No plain or tagged arm reached the row floor on any panel.

The two interventions change the training distribution and report schema. Presenting rotated rows while always requesting canonical output differs from training both order factors. A follow-up can hold the output format constant and perturb only the displayed order during fitting, then compare that writer with one that learns to produce arbitrary specified orders. The present data support a difference between the target reporting tasks at one learning budget. They leave the effect of other augmentation schedules and autoregressive reporting as a general limit open.

## Evidence

The real CUDA run used the same pinned backbone, 4 fits at 256 updates per fit, and 2,304 greedy reports. All reports reached native EOS. The cyclic/plain model reproduced all 192 archived primary-panel prompt hashes, token sequences, texts and stops on the original cyclic display. Evaluation under wholly unseen orders used newly generated reports. CPU replay verified all 3,456 route presentations, including both synthetic anchors, and checked fit and archive hashes. The scoped regression suite passed 33 tests and 51 subtests. A tokenizer-only preflight validated all 8,192 teacher-forced training traces. The independent qualification stayed closed.

## Replay

The [closed archive](writer-order-run.tgz) contains the original reports, scored outcomes, both input bindings and all four training traces and adapters. The replay uses the published frozen 2B scores and reconstructs each route from the generated reports.

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dest="$(mktemp -d)"
tar -xzf provenance/writer_order_tags_20261202/writer-order-run.tgz -C "$dest"
python scripts/fit_writer_order_tags.py --reduce "$dest/run"
```

The execution seal is recorded in [binding.json](binding.json). The fit command and checkpoint are in the [plan](PLAN.md).
