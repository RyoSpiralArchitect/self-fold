# Input-order augmentation with canonical reports in Gemma 2 9B

On four unseen input orders, both 9B writers passed 81 of 96 opposed-donor presentations on the joint endpoint. Input-only augmentation improved the exact four-row report count from 169 to 173 of 192. Correct defaults and complete downstream choices decreased from 91 to 90 of 96 pairs. The candidate missed the improvement gate fixed in the [plan](PLAN.md).

Each pair has the same four coordinate–action assignments and opposite default actions. Joint success requires both reports to preserve all four assignments and their respective defaults, followed by 112 correct downstream choices per donor. Direct state and exact text achieved 96/96 joint successes in each panel. The 9B checkpoint produces the reports. The evaluation parses those reports, applies the same frozen edit controller in both arms, and scores choices with the same stored Gemma 2 2B native outputs.

| Input at evaluation | 9B training displays | Exact reports /192 | Both four-row tables /96 | Both defaults /96 | All downstream choices /96 | Joint /96 | Joint in all four orders /24 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unseen | Four cyclic orders | 169 | 82 | 91 | 91 | 81 | 11 |
| Unseen | Twelve input orders | 173 | 83 | 90 | 90 | 81 | 12 |
| Cyclic | Four cyclic orders | 166 | 78 | 94 | 94 | 77 | 10 |
| Cyclic | Twelve input orders | 171 | 83 | 93 | 93 | 82 | 13 |

On unseen orders, augmentation recovered five joint successes and lost five. The four menu counts changed by −2, +2, +1 and −1. The candidate passed the 164/192 exact-report floor and the anchor check. It missed the minimum gain of five joint successes, the gain on at least three menus, and the requirement to retain the control's default and downstream counts. On cyclic orders, it recovered ten joint successes and lost five.

In every generated report, the recognized labels appeared in canonical order. On unseen orders, 185/192 control and 187/192 candidate reports matched the required format exactly. Both donors produced the same erroneous table in 9/96 control and 6/96 candidate presentations. Across all 768 generated reports, the downstream choices were 112/112 when the parsed default was correct and 0/112 otherwise. Accordingly, downstream accuracy on this panel tracked the default, and the joint endpoint tested preservation of the four rows as a separate condition.

## Scope and evidence

Both arms trained for 256 updates from the same saved initialization, with 425,984 trainable parameters and the same optimizer and batch schedule. Each arm saw 2,048 examples, 404,736 non-padding tokens, 440,096 padding-inclusive tokens and 84,224 supervised tokens. Per-exposure targets and token counts matched. The sealed source commit was `dc1f9873af3f5279ed787a39d6cb5bebcc3d78b4`.

The four primary orders were absent from both fits. Each panel repeats the same 24 balanced assignments from the development fixtures, four familiar menus and both donors. The two 9B fits use one training schedule and measure the effect of this input-order curriculum at that budget.

The CUDA run produced 768 greedy reports. All reached native EOS. A CPU tokenizer check reproduced all 768 decoded texts and stop classifications from the saved token IDs. CPU replay verified all 1,536 route presentations, including the two anchors, and checked the source bindings, training schedule and closed archive. The repository suite passed 431 tests and 51 subtests. The previous coupled-order experiment also replayed exactly across 3,456 routes after the shared scoring changes.

The [closed archive](run.tgz) contains both training traces, adapters, the generated reports, scored routes and the Gemma notices. The [summary](summary.json) contains per-order and per-menu metrics and paired changes.

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dest="$(mktemp -d)"
tar -xzf provenance/input_order_only_20261202/run.tgz -C "$dest"
python scripts/fit_input_order_only.py --reduce "$dest/run"
```
