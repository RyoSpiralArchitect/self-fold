# Self-training the role bit of a structured report writer

Can a small writer learn which role to write from a larger writer’s reports? This control distills structurally filtered pseudo-labels from a frozen Gemma 2 9B writer into two cue logits. The small student copied the four labeled action rows from the displayed input. The only quantity it had to learn was whether the word in the source cue assigned the default or alternative role to the reference row. It emitted an ordinary five-line text report. The next stage received only that text, parsed it and applied the frozen editor. A saved bank of native Gemma 2 2B logits scored all 112 downstream choices per donor. The grammar explicitly names the two roles, and the coordinate copier and text renderer were supplied.

## Which reports could teach it?

There were 48 candidate tables, each with both opposed donors in two input orders. None of the target answers was used to select a table. A view proposed supervision only if both reports agreed on four rows containing both action names and gave opposite defaults. When two views both proposed labels they had to agree exactly. The writer could learn from a rejected view of the same table if the other view supplied an admissible target. Keep every candidate in the audit.

Of 48 tables, 34 supplied one coherent pair of targets, 11 supplied none, and three had conflicting admissible views. After selection, comparing all 34 pairs with the generating policy found that both absolute default names were correct on all 34. All four rows were correct on 32. Under disagreement selection the two erroneous row targets were both acquired, one in each wave. The matched random selection acquired neither. Both methods had looked at exactly the same 192 generated reports. Among eligible tables, 24/24 with no display disagreement and 8/10 with a disagreement had entirely correct self-targets. This is one acquisition pool with the approved structural filter. The other 14 tables also matter when considering coverage. [All 48 candidates](acquisition-audit.json)

## From a learned bit to an edited choice

The student started with both cue logits zero. Its pseudo-target was the equality or inequality of the default and off/off names in the selected self-report. Each wave brought four menus and one selected assignment per menu. A minibatch contained both donors from all four tables in one display. The two batches per wave used the two different displays. We evaluated the same 32 source assignments excluded from pseudo-label selection in a held-out display and the canonical display. These 32 previously studied tables form 16 complementary pairs across eight menus. Repeated donors and displays are paired measures on the same tables. Both the source and the five-field report used the familiar grammar.

| Writer and text intervention | First four menus, target /16 | Last four menus, target /16 | Canonical across both /32 |
| --- | ---: | ---: | ---: |
| Untrained, reference row treated as default | 0 | 0 | 0 |
| After wave one, intact bit, either selection | 16 | 16 | 32 |
| After wave two, intact bit, either selection | 16 | 16 | 32 |
| Bit erased after either wave | 0 | 0 | 0 |
| Bit inverted after either wave | 0 | 0 | 0 |

Each success requires both donors' four rows, both opposite defaults and all subsequent choices for both donors. Erasing the bit writes the same default for the two donors on a shared table. Inversion writes the other default for each. Both interventions preserved the copied rows on every table. All 16 previously successful first-wave tables survived wave two. The second wave’s transfer panel was already at ceiling after wave one. Both waves reused the same two cue words with compatible targets, so retention here measures stability under additional compatible examples. The active and random fits had identical weights. Cue sharing enabled immediate transfer between menus in this grammar, leaving no observed benefit from selecting disagreement. This control does not learn row copying or update 9B parameters. Its outcomes have no bearing on preserving unrelated language capabilities. The full 9B writer must emit its own rows and use the cue under the same downstream test.

The [protocol](../../experiments/b_self_learning/PLAN.md) records that source pool quality was audited before defining this small control. The fits and test outcomes were obtained afterwards. [Per-table scores, intervention hashes and weights](bit-writer.json)

## Reproducibility

Run from the repository root with the project dependencies installed. Choose a new output path. The command verifies the input archive before loading the scorer.

```sh
PYTHONPATH=src:scripts:. python -m experiments.b_self_learning.bit_writer \
  --archive provenance/active9_20261202/active9-evidence.tgz \
  --out /tmp/self-fold-bit-writer.json
cmp /tmp/self-fold-bit-writer.json provenance/b_self_learning_20261203/bit-writer.json
```
