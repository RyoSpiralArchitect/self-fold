# Learning to preserve a four-row state across display orders

This development experiment follows the published [four-objective comparison](../paired_row_objectives_20261124/run_20261130/RESULTS.md) and the [fixed-writer diagnostic](../paired_row_objectives_20261124/ROW_ORDER_DIAGNOSTIC_PLAN.md). We ask whether a writer can retain the four coordinate–action assignments and the default after its input is reordered, and whether an explicit role layout helps. The downstream test keeps the learned edit controller and the stored native Gemma recipient fixed. Each report comes from the four labeled rows and the supplied role of off/off, without access to the future mask or question.

## Four matched objectives

| ID | Input order while fitting | Requested and supervised output order | Report roles |
| --- | --- | --- | --- |
| cyclic_plain | Four original cyclic orders | Canonical | One default line |
| augmented_plain | One of 12 declared orders | Independently one of those 12 orders | One default line |
| cyclic_tags | Four original cyclic orders | Canonical | Explicit default and exception tags |
| augmented_tags | One of 12 declared orders | Independently one of those 12 orders | Explicit default and exception tags |

The 12 orders are the cyclic rotations of 0123, 0132 and 0213, using zero-based semantic labels off/off, off/on, on/off, on/on. For each task, assignment and epoch, draw four training display orders and four training output orders without replacement from the 12, independently, using NumPy seed 257. Both opposed donors receive the same order changes. Roles are always requested after the four rows. The tag format uses the separate named lines `[default] = <action>` and `[exception] = <action>`. Adding a line and changing the instruction makes this a comparison of the full interface package. The same rank-8 writer (245,760 parameters) and Gemma-2-2B-IT backbone as in the published runs are used. All fits start from the original structured-writer checkpoint, use the original mean opponent penalty and batch-order seed 257, and take 256 updates of eight reports, with matched underlying examples. The common lexical choice loss covers the four rows and default. The extra exception line contributes to the full token loss. Token exposure lengths are saved because training formats differ in length. Each arm uses its final fitted weights.

The plain canonical-output prompt is byte-identical to the earlier control. Noncanonical requests name the row order explicitly. The augmentation therefore tests a curriculum of varied input and output orders, including the corresponding instruction variants. Holding the report prompt and format fixed within each evaluation comparison prevents that training contrast from changing the task at test time.

Training uses every topic and the original 3-to-1 or 1-to-3 assignments. Each evaluation panel uses the four original primary topics, six balanced 2-to-2 assignments per topic, four orders and both opposite roles. Each report is generated independently using the prompt's requested format, using greedy decoding until native EOS or 160 tokens. The three panels reuse the same 24 assignments.

| Panel | Displayed input order | Requested output order |
| --- | --- | --- |
| cyclic_display | Original four cyclic orders | Canonical |
| new_display | Reverse rotations of 0321, all unseen during fitting | Canonical |
| new_display_and_output | Same new displays | The next unseen reverse rotation |

Primary comparison is augmented_plain versus cyclic_plain on new_display. Success requires all native anchors, at least 164/192 exact reports, at least five joint gains net of losses across 96 opposed pairs, improvement in at least three menus, and at least the control's correct opposed defaults and perfect follow-through. The joint endpoint requires both donors' four coordinates, both opposing defaults and all 112 native judgments per donor. For each arm report exact format and requested output order separately, plus both correctly named roles in the tags arm. The shared parser accepts bracketed default labels for the common endpoint. The exception is independently audited and does not affect the common endpoint or reconstruct the default. This keeps the same decoder of the five common fields in all arms.

Other panels and the tag contrasts are descriptive. Report per-order and per-menu changes, whole tables correct in all four presentations, and pairs with perfect next edits despite a row error. These are development comparisons at one optimizer schedule. The order families are novel to these fits and the same physical evaluation tables occurred in previous development results. Recovery under augmentation would establish one training intervention that reduces these errors. Residual errors under this intervention would leave other training budgets, decoding and representations open. The independent qualification is excluded.

## Reproduction

From a clean sealed checkout, run `PYTHONPATH=src python scripts/fit_writer_order_tags.py --check` on CPU. Run the same command with `--run NEW_DIR --checkpoint GEMMA_CHECKPOINT --seal FULL_COMMIT` in place of `--check` for the live model. Both preflight and replay are CPU-capable. Run `--reduce RUN_DIR` for no-generation verification of the sealed outcomes, training-order traces and pre-existing native score banks.
