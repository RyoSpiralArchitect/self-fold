# Same Actions, Different Defaults

## What a model must remember to edit a conditional policy

Two walkers choose the same route in each of four situations. When both receive the same instruction to change the exception, they need opposite answers. Which part of the earlier policy must survive for an editor to get both right?

[Read the December 2 preprint](working.md) · [PDF](working.pdf) · [v1.2.1 on Zenodo](https://doi.org/10.5281/zenodo.24743458) · [Evaluation units and shared inputs](REPORT_PANEL_COUNTS.md)

Sections 1–3 follow the walkers through one edit, then exchange which action is the default while holding the four current actions fixed. A reward-trained controller learned to carry this distinction in one bit. Erasing it changed paired correctness from 9,216/9,216 to 0/9,216 per seed. The registered fourth-edit comparison tied because earlier role reversals could cancel by the last question. [Four-row editor](../provenance/state_only_20261104/RESULTS.md) · [Role erasure and exhaustive sequences](../provenance/role_memory_20261104/RESULTS.md)

Section 4 asks whether a writer can preserve the same distinction in words when it sees a table and a role cue. On 32 held-out assignments a 9B writer already reported all four rows correctly for both donors. One update on selected examples raised joint success from 18 tables to 23 by repairing the reported default and its use at the next edit. Matched random selection reached 20. [One-update adaptation](../provenance/active9_20261202/RESULTS.md) · [Report-guided updates](../provenance/message_boundary_20261106/write9/RESULTS.md) · [Single-record queries](../provenance/message_boundary_20261106/write12/RESULTS.md) · [Field interventions](../provenance/structured_report_20261122/RESULTS.md) · [Opposed donors](../provenance/paired_writer_20261123/RESULTS.md) · [Training objectives and display order](../provenance/paired_row_objectives_20261124/run_20261130/RESULTS.md)

Section 5 starts both routes from an identical internal state. After the source wording was removed, neither the learned 2B slots nor the 9B attention-cache experiment yielded reliable native donor reversals. Six prompts tested what the writer produced. On correct four-row reports, recalibrating the external readout on other assignments recovered both defaults on 15/24 tables immediately after encoding and 12/24 after the edit. Section 6 identifies the successful direct and ideal-report controls needed to measure the cost of verbalization. Appendix A traces the earlier source and reader calibrations. [2B slot fork](../provenance/raw_fork_2b_20261202/RESULTS.md) · [9B cache fork](../provenance/kv_midpoint_20261202/RESULTS.md) · [Clause order](../provenance/role_order_20261202/RESULTS.md) · [Report sweep](../provenance/report_sweep_20261202/RESULTS.md) · [Grammar and stage maps](../provenance/stage_grammar_20261104/RESULTS.md) · [Readout comparison and faithful reports](../provenance/reader_challenge_20261202/RESULTS.md)

[Proposed eight-position distillation experiment](../experiments/relay_distillation/PLAN.md) · [Active-learning research note](ACTIVE_LEARNING.md)

## Earlier editions and supporting records

The preceding edition of *Same Actions, Different Defaults* is [v1.2.0 on Zenodo](https://doi.org/10.5281/zenodo.24736248). The November 30 preprint, *Self Without a Transcript*, is archived as v1.1.0. Its Markdown, PDF and DOI identify that edition. [v1.1.0 text](main.md) · [v1.1.0 PDF](self-fold.pdf) · [v1.1.0 on Zenodo](https://doi.org/10.5281/zenodo.24686505)

The [development record and experiment key](DEVELOPMENT_RECORD.md) preserves all nineteen previous result sections, human-readable experiment names, internal route and arm identifiers, controls and raw evidence links. The [reference audit](REFERENCE_AUDIT.md) and [bibliography](references.bib) retain the source records. Build v1.2.1 with `tectonic working.tex` and the v1.1.0 source with `tectonic main.tex`. The [v1.0.0 Git tag](https://github.com/RyoSpiralArchitect/self-fold/tree/v1.0.0/paper) preserves the source of the first edition.
