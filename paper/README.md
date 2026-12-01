# Self Without a Transcript

## Reading, changing and reusing a conditional policy

Follow a walker's rule from its original wording through a table of cases and back to a compact rule. The paper asks which distinction survives when only a current state is available for a later task.

[Read the preprint](main.md) · [Download the PDF](self-fold.pdf) · [Zenodo versions](https://doi.org/10.5281/zenodo.23930928) · [Archived v1.0.0](https://doi.org/10.5281/zenodo.23930929)

The December 2 working manuscript adds a matched 9B test of input order and donor agreement and proposes a test of task-specific adaptation with few updates. [Read the working manuscript](working.md) · [Working PDF](working.pdf)

The paper follows a remembered preference into a conditional decision. A supervised memory drove a native action after the original policy text was removed. On familiar clause patterns all 3,072 decisions and opposed-donor reversals were correct. New wording lowered native accuracy to 1,140/1,536. Passing the updater its own edited table exposed a further limit on reuse. An external two-role rearrangement restored all 9,216 second choices from the same tables. [Single edits and two-edit sequences](../provenance/state_only_20261104/RESULTS.md)

A nine-parameter controller then learned to retain the role of a reference row across edits, even when current action tables were identical. Reward-based learning matched explicit bit supervision. A no-bit control exposed why assessing every step and balancing the order of edits matters. [Learning and exhaustive sequence results](../provenance/role_memory_20261104/RESULTS.md)

Sections 7.2 and 7.3 ask whether a reported action can guide a later edit. Given the original action-to-role reference, a trained reader used directed reports across three boundaries on four fitted menus. When the model itself had to report the action at a named row, it answered 602/768 queries correctly even with the correct record supplied. [Report-guided updates](../provenance/message_boundary_20261106/write9/RESULTS.md) · [Single-record queries](../provenance/message_boundary_20261106/write12/RESULTS.md)

Sections 7.4 and 7.5 test whether training the writer lets an opposed pair preserve the same four rows and reverse its next decisions. The paired fit preserved all fields and decisions in 64/96 pairs. Extra row supervision and donor agreement improved joint results in two of three runs, while each run missed the row-accuracy criterion. [Structured report and field interventions](../provenance/structured_report_20261122/RESULTS.md) · [Opposed donors](../provenance/paired_writer_20261123/RESULTS.md) · [Four objectives and display order](../provenance/paired_row_objectives_20261124/run_20261130/RESULTS.md)

Sections 5.1 and 6.1 follow the literal grammar gap into two learned eight-slot maps on a frozen native reader. The state-only chain reached 252/512 after native-gradient training, while a supplied correct class rendered as a canonical rule reached 508/512. [Grammar, stage maps and native controls](../provenance/stage_grammar_20261104/RESULTS.md)

The [development record and experiment key](DEVELOPMENT_RECORD.md) preserves all nineteen previous result sections, human-readable experiment names, internal route and arm identifiers, controls and raw evidence links. The [reference audit](REFERENCE_AUDIT.md) and [bibliography](references.bib) retain the source records. Build v1.1.0 with `tectonic main.tex` or `latexmk -pdf main.tex`. The [v1.0.0 Git tag](https://github.com/RyoSpiralArchitect/self-fold/tree/v1.0.0/paper) preserves the source of the first edition.
