# Can eight trained relay positions carry a policy into a later edit?

Design proposal, December 3, 2026. This note defines a staged study with proposed thresholds. A run requires a separate dated protocol.

On the archived Gemma 2 9B panel, the full source yielded 501/512 correct choices and correct opposed answers on the edited row on 16/16 tables. Only 12/16 passed every check. Eight relay positions gave 257/512 correct choices, 0/16 edited-row reversals and 0/16 tables with all four original rows recovered. Can one compact state support several edits introduced **after** capture? Mu, Li and Goodman fine-tuned a language model under a gist-token attention mask. Here only eight input offsets of width 3,584 are trained, giving 28,672 parameters and a budget of 64 updates. [Archived native controls](../../provenance/kv_midpoint_20261202/RESULTS.md) · [Mu et al. (2023)](https://arxiv.org/abs/2304.08467)

## The task and its scoring unit

Two action names each occupy two of four rows. Opposed donors share all four rows and exchange which action is the default. Both the source description and the independently worded faithful report specify the four bindings and both roles, mentioning each name three times. Cross both donors with default-first and alternative-first clause orders. Verify mention counts and first/last names. Rotating the display preserves the table.

The formal reference implementation scores the initial rows, a no-op that preserves all rows, and four instructions that each set one specified row to the stored default while preserving the other three. Every question offers the two names in both A/B orders. For **one display, one rendering and one route**, a strict table requires all of the following decisions to be correct.

`2 donors × 2 clause orders × (4 initial rows + 5 instructions × 4 rows) × 2 A/B orders = 192`

For the combined score a table must pass every prescribed display and rendering. Report initial rows, no-op preservation, each target reversal and its untouched rows. A target reversal requires both donors’ correct, opposite answers in both A/B orders across the specified clause orders and displays. Use positive correct-answer margins, count ties as failures and report greedy tokens separately.

Split by action menu and canonical assignment, keeping both complements and all their variants together. Calibration, fitting and final sets use disjoint physical tables. Reserve 16 previously untested final tables in eight complement pairs. Seal group IDs and rendering-family assignments before the teacher pilot. Document any familiar menus and assignment shapes.

## Can the intact teacher do the full task?

First seal a **teacher-only** pilot on four development tables in two complement pairs. Run the pinned writer with the entire prefix, separately for source and faithful text, across all edits and orders. One display and one rendering per input type give 1,536 choices across four tables. The archived 32-choice unit covered one edited address and one clause order.

Proposed feasibility floors are strict success on at least the same three of four tables for both forms, and at least three of four reversals **per target** for each form. Publish failures by table and row. If the teacher passes, use its development results to fix final floors, paired controls and the compute budget in a dated protocol **before fitting**. The earlier 12/16 strict and 14/16 reversal floors are reference values. If the teacher fails, retain the failure and leave the final panel sealed. A fitting-only diagnostic may still measure imitation within the same 64-update budget. A redesigned task needs a new pilot.

## What the relay learns

Freeze the pinned Gemma 2 9B IT model and the archived paired writer at zero additional updates. Share the zero-initialized offsets across capture, re-encoding and update. Verify trainable parameter identities. On a fitting sample compare zero-offset capture and A/B margins with the archived inference path, then the differentiable slice with physically sliced replay under a sealed tolerance. A failed numerical or cache-boundary check stops the run. [Cache implementation](../kv_midpoint_20261202/kv_host.py) · [Archived fork and checkpoint](../kv_midpoint_20261202/study.py)

1. Capture the initial relay keys and values at all 42 layers before introducing any edit, row question or answer order. Drop the source prefix. Clone the same initial state for the no-op and all four targeted edits. Each instruction specifies the operation without naming an action.
2. After an edit retain only the eight **new** relay positions. Discard the initial cache, instruction and any public cue tokens. Seal the five updated states before reading them. Use fresh copies for each question. Check cache lengths, rotary coordinates and fork hashes. The relay updater and reader cannot access the source or scoring metadata.
3. Balance training exposures between source descriptions and faithful reports, with at least two wording families of each type. Reserve whole families of each type for final transfer and separate forms for calibration. Balance clause and answer order. Within each forward pass reuse each encoded donor for its scheduled edits, recapturing after updates. Match the corresponding full-prefix teacher’s A/B distribution at temperature one with binary KL, balancing pre-edit, no-op, target and untouched-row probes. Opposed donors agree on all initial rows. The edited targets give the learner a reason to retain their different defaults.

Seal fitting IDs, texts, token IDs, probes, optimizer, learning rate, seed, batch schedule, position convention and compute. Compare the zero-offset and fixed step-64 checkpoints. Proposed fitting criteria are ≥95% sign agreement with non-tied teacher margins in **each** input type (student ties fail), and strict success against **formal gold** on at least the same three of four prespecified fitting tables in both types. An empty non-tied set fails. Report teacher errors, ties and sign coverage, margin differences, no-op preservation and reversals by target. A missed fitting screen localizes failure to training support and leaves transfer untested.

## Qualification on common held-out tables

After the development and fitting checks pass, open the 16-table panel once. Score familiar and held-out forms separately on the same assignments. Test the full-prefix teacher on source and faithful text, the untrained relay, trained direct route, zeroed relay, opposed-donor substitution and independently worded faithful-report route. The last route encodes just the supplied report and uses the direct route’s updater, cuts and native reader.

Require the registered strict floor on the **same physical tables** for teacher, direct and faithful routes, together with the reversal floor for each target. Publish the individual scores and their intersection. The proposed direct route must pass at least four more strict tables than zero. Substitution of the opposed initial cache must give that donor’s correct target choice and preserve the untouched rows. Register the paired gain over the untrained route needed to claim a training benefit.

## Does writing the state change what survives?

Compare an uncued condition with two cued conditions listing the same action names in opposite orders. The list gives only the shared menu. Cross list order independently with later A/B order, clause order and donor. Append each public prelude **before the fork**. Clone the resulting state into L and B, verifying identical relay bytes, cue context and rotary coordinates within each comparison. The cue supplies no policy-specific information. The edit and row question have yet to be introduced.

| Route within each cue condition | What the next edit receives |
| --- | --- |
| Direct (L) | The initial relay and the public prelude, followed by the edit instruction. |
| Generated report (B) | A fresh eight-position encoding of the emitted report alone, followed by the same instruction. |
| Supplied faithful report | A fresh eight-position encoding of an independently written, correct report in the requested format, followed by that instruction. Pair it to the same donor and cue condition. |

All routes use the same post-edit cut and reader. Qualify the direct and supplied-report routes on common tables for each cue before interpreting its L–B contrast. Report failures at that cue. Reuse a faithful control across cues only when its bytes, coordinates and later inputs match. Greedily write one B report before any edit or question, stopping at EOS, turn end or 128 new tokens. Reuse it across all five edits. Keep every report, including empty or truncated outputs.

Grade all four row and both role fields. Record omissions, contradictions and ambiguities. Where menu-name substitutions suffice, repair just those names and rerun the same edits and questions. Leave faithful reports unchanged and report repair eligibility. Retain the full panel for primary scoring. For each cue give L-only, B-only, both and neither by physical table, grouped by complement pair. Archive hashes, tokens, margins and every failed screen.

The uncued writer must retrieve the names. The cued writer has both spellings available and must still bind them to the right rows and roles. A difference between the cued branches measures the effect of the specified text round trip, including generation, re-encoding and using the resulting state. The supplied-report and repair controls locate some of these losses. A general cost of verbalization would require evidence across additional writers, report formats and receivers.
