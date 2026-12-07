# Which donor determines the answer after the query-time report is exchanged?

Frozen before the crossed native judgments. This development intervention follows the
[December 5 timing experiment](../cut_timing_20261205/RESULTS.md). We ask whether a changed row
follows the donor whose report was present during the edit or the donor whose report prefix is
available during the question. Both donors have the same four initial row answers and opposite defaults.

## Panel fixed from archived outputs

Use the frozen Gemma 2 9B IT host with the original embeddings (zero learned offset). Reuse the actual
writer outputs from the timing study. Pair writers within the same table, row display, role clause
order, and candidate order in the writing request. The independent literal check must recover the
four rows and both roles from each text. Mask only the action name on each of the default and
alternative lines. Require identical remaining text, including punctuation, case, spaces and line
breaks, and require the two masked names to swap exactly, including case. Require identical
physical length and absolute next position in the saved initial cache.

Of 32 archived report pairs on eight known tables, 27 meet these criteria. Apply each of the
four edits independently from its own unedited starting state. This gives **108 paired edit units**.
The [panel](panel.json) records all IDs, exclusions and historical qualification flags. With the same
donor's report available throughout each archived edit and question,
79 units pass target reversal, 100 pass untouched-row retention and **75 pass both**. These 75 are
the primary follow-up stratum. Include all 108, and report counts by table. Each table recurs across
conditions. Neither 108 nor 75 counts distinct tables. Exact panel SHA-256
`01f63fb8ddbfad6673e0eeb00ef8e9b5a70a3259b1cb5c0ff8ef29289a48bfa0`.
To reproduce it, run `python3 -S -m experiments.relay_distillation.cross_donor_panel`.

## Intervention

For each donor and addressed row, encode the full report and apply the usual request to set that
row to the stored default. Split the resulting native cache into the wrapper and report prefix
(`P`), and the full suffix (eight intake positions, the edit instruction, and eight post-edit
positions). Preserve the suffix from this edit in both question branches. For the sham, rejoin
that donor's own prefix. For the cross, prepend the other donor's prefix at the same positions.
Keep the absolute position of the question, suffix values, masks, question wording and option
order identical between branches. Run both donor directions and both A/B orders for all four rows.
The two branches contain 1,728 native judgments each (108 units × 2 donors × 4 rows × 2 orders).
There is no fitting, new writing or independent final panel.

Before interpreting the cross, check that the same-donor sham reproduces every archived A and B
logit and greedy token for the identical question. Check that prefix and suffix boundaries,
lengths and position indices match. If any parity check fails, retain that failure and withhold
interpretation until the discrepancy is located.

## Endpoints and interpretation

Use the sign of the native A-minus-B logit margin and map it back to the named action. An exact tie
fails the corresponding choice. On the addressed row, call a unit **edit-donor following** if
all four decisions (two donor directions × two A/B orders) choose the edit donor's default.
Call it **question-donor following** if all four choose the question donor's default. These
categories are mutually exclusive on crossed units. Keep the remaining units as neither,
including mixed or tied choices. Separately, require the original actions on all 12 untouched
decisions. The primary comparison counts each donor-following outcome *with* this 12/12 retention
among the 75 qualified units. Report target-only and retention-only counts as well, to distinguish
choice of donor from collateral errors. Give the same outcomes on all 108 units. Report table
denominators and both directions of the comparison, regardless of outcome.

A strict edit-following result places donor-specific influence in the retained suffix under the
crossed report. Intake positions and instruction states remain in that suffix. Locating an edited
value in the final eight positions requires a further intervention. Question-following indicates
that replacing the prefix can redirect the answer under this conflict. Heterogeneous responses
remain informative and will not trigger removal of tables, a threshold change, or a refit.
