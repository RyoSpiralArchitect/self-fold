# Does adding “row” or “default” transfer an edit to a new destination on other tables?

Locked before acquiring native judgments. The preceding [word-exchange experiment](../instruction_word_20261208/RESULTS.md) found a complete transfer on a ribbon table with OFF/ON as destination. This experiment repeats the paired intervention on fresh physical tables with OFF/OFF, ON/OFF and ON/ON as destinations. All candidate inputs and the endpoint qualification rule are fixed in advance. No model updates, text generation, parameter search or sealed qualification data are used.

## Fresh tables and reports

The [candidate panel](candidates.json) has SHA-256 `57c0a8776e217d4f50c0bad8f277ca54102da981d523425e554fd488b160cf74`. Rebuild it from the repository root with `python3 -S -m experiments.relay_distillation.word_transfer_panel`. There are four new action pairs (brass/steel keys, red/blue flags, black/white pens, glass/clay jars). Their full action names and table IDs are disjoint from the preceding word swaps. For each pair we take every assignment of two rows to each action, yielding 24 physical tables. The six abstract binary assignments recur across menus.

The reports are constructed. They reproduce the six-line syntax and row display of the original ribbon comparison, in the order ON/OFF, OFF/OFF, OFF/ON, ON/ON. The generator checks that these templates reproduce an archived ribbon report byte-for-byte. For each physical table, cross two role-clause orders (default first or alternative first) with two donors who agree on all four rows and have opposite defaults. The candidate generator independently parses all four assignments and both roles and rejects duplicate report texts. There are 48 paired presentations and 96 distinct reports. Each report uses each action name three times. Both question answer orders are tested for every report. There are no replicated writer prompt cues. The physical tables are fresh relative to the earlier word swaps. The bank is a constructed development panel, drawn independently of any new model answers.

## Stage 1. Qualify both edits intact

Use frozen Gemma 2 9B IT, the same original embeddings, chat templates, intake, eight-slot exit, report splice and four action-free edit commands as the previous word exchange. For each donor, apply each edit independently to the original report. Before asking questions, substitute the opposite donor's report prefix while preserving the editing donor's intake and intact edit cache. For the two donors of a presentation validate equal tokenized capture widths and compatible positions. Retain both answer logits, resolve their difference in the actual A/B order, and count ties as unsuccessful.

For a given table, clause order and edit index k, qualify the intact endpoint only when **both donors** answer all four row questions in **both answer orders** correctly (16/16). The expected map sets row k to the editing donor's default and keeps the three other rows unchanged. Store all 48 × 4 × 16 = 3,072 choices, including failures. From these intact results alone, lock the eligible table, clause and ordered edit pairs i → j where **both** i and j independently qualify, i differs from j, and j is OFF/OFF, ON/OFF or ON/ON. OFF/ON remains an allowed origin. There are nine candidate directions per presentation, 432 total. Freeze the eligible list and the qualification records by hash before acquiring the first intervention. Include all eligible pairs, preserve zero-coverage destinations, and close with qualification only if the count is zero. Do not backfill.

## Stage 2. Run three paired cache interventions

For each eligible pair, independently edit i and j from the same donor report. Keep the opposed report prefix at query time. Take the recipient cache from i and copy the specified keys and values from j in every layer immediately before the queries.

| Cache positions copied | Arm | Edit-relative offsets | Absolute positions |
| --- | --- | --- | --- |
| Row name (two switch words) | `address2` | 4, 6 | 396, 398 |
| Row name and “row” | `address_row` | 4, 6, 7 | 396, 398, 399 |
| Row name and “default” | `address_default` | 4, 6, 11 | 396, 398, 403 |

Check the switch tokens and neighboring slash in all four commands and the tokenizer identities of “row” (2172) and “default” (3097). Check copied keys and values against j and every other cached position against i, including the final eight at 406–413. Questions start at 414. Retain physical offsets based on each donor's measured initial width. No suffix is recomputed after the splice. Each arm uses the same 16 questions per directed unit. The intervention budget is 48 choices per eligible unit, at most 20,736.

## What counts as replication

The target is the source-j four-row map. In one directed unit require restoration of old row i (4/4), the editing donor's default on new row j under both answer orders (4/4), and preservation of the untouched two rows (8/8). A strict transfer meets all three conditions simultaneously (16/16). Each addressed row has one donor whose original action differs from its default. Report choices and both-order agreement for the discriminating donor. These show whether a word can cancel an old edit while failing to write the new default. Count strict recipient-map retention, initial-map restoration, both-edit maps and mixtures separately.

Report raw strict transfer per arm and, for each added word, paired gains and losses relative to row name alone. A **baseline-adjusted replication** is a strict success under an added-word arm on an eligible fresh table and non-OFF/ON destination where the matched address-only arm misses. Report the directed comparisons, distinct physical tables, lexical menus and destination rows behind every gain, as well as losses, overlaps of the two words and comparisons where all arms succeed. Give eligibility and arm denominators per destination even when they are zero. Repeated presentations of the same table and reciprocal directions share information. One gain establishes its occurrence for that specific table, destination and report layout. Breadth across tables and destinations must be read from their separate counts. If clean endpoints exist but neither added word gains a strict map, retain that negative result under the locked criterion.
