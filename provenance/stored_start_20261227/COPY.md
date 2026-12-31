# Can the writers check a report against one another?

**Exploratory replay.** We designed this check after examining the
[writer scores](writing.json) and counting disagreements. We knew the
original reading outcomes. The new reader was running, and we had
not inspected its outcomes. The 368 inexact reports all used each
action twice. Each placed two actions at the wrong addresses.
The advertised balance of words could not reveal these errors.

## Inputs and rule

At one fixed stored start and clause, use the four complete reports
from two people describing the same table and its complement. Align
the second table by interchanging its two public names. The check
knows the pair structure and the two names, but never sees which row
should take which name, who has which default, an edit, or any of
the downstream answers. Compare two reports from the same table,
or the same person's two opposite tables, or all four at once.
A quartet is flagged if any normalized patterns differ or fail to
parse. All four can agree on the wrong permutation.

Try a single repair. If exactly three normalized four-row patterns
agree, replace the outlier's whole report with the unchanged report
from the other person **on the same table**. In every other case
keep all four. This can damage an individually correct report when
three agree on a mistake. There is no alternative ordering, new
generation, hidden state exchange, or retry. These four texts are
available together only on the paired benchmark.

## Keep the repaired score separate

Compare with exact text after the decision. For any quartet passing
after the rule, require all four reports to be byte-identical to the
corresponding supplied texts at **each** reading order, moving only
complete lines. Therefore the recorded supplied responses are the
responses for that input at the identical frozen edit. A quartet
that still fails transcription fails the composite score immediately.
Never impute its missing responses, including those for protection.
Report the extra and lost strict completions at each (s,r). Compare to
the unmodified strict score and to the fully supplied score.
The original [protocol](PROTOCOL.md) has no repairs. All primary
decisions and the order selector use the unmodified reports.

This rule can borrow information from the second writer. Its performance
on a single self-report, independent policies and future updates is
unknown. This replay is conditional on the panel, including the 1,536
reports generated in the previous study. It has no additional inference
budget and cannot establish learning.
