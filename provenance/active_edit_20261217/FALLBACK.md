# Can answer-order checks flag a risky learned transfer?

Post hoc analysis only. The 92-direction scores and their failures were known
when defining this question. The [original comparison](evaluate/result.json)
and its failed criteria remain unchanged. No further model calls or training.

Among 36 fits we observed 75 instances where a direction lost all-three-row
retention relative to exact copying. Of these, 70 were the two moves into ON/ON
on the same boards table. We looked at the logit margins behind these cases
before designing this analysis. The following policies are exploratory.

For one donor, inspect both answer orders at fixed probe rows. If either order
ties or the physical actions differ, substitute that donor's **entire** eight
answers from the exact four-position copy. Otherwise keep all eight learned
answers. The route decision sees only the learned comparisons on the designated
probes, never the copy answers, gold actions or other donor. It uses no explicit
table ID. Do not mix rows within a donor. Compare all four probe sets.

- Destination j alone (two forced choices). The three protected rows are unprobed.
- Original row i alone (two choices). The two untouched rows are unprobed.
- Both untouched rows (four choices). Neither i nor j is probed.
- All three non-target rows (six choices). This is an upper reference for the
  coverage of this order test on protected rows.

For the replication and comparison banks report the number of donor
substitutions, complete transfers, losses of three-row retention relative to
copying, and individual non-target rows lost versus copying. Count how often
a substitution prevents a loss on a row outside its probes. Also count lost
correct destinations and failures carried over from copying. Apply the same
historical development criterion for descriptive comparison only.

An all-correct donor never triggers any of these rules by construction.
Testing all protected rows reuses the questions that define retention and
can therefore look particularly favorable. Checking a row for order stability
cannot catch a stable wrong answer on that row. This is a consistency check
over stored outputs, with extra query costs in deployment. It provides
neither independent validation nor evidence of a repaired internal update.
