# Replaying the held-table comparison

Run from the repository root with Python and NumPy. The scorer checks the digest of the original state archive, matches the two archives by menu, capture index and state hash, and requires every held table, form, operation, display, clause order and donor exactly once. These checks can be replayed without Gemma or its private state cache.

```sh
python -m experiments.relay_distillation.front_pair_score \
  provenance/row_order_20261204/predictions.jsonl.gz \
  provenance/front_pair_20261204/predictions.jsonl.gz \
  provenance/front_pair_20261204/result.json \
  --all-edits-output provenance/front_pair_20261204/all-four-edits.json
```

The output enforces an exact match with any existing result. It records one historical baseline and eight matched acquisition draws. Each arm contains counts for the pre-edit state, the no-op and all four addressed edits pooled. Below each stage, `overall` includes both source families, `source` uses policy descriptions, and `faithful` uses faithful reports supplied by the experiment. The two forms for each physical table share its menu's previously fixed training vocabulary.

- `states`, `name_correct`, and `composed_correct` count individual decisions across all 24 orders. The composed choice uses the predicted final role to select the name or its alternative. Ties at either component fail the choice. The unchanged direct readout has its own count.
- `name_flips / exchanges` counts changes in the sign of the last-name margin across an undirected exchange of unlike action names in the first two rows. Crossing to or from zero counts as a change. `tie_either_end` counts these pairs separately, including pairs with two ties.
- `correct_to_wrong / correct_origins` gives the chance of losing a correct name on the exchange. Each pair enters twice, once per direction, and only correct starting points enter the denominator.
- `strict_composed / strict_edges` requires both donors under both clause orders at both ends of a single exchange to recover their own default. `strict_all24 / table_form_operations` requires all four donor/clause combinations to succeed on all 24 orders for one held table, form and operation.
- `post_by_table` stores counts by held table in the common `table_ids` order. `paired` compares exact matched decisions. For each pair of arms, `gained` and `lost` count previously failing and previously passing units respectively. A stable name is a success on the flip comparison even if it is consistently wrong. The strict and individual accuracy measures test correctness separately.
- `decision` uses only the two arms with pair consistency weight one after addressed edits. Every draw has 4,096 name comparisons, 1,024 strict edges and 12,288 individual choices. Repeated acquisition draws share the same development tables. The no-penalty fits use the same training endpoints as their respective weight-one arm.

The immutable [protocol](PROTOCOL.md) specifies the comparison and thresholds. The two archives contain margins from the external readouts. A faithful report in this panel is rendered from the policy and supplied as an input, so accuracy on that family does not establish successful report generation.

The supplementary [all-four-edits score](all-four-edits.json) was requested after the decision criteria were sealed. It joins the four addressed-edit units to score 384 individual default choices for each table and input form, then joins both forms to score 768 choices for each physical table. The flags identify each passing table in the listed order. This aggregation is descriptive.
