# Comparing the two readouts on identical states

The scorer accepts the [fitted head outputs](predictions.jsonl.gz) and checks every state identity against the previous 9B cache extraction. A positive literal-name score chooses the menu's second name. A positive final-role score identifies the last clause as the default. The composition returns the literal name in that case and its counterpart if the final clause specifies the alternative. A tie in either head fails the combined decision. The direct reader uses a single default-name score.

Run this command from the repository root to reconstruct the [full comparison](result.json). The existing file is verified byte for byte if already present.

```sh
p=provenance/factor_default_20261204
python3 -S experiments/relay_distillation/factor_default_score.py "$p/predictions.jsonl.gz" "$p/result.json"
```

In `panels.stage`, one stage-specific head estimates each component. `cross_clause_name` fits the name and direct readers on one clause order, holding out the other order; its final-role head is the stage-specific model fitted on both orders. `capture_transfer` scores every stage with all heads fitted at initial capture. Each comparison includes both presentations of the four physical rows. A context succeeds if all required individual states have the right sign. For each display, the strict unit comprises both donors in both clause orders on the same table, input form and operation. The paired categories record contexts correct only under composition (`gained`), correct only under direct decoding (`lost`), correct under both, and correct under neither. The joint display and all-address fields require every constituent decision to succeed.

The individual error counts are mutually exclusive. If both binary heads choose the wrong sign, the two inversions restore the correct default by cancellation. A component tie fails the joint prediction. Under oracle substitution, using the true final role gives exactly the `name` correctness counts; supplying the true literal name gives the `role` counts. This holds for both individual decisions and `strict_components`. The `components` count requires both head predictions to be correct separately on every included state.
