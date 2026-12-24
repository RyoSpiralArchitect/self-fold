# Retrospective preflight interruption

At 2026-12-24 19:19:20 UTC, after the two fresh panels and their scores
were closed at `e7c3634607fe02cd4b4e37254f1d2500bee7fd58`, the first
historical launch exited with code 1. The only native output was a traceback.
The unmodified private log has SHA-256
`a86a8fd1f520aac72206afb30b156deff26c416b1c98614aa9b9e07dcea91898`.

```text
reciprocal_loss_evidence.py, line 49, in bindings
    paths += [HERE / "legacy_cases.json", matched.METADATA]
AttributeError: module 'experiments.relay_distillation.within_panel' has no attribute 'METADATA'
```

The input list was constructed before the runner opened a model, computed
a gain, wrote a runtime receipt or asked a question. No update, selection,
qualification or fresh measurement was repeated. [The historical entry point](historical.py)
provides the parent path together with the CSV path already named by
`reciprocal_loss_panel.METADATA`. It requires the original 107 links, source
digest, 32 directions and 121 measured states. The frozen runner and
scoring files remain unchanged. The ledger counts the successful launch
separately from this failed preflight, which incurred zero judgments.
