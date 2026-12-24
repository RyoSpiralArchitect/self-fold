"""Supply the frozen retrospective CSV path to the historical input checker only."""

from contextlib import contextmanager
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

from experiments.relay_distillation import reciprocal_loss_evidence as evidence
from experiments.relay_distillation import reciprocal_loss_panel as panel


@contextmanager
def historical_index():
    """Resolve METADATA on the panel that defined it. Leave all source and receipt bytes intact."""
    original = evidence.matched
    panel.require(original is panel.matched and not hasattr(original, "METADATA"), "Unexpected parent namespace")
    locked = panel.read(panel.HERE / "legacy_cases.json")
    panel.require(locked == panel.legacy_cases() and len(locked["pairs"]) == 107, "Wrong historical cohort")
    index = original.HERE / "roundtrip_pairs.csv"
    panel.require(index == panel.METADATA and panel.file_hash(index) == locked["source_sha256"],
                  "Historical index digest or path changed")
    # The frozen binding resolver reads two attributes from its local parent reference.
    # Pass the two paths together, scoped to this context. Do not modify the parent module.
    evidence.matched = SimpleNamespace(HERE=original.HERE, METADATA=index)
    try:
        paths = evidence.bindings("legacy")
        panel.require(paths[str(index.relative_to(panel.ROOT))] == locked["source_sha256"],
                      "Index missing from receipt")
        yield
    finally:
        evidence.matched = original


def verify():
    with historical_index():
        inputs = evidence.bindings("legacy")
        units, _, _ = panel.collect(panel.MEASURE["legacy"])
        panel.require({panel.identify(u) for u in units} == panel.legacy_ids() and len(units) == 32,
                      "Mismatched historical directions")
        panel.require(len(evidence.gains()) == 121, "Checkpoints")
        print("Historical preflight", len(inputs), "inputs,", len(units), "directions")
    panel.require(evidence.matched is panel.matched, "Scope")


def main():
    if sys.argv[1:] == ["verify"]:
        return verify()
    if sys.argv[1:] == ["score"]:
        from experiments.relay_distillation import reciprocal_loss_score
        with historical_index():
            return reciprocal_loss_score.run(legacy=True)
    panel.require(sys.argv[1:2] == ["native"], "Use verify, score or native")
    panel.require(Path(__file__).resolve() == panel.HERE / "historical.py", "Use the study entry point")
    sys.argv[1] = "legacy"
    with historical_index():
        runpy.run_module("experiments.relay_distillation.reciprocal_loss_native", run_name="__main__")


if __name__ == "__main__":
    main()
