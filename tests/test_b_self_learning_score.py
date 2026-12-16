"""Test score reduction only. This reuses published reports, without any 9B update."""

import json
from pathlib import Path
import sys
import tarfile

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiments.b_self_learning import score


def test_paired_change_reports_forgotten_table_even_at_equal_totals():
    move = score.transition({"a": True, "b": False}, {"a": False, "b": True})
    assert move["net"] == 0 and move["gained_ids"] == ["b"] and move["lost_ids"] == ["a"]
    with pytest.raises(ValueError, match="units differ"):
        score.transition({"a": False}, {"b": False})


def test_archived_baseline_copied_in_memory_has_no_transfer_gain_and_passes_retention():
    # A process-wide default also changes how later CPU replay tests dispatch operations.
    with torch.device("cpu"):
        _check_archived_baseline()


def _check_archived_baseline():
    archive = score.DEFAULT_ARCHIVE
    with tarfile.open(archive) as ar:
        raw, probes = [
            [r for line in ar.extractfile("final/" + name) if (r := json.loads(line))["arm"] == "baseline"]
            for name in ("reports.jsonl", "retention.jsonl")
        ]
    rows, checks = [[dict(r, arm=arm, step=step)
                     for arm, step in score.ENDPOINTS for r in batch] for batch in (raw, probes)]
    queries = score.active9_tables.dataset()["final"]
    bank = score.archived_bank(archive)
    s = score.summarize(queries, rows, checks, bank)
    assert not s["active_advantage"]
    for arm in score.ARMS:
        result = s["decisions"][arm]
        assert not result["qualifies"] and not result["checks"]["wave2_gain_at_least_two"]
        assert all(v for k, v in result["checks"].items() if k != "wave2_gain_at_least_two")
        diffs = s["comparisons"][f"{arm}/4"]
        assert diffs["wave1_reference_step"] == 2 and diffs["wave2_reference_step"] == 0
        for delta in diffs["target"].values():
            assert delta["total"] == 16 and delta["lost"] == 0 and delta["gained"] == 0
    with pytest.raises(ValueError, match="reports"):
        score.summarize(queries, rows[:-1], checks, bank)
