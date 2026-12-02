import json
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
STUDY = "reader_challenge_20261202"
SCRIPTS = ROOT / "experiments" / STUDY
EVIDENCE = ROOT / "provenance" / STUDY


def assert_replay(actual, recorded):
    """BLAS results may differ in their last digits; labels and counts must agree."""
    if isinstance(recorded, dict):
        assert actual.keys() == recorded.keys()
        for key, expected in recorded.items():
            assert_replay(actual[key], expected)
    elif isinstance(recorded, list):
        assert len(actual) == len(recorded)
        for value, expected in zip(actual, recorded, strict=True):
            assert_replay(value, expected)
    elif isinstance(recorded, float):
        assert actual == pytest.approx(recorded, rel=1e-9, abs=1e-8)
    else:
        assert actual == recorded


def test_reader_predictions_replay_from_distributed_geometry(tmp_path):
    output = tmp_path / "replay.json"
    subprocess.run(
        [sys.executable, SCRIPTS / "fit_readers.py", EVIDENCE / "geometry.json", output],
        check=True,
    )

    result = json.loads(output.read_text())
    assert len(result["predictions"]) == 528
    assert_replay(result, json.loads((EVIDENCE / "result.json").read_text()))


def test_faithful_report_folds_replay_from_distributed_text_records(tmp_path):
    archive_path = ROOT / "provenance/report_sweep_20261202/text-and-score-receipts.tgz"
    names = (
        "bank/index.json",
        "controls.json",
        "self-fold-report-sweep-ideal-stage-20261202.json",
    )
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for name in names:
            member = archive.getmember(name)
            assert member.isfile()
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                target.write_bytes(source.read())

    calibrate = runpy.run_path(str(SCRIPTS / "faithful_report_calibration.py"))["run"]
    result = calibrate(tmp_path)
    assert_replay(result, json.loads((EVIDENCE / "faithful_report.json").read_text()))

    for stage, correct in (("after_reencoding", 15), ("after_edit", 12)):
        summary = result["summary"][stage]
        for method, expected in (("original", 0), ("cross_fitted", correct)):
            totals = summary[method]["total"]
            assert (totals["correct_pairs"], totals["pairs"]) == (expected, 24)
