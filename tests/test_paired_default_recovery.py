"""The final reduction can resume only from verified generation output."""

import json
import shutil
from pathlib import Path
import tarfile

import pytest


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import fit_paired_default_9b as run

        paths = []
        for archive_path in (run.BASELINE_ARCHIVE, run.STUDY / "run.tgz"):
            dest = tmp_path_factory.mktemp("saved")
            with tarfile.open(archive_path) as archive:
                archive.extractall(dest, filter="data")
            paths.append(dest / "run")
        baseline, original = paths
        (original / "closed.json").unlink()
        yield run, baseline, original


def test_partial_reduction_matches_historical_evidence(study, tmp_path):
    run, baseline, original = study
    prepared = run.checked_data(baseline)
    partial = tmp_path / "partial"
    shutil.copytree(original, partial)
    (partial / "summary.json").unlink()
    run.finish_saved(prepared, baseline, partial, tmp_path / "complete")
    assert (tmp_path / "complete" / "summary.json").read_bytes() == (
        original / "summary.json"
    ).read_bytes()
    assert run.replay(prepared, baseline, tmp_path / "complete")["new_reports"] == 384


def test_conflicting_partial_reduction_is_rejected(study, tmp_path):
    run, baseline, original = study
    damaged = tmp_path / "original"
    shutil.copytree(original, damaged)
    (damaged / "outcomes.json").write_text("[]")
    with pytest.raises(ValueError, match="Existing reduction disagrees"):
        run.finish_saved(
            run.checked_data(baseline), baseline, damaged, tmp_path / "recovered"
        )
    assert not (tmp_path / "recovered" / "closed.json").exists()


def test_new_run_requires_post_generation_receipt(study, tmp_path):
    run, _, original = study
    folder = tmp_path / "new"
    shutil.copytree(original, folder)
    (folder / "sample_sha.json").write_text('"another fit"')
    with pytest.raises(ValueError, match="Missing post-generation"):
        run.verify_generation(folder)
    backbone = json.loads((folder / "host.json").read_text())["base"]
    receipt = dict(before=backbone, after=backbone, files=run.raw_hashes(folder))
    marker = folder / run.GENERATION_RECEIPT
    marker.write_text(json.dumps(dict(receipt, after="changed")))
    with pytest.raises(ValueError, match="Generation receipt differs"):
        run.verify_generation(folder)
    marker.write_text(json.dumps(receipt))
    run.verify_generation(folder)
    with (folder / "reports.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Generation receipt differs"):
        run.verify_generation(folder)


def test_gate_type_cannot_change_in_recovery_or_replay(study, tmp_path):
    run, baseline, original = study
    folder = tmp_path / "partial"
    shutil.copytree(original, folder)
    summary_file = folder / "summary.json"
    summary = json.loads(summary_file.read_text())
    assert summary["primary"]["met"] is False
    summary["primary"]["met"] = 0
    summary_file.write_text(json.dumps(summary))
    prepared = run.checked_data(baseline)
    with pytest.raises(ValueError, match="Existing reduction disagrees: summary.json"):
        run.finish_saved(prepared, baseline, folder, tmp_path / "dest")
    assert not (tmp_path / "dest" / "closed.json").exists()
    (folder / "closed.json").write_text(json.dumps(run.hashes(folder)))
    with pytest.raises(ValueError, match="Outcome replay differs: summary.json"):
        run.replay(prepared, baseline, folder)
