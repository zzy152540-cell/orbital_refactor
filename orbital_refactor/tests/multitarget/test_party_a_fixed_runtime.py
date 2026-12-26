import json
from pathlib import Path

import pytest

import interfaces.party_a_fixed_runtime as fixed_runtime


def _fake_batch(input_path, output_directory, **kwargs):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    marker = Path(input_path).read_text(encoding="utf-8")
    (output / "estimated_trajectory.json").write_text("{}", encoding="utf-8")
    (output / "display_telemetry.json").write_text(
        json.dumps({"marker": marker, "frames": []}), encoding="utf-8"
    )
    summary = {
        "sceneId": kwargs["scene_id"],
        "marker": marker,
        "algorithm": {"status": "COMPLETED"},
        "outputs": {
            "estimatedTrajectory": str(output / "estimated_trajectory.json"),
            "displayTelemetry": str(output / "display_telemetry.json"),
        },
        "displayImages": {"enabled": False, "directory": None},
    }
    (output / "summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    return summary


def test_fixed_runtime_publishes_direct_output_and_replaces_previous(
    tmp_path, monkeypatch,
):
    source = tmp_path / "input/input.json"
    source.parent.mkdir()
    source.write_text("first", encoding="utf-8")
    monkeypatch.setattr(fixed_runtime, "run_party_a_batch", _fake_batch)

    first = fixed_runtime.run_fixed_workspace(tmp_path)
    output = tmp_path / "output"
    assert first["algorithm"]["status"] == "COMPLETED"
    assert (output / "input_snapshot.json").read_text("utf-8") == "first"
    assert Path(first["outputs"]["estimatedTrajectory"]) == (
        output / "estimated_trajectory.json"
    ).resolve()

    source.write_text("second", encoding="utf-8")
    second = fixed_runtime.run_fixed_workspace(tmp_path)

    assert second["marker"] == "second"
    assert (output / "input_snapshot.json").read_text("utf-8") == "second"
    assert not any(tmp_path.glob(".party_a_previous-*"))
    assert not any(tmp_path.glob(".party_a_staging-*"))
    assert not (tmp_path / ".party_a_run.lock").exists()


def test_fixed_runtime_preserves_output_when_new_run_fails(
    tmp_path, monkeypatch,
):
    source = tmp_path / "input/input.json"
    source.parent.mkdir()
    source.write_text("first", encoding="utf-8")
    monkeypatch.setattr(fixed_runtime, "run_party_a_batch", _fake_batch)
    fixed_runtime.run_fixed_workspace(tmp_path)

    def fail_after_staging(input_path, output_directory, **kwargs):
        output = Path(output_directory)
        (output / "partial.txt").write_text("partial", encoding="utf-8")
        raise ValueError("deliberate failure")

    source.write_text("second", encoding="utf-8")
    monkeypatch.setattr(fixed_runtime, "run_party_a_batch", fail_after_staging)
    with pytest.raises(ValueError, match="deliberate failure"):
        fixed_runtime.run_fixed_workspace(tmp_path)

    assert (tmp_path / "output/input_snapshot.json").read_text(
        "utf-8"
    ) == "first"
    assert "deliberate failure" in (
        tmp_path / "party_a_last_error.log"
    ).read_text(encoding="utf-8")
    assert not any(tmp_path.glob(".party_a_staging-*"))
    assert not (tmp_path / ".party_a_run.lock").exists()


def test_fixed_runtime_rejects_missing_input_and_concurrent_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="input.json"):
        fixed_runtime.run_fixed_workspace(tmp_path)

    source = tmp_path / "input/input.json"
    source.parent.mkdir()
    source.write_text("input", encoding="utf-8")
    lock = tmp_path / ".party_a_run.lock"
    lock.write_text("busy", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Another Party-A run"):
        fixed_runtime.run_fixed_workspace(tmp_path)
