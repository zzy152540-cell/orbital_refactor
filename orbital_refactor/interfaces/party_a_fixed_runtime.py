"""Fixed-directory launcher for Party-A file-based integration."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import traceback
from typing import Iterator
from uuid import uuid4

from interfaces.party_a_batch import run_party_a_batch


INPUT_RELATIVE_PATH = Path("input/input.json")
OUTPUT_RELATIVE_PATH = Path("output")
LOCK_RELATIVE_PATH = Path(".party_a_run.lock")


def run_fixed_workspace(
    workspace_root: str | Path,
    *,
    topology_policy: str = "ring",
    random_seed: int = 0,
    image_size: int = 17,
    image_output_stride: int = 1,
) -> dict:
    """Read ``input/input.json`` and atomically publish directly to ``output``."""

    root = Path(workspace_root).resolve()
    input_path = root / INPUT_RELATIVE_PATH
    output = root / OUTPUT_RELATIVE_PATH
    lock_path = root / LOCK_RELATIVE_PATH
    if not input_path.is_file():
        raise FileNotFoundError(f"Fixed Party-A input does not exist: {input_path}")

    run_id = _run_id()
    staging = root / f".party_a_staging-{run_id}-{uuid4().hex[:8]}"
    previous = None
    with _exclusive_lock(lock_path, run_id):
        try:
            staging.mkdir(parents=True)
            input_snapshot = staging / "input_snapshot.json"
            shutil.copy2(input_path, input_snapshot)
            summary = run_party_a_batch(
                input_snapshot,
                staging,
                scene_id=run_id,
                topology_policy=topology_policy,
                random_seed=random_seed,
                image_size=image_size,
                generate_display_images=True,
                image_output_stride=image_output_stride,
            )
            summary = _rewrite_summary_paths(staging, output)

            if output.exists():
                if not output.is_dir():
                    raise NotADirectoryError(
                        f"Fixed Party-A output is not a directory: {output}"
                    )
                previous = root / f".party_a_previous-{uuid4().hex[:8]}"
                output.replace(previous)
            try:
                staging.replace(output)
            except Exception:
                if previous is not None and not output.exists():
                    previous.replace(output)
                    _rewrite_summary_paths(output, output)
                raise
            if previous is not None:
                shutil.rmtree(previous)
            (root / "party_a_last_error.log").unlink(missing_ok=True)
            return summary
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            (root / "party_a_last_error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            raise


def default_workspace_root() -> Path:
    """Resolve the deployment root, independent of the caller's CWD."""

    override = os.environ.get("PARTY_A_WORKSPACE_ROOT")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parent.parent


def _rewrite_summary_paths(
    physical_directory: Path,
    logical_directory: Path,
) -> dict:
    summary_path = physical_directory / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    logical = logical_directory.resolve()
    outputs = payload.get("outputs", {})
    filenames = {
        "estimatedTrajectory": "estimated_trajectory.json",
        "displayTelemetry": "display_telemetry.json",
    }
    for key, filename in filenames.items():
        if key in outputs:
            outputs[key] = str(logical / filename)
    display = payload.get("displayImages", {})
    if display.get("enabled"):
        display["directory"] = str(logical / "display_images")
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(summary_path)
    return payload


@contextmanager
def _exclusive_lock(lock_path: Path, run_id: str) -> Iterator[None]:
    try:
        descriptor = os.open(
            str(lock_path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )
    except FileExistsError as exc:
        raise RuntimeError(
            f"Another Party-A run may be active; lock exists: {lock_path}"
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"runId={run_id}\npid={os.getpid()}\n")
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def _run_id() -> str:
    return datetime.now().astimezone().strftime("run-%Y%m%dT%H%M%S-%f%z")
