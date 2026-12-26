"""Generate a Party-A-style 15-red/1-blue J2000 truth input example."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np

from scenarios.bilateral_multitarget import generate_bilateral_walker_truth
from scenarios.measurement_visibility import (
    VisibilityConfig,
    evaluate_inter_satellite_visibility,
)


BEIJING = timezone(timedelta(hours=8), name="UTC+08:00")


def generate_party_a_truth_input(
    destination: str | Path,
    *,
    duration_seconds: float = 20.0,
    sample_interval_seconds: float = 1.0,
    start_time: str = "2026-09-23 16:02:02.000",
    maximum_observation_range_m: float = 6_000_000.0,
    observation_segments: tuple[tuple[float, float], ...] | None = None,
    maximum_observers_per_frame: int | None = None,
) -> dict:
    """Write complete snapshots with visibility-derived red observations."""

    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing input: {output}")
    start = datetime.fromisoformat(str(start_time)).replace(tzinfo=BEIJING)
    truth = generate_bilateral_walker_truth(
        duration_seconds=float(duration_seconds),
        sample_interval_seconds=float(sample_interval_seconds),
    )
    red_source_ids = truth.manifest.friendly_observer_ids
    selected_blue_source_id = truth.manifest.hostile_target_ids[0]
    red_external_id = {
        source_id: 90_001 + index
        for index, source_id in enumerate(red_source_ids)
    }
    blue_external_id = 70_001
    visibility_config = VisibilityConfig(
        earth_occultation=True,
        maximum_range=float(maximum_observation_range_m),
    )
    segments = (
        ((0.0, float(duration_seconds)),)
        if observation_segments is None else tuple(
            (float(start), float(end))
            for start, end in observation_segments
        )
    )
    if any(
        not np.isfinite(start)
        or not np.isfinite(end)
        or start < 0.0
        or end < start
        or end > float(duration_seconds)
        for start, end in segments
    ):
        raise ValueError(
            "observation_segments must be finite ordered intervals inside the run."
        )
    observer_limit = (
        None
        if maximum_observers_per_frame is None
        else int(maximum_observers_per_frame)
    )
    if observer_limit is not None and observer_limit < 1:
        raise ValueError("maximum_observers_per_frame must be positive.")
    red_info = []
    blue_info = []
    observation_count_by_frame = []
    red_histories = truth.friendly_truth_state_history_by_node
    target_history = truth.hostile_truth_state_history_by_target[
        selected_blue_source_id
    ]
    for index, timestamp in enumerate(truth.timestamps):
        instant = start + timedelta(seconds=float(timestamp))
        time_text = instant.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        target_state = target_history[index]
        visible_red_ids = []
        red_sats = []
        for source_id in red_source_ids:
            observer_state = red_histories[source_id][index]
            red_sats.append({
                "id": red_external_id[source_id],
                "pv": np.asarray(observer_state, dtype=float).tolist(),
            })
            visibility = evaluate_inter_satellite_visibility(
                observer_state,
                target_state,
                visibility_config,
            )
            if visibility.visible:
                visible_red_ids.append(red_external_id[source_id])
        observation_enabled = any(
            start <= float(timestamp) <= end for start, end in segments
        )
        selected_red_ids = visible_red_ids if observation_enabled else []
        if (
            observer_limit is not None
            and len(selected_red_ids) > observer_limit
        ):
            start_index = index % len(selected_red_ids)
            selected_red_ids = [
                selected_red_ids[(start_index + offset) % len(selected_red_ids)]
                for offset in range(observer_limit)
            ]
        observation_count_by_frame.append(len(selected_red_ids))
        red_info.append({
            "time": time_text,
            "sats": red_sats,
            "events": {
                "myId": selected_red_ids,
                "enemyId": [blue_external_id] if selected_red_ids else [],
            },
        })
        blue_info.append({
            "time": time_text,
            "sats": [{
                "id": blue_external_id,
                "pv": np.asarray(target_state, dtype=float).tolist(),
            }],
            "events": {"myId": [], "enemyId": []},
        })
    payload = [
        {"type": "red", "info": red_info},
        {"type": "blue", "info": blue_info},
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "output": str(output),
        "coordinateFrame": "J2000",
        "timeScale": "UTC+08:00",
        "frameCount": len(truth.timestamps),
        "redSatelliteCount": len(red_source_ids),
        "blueTargetCount": 1,
        "observationSegmentsSeconds": [list(item) for item in segments],
        "observationCountByFrame": observation_count_by_frame,
        "minimumObserversPerFrame": min(observation_count_by_frame),
        "maximumObserversPerFrame": max(observation_count_by_frame),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument(
        "--start-time", default="2026-09-23 16:02:02.000",
    )
    parser.add_argument("--maximum-observation-range-km", type=float, default=6000.0)
    parser.add_argument(
        "--observation-segments",
        help="Comma-separated inclusive second ranges, for example 2:8,12:18.",
    )
    parser.add_argument("--maximum-observers-per-frame", type=int)
    args = parser.parse_args()
    summary = generate_party_a_truth_input(
        args.output,
        duration_seconds=args.duration,
        sample_interval_seconds=args.dt,
        start_time=args.start_time,
        maximum_observation_range_m=(
            args.maximum_observation_range_km * 1_000.0
        ),
        observation_segments=_parse_segments(args.observation_segments),
        maximum_observers_per_frame=args.maximum_observers_per_frame,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _parse_segments(value):
    if value is None:
        return None
    result = []
    for raw_interval in str(value).split(","):
        pieces = raw_interval.strip().split(":")
        if len(pieces) != 2:
            raise ValueError(
                "Each observation segment must use start:end seconds."
            )
        result.append((float(pieces[0]), float(pieces[1])))
    return tuple(result)


if __name__ == "__main__":
    main()
