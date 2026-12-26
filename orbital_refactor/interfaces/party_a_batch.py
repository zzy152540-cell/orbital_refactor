"""Party-A batch JSON adapter for red-to-blue cooperative estimation.

The external position/velocity snapshots are simulation truth.  They are used
to render sensor images and to score the exported estimates, but target truth
is stripped before observations enter the target-free tracker.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from adapters.multimodal_sensor_simulator import simulate_multimodal_sensor_epoch
from brain_inspired.online_multitarget_sidecar import (
    OnlineMultiTargetBrainSidecar,
)
from cooperative.topology import (
    chain_topology,
    fully_connected_topology,
    ring_topology,
    star_topology,
)
from experiments.bilateral_multitarget_frontend import (
    BilateralFrontendConfig,
    BilateralFrontendResult,
    _rng_by_modality,
    _run_bilateral_online_arm,
    _sensor_config,
    _strip_truth_identity,
    _target_pointing_quaternion,
)
from scenarios.bilateral_multitarget import (
    BilateralMultiTargetScenario,
    HostileTargetRegistry,
)
from tracking.initial_orbit.observation_buffer import IODBufferConfig


BEIJING = timezone(timedelta(hours=8), name="UTC+08:00")
SUPPORTED_TOPOLOGIES = frozenset({
    "ring", "chain", "star", "fully_connected",
})
_JSON_NUMBER = r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?"
_NUMERIC_ARRAY_PATTERN = re.compile(
    rf"\[\s*({_JSON_NUMBER}(?:\s*,\s*{_JSON_NUMBER})*)\s*\]"
)


def _brain_item(target_id, satellite_id, snapshot):
    return {
        "satObj": target_id,
        "satId": int(satellite_id),
        "activityEncoding": "UINT8_NORMALIZED",
        "brainStateSource": "ONLINE_COOPERATIVE_TARGET_POSTERIOR",
        "directionRingNeuronCount": int(snapshot.direction_ring.size),
        "directionPhaseType": "ABSOLUTE_ARGUMENT_OF_LATITUDE",
        "directionZeroReference": "ASCENDING_NODE",
        "directionRing": _quantize_brain_activity(snapshot.direction_ring),
        "directionDegrees": float(
            np.degrees(snapshot.decoded_phase_rad) % 360.0
        ),
        "positionHeatmapShape": [3, 3],
        "positionHeatmapRadialCentersM": [-2_000.0, 0.0, 2_000.0],
        "positionHeatmapAlongTrackCentersM": [-2_000.0, 0.0, 2_000.0],
        "positionHeatmap": _quantize_brain_activity(
            snapshot.place_heatmap_3x3
        ),
        "decodedRadialAlongTrackM": [
            float(value) for value in snapshot.decoded_rt_m
        ],
        "valid": bool(snapshot.valid),
        "status": "OK" if snapshot.valid else "INVALID",
    }


def _quantize_brain_activity(values):
    activity = np.asarray(values, dtype=float)
    activity = np.maximum(activity - float(np.min(activity)), 0.0)
    maximum = float(np.max(activity))
    if maximum <= np.finfo(float).tiny:
        activity = np.ones_like(activity)
        maximum = 1.0
    return np.rint(
        np.clip(activity / maximum, 0.0, 1.0) * 255.0
    ).astype(int).reshape(-1).tolist()


@dataclass(frozen=True)
class PartyAFrame:
    time_text: str
    time_ms: int
    state_by_id: Mapping[str, np.ndarray]
    my_ids: tuple[str, ...]
    enemy_ids: tuple[str, ...]


@dataclass(frozen=True)
class PartyAInput:
    scene_id: str
    red_frames: tuple[PartyAFrame, ...]
    blue_frames: tuple[PartyAFrame, ...]
    red_ids: tuple[str, ...]
    blue_ids: tuple[str, ...]
    timestamps: np.ndarray
    sample_interval_seconds: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ExternalBilateralTruth:
    """Minimal truth contract consumed by the accepted bilateral runtime."""

    manifest: BilateralMultiTargetScenario
    timestamps: np.ndarray
    friendly_truth_state_history_by_node: Mapping[str, np.ndarray]
    hostile_truth_state_history_by_target: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class PartyADirectionWindow:
    """One unidirectional estimation arm normalized to observer/target roles."""

    direction: str
    observing_camp: str
    target_camp: str
    start_index: int
    end_index: int
    value: PartyAInput


def load_party_a_input(
    source: str | Path,
    *,
    scene_id: str | None = None,
) -> PartyAInput:
    """Load strict JSON or the supplied ``//``-commented example format."""

    path = Path(source)
    text = path.read_text(encoding="utf-8-sig")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = json.loads(_strip_json_line_comments(text))
    return parse_party_a_input(
        payload,
        scene_id=(scene_id or f"party-a-{path.stem}"),
    )


def parse_party_a_input(
    payload: Any,
    *,
    scene_id: str = "party-a-red-to-blue",
) -> PartyAInput:
    if not isinstance(payload, list):
        raise TypeError("Party-A input must be a top-level JSON array.")
    camps: dict[str, Mapping[str, Any]] = {}
    for index, value in enumerate(payload):
        if not isinstance(value, Mapping):
            raise TypeError(f"Top-level item {index} must be an object.")
        camp = str(value.get("type", "")).strip().lower()
        if camp not in {"red", "blue"}:
            raise ValueError(f"Unsupported camp type {camp!r}; expected red or blue.")
        if camp in camps:
            raise ValueError(f"Duplicate {camp!r} camp object.")
        camps[camp] = value
    if set(camps) != {"red", "blue"}:
        raise ValueError("Party-A input requires exactly one red and one blue camp.")

    red = _parse_camp_frames(camps["red"], camp="red")
    blue = _parse_camp_frames(camps["blue"], camp="blue")
    if len(red) != len(blue):
        raise ValueError("Red and blue frame counts must match.")
    if not red:
        raise ValueError("Party-A input must contain at least one frame.")
    for index, (red_frame, blue_frame) in enumerate(zip(red, blue)):
        if red_frame.time_ms != blue_frame.time_ms:
            raise ValueError(
                f"Red/blue timestamps differ at frame {index}: "
                f"{red_frame.time_text!r} != {blue_frame.time_text!r}."
            )

    warnings = []
    for index, (red_frame, blue_frame) in enumerate(zip(red, blue)):
        red_current = set(red_frame.state_by_id)
        blue_current = set(blue_frame.state_by_id)
        overlap = red_current & blue_current
        if overlap:
            raise ValueError(
                "Satellite IDs must be globally unique across camps at frame "
                f"{index}; overlap={sorted(overlap)}."
            )
        _validate_event_roles(
            red_frame, own_ids=red_current, enemy_ids=blue_current,
            camp="red", frame_index=index,
        )
        _validate_event_roles(
            blue_frame, own_ids=blue_current, enemy_ids=red_current,
            camp="blue", frame_index=index,
        )
        if index and red_current != set(red[index - 1].state_by_id):
            warnings.append(
                f"frame {index}: red roster changed; added="
                f"{sorted(red_current - set(red[index - 1].state_by_id))}, "
                f"removed={sorted(set(red[index - 1].state_by_id) - red_current)}"
            )
        if index and blue_current != set(blue[index - 1].state_by_id):
            warnings.append(
                f"frame {index}: blue roster changed; added="
                f"{sorted(blue_current - set(blue[index - 1].state_by_id))}, "
                f"removed={sorted(set(blue[index - 1].state_by_id) - blue_current)}"
            )

    red_ids = tuple(sorted(
        set().union(*(frame.state_by_id for frame in red)),
        key=_identifier_sort_key,
    ))
    blue_ids = tuple(sorted(
        set().union(*(frame.state_by_id for frame in blue)),
        key=_identifier_sort_key,
    ))

    time_ms = np.asarray([frame.time_ms for frame in red], dtype=np.int64)
    if time_ms.size > 1:
        deltas_ms = np.diff(time_ms)
        if np.any(deltas_ms <= 0):
            raise ValueError("Frame timestamps must be strictly increasing.")
        if np.any(deltas_ms != deltas_ms[0]):
            raise ValueError("Frame timestamps must use a constant interval.")
        sample_interval = float(deltas_ms[0]) / 1_000.0
    else:
        sample_interval = 1.0
    if not np.isclose(sample_interval, 1.0, atol=1e-9, rtol=0.0):
        raise ValueError(
            "The current TRAJECTORY-2.0 integration requires a one-second interval."
        )
    timestamps = (time_ms - time_ms[0]).astype(float) / 1_000.0
    timestamps.setflags(write=False)
    return PartyAInput(
        scene_id=_required_text(scene_id, "scene_id"),
        red_frames=red,
        blue_frames=blue,
        red_ids=red_ids,
        blue_ids=blue_ids,
        timestamps=timestamps,
        sample_interval_seconds=sample_interval,
        warnings=tuple(warnings),
    )


def _select_direction_window(value: PartyAInput) -> PartyADirectionWindow | None:
    red_active = any(frame.my_ids for frame in value.red_frames)
    blue_active = any(frame.my_ids for frame in value.blue_frames)
    if not red_active and not blue_active:
        return None
    if red_active and blue_active:
        raise ValueError(
            "A single input file currently supports one estimation direction; "
            "red and blue observation events must not both be nonempty."
        )

    observing_camp = "red" if red_active else "blue"
    target_camp = "blue" if red_active else "red"
    direction = (
        "RED_OBSERVES_BLUE" if red_active else "BLUE_OBSERVES_RED"
    )
    observer_frames = (
        value.red_frames if observing_camp == "red" else value.blue_frames
    )
    target_frames = (
        value.blue_frames if target_camp == "blue" else value.red_frames
    )
    start_index = next(
        index for index, frame in enumerate(observer_frames) if frame.my_ids
    )
    observer_ids = tuple(sorted(
        observer_frames[start_index].state_by_id, key=_identifier_sort_key,
    ))
    target_ids = tuple(sorted(
        target_frames[start_index].state_by_id, key=_identifier_sort_key,
    ))

    # A camp transfer changes the physical meaning of observer/target roles.
    # Finish the current arm immediately before that boundary.  Ordinary event
    # list changes do not affect the window and are handled epoch by epoch.
    end_index = len(observer_frames) - 1
    expected_observers = set(observer_ids)
    expected_targets = set(target_ids)
    for index in range(start_index + 1, len(observer_frames)):
        if (
            set(observer_frames[index].state_by_id) != expected_observers
            or set(target_frames[index].state_by_id) != expected_targets
        ):
            end_index = index - 1
            break

    normalized_observers = observer_frames[start_index:end_index + 1]
    normalized_targets = target_frames[start_index:end_index + 1]
    start_ms = normalized_observers[0].time_ms
    timestamps = np.asarray([
        (frame.time_ms - start_ms) / 1_000.0
        for frame in normalized_observers
    ], dtype=float)
    timestamps.setflags(write=False)
    normalized = PartyAInput(
        scene_id=value.scene_id,
        red_frames=normalized_observers,
        blue_frames=normalized_targets,
        red_ids=observer_ids,
        blue_ids=target_ids,
        timestamps=timestamps,
        sample_interval_seconds=value.sample_interval_seconds,
        warnings=value.warnings,
    )
    return PartyADirectionWindow(
        direction=direction,
        observing_camp=observing_camp,
        target_camp=target_camp,
        start_index=start_index,
        end_index=end_index,
        value=normalized,
    )


def build_party_a_frontend(
    value: PartyAInput,
    *,
    random_seed: int = 0,
    image_size: int = 17,
    topology_policy: str = "ring",
    retain_raw_frames: bool = True,
    raw_frame_stride: int = 1,
) -> BilateralFrontendResult:
    """Render only the red ``myId`` to red ``enemyId`` event pairs."""

    if int(raw_frame_stride) < 1:
        raise ValueError("raw_frame_stride must be a positive integer.")
    raw_frame_stride = int(raw_frame_stride)
    topology = _topology(value.red_ids, topology_policy)
    manifest = BilateralMultiTargetScenario(
        scene_id=value.scene_id,
        friendly_observer_ids=value.red_ids,
        hostile_targets=HostileTargetRegistry(
            value.blue_ids,
            metadata_by_target={
                target_id: {"truth_only": True, "sourceCamp": "blue"}
                for target_id in value.blue_ids
            },
        ),
        friendly_topology=topology,
    )
    friendly_histories = MappingProxyType({
        observer_id: _history(value.red_frames, observer_id)
        for observer_id in value.red_ids
    })
    hostile_histories = MappingProxyType({
        target_id: _history(value.blue_frames, target_id)
        for target_id in value.blue_ids
    })
    truth = ExternalBilateralTruth(
        manifest=manifest,
        timestamps=value.timestamps,
        friendly_truth_state_history_by_node=friendly_histories,
        hostile_truth_state_history_by_target=hostile_histories,
    )
    sensor_config = _sensor_config(int(image_size))
    config = BilateralFrontendConfig(
        duration_seconds=max(float(value.timestamps[-1]), 1.0),
        sample_interval_seconds=value.sample_interval_seconds,
        random_seed=int(random_seed),
        sensor_config=sensor_config,
        retain_raw_frames=bool(retain_raw_frames),
        maximum_track_count=len(value.blue_ids),
        association_minimum_cost_margin=0.0,
        association_velocity_sigma_floor_mps=50.0,
        process_noise_acceleration=0.1,
        use_local_unified_multimodal_measurement_update=True,
    )
    messages_by_timestamp = {}
    observer_state_by_epoch = {}
    truth_by_group = {}
    visible_by_target_epoch = {}
    raw_frames = {}
    observer_index = {node_id: index for index, node_id in enumerate(value.red_ids)}
    target_index = {node_id: index for index, node_id in enumerate(value.blue_ids)}

    for epoch_index, (timestamp_value, red_frame, blue_frame) in enumerate(zip(
        value.timestamps, value.red_frames, value.blue_frames,
    )):
        timestamp = float(timestamp_value)
        for observer_id in value.red_ids:
            observer_state_by_epoch[(observer_id, timestamp)] = np.array(
                red_frame.state_by_id[observer_id], dtype=float, copy=True,
            )
        epoch_messages = []
        visible = {target_id: [] for target_id in value.blue_ids}
        # The external event is authoritative visibility.  With the expected
        # many-observer/one-target scene this is naturally one pair per myId.
        for observer_id in red_frame.my_ids:
            observer_state = red_frame.state_by_id[observer_id]
            for target_id in red_frame.enemy_ids:
                manifest.require_observation_pair(observer_id, target_id)
                target_state = blue_frame.state_by_id[target_id]
                visible[target_id].append(observer_id)
                detection_group = (
                    f"det:{epoch_index:06d}:"
                    f"{observer_index[observer_id]:04d}:"
                    f"{target_index[target_id]:04d}"
                )
                sensor_epoch = simulate_multimodal_sensor_epoch(
                    timestamp=timestamp,
                    observer_id=observer_id,
                    target_id=target_id,
                    observer_state=observer_state,
                    target_state=target_state,
                    quaternion_i2b_wxyz=_target_pointing_quaternion(
                        target_state[:3] - observer_state[:3]
                    ),
                    config=sensor_config,
                    rng_by_modality=_rng_by_modality(
                        int(random_seed), epoch_index,
                        observer_index[observer_id], target_index[target_id],
                    ),
                )
                truth_by_group[detection_group] = target_id
                if retain_raw_frames and epoch_index % raw_frame_stride == 0:
                    raw_frames[detection_group] = MappingProxyType(
                        dict(sensor_epoch.raw_frames)
                    )
                epoch_messages.extend(
                    _strip_truth_identity(message, detection_group)
                    for message in sensor_epoch.messages
                )
        messages_by_timestamp[timestamp] = tuple(epoch_messages)
        for target_id, observers in visible.items():
            visible_by_target_epoch[(target_id, timestamp)] = tuple(observers)

    return BilateralFrontendResult(
        config=config,
        truth=truth,
        messages_by_timestamp=MappingProxyType(messages_by_timestamp),
        observer_state_by_epoch=MappingProxyType(observer_state_by_epoch),
        truth_target_by_detection_group=MappingProxyType(truth_by_group),
        visible_observers_by_target_and_timestamp=MappingProxyType(
            visible_by_target_epoch
        ),
        raw_frames_by_detection_group=MappingProxyType(raw_frames),
    )


def run_party_a_batch(
    input_path: str | Path,
    output_directory: str | Path,
    *,
    scene_id: str | None = None,
    topology_policy: str = "ring",
    random_seed: int = 0,
    image_size: int = 17,
    generate_display_images: bool = True,
    image_output_stride: int = 1,
) -> dict[str, Any]:
    """Run the current algorithm and write trajectory plus merged telemetry."""

    if int(image_output_stride) < 1:
        raise ValueError("image_output_stride must be a positive integer.")
    image_output_stride = int(image_output_stride)
    value = load_party_a_input(input_path, scene_id=scene_id)
    output = Path(output_directory)
    paths = {
        "estimatedTrajectory": output / "estimated_trajectory.json",
        "displayTelemetry": output / "display_telemetry.json",
    }
    summary_path = output / "summary.json"
    existing = [path for path in (*paths.values(), summary_path) if path.exists()]
    display_directory = output / "display_images"
    if generate_display_images and display_directory.exists():
        existing.append(display_directory)
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing Party-A output files: "
            + ", ".join(str(path) for path in existing)
        )
    output.mkdir(parents=True, exist_ok=True)
    window = _select_direction_window(value)
    captured = [None] * len(value.timestamps)
    result = None
    frontend = None
    if window is not None:
        frontend = build_party_a_frontend(
            window.value,
            random_seed=random_seed,
            image_size=image_size,
            topology_policy=topology_policy,
            # The filter consumes extracted measurements, not raw sensor
            # matrices. Avoid retaining one matrix per modality and detection
            # group until output serialization in large delivery scenarios.
            retain_raw_frames=False,
        )
        local_captured = []
        result = _run_bilateral_online_arm(
            frontend,
            enable_cann=True,
            enable_consensus=True,
            enable_local_unified=True,
            local_multimodal_update_mode="batch",
            require_scored_truth=False,
            epoch_callback=local_captured.append,
            iod_buffer_config=IODBufferConfig(minimum_observers=1),
            use_direct_multimodal_initialization=True,
            iod_bundle_clustering_gate_m=2_000.0,
        )
        expected = window.end_index - window.start_index + 1
        if len(local_captured) != expected:
            raise RuntimeError("Estimator capture did not cover its role window.")
        captured[window.start_index:window.end_index + 1] = local_captured

    targets = _numeric_ids(window.value.blue_ids if window else ())
    time_base_id = (
        f"TB-{value.red_frames[0].time_ms}-1S-{len(value.red_frames)}"
    )
    dataset_id = f"ESTIMATED-{value.scene_id}"
    trajectory, telemetry = _build_outputs(
        value,
        captured,
        satellite_id_by_target=targets,
        time_base_id=time_base_id,
        dataset_id=dataset_id,
    )
    if window is None:
        measurements = _empty_measurement_output(
            value, image_output_stride=image_output_stride,
        )
    else:
        measurements = _measurement_output(
            window.value,
            frontend,
            display_directory=(
                display_directory if generate_display_images else None
            ),
            random_seed=random_seed,
            frame_index_offset=window.start_index,
            image_output_stride=image_output_stride,
        )
        measurements = _expand_measurement_output(
            value, measurements,
            start_index=window.start_index,
            end_index=window.end_index,
        )
    telemetry = _merge_telemetry_measurements(telemetry, measurements)
    _write_json(paths["estimatedTrajectory"], trajectory)
    _write_json(paths["displayTelemetry"], telemetry)
    summary = {
        "protocolVersion": "PARTY-A-BATCH-1.0",
        "sceneId": value.scene_id,
        "estimationDirection": (
            window.direction if window else "NO_OBSERVATIONS"
        ),
        "coordinateFrame": "J2000",
        "timeScale": "UTC+08:00",
        "sampleIntervalSeconds": value.sample_interval_seconds,
        "frameCount": len(value.timestamps),
        "observerCamp": window.observing_camp if window else None,
        "targetCamp": window.target_camp if window else None,
        "observerCount": len(window.value.red_ids) if window else 0,
        "targetCount": len(window.value.blue_ids) if window else 0,
        "topologyPolicy": str(topology_policy),
        "observationSchedule": _observation_schedule_summary(
            value, camp=(window.observing_camp if window else None),
        ),
        "directionWindow": (
            {
                "startFrameIndex": window.start_index,
                "endFrameIndex": window.end_index,
                "terminatedByRosterChange": (
                    window.end_index < len(value.timestamps) - 1
                ),
            }
            if window else None
        ),
        "warnings": list(value.warnings),
        "algorithm": {
            "status": "COMPLETED" if result is not None else "NO_OBSERVATIONS",
            "finalActiveTrackCount": (
                int(result.final_active_track_count) if result else 0
            ),
            "initializedTrackCount": (
                int(result.initialized_track_count) if result else 0
            ),
            "framesWithEstimates": int(sum(
                bool(_system_estimates_by_truth(payload))
                for payload in captured if payload is not None
            )),
            "allStatesFinite": (
                bool(result.all_states_finite)
                if result and result.final_active_track_count else None
            ),
            "identitySwitchCount": (
                int(result.identity_switch_count) if result else 0
            ),
            "consensusIdentitySwitchCount": int(
                result.consensus_identity_switch_count if result else 0
            ),
            "cannPreprocessedObservationCount": int(
                result.cann_preprocessed_observation_count if result else 0
            ),
            "consensusReceivedMessageCount": int(
                result.consensus_received_message_count if result else 0
            ),
        },
        "outputs": {key: str(path) for key, path in paths.items()},
        "displayImages": {
            "enabled": bool(generate_display_images and window is not None),
            "directory": (
                str(display_directory)
                if generate_display_images and window is not None else None
            ),
            "modelId": (
                "tango-like-public-dimensions-v1"
                if generate_display_images and window is not None else None
            ),
            "filterInput": False,
            "frameStride": image_output_stride,
        },
        "truthUsage": "SENSOR_SIMULATION_AND_SCORING_ONLY",
    }
    _write_json(summary_path, summary)
    return summary


def _merge_telemetry_measurements(telemetry, measurements):
    telemetry_frames = telemetry.get("frames", [])
    measurement_frames = measurements.get("frames", [])
    if len(telemetry_frames) != len(measurement_frames):
        raise RuntimeError(
            "Telemetry and measurement frame counts do not match."
        )
    for telemetry_frame, measurement_frame in zip(
        telemetry_frames, measurement_frames,
    ):
        for key in ("frameIndex", "time", "timeMs"):
            if telemetry_frame.get(key) != measurement_frame.get(key):
                raise RuntimeError(
                    f"Telemetry and measurement {key} do not match."
                )
        telemetry_frame["observationGroups"] = list(
            measurement_frame.get("observationGroups", [])
        )
    telemetry["measurementMetadata"] = {
        key: value
        for key, value in measurements.items()
        if key != "frames"
    }
    return telemetry


def _build_outputs(
    value,
    captured,
    *,
    satellite_id_by_target,
    time_base_id,
    dataset_id,
):
    trajectory_frames = []
    telemetry_frames = []
    brain_sidecar = OnlineMultiTargetBrainSidecar()
    for index, (source, payload) in enumerate(zip(value.red_frames, captured)):
        # Use the common system track rather than one fixed observer's local or
        # consensus view.  With a changing observer list, a representative
        # node may temporarily have no local posterior even though the shared
        # tracker is valid and continues to coast or accept new measurements.
        estimates = (
            _system_estimates_by_truth(payload) if payload is not None else {}
        )
        brain = brain_sidecar.update(
            timestamp=(source.time_ms - value.red_frames[0].time_ms) / 1_000.0,
            state_by_target={
                target_id: estimate.state_eci
                for target_id, estimate in estimates.items()
            },
            covariance_by_target={
                target_id: estimate.covariance_eci
                for target_id, estimate in estimates.items()
            },
        ) if estimates else {}
        satellite_list = [
            {
                "satObj": target_id,
                "satId": satellite_id_by_target[target_id],
                "position": {
                    name: float(component)
                    for name, component in zip(
                        ("x", "y", "z", "vx", "vy", "vz"),
                        estimates[target_id].state_eci,
                    )
                },
            }
            for target_id in sorted(estimates, key=_identifier_sort_key)
        ]
        trajectory_frames.append({
            "frameIndex": index,
            "time": source.time_text,
            "timeMs": source.time_ms,
            "satelliteList": satellite_list,
        })
        errors = []
        position_norms = []
        velocity_norms = []
        truth = payload["truth_state_by_target"] if payload is not None else {}
        for target_id in sorted(estimates, key=_identifier_sort_key):
            delta = np.asarray(estimates[target_id].state_eci) - np.asarray(
                truth[target_id]
            )
            position_error = float(np.linalg.norm(delta[:3]))
            velocity_error = float(np.linalg.norm(delta[3:]))
            position_norms.append(position_error)
            velocity_norms.append(velocity_error)
            errors.append({
                "satObj": target_id,
                "satId": satellite_id_by_target[target_id],
                "positionErrorM": position_error,
                "velocityErrorMps": velocity_error,
            })
        telemetry_frames.append({
            "frameIndex": index,
            "time": source.time_text,
            "timeMs": source.time_ms,
            "estimation": {
                "fleetPositionRmseM": _rmse_or_none(position_norms),
                "fleetVelocityRmseMps": _rmse_or_none(velocity_norms),
                "satelliteErrors": errors,
                "metricPurpose": "SIMULATION_TRUTH_SCORING",
                "accuracyClaimAllowed": True,
                "activeTargetCount": len(estimates),
                "estimationScope": "SYSTEM_TRACK_MANAGER_WITH_CONSENSUS_FEEDBACK",
            },
            "cannBySatellite": [
                _brain_item(
                    target_id,
                    satellite_id_by_target[target_id],
                    brain[target_id],
                )
                for target_id in sorted(brain, key=_identifier_sort_key)
            ],
        })

    first_ms = value.red_frames[0].time_ms
    last_ms = value.red_frames[-1].time_ms
    trajectory = {
        "schemaVersion": "TRAJECTORY-2.0",
        "type": "TRAJECTORY",
        "sceneId": value.scene_id,
        "timeBaseId": time_base_id,
        "datasetId": dataset_id,
        "dataKind": "ESTIMATED",
        "startTime": value.red_frames[0].time_text,
        "startTimeMs": first_ms,
        "endTime": value.red_frames[-1].time_text,
        "endTimeMs": last_ms,
        "durationMs": last_ms - first_ms,
        "sampleIntervalMs": int(round(
            value.sample_interval_seconds * 1_000.0
        )),
        "frameCount": len(trajectory_frames),
        "timeScale": "UTC+08:00",
        "frame": "J2000",
        "unit": "m",
        "unitV": "m/s",
        "frames": trajectory_frames,
    }
    telemetry = {
        "schemaVersion": "DISPLAY-TELEMETRY-1.0",
        "messageType": "DISPLAY_TELEMETRY",
        "type": "VISUALIZATION",
        "sceneId": value.scene_id,
        "timeBaseId": time_base_id,
        "sourceDatasetId": dataset_id,
        "frameCount": len(telemetry_frames),
        "sampleIntervalMs": trajectory["sampleIntervalMs"],
        "frames": telemetry_frames,
    }
    return trajectory, telemetry


def _system_estimates_by_truth(payload):
    tracks = tuple(payload["tracker_update"].tracks_by_target.values())
    result = {}
    for target_id, sample in payload["identity_epoch"].samples_by_truth.items():
        track = next((
            item for item in tracks
            if item.estimate.track_id == sample.track_id
            and item.lifecycle.value != "TERMINATED"
        ), None)
        if track is not None:
            result[str(target_id)] = track.estimate
    return result


def _measurement_output(
    value,
    frontend,
    *,
    display_directory=None,
    random_seed=0,
    frame_index_offset=0,
    image_output_stride=1,
):
    frames = []
    for index, (source, timestamp_value) in enumerate(zip(
        value.red_frames, value.timestamps,
    )):
        timestamp = float(timestamp_value)
        output_index = index + int(frame_index_offset)
        groups = []
        by_group = {}
        for message in frontend.messages_by_timestamp[timestamp]:
            by_group.setdefault(message.detection_group_id, []).append(message)
        for group_id in sorted(by_group):
            target_id = frontend.truth_target_by_detection_group[group_id]
            observer_id = by_group[group_id][0].observer_id
            display_images = (
                {}
                if display_directory is None or index % image_output_stride else
                _render_display_images(
                    display_directory=Path(display_directory),
                    epoch_index=output_index,
                    group_index=len(groups),
                    timestamp=timestamp,
                    observer_id=observer_id,
                    target_id=target_id,
                    observer_state=value.red_frames[index].state_by_id[
                        observer_id
                    ],
                    target_state=value.blue_frames[index].state_by_id[
                        target_id
                    ],
                    random_seed=random_seed,
                )
            )
            modalities = []
            for message in sorted(by_group[group_id], key=lambda item: item.modality):
                modality_payload = {
                    "modality": message.modality,
                    "measurement": np.asarray(message.measurement).tolist(),
                    "covariance": np.asarray(message.covariance).tolist(),
                    "valid": bool(message.valid_flag),
                    # Stable Java-facing field.  It is null when presentation
                    # image generation is disabled or this frame is skipped by
                    # image_output_stride.
                    "imagePath": display_images.get(message.modality),
                }
                if message.modality in display_images:
                    modality_payload.update({
                        "displayImage": display_images[message.modality],
                        "displayImageRole": (
                            "PRESENTATION_ONLY_NOT_FILTER_INPUT"
                        ),
                        "displayModelId": (
                            "tango-like-public-dimensions-v1"
                        ),
                    })
                modalities.append(modality_payload)
            groups.append({
                "detectionGroupId": group_id,
                "observerId": observer_id,
                "targetId": target_id,
                "targetIdentityUsage": "OUTPUT_DISPLAY_ONLY",
                "modalities": modalities,
            })
        frames.append({
            "frameIndex": output_index,
            "time": source.time_text,
            "timeMs": source.time_ms,
            "observationGroups": groups,
        })
    return {
        "schemaVersion": "MULTIMODAL-MEASUREMENT-1.0",
        "type": "MEASUREMENT_OBSERVATIONS",
        "sceneId": value.scene_id,
        "coordinateFrame": "J2000",
        "frameCount": len(frames),
        "imageEncoding": None,
        "displayImageEncoding": (
            "PNG_REFERENCED_BY_RELATIVE_PATH"
            if display_directory is not None else None
        ),
        "filterInputContainsTargetIdentity": False,
        "displayImagesEnterFilter": False,
        "imageOutputFrameStride": int(image_output_stride),
        "frames": frames,
    }


def _empty_measurement_output(value, *, image_output_stride=1):
    return {
        "schemaVersion": "MULTIMODAL-MEASUREMENT-1.0",
        "type": "MEASUREMENT_OBSERVATIONS",
        "sceneId": value.scene_id,
        "coordinateFrame": "J2000",
        "frameCount": len(value.red_frames),
        "imageEncoding": None,
        "displayImageEncoding": None,
        "filterInputContainsTargetIdentity": False,
        "displayImagesEnterFilter": False,
        "imageOutputFrameStride": int(image_output_stride),
        "frames": [
            {
                "frameIndex": index,
                "time": frame.time_text,
                "timeMs": frame.time_ms,
                "observationGroups": [],
            }
            for index, frame in enumerate(value.red_frames)
        ],
    }


def _expand_measurement_output(value, measurements, *, start_index, end_index):
    by_index = {
        int(frame["frameIndex"]): frame for frame in measurements["frames"]
    }
    frames = []
    for index, source in enumerate(value.red_frames):
        frames.append(by_index.get(index, {
            "frameIndex": index,
            "time": source.time_text,
            "timeMs": source.time_ms,
            "observationGroups": [],
        }))
    result = dict(measurements)
    result["sceneId"] = value.scene_id
    result["frameCount"] = len(frames)
    result["frames"] = frames
    result["estimationWindow"] = {
        "startFrameIndex": int(start_index),
        "endFrameIndex": int(end_index),
    }
    return result


def _render_display_images(
    *,
    display_directory,
    epoch_index,
    group_index,
    timestamp,
    observer_id,
    target_id,
    observer_state,
    target_state,
    random_seed,
):
    # Lazy imports keep the numerical batch adapter usable without the
    # visualization extra when display images are explicitly disabled.
    import os
    import tempfile

    matplotlib_cache = Path(
        os.environ.get("MPLCONFIGDIR")
        or Path(tempfile.gettempdir()) / "party_a_matplotlib_cache"
    )
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    import matplotlib.image as mpl_image
    from adapters.tango_like_physical_frontend import (
        PhysicalFrontendConfig,
        simulate_tango_like_physical_epoch,
    )

    frame_directory = display_directory / f"frame_{int(epoch_index):06d}"
    frame_directory.mkdir(parents=True, exist_ok=True)
    phase = 0.04 * float(timestamp) + 0.31 * int(group_index)
    target_quaternion = np.array([
        np.cos(0.5 * phase),
        0.25 * np.sin(0.5 * phase),
        0.70 * np.sin(0.5 * phase),
        0.20 * np.sin(0.5 * phase),
    ])
    target_quaternion /= np.linalg.norm(target_quaternion)
    selected = PhysicalFrontendConfig(
        display_minimum_extent_pixels=48.0,
        display_maximum_extent_pixels=96.0,
    )
    seed_text = (
        f"{int(random_seed)}|{int(epoch_index)}|{observer_id}|{target_id}"
    )
    seed = int.from_bytes(
        hashlib.sha256(seed_text.encode("utf-8")).digest()[:4], "big"
    )
    epoch = simulate_tango_like_physical_epoch(
        timestamp=float(timestamp),
        observer_id=str(observer_id),
        target_id=str(target_id),
        observer_state=np.asarray(observer_state, dtype=float),
        target_state=np.asarray(target_state, dtype=float),
        sensor_quaternion_i2b_wxyz=_target_pointing_quaternion(
            np.asarray(target_state, dtype=float)[:3]
            - np.asarray(observer_state, dtype=float)[:3]
        ),
        target_quaternion_i2b_wxyz=target_quaternion,
        target_angular_velocity_body_radps=np.array([0.01, 0.02, 0.03]),
        config=selected,
        random_seed=seed,
    )
    stem = f"obs_{_safe_name(observer_id)}_target_{_safe_name(target_id)}"
    styles = {
        "OPTICAL": ("gray", "upper"),
        "INFRARED": ("inferno", "upper"),
        "RADAR": ("winter", "lower"),
    }
    relative_paths = {}
    for modality, (color_map, origin) in styles.items():
        values = np.asarray(epoch.presentation_frames[modality], dtype=float)
        finite = values[np.isfinite(values)]
        lower = float(np.percentile(finite, 1.0))
        upper = float(np.percentile(finite, 99.8))
        if upper <= lower:
            upper = lower + 1.0
        path = frame_directory / f"{stem}_{modality.lower()}.png"
        mpl_image.imsave(
            path,
            values,
            cmap=color_map,
            origin=origin,
            vmin=lower,
            vmax=upper,
        )
        relative_paths[modality] = path.relative_to(
            display_directory.parent
        ).as_posix()
    return relative_paths


def _safe_name(value):
    result = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("._")
    return result or "unknown"


def _observation_schedule_summary(value, *, camp):
    if camp == "red":
        source_frames = value.red_frames
    elif camp == "blue":
        source_frames = value.blue_frames
    else:
        source_frames = value.red_frames
    observed = (
        [bool(frame.my_ids) for frame in source_frames]
        if camp is not None else [False] * len(source_frames)
    )
    observer_sets = (
        [tuple(frame.my_ids) for frame in source_frames]
        if camp is not None else [()] * len(source_frames)
    )
    segments = []
    start = None
    for index, is_observed in enumerate((*observed, False)):
        if is_observed and start is None:
            start = index
        elif not is_observed and start is not None:
            segments.append({
                "startFrameIndex": start,
                "endFrameIndex": index - 1,
                "startTime": source_frames[start].time_text,
                "endTime": source_frames[index - 1].time_text,
            })
            start = None
    counts = [len(ids) for ids in observer_sets]
    changes = sum(
        previous != current
        for previous, current in zip(observer_sets, observer_sets[1:])
    )
    return {
        "observedFrameCount": int(sum(observed)),
        "unobservedFrameCount": int(len(observed) - sum(observed)),
        "observationSegments": segments,
        "observerListChangeCount": int(changes),
        "minimumObserverCountPerFrame": int(min(counts)),
        "maximumObserverCountPerFrame": int(max(counts)),
    }


def _parse_camp_frames(value, *, camp):
    info = value.get("info")
    if not isinstance(info, list) or not info:
        raise ValueError(f"{camp}.info must be a nonempty array.")
    frames = []
    for frame_index, raw in enumerate(info):
        if not isinstance(raw, Mapping):
            raise TypeError(f"{camp}.info[{frame_index}] must be an object.")
        time_text, time_ms = _parse_beijing_time(raw.get("time"))
        sats = raw.get("sats")
        if not isinstance(sats, list) or not sats:
            raise ValueError(f"{camp}.info[{frame_index}].sats must be nonempty.")
        states = {}
        for sat_index, satellite in enumerate(sats):
            if not isinstance(satellite, Mapping):
                raise TypeError(
                    f"{camp}.info[{frame_index}].sats[{sat_index}] must be an object."
                )
            node_id = _identifier(satellite.get("id"), "satellite id")
            if node_id in states:
                raise ValueError(
                    f"Duplicate satellite id {node_id!r} in {camp} frame {frame_index}."
                )
            state = np.asarray(satellite.get("pv"), dtype=float).reshape(-1)
            if state.shape != (6,) or np.any(~np.isfinite(state)):
                raise ValueError(
                    f"Satellite {node_id!r} pv must contain six finite values."
                )
            states[node_id] = state.copy()
        events = raw.get("events", {})
        if not isinstance(events, Mapping):
            raise TypeError(f"{camp}.info[{frame_index}].events must be an object.")
        frames.append(PartyAFrame(
            time_text=time_text,
            time_ms=time_ms,
            state_by_id=MappingProxyType(states),
            my_ids=_event_ids(events.get("myId", []), "myId"),
            enemy_ids=_event_ids(events.get("enemyId", []), "enemyId"),
        ))
    return tuple(frames)


def _parse_beijing_time(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Every frame requires a nonempty time string.")
    text = value.strip()
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid frame time {text!r}.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=BEIJING)
    else:
        parsed = parsed.astimezone(BEIJING)
    time_ms = int(round(parsed.timestamp() * 1_000.0))
    return parsed.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], time_ms


def _event_ids(value, field_name):
    if not isinstance(value, list):
        raise TypeError(f"events.{field_name} must be an array.")
    result = tuple(_identifier(item, field_name) for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"events.{field_name} must contain unique IDs.")
    return result


def _validate_event_roles(frame, *, own_ids, enemy_ids, camp, frame_index):
    unknown_my = set(frame.my_ids) - own_ids
    unknown_enemy = set(frame.enemy_ids) - enemy_ids
    if unknown_my or unknown_enemy:
        raise ValueError(
            f"{camp} frame {frame_index} event role mismatch; "
            f"unknown myId={sorted(unknown_my)}, "
            f"unknown enemyId={sorted(unknown_enemy)}."
        )
    if bool(frame.my_ids) != bool(frame.enemy_ids):
        raise ValueError(
            f"{camp} frame {frame_index} must leave both event arrays empty "
            "or populate both arrays."
        )


def _require_full_snapshots(frames, *, expected_ids, camp):
    expected = set(expected_ids)
    for index, frame in enumerate(frames):
        actual = set(frame.state_by_id)
        if actual != expected:
            raise ValueError(
                f"{camp} frame {index} is not a complete snapshot; "
                f"missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}."
            )


def _topology(node_ids, policy):
    selected = str(policy).strip().lower()
    if selected not in SUPPORTED_TOPOLOGIES:
        raise ValueError(
            f"Unsupported topology policy {policy!r}; expected one of "
            f"{sorted(SUPPORTED_TOPOLOGIES)}."
        )
    if selected == "fully_connected":
        return fully_connected_topology(node_ids)
    if selected == "ring":
        return ring_topology(node_ids) if len(node_ids) >= 3 else chain_topology(node_ids)
    if selected == "star":
        return star_topology(node_ids) if len(node_ids) >= 2 else chain_topology(node_ids)
    return chain_topology(node_ids)


def _history(frames, node_id):
    result = np.stack([frame.state_by_id[node_id] for frame in frames])
    result.setflags(write=False)
    return result


def _numeric_ids(node_ids):
    result = {}
    used = set()
    next_generated = 1
    for node_id in sorted(node_ids, key=_identifier_sort_key):
        try:
            numeric = int(node_id)
        except ValueError:
            while next_generated in used:
                next_generated += 1
            numeric = next_generated
            next_generated += 1
        if numeric < 0 or numeric in used:
            raise ValueError("Output satellite numeric IDs must be unique and nonnegative.")
        result[node_id] = numeric
        used.add(numeric)
    return result


def _identifier(value, field_name):
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a string or integer identifier.")
    result = str(value).strip()
    if not result:
        raise ValueError(f"{field_name} cannot be empty.")
    return result


def _required_text(value, field_name):
    result = str(value).strip()
    if not result:
        raise ValueError(f"{field_name} cannot be empty.")
    return result


def _identifier_sort_key(value):
    text = str(value)
    try:
        return 0, int(text)
    except ValueError:
        return 1, text


def _rmse_or_none(values):
    data = np.asarray(values, dtype=float)
    return None if data.size == 0 else float(np.sqrt(np.mean(data ** 2)))


def _write_json(path, payload):
    path.write_text(
        _dumps_readable_json(payload),
        encoding="utf-8",
    )


def _dumps_readable_json(payload):
    """Pretty-print objects while keeping pure numeric arrays on one line."""

    formatted = json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False,
    )
    return _NUMERIC_ARRAY_PATTERN.sub(
        lambda match: "[" + re.sub(r"\s+", "", match.group(1)) + "]",
        formatted,
    )


def _strip_json_line_comments(text):
    result = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        char = text[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < len(text) and text[index + 1] == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        result.append(char)
        index += 1
    return "".join(result)
