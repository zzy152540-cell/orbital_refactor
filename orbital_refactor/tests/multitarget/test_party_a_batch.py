import json

import numpy as np
import pytest

from interfaces.party_a_batch import parse_party_a_input, run_party_a_batch
from scenarios.bilateral_multitarget import generate_bilateral_walker_truth
from scenarios.walker_scenario import WalkerDeltaConfig
from orbital_core.constants import R_EARTH


def _input_payload(*, blue_events=False, frame_count=7):
    truth = generate_bilateral_walker_truth(
        duration_seconds=float(frame_count - 1),
        sample_interval_seconds=1.0,
        friendly_config=WalkerDeltaConfig(
            total_satellites=3,
            plane_count=1,
            phasing=0,
            semi_major_axis=R_EARTH + 700_000.0,
            eccentricity=0.0,
            inclination=np.deg2rad(53.0),
            node_prefix="red",
        ),
        hostile_config=WalkerDeltaConfig(
            total_satellites=2,
            plane_count=1,
            phasing=0,
            semi_major_axis=R_EARTH + 705_000.0,
            eccentricity=0.0,
            inclination=np.deg2rad(53.0),
            raan_origin=np.deg2rad(0.5),
            base_true_anomaly=np.deg2rad(20.0),
            node_prefix="blue",
        ),
        minimum_total_satellites=2,
    )
    red_ids = truth.manifest.friendly_observer_ids
    blue_ids = truth.manifest.hostile_target_ids
    camps = []
    for camp, ids, histories in (
        ("red", red_ids, truth.friendly_truth_state_history_by_node),
        ("blue", blue_ids, truth.hostile_truth_state_history_by_target),
    ):
        info = []
        for index in range(frame_count):
            events = (
                {"myId": list(red_ids), "enemyId": list(blue_ids[:1])}
                if camp == "red"
                else {
                    "myId": list(blue_ids) if blue_events and index == 0 else [],
                    "enemyId": list(red_ids[:1]) if blue_events and index == 0 else [],
                }
            )
            info.append({
                "time": f"2026-09-23 16:02:{index:02d}.000",
                "sats": [
                    {"id": node_id, "pv": histories[node_id][index].tolist()}
                    for node_id in ids
                ],
                "events": events,
            })
        camps.append({"type": camp, "info": info})
    return camps


def test_party_a_batch_runs_current_algorithm_and_writes_compatible_outputs(tmp_path):
    source = tmp_path / "input.json"
    payload = _input_payload(blue_events=False)
    payload[0]["info"][3]["events"] = {"myId": [], "enemyId": []}
    source.write_text(
        json.dumps(payload), encoding="utf-8",
    )

    summary = run_party_a_batch(
        source, tmp_path / "output", scene_id="party-a-test",
        random_seed=2, image_size=17,
    )

    assert summary["estimationDirection"] == "RED_OBSERVES_BLUE"
    assert summary["coordinateFrame"] == "J2000"
    assert summary["warnings"] == []
    trajectory = json.loads(
        (tmp_path / "output/estimated_trajectory.json").read_text("utf-8")
    )
    telemetry = json.loads(
        (tmp_path / "output/display_telemetry.json").read_text("utf-8")
    )
    measurements = telemetry
    assert trajectory["schemaVersion"] == "TRAJECTORY-2.0"
    assert trajectory["timeScale"] == "UTC+08:00"
    assert trajectory["frameCount"] == telemetry["frameCount"] == 7
    assert trajectory["timeBaseId"] == telemetry["timeBaseId"]
    assert summary["observationSchedule"]["observedFrameCount"] == 6
    assert summary["observationSchedule"]["unobservedFrameCount"] == 1
    assert measurements["measurementMetadata"][
        "filterInputContainsTargetIdentity"
    ] is False
    assert measurements["measurementMetadata"][
        "displayImagesEnterFilter"
    ] is False
    assert len(measurements["frames"][0]["observationGroups"]) == 3
    assert measurements["frames"][3]["observationGroups"] == []
    assert trajectory["frames"][3]["satelliteList"]
    display_path = measurements["frames"][0]["observationGroups"][0][
        "modalities"
    ][0]["displayImage"]
    assert measurements["frames"][0]["observationGroups"][0][
        "modalities"
    ][0]["imagePath"] == display_path
    assert (tmp_path / "output" / display_path).is_file()
    assert {
        item["modality"]
        for item in measurements["frames"][0]["observationGroups"][0]["modalities"]
    } == {"RADAR", "INFRARED", "OPTICAL"}
    assert not (tmp_path / "output/measurement_observations.json").exists()
    active = [
        frame for frame in telemetry["frames"] if frame["cannBySatellite"]
    ]
    assert active
    brain = active[-1]["cannBySatellite"][0]
    assert brain["directionPhaseType"] == "ABSOLUTE_ARGUMENT_OF_LATITUDE"
    assert brain["directionZeroReference"] == "ASCENDING_NODE"
    telemetry_text = (
        tmp_path / "output/display_telemetry.json"
    ).read_text("utf-8")
    direction_line = next(
        line for line in telemetry_text.splitlines()
        if '"directionRing": [' in line
    )
    assert direction_line.rstrip().endswith("],")


def test_party_a_input_requires_per_frame_global_ids_and_allows_roster_changes():
    payload = _input_payload(frame_count=2)
    payload[1]["info"][0]["sats"][0]["id"] = payload[0]["info"][0]["sats"][0]["id"]
    payload[1]["info"][1]["sats"][0]["id"] = payload[0]["info"][0]["sats"][0]["id"]
    with pytest.raises(ValueError, match="globally unique"):
        parse_party_a_input(payload)

    payload = _input_payload(frame_count=2)
    payload[0]["info"][1]["events"] = {"myId": [], "enemyId": []}
    payload[0]["info"][1]["sats"].pop()
    parsed = parse_party_a_input(payload)
    assert any("red roster changed" in item for item in parsed.warnings)


def test_party_a_input_rejects_blue_role_reversal_errors():
    payload = _input_payload(frame_count=2)
    payload[1]["info"][0]["events"] = {
        "myId": [payload[0]["info"][0]["sats"][0]["id"]],
        "enemyId": [payload[1]["info"][0]["sats"][0]["id"]],
    }
    with pytest.raises(ValueError, match="blue frame 0 event role mismatch"):
        parse_party_a_input(payload)


def test_party_a_batch_runs_blue_observes_red_direction(tmp_path):
    payload = _input_payload(blue_events=False, frame_count=7)
    red_id = payload[0]["info"][0]["sats"][0]["id"]
    blue_ids = [item["id"] for item in payload[1]["info"][0]["sats"]]
    for red_frame, blue_frame in zip(
        payload[0]["info"], payload[1]["info"],
    ):
        red_frame["events"] = {"myId": [], "enemyId": []}
        blue_frame["events"] = {
            "myId": blue_ids,
            "enemyId": [red_id],
        }
    source = tmp_path / "blue-input.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    summary = run_party_a_batch(
        source, tmp_path / "blue-output", generate_display_images=False,
    )

    assert summary["estimationDirection"] == "BLUE_OBSERVES_RED"
    assert summary["observerCamp"] == "blue"
    assert summary["targetCamp"] == "red"
    measurements = json.loads(
        (tmp_path / "blue-output/display_telemetry.json").read_text("utf-8")
    )
    assert measurements["frames"][0]["observationGroups"]
    assert summary["algorithm"]["status"] == "COMPLETED"


def test_party_a_batch_stops_direction_at_camp_transfer(tmp_path):
    payload = _input_payload(blue_events=False, frame_count=7)
    transferred = payload[1]["info"][-1]["sats"].pop()
    payload[0]["info"][-1]["sats"].append(transferred)
    payload[0]["info"][-1]["events"] = {"myId": [], "enemyId": []}
    source = tmp_path / "transfer-input.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    summary = run_party_a_batch(
        source, tmp_path / "transfer-output", generate_display_images=False,
    )

    assert summary["directionWindow"]["endFrameIndex"] == 5
    assert summary["directionWindow"]["terminatedByRosterChange"] is True
    trajectory = json.loads(
        (tmp_path / "transfer-output/estimated_trajectory.json").read_text("utf-8")
    )
    assert trajectory["frames"][-1]["satelliteList"] == []


def test_party_a_batch_writes_explicit_no_observation_result(tmp_path):
    payload = _input_payload(blue_events=False, frame_count=2)
    for camp in payload:
        for frame in camp["info"]:
            frame["events"] = {"myId": [], "enemyId": []}
    source = tmp_path / "empty-input.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    summary = run_party_a_batch(source, tmp_path / "empty-output")

    assert summary["estimationDirection"] == "NO_OBSERVATIONS"
    assert summary["algorithm"]["status"] == "NO_OBSERVATIONS"
    assert summary["algorithm"]["allStatesFinite"] is None
    measurements = json.loads(
        (tmp_path / "empty-output/display_telemetry.json").read_text("utf-8")
    )
    assert all(not frame["observationGroups"] for frame in measurements["frames"])


def test_party_a_batch_adds_close_target_without_losing_existing_track(tmp_path):
    payload = _input_payload(blue_events=False, frame_count=10)
    blue_ids = [item["id"] for item in payload[1]["info"][0]["sats"]]
    for frame in payload[0]["info"][5:]:
        frame["events"]["enemyId"] = blue_ids
    source = tmp_path / "target-addition-input.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    summary = run_party_a_batch(
        source, tmp_path / "target-addition-output",
        generate_display_images=False, image_output_stride=3,
    )

    assert summary["algorithm"]["initializedTrackCount"] == 2
    assert summary["algorithm"]["finalActiveTrackCount"] == 2
    assert summary["algorithm"]["identitySwitchCount"] == 0
    measurements = json.loads(
        (tmp_path / "target-addition-output/display_telemetry.json")
        .read_text("utf-8")
    )
    assert all(
        "rawImage" not in modality and "rawImageShape" not in modality
        for frame in measurements["frames"]
        for group in frame["observationGroups"]
        for modality in group["modalities"]
    )
    assert measurements["measurementMetadata"]["imageEncoding"] is None
    assert measurements["frames"][1]["observationGroups"][0][
        "modalities"
    ][0]["imagePath"] is None
