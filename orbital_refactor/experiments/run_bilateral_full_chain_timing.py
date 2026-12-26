"""Time one complete bilateral visualization/estimation acceptance run.

The benchmark executes the normal visualization-recording entrypoint once and
adds non-invasive wall-clock probes around the major production stages.  The
probes deliberately do not alter the algorithm configuration or replay the
estimator with a different feature set.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

import adapters.multimodal_sensor_simulator as sensor_module
import brain_inspired.incremental_measurement_preprocessor as cann_module
import experiments.bilateral_multitarget_frontend as frontend_module
import experiments.run_bilateral_visualization_recording as recording_module
from tracking.association.online_tracker import OnlineMultiTargetTracker
from tracking.distributed_target_consensus import DistributedTargetConsensus
from visualization.recording import VisualizationRecordingWriter


class Timings:
    def __init__(self) -> None:
        self.seconds = Counter()
        self.calls = Counter()
        self.results = {}

    def wrap(self, key, function, *, keep_result=False):
        def measured(*args, **kwargs):
            started = perf_counter()
            try:
                result = function(*args, **kwargs)
            finally:
                self.seconds[key] += perf_counter() - started
                self.calls[key] += 1
            if keep_result:
                self.results[key] = result
            return result

        return measured


def run(output: Path, report: Path, *, duration: float, dt: float, seed: int):
    timings = Timings()
    patches = []

    def patch(owner, name, key, *, keep_result=False):
        original = getattr(owner, name)
        patches.append((owner, name, original))
        setattr(owner, name, timings.wrap(key, original, keep_result=keep_result))

    # Outer production stages.
    patch(recording_module, "generate_bilateral_walker_truth", "truth_generation")
    patch(recording_module, "build_bilateral_raw_frontend", "frontend_total")
    patch(
        recording_module, "_run_bilateral_online_arm", "estimation_total",
        keep_result=True,
    )
    patch(
        recording_module, "write_bilateral_visualization_recording",
        "recording_total",
    )

    # Frontend detail: visibility, three renderers and measurement extraction.
    patch(
        frontend_module, "evaluate_inter_satellite_visibility",
        "visibility_evaluation",
    )
    patch(sensor_module, "render_optical_point_source_frame", "render_optical")
    patch(
        sensor_module, "render_infrared_point_source_frame", "render_infrared",
    )
    patch(
        sensor_module, "render_radar_range_doppler_frame", "render_radar",
    )
    patch(
        sensor_module, "optical_frame_to_observation_message",
        "extract_optical_measurement",
    )
    patch(
        sensor_module, "infrared_frame_to_observation_message",
        "extract_infrared_measurement",
    )
    patch(
        sensor_module, "radar_frame_to_observation_message",
        "extract_radar_measurement",
    )

    # Estimator detail.  CANN preprocessing is nested inside tracker.step;
    # consensus is executed after tracker.step in the online arm.
    patch(OnlineMultiTargetTracker, "step", "tracker_step")
    patch(DistributedTargetConsensus, "step", "consensus_step")
    patch(
        cann_module.IncrementalMultimodalCANNPreprocessor,
        "process", "measurement_cann_preprocessing",
    )

    # Visualization and persistence detail.
    patch(
        recording_module, "_hostile_target_cann_history",
        "visual_cann_history",
    )
    patch(VisualizationRecordingWriter, "append", "recording_append")
    patch(VisualizationRecordingWriter, "close", "recording_close")

    progress_events = []

    def progress(stage, fraction, _unused):
        progress_events.append({
            "stage": str(stage), "fraction": float(fraction),
            "wallSeconds": float(perf_counter() - wall_started),
        })
        print(
            f"[{fraction * 100:5.1f}%] {stage} "
            f"({progress_events[-1]['wallSeconds']:.3f} s)",
            flush=True,
        )

    wall_started = perf_counter()
    try:
        recording_module.generate_bilateral_visualization_recording(
            output,
            duration=float(duration),
            dt=float(dt),
            seed=int(seed),
            include_cann=True,
            cann_node_limit=15,
            retain_raw_frames=True,
            enable_consensus=True,
            progress_callback=progress,
        )
    finally:
        wall_seconds = perf_counter() - wall_started
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)

    arm = timings.results["estimation_total"]
    frame_count = int(round(float(duration) / float(dt))) + 1
    modality_render = sum(
        timings.seconds[name]
        for name in ("render_optical", "render_infrared", "render_radar")
    )
    measurement_extraction = sum(
        timings.seconds[name]
        for name in (
            "extract_optical_measurement", "extract_infrared_measurement",
            "extract_radar_measurement",
        )
    )
    tracker_other = (
        timings.seconds["tracker_step"]
        - timings.seconds["measurement_cann_preprocessing"]
    )
    estimator_orchestration = (
        timings.seconds["estimation_total"]
        - timings.seconds["tracker_step"]
        - timings.seconds["consensus_step"]
    )
    recording_assembly = (
        timings.seconds["recording_total"]
        - timings.seconds["visual_cann_history"]
        - timings.seconds["recording_append"]
        - timings.seconds["recording_close"]
    )
    frontend_other = (
        timings.seconds["frontend_total"]
        - timings.seconds["visibility_evaluation"]
        - modality_render
        - measurement_extraction
    )
    output_bytes = sum(
        item.stat().st_size for item in output.rglob("*") if item.is_file()
    )
    observations = sum(
        timings.calls[name]
        for name in (
            "extract_optical_measurement", "extract_infrared_measurement",
            "extract_radar_measurement",
        )
    )
    report_payload = {
        "schemaVersion": "bilateral-full-chain-instrumented-timing.v1",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "processorIdentifier": os.environ.get("PROCESSOR_IDENTIFIER", ""),
            "logicalProcessorCount": os.cpu_count(),
        },
        "scenario": {
            "friendlyObserverCount": 15,
            "hostileTargetCount": 15,
            "durationSeconds": float(duration),
            "sampleIntervalSeconds": float(dt),
            "frameCount": frame_count,
            "seed": int(seed),
            "modalities": ["RADAR", "INFRARED", "OPTICAL"],
            "rawFramesRetained": True,
            "consensusEnabled": True,
            "measurementCannEnabled": True,
            "visualCannTargetLimit": 15,
        },
        "wallSeconds": wall_seconds,
        "stages": {
            "truthGeneration": timings.seconds["truth_generation"],
            "frontendTotal": timings.seconds["frontend_total"],
            "frontend": {
                "visibilityEvaluation": timings.seconds["visibility_evaluation"],
                "imageRendering": {
                    "total": modality_render,
                    "optical": timings.seconds["render_optical"],
                    "infrared": timings.seconds["render_infrared"],
                    "radar": timings.seconds["render_radar"],
                },
                "measurementExtraction": {
                    "total": measurement_extraction,
                    "optical": timings.seconds["extract_optical_measurement"],
                    "infrared": timings.seconds["extract_infrared_measurement"],
                    "radar": timings.seconds["extract_radar_measurement"],
                },
                "otherAssembly": frontend_other,
            },
            "estimationTotal": timings.seconds["estimation_total"],
            "estimation": {
                "trackerTotal": timings.seconds["tracker_step"],
                "measurementCannPreprocessing": timings.seconds[
                    "measurement_cann_preprocessing"
                ],
                "trackerAssociationFilterAndReporting": tracker_other,
                "cooperativeConsensus": timings.seconds["consensus_step"],
                "evaluationCaptureAndOrchestration": estimator_orchestration,
            },
            "recordingTotal": timings.seconds["recording_total"],
            "recording": {
                "visualCannHistory": timings.seconds["visual_cann_history"],
                "frameAssembly": recording_assembly,
                "frameSerializationAndFileWrite": timings.seconds[
                    "recording_append"
                ],
                "manifestClose": timings.seconds["recording_close"],
            },
            "unattributedOuterOverhead": wall_seconds
            - timings.seconds["truth_generation"]
            - timings.seconds["frontend_total"]
            - timings.seconds["estimation_total"]
            - timings.seconds["recording_total"],
        },
        "counts": {
            "visibleObserverTargetPairs": int(
                timings.calls["render_optical"]
            ),
            "observationMessages": int(observations),
            "measurementCannCalls": int(
                timings.calls["measurement_cann_preprocessing"]
            ),
            "consensusEpochs": int(timings.calls["consensus_step"]),
            "cannPreprocessedObservations": int(
                arm.cann_preprocessed_observation_count
            ),
            "consensusReceivedMessages": int(
                arm.consensus_received_message_count
            ),
            "finalActiveTracks": int(arm.final_active_track_count),
        },
        "algorithmSummary": {
            "processingMeanMilliseconds": float(arm.processing_mean_ms),
            "processingP95Milliseconds": float(arm.processing_p95_ms),
            "allStatesFinite": bool(arm.all_states_finite),
            "identitySwitchCount": int(arm.identity_switch_count),
            "consensusIdentitySwitchCount": int(
                arm.consensus_identity_switch_count
            ),
        },
        "output": {
            "recordingPath": str(output),
            "reportPath": str(report),
            "recordingBytes": int(output_bytes),
        },
        "probeCalls": dict(timings.calls),
        "progressEvents": progress_events,
        "notes": [
            "All timings use perf_counter wall time in one complete run.",
            "Nested categories are subtracted only where explicitly named.",
            "Probe overhead is included and expected to be small.",
            "External Java JSON, command API, UDP and display PNG rendering are outside this current algorithm path.",
        ],
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report_payload, ensure_ascii=False, indent=2), flush=True)
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(
        args.output, args.report, duration=args.duration, dt=args.dt,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
