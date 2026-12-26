from __future__ import annotations

import numpy as np

from tracking.data_contracts import TargetInitialState

from .batch_least_squares import refine_initial_state
from .data_contracts import InitialOrbitEstimate, IODObservation, IODStatus
from .multimodal_initializer import multimodal_state_guess


def initialize_target(
    observations,
    *,
    target_id: str,
    track_id: str | None = None,
    maximum_information_condition_number: float = 1e9,
) -> InitialOrbitEstimate:
    if (
        not np.isfinite(maximum_information_condition_number)
        or maximum_information_condition_number <= 0.0
    ):
        raise ValueError(
            "maximum_information_condition_number must be positive and finite."
        )
    selected = tuple(
        item for item in observations
        if item.valid_flag and item.target_id == target_id
    )
    if len(selected) < 4:
        return _failure(target_id, track_id, IODStatus.INSUFFICIENT_OBSERVATIONS)
    try:
        epoch, guess, guess_diagnostics = multimodal_state_guess(selected)
        result, covariance, diagnostics = refine_initial_state(
            selected, epoch=epoch, initial_state_eci=guess,
        )
    except ValueError as exc:
        return _failure(
            target_id, track_id, IODStatus.INSUFFICIENT_OBSERVATIONS,
            message=str(exc),
        )
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        return _failure(
            target_id, track_id, IODStatus.NUMERICAL_FAILURE,
            message=str(exc),
        )
    diagnostics = {
        **guess_diagnostics,
        **diagnostics,
        "solverMessage": result.message,
        "maximumInformationConditionNumber": float(
            maximum_information_condition_number
        ),
    }
    poor_condition = (
        not np.isfinite(diagnostics["informationConditionNumber"])
        or diagnostics["informationConditionNumber"]
        > maximum_information_condition_number
    )
    if diagnostics["jacobianRank"] < 6 or poor_condition:
        diagnostics["qualityGateReason"] = (
            "RANK_DEFICIENT"
            if diagnostics["jacobianRank"] < 6
            else "ILL_CONDITIONED_INFORMATION"
        )
        return InitialOrbitEstimate(
            target_id=target_id,
            track_id=track_id or f"track-{target_id}",
            epoch=epoch,
            state_eci=result.x,
            covariance_eci=covariance,
            status=IODStatus.POOR_GEOMETRY,
            method="MULTIMODAL_J2_BATCH_LS",
            converged=False,
            quality_score=0.0,
            diagnostics=diagnostics,
        )
    quality = 1.0 / (1.0 + diagnostics["residualRms"])
    return InitialOrbitEstimate(
        target_id=target_id,
        track_id=track_id or f"track-{target_id}",
        epoch=epoch,
        state_eci=result.x,
        covariance_eci=covariance,
        status=IODStatus.SUCCESS if result.success else IODStatus.NUMERICAL_FAILURE,
        method="MULTIMODAL_J2_BATCH_LS",
        converged=bool(result.success),
        quality_score=quality if result.success else 0.0,
        diagnostics=diagnostics,
    )


def initialize_target_direct_multimodal(
    observations,
    *,
    target_id: str,
    track_id: str | None = None,
) -> InitialOrbitEstimate:
    """Initialize from paired range/LOS positions without iterative batch LS.

    This causal path is intended for short external-interface scenes where a
    radar range is available at every detection.  It does not use target truth.
    The velocity is fitted from the reconstructed positions and corrected from
    the mean observation time back to the first observation epoch with the
    same two-body-plus-J2 dynamics used by the tracker.
    """

    selected = tuple(
        item for item in observations
        if item.valid_flag and item.target_id == target_id
    )
    if len(selected) < 4:
        return _failure(target_id, track_id, IODStatus.INSUFFICIENT_OBSERVATIONS)
    try:
        epoch, state, diagnostics = multimodal_state_guess(
            selected,
            use_range_rate_velocity=False,
            correct_velocity_to_epoch=True,
        )
    except ValueError as exc:
        return _failure(
            target_id, track_id, IODStatus.INSUFFICIENT_OBSERVATIONS,
            message=str(exc),
        )
    if np.any(~np.isfinite(state)):
        return _failure(
            target_id, track_id, IODStatus.NUMERICAL_FAILURE,
            message="direct multimodal state contains non-finite values",
        )
    position_sigma_m = 100.0
    velocity_sigma_mps = 25.0
    covariance = np.diag([
        position_sigma_m ** 2,
        position_sigma_m ** 2,
        position_sigma_m ** 2,
        velocity_sigma_mps ** 2,
        velocity_sigma_mps ** 2,
        velocity_sigma_mps ** 2,
    ])
    return InitialOrbitEstimate(
        target_id=target_id,
        track_id=track_id or f"track-{target_id}",
        epoch=epoch,
        state_eci=state,
        covariance_eci=covariance,
        status=IODStatus.SUCCESS,
        method="MULTIMODAL_DIRECT_KINEMATIC_J2",
        converged=True,
        quality_score=1.0 / (1.0 + position_sigma_m),
        diagnostics={
            **diagnostics,
            "positionSigmaM": position_sigma_m,
            "velocitySigmaMps": velocity_sigma_mps,
            "truthUsed": False,
        },
    )


def target_initial_state_from_iod(value: InitialOrbitEstimate) -> TargetInitialState:
    if value.status is not IODStatus.SUCCESS or value.state_eci is None:
        raise ValueError("Only a successful IOD estimate can initialize a target track.")
    return TargetInitialState(
        target_id=value.target_id,
        track_id=value.track_id,
        timestamp=value.epoch,
        state_eci=value.state_eci,
        covariance_eci=value.covariance_eci,
    )


def _failure(target_id, track_id, status, *, message=None):
    return InitialOrbitEstimate(
        target_id=target_id,
        track_id=track_id or f"track-{target_id}",
        epoch=0.0,
        state_eci=None,
        covariance_eci=None,
        status=status,
        method="MULTIMODAL_J2_BATCH_LS",
        converged=False,
        quality_score=0.0,
        diagnostics={} if message is None else {"message": message},
    )
