"""Opt-in camera-guided marble sorting for the simulated SO-101."""

from __future__ import annotations

from copy import deepcopy
from math import dist, isfinite
from time import time
from typing import TYPE_CHECKING, Any, Iterator

from .jobs import JobRequest, JobStep, compile_job, run_compiled_job

if TYPE_CHECKING:
    from .runtime import SomaRuntime

COLORS = ("green", "blue")
ZONES = ("tray", "green_box", "blue_box", "outside")
MATCH_RADIUS_M = 0.035
ATTEMPTS_PER_MARBLE = 2
HISTORY_LIMIT = 60


def initial_status() -> dict[str, Any]:
    return {
        "detections": [], "phase": "idle", "attempts": 0, "history": [],
        "trajectory": [], "message": "", "sorted": 0, "dispatched": 0, "measured_reach_m": 0.0,
    }


def block_reason(runtime: SomaRuntime, *, motion: bool = False) -> str | None:
    if runtime.active_rcd.id != "so101_arm" or runtime.env_id != "marble_sort":
        return "Select the SO-101 marble_sort environment."
    if runtime.driver.get_telemetry().mode not in ("simulated", "mujoco"):
        return "Vision sorting requires simulation."
    if runtime.disabled_sensors.intersection({"wrist_camera", "overhead_camera", "sim_top"}):
        return "The camera is faulted."
    if motion:
        if runtime.tool_profile not in ("direct", "compiled_jobs"):
            return "The active tool profile blocks motion."
        if runtime._estop_flag:
            return "E-STOP is engaged."
        if runtime.disabled_joints:
            return "An arm joint is faulted."
        if runtime._effective_battery_pct() <= runtime.active_rcd.safety.min_battery_pct:
            return "Power bus below cutoff."
    return None


def _update(runtime: SomaRuntime, **changes: Any) -> None:
    runtime.vision_status = {**runtime.vision_status, **changes}
    runtime._emit({"type": "vision_update", "vision": deepcopy(runtime.vision_status)})


def _valid_detection(item: Any) -> bool:
    if not isinstance(item, dict) or item.get("color") not in COLORS or item.get("zone") not in ZONES:
        return False
    xyz = item.get("xyz")
    confidence = item.get("confidence")
    return (
        isinstance(xyz, (list, tuple)) and len(xyz) == 3
        and all(isinstance(v, (int, float)) and isfinite(v) for v in xyz)
        and isinstance(confidence, (int, float)) and 0.0 <= confidence <= 1.0
    )


async def _capture(runtime: SomaRuntime) -> dict[str, Any]:
    revision = runtime.state_revision
    blocked = block_reason(runtime)
    if blocked:
        return {"camera": None, "error": blocked, "detections": []}
    try:
        from .perception import observe_marbles

        frame = await observe_marbles(runtime)
        if runtime.state_revision != revision:
            raise RuntimeError("Robot state changed during camera observation.")
        if frame.get("error"):
            return {"camera": frame.get("camera"), "error": str(frame["error"]), "detections": []}
        detections = [
            {"color": item["color"], "xyz": list(item["xyz"]), "zone": item["zone"],
             "confidence": float(item["confidence"])}
            for item in frame["detections"] if _valid_detection(item)
        ]
        return {"camera": frame.get("camera"), "detections": detections}
    except Exception as exc:
        return {"camera": None, "error": str(exc), "detections": []}


async def observe(runtime: SomaRuntime) -> dict[str, Any]:
    frame = await _capture(runtime)
    if not runtime._vision_lock.locked():
        _update(runtime, detections=frame["detections"], message=frame.get("error", "Camera observation ready."))
    return frame


def _rank(runtime: SomaRuntime, detection: dict) -> tuple[int, float, float]:
    history = runtime.vision_status["history"]
    nearby = [
        entry for entry in history
        if entry["backend"] == runtime.physics_backend and entry["color"] == detection["color"]
        and dist(entry["xyz"], detection["xyz"]) <= MATCH_RADIUS_M
    ]
    failures = sum(entry["outcome"] != "sorted" for entry in nearby)
    successes = len(nearby) - failures
    return failures - successes, -detection["confidence"], dist([0, 0, 0], detection["xyz"])


def _candidates(
    runtime: SomaRuntime, detections: list[dict], color: str, tries: dict[str, int]
) -> Iterator[tuple[dict, str]]:
    marbles = runtime.get_game_state().marble_statuses
    claimed = set()
    for detection in sorted(detections, key=lambda item: _rank(runtime, item)):
        detected_color = detection["color"]
        if color not in ("any", detected_color) or detection["zone"] == f"{detected_color}_box":
            continue
        nearest = min(
            (m for m in marbles if m.color_tag == detected_color and not m.held and not m.sorted),
            key=lambda m: dist(m.position_xyz, detection["xyz"]), default=None,
        )
        if nearest is None or dist(nearest.position_xyz, detection["xyz"]) > MATCH_RADIUS_M:
            continue
        if nearest.id not in claimed and tries.get(nearest.id, 0) < ATTEMPTS_PER_MARBLE:
            claimed.add(nearest.id)
            yield detection, nearest.id


def _verified(runtime: SomaRuntime, marble_id: str, box: str, before: list[dict], after: list[dict]) -> bool:
    def count(detections):
        return sum(item["zone"] == box and f'{item["color"]}_box' == box for item in detections)

    return count(after) > count(before) and any(
        marble.id == marble_id and marble.sorted for marble in runtime.get_game_state().marble_statuses
    )


def _result(runtime: SomaRuntime, phase: str, message: str) -> dict[str, Any]:
    _update(runtime, phase=phase, message=message)
    return {
        "status": phase, "executed": runtime.vision_status["dispatched"] > 0,
        **deepcopy(runtime.vision_status),
    }


async def sort_marbles(runtime: SomaRuntime, color: str = "any", limit: int = 6) -> dict[str, Any]:
    if color not in (*COLORS, "any") or type(limit) is not int or not 1 <= limit <= 6:
        raise ValueError("Expected color any, green or blue, and an integer limit from 1 to 6.")
    blocked = block_reason(runtime, motion=True)
    if blocked:
        return {"executed": False, "status": "blocked", "message": blocked}
    if (runtime._vision_lock.locked() or runtime._motion_lock.locked()
            or any(record.outcome == "running" for record in runtime.job_records)):
        return {"executed": False, "status": "busy", "message": "Robot motion is active."}

    async with runtime._vision_lock:
        _update(runtime, phase="observing", attempts=0, dispatched=0, sorted=0, trajectory=[], planned_path=[], detections=[],
                message="Looking for marbles.")
        tries: dict[str, int] = {}
        retry_id = None
        frame = await _capture(runtime)
        if runtime.physics_backend == "mujoco" and not frame.get("error"):
            if any(m.held for m in runtime.get_game_state().marble_statuses):
                return _result(runtime, "blocked", "Release the held marble before scanning.")
            # Home obscures the back row. Clear the view only on a motion request.
            pose = runtime.active_rcd.named_pose_by_name("camera_clear")
            if pose and len(frame["detections"]) < 6:
                _update(runtime, phase="observing", message="Moving aside for the overhead camera.")
                move = await runtime.move_joints(pose.angles_deg, duration_ms=pose.duration_ms,
                                                 bump_rev=False, vision_revision=runtime.state_revision)
                if not move.get("executed"):
                    return _result(runtime, "blocked", f"Camera clearance failed: {move.get('status')}")
                runtime._bump_revision("camera_clear")
                frame = await _capture(runtime)
        while runtime.vision_status["attempts"] < limit * ATTEMPTS_PER_MARBLE:
            blocked = block_reason(runtime, motion=True) or frame.get("error")
            if blocked:
                return _result(runtime, "blocked", blocked)
            before = frame["detections"]
            revision = runtime.state_revision
            _update(runtime, detections=before)
            if runtime.state_revision != revision:
                return _result(runtime, "blocked", "Robot state changed after observation.")
            candidates = list(_candidates(runtime, before, color, tries))
            if not candidates:
                break
            if any(m.held for m in runtime.get_game_state().marble_statuses):
                return _result(runtime, "blocked", "The gripper is already holding a marble.")

            detection, marble_id = next((item for item in candidates if item[1] == retry_id), candidates[0])
            xyz = detection["xyz"]
            marble_color = detection["color"]
            box = f"{marble_color}_box"
            tries[marble_id] = tries.get(marble_id, 0) + 1
            phase = "recovering" if tries[marble_id] > 1 else "planning"
            _update(runtime, phase=phase, attempts=runtime.vision_status["attempts"] + 1,
                    message=f"Planning a pick for a {marble_color} marble.")
            reach = runtime.solve_ik_active(xyz).distance_from_shoulder_m
            job = compile_job(runtime, JobRequest(
                purpose=f"Camera-guided pick for {marble_id}", expected_revision=revision,
                steps=[JobStep(kind="pick_and_place", params={"object_id": marble_id, "destination": box})],
            ), observed_pick_xyz=xyz)
            error = job.rejection_reason
            after = frame
            if job.valid:
                if runtime.game_started_at is None:
                    runtime.game_started_at = time()
                runtime.game_moves_attempted += 1
                _update(runtime, planned_path=[w.tcp_xyz for w in job.waypoints if w.tcp_xyz],
                        phase="moving", dispatched=runtime.vision_status["dispatched"] + 1,
                        message=f"Moving the {marble_color} marble to its box.")

                def waypoint_done(waypoint):
                    tcp = runtime.compute_fk_active().tcp_xyz
                    if tcp is not None:
                        _update(runtime, trajectory=[*runtime.vision_status["trajectory"], list(tcp)],
                                message=waypoint.label)

                try:
                    record = await run_compiled_job(runtime, job.job_id, expected_revision=revision,
                                                    record_trace=False, on_waypoint=waypoint_done)
                finally:
                    runtime.compiled_jobs.pop(job.job_id, None)
                error = record.error
                _update(runtime, phase="verifying", message="Checking the destination with the camera.")
                after = await _capture(runtime)
            else:
                runtime.compiled_jobs.pop(job.job_id, None)
                after = await _capture(runtime)

            error = error or after.get("error")
            verified = job.valid and not error and _verified(runtime, marble_id, box, before, after["detections"])
            entry = {
                "color": marble_color, "xyz": xyz, "backend": runtime.physics_backend, "marble_id": marble_id,
                "reach_m": reach, "outcome": "sorted" if verified else "failed",
                "error": None if verified else error or "Placement was not confirmed.",
            }
            runtime.game_moves_succeeded += int(verified)
            sorted_count = runtime.vision_status["sorted"] + int(verified)
            _update(
                runtime, detections=after["detections"], sorted=sorted_count,
                history=[*runtime.vision_status["history"], entry][-HISTORY_LIMIT:],
                measured_reach_m=max(runtime.vision_status["measured_reach_m"], reach if verified else 0.0),
                message=f"Verified placement in {box}." if verified else entry["error"],
            )
            blocked = block_reason(runtime, motion=True) or after.get("error")
            if blocked:
                return _result(runtime, "blocked", blocked)
            if runtime.state_revision != revision + int(job.valid):
                return _result(runtime, "blocked", "Robot state changed during the attempt.")
            if sorted_count >= limit:
                return _result(runtime, "completed", "Requested number of placements verified.")
            if (not verified and error and "Lost finger contact" in error
                    and runtime.physics_backend == "mujoco" and not any(
                        m.held for m in runtime.get_game_state().marble_statuses)):
                fence = runtime.state_revision
                _update(runtime, phase="recovering", message="Clearing the view after a slip.")
                pose = runtime.active_rcd.named_pose_by_name("camera_clear")
                move = await runtime.move_joints(pose.angles_deg, duration_ms=1300,
                                                 bump_rev=False, vision_revision=fence)
                if not move.get("executed"):
                    return _result(runtime, "blocked", "Could not clear the camera after a slip.")
                runtime._bump_revision("recovery_clear")
                after = await _capture(runtime)
            retry_id = None if verified else marble_id
            frame = after

        remaining = any(
            item["color"] in COLORS and color in ("any", item["color"])
            and item["zone"] != f'{item["color"]}_box' for item in frame["detections"]
        )
        unverified = any(
            not marble.sorted and color in ("any", marble.color_tag)
            for marble in runtime.get_game_state().marble_statuses
        )
        if remaining or unverified or runtime.vision_status["sorted"] < len(tries):
            return _result(runtime, "partial", "No further camera-guided picks could be verified.")
        return _result(runtime, "completed", "No more matching unsorted marbles detected.")
