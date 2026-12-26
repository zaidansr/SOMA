"""RUA-inspired Compiled Typed Jobs + Monotonic Revision Fencing for SOMA.

Agents submit multi-step typed jobs pinned to an `expected_revision` from their
last observation. SOMA compiles the job (resolving IK waypoints and checking
EVERY interpolated path sample against joint limits, faults, slew rates, table
collision floor, and CoM balance) into an immutable, SHA-256-digested plan.
If an E-STOP, fault toggle, or manual edit happens before dispatch, the fencing
revision bumps and stale jobs are automatically rejected (`stale_revision`).
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from .game import drop_slot_xyz
from .kinematics import compute_fk, solve_ik, validate_pose

if TYPE_CHECKING:
    from .runtime import SomaRuntime


class JobStep(BaseModel):
    kind: Literal[
        "move_joints",
        "move_xyz",
        "set_gripper",
        "named_pose",
        "pick_and_place",
        "wait",
    ]
    params: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 550
    label: str = ""


class JobRequest(BaseModel):
    purpose: str
    expected_revision: Optional[int] = None
    steps: list[JobStep] = Field(default_factory=list)
    auto_stabilize: bool = False


class CompiledWaypoint(BaseModel):
    step_index: int
    label: str
    kind: str
    angles: Optional[dict[str, float]] = None
    gripper_value: Optional[float] = None
    expected_hold: Optional[str] = None
    expected_release: Optional[str] = None
    expected_bin: Optional[str] = None
    duration_ms: int = 550
    tcp_xyz: Optional[list[float]] = None
    min_z_m: float = 0.0
    com_margin_mm: float = 0.0


class CompiledJob(BaseModel):
    job_id: str
    digest: str
    robot_id: str
    purpose: str
    compiled_at_revision: int
    valid: bool
    rejection_reason: Optional[str] = None
    rejection_code: Optional[
        Literal[
            "stale_revision",
            "safety_violation",
            "unreachable",
            "capability_unavailable",
        ]
    ] = None
    waypoints: list[CompiledWaypoint] = Field(default_factory=list)
    vision_pick: bool = False
    checked_samples: int = 0
    violations: list[dict[str, Any]] = Field(default_factory=list)
    created_unix_ns: int = Field(default_factory=time.time_ns)


class JobExecutionRecord(BaseModel):
    job_id: str
    digest: str
    purpose: str
    outcome: Literal[
        "compiled",
        "running",
        "completed",
        "rejected_stale_revision",
        "rejected_safety",
        "cancelled_estop",
        "failed",
    ]
    accepted_unix_ns: int = Field(default_factory=time.time_ns)
    finished_unix_ns: Optional[int] = None
    trace_id: Optional[str] = None
    step_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


def _digest_waypoints(robot_id: str, rev: int, purpose: str, waypoints: list[CompiledWaypoint]) -> str:
    payload = {
        "robot_id": robot_id,
        "rev": rev,
        "purpose": purpose,
        "waypoints": [w.model_dump() for w in waypoints],
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _ik_solve(runtime: "SomaRuntime", target_xyz: list[float], seed_angles: dict[str, float]):
    return runtime.solve_ik_active(target_xyz, seed_angles)


def _fk_compute(runtime: "SomaRuntime", angles: dict[str, float]):
    return runtime.compute_fk_active(angles)


def _validate_transition(
    runtime: "SomaRuntime",
    start: dict[str, float],
    goal: dict[str, float],
    duration_ms: int,
    label: str,
    samples: int = 5,
) -> tuple[int, list[dict[str, Any]]]:
    """Validate endpoint AND intermediate interpolated path samples."""
    rcd = runtime.active_rcd
    tel = runtime.driver.get_telemetry()
    batt = runtime._effective_battery_pct()  # noqa: SLF001
    violations: list[dict[str, Any]] = []
    checked = 0

    for s in range(1, samples + 1):
        alpha = s / samples
        interp = {
            k: round(start[k] + (goal.get(k, start[k]) - start[k]) * alpha, 2)
            for k in start
        }
        # Only check slew rate on final full move, geometry/limits on EVERY sample
        dur = duration_ms if s == samples else max(duration_ms, rcd.safety.min_travel_ms)
        rep = validate_pose(
            rcd,
            target_angles=interp,
            current_angles=start if s == samples else interp,
            duration_ms=dur,
            battery_pct=batt,
            charging=tel.charging,
            disabled_joints=runtime.disabled_joints,
        )
        # Replace kinematic FK with MuJoCo exact FK when running on MuJoCo driver
        fk_exact = _fk_compute(runtime, interp)
        checked += 1
        if rcd.safety.enforce_table_clearance and fk_exact.min_link_z_m < rcd.safety.table_min_z_m:
            violations.append(
                {
                    "kind": "table_collision",
                    "step": label,
                    "sample": f"{s}/{samples}",
                    "message": (
                        f"Path sample {s}/{samples} of '{label}' hits tabletop floor "
                        f"(z={fk_exact.min_link_z_m * 1000:.1f}mm < {rcd.safety.table_min_z_m * 1000:.1f}mm)."
                    ),
                }
            )
            break
        if not rep.valid:
            for v in rep.violations:
                if v.kind == "table_collision" and fk_exact.min_link_z_m >= rcd.safety.table_min_z_m:
                    continue
                violations.append({"step": label, "sample": f"{s}/{samples}", **v.model_dump()})
            break
    return checked, violations


def compile_job(
    runtime: "SomaRuntime", req: JobRequest, *, observed_pick_xyz: list[float] | None = None
) -> CompiledJob:
    """Compile a typed multi-step JobRequest into an immutable, path-checked CompiledJob."""
    job_id = f"job-{uuid.uuid4().hex[:8]}"
    rev = runtime.state_revision
    rcd = runtime.active_rcd

    if req.expected_revision is not None and req.expected_revision != rev:
        reason = (
            f"Stale revision: agent observed rev #{req.expected_revision}, "
            f"but robot is now at rev #{rev}. Re-observe state before compiling."
        )
        job = CompiledJob(
            job_id=job_id,
            digest="stale",
            robot_id=rcd.id,
            purpose=req.purpose,
            compiled_at_revision=rev,
            valid=False,
            rejection_reason=reason,
            rejection_code="stale_revision",
        )
        runtime.compiled_jobs[job_id] = job
        return job

    if not req.steps:
        job = CompiledJob(
            job_id=job_id,
            digest="empty",
            robot_id=rcd.id,
            purpose=req.purpose,
            compiled_at_revision=rev,
            valid=False,
            rejection_reason="Job contains zero steps.",
            rejection_code="safety_violation",
        )
        runtime.compiled_jobs[job_id] = job
        return job

    sim_angles = dict(runtime.driver.current_angles)
    waypoints: list[CompiledWaypoint] = []
    total_checked = 0
    all_violations: list[dict[str, Any]] = []

    def _reject(code: Literal["safety_violation", "unreachable", "capability_unavailable"], reason: str) -> CompiledJob:
        j = CompiledJob(
            job_id=job_id,
            digest="rejected",
            robot_id=rcd.id,
            purpose=req.purpose,
            compiled_at_revision=rev,
            valid=False,
            rejection_reason=reason,
            rejection_code=code,
            waypoints=waypoints,
            checked_samples=total_checked,
            violations=all_violations,
        )
        runtime.compiled_jobs[job_id] = j
        return j

    caps = runtime.get_capabilities()
    aff_map = {a.name: a for a in caps.affordances}

    for idx, step in enumerate(req.steps):
        lbl = step.label or f"{step.kind}_{idx + 1}"
        if step.kind == "wait":
            fk = _fk_compute(runtime, sim_angles)
            waypoints.append(
                CompiledWaypoint(
                    step_index=idx,
                    label=lbl,
                    kind="wait",
                    duration_ms=max(50, step.duration_ms),
                    tcp_xyz=fk.tcp_xyz,
                    min_z_m=fk.min_link_z_m,
                    com_margin_mm=fk.com_margin_mm,
                )
            )
            continue

        if step.kind == "set_gripper":
            if "object_grasping" not in aff_map or aff_map["object_grasping"].status == "unavailable":
                return _reject("capability_unavailable", "object_grasping is unavailable on this robot right now.")
            val = float(step.params.get("value", 55.0))
            gjoint = rcd.joint_by_name("gripper") or rcd.joint_by_name("gripper_aperture")
            if gjoint is None:
                return _reject("capability_unavailable", "No gripper joint exists.")
            val = max(gjoint.safe_min_deg, min(gjoint.safe_max_deg, val))
            next_angles = {**sim_angles, gjoint.name: val}
            fk = _fk_compute(runtime, next_angles)
            total_checked += 1
            waypoints.append(
                CompiledWaypoint(
                    step_index=idx,
                    label=lbl,
                    kind="set_gripper",
                    angles=next_angles,
                    gripper_value=val,
                    duration_ms=max(rcd.safety.min_travel_ms, step.duration_ms),
                    tcp_xyz=fk.tcp_xyz,
                    min_z_m=fk.min_link_z_m,
                    com_margin_mm=fk.com_margin_mm,
                )
            )
            sim_angles = next_angles
            continue

        if step.kind == "pick_and_place":
            if "pick_and_place" not in aff_map or aff_map["pick_and_place"].status == "unavailable":
                return _reject("capability_unavailable", "pick_and_place affordance is currently unavailable.")
            obj_id = str(step.params.get("object_id", "red_cube"))
            dest = step.params.get("destination", "green_bin")
            obj = runtime._find_workspace_obj(obj_id)  # noqa: SLF001
            if obj is None:
                return _reject("unreachable", f"Object '{obj_id}' not found in workspace.")
            if not obj.graspable:
                return _reject("capability_unavailable", f"Object '{obj.label}' is non-graspable.")
            if isinstance(dest, str):
                d_obj = runtime._find_workspace_obj(dest)  # noqa: SLF001
                if d_obj is None:
                    return _reject("unreachable", f"Destination '{dest}' not found.")
                if d_obj.id in ("green_box", "blue_box"):
                    dest_xyz = drop_slot_xyz(d_obj.id, 0, runtime.driver.get_workspace_objects())
                else:
                    dest_xyz = [d_obj.position_xyz[0], d_obj.position_xyz[1], d_obj.position_xyz[2] + 0.055]
                if runtime.env_id == "block_transfer" and d_obj.id == "green_bin":
                    dest_xyz[0] += -0.036 if obj.id == "red_cube" else 0.036
                dest_lbl = d_obj.id
            else:
                dest_xyz = [float(dest[0]), float(dest[1]), max(0.04, float(dest[2]))]
                dest_lbl = f"{dest_xyz}"

            source_xyz = observed_pick_xyz if observed_pick_xyz is not None else obj.position_xyz
            is_sphere = obj.shape == "sphere"
            pinch = getattr(runtime.driver, "friction_grip", False)
            pick_xyz = [source_xyz[0], source_xyz[1], max(0.022, source_xyz[2] + (0.004 if is_sphere else 0.008))]
            open_angle, close_angle, release_angle = 82.0, (12.0 if is_sphere else 14.0), 80.0
            if pinch:
                # Keep the open jaw clear of adjacent objects and tray walls.
                open_angle, close_angle, release_angle = (18, 8, 22) if is_sphere else (26, 12, 22)
                pick_xyz[2] = source_xyz[2] + (0 if is_sphere else 0.005)
            hover_z = max(0.118, pick_xyz[2] + 0.088)
            pick_hover = [pick_xyz[0], pick_xyz[1], hover_z]
            place_hover = [dest_xyz[0], dest_xyz[1], max(0.122, dest_xyz[2] + 0.068)]
            sub_plan: list[tuple[str, str, Any, int]] = [
                ("open_before_pick", "set_gripper", open_angle, 220),
                (f"hover_{obj.id}", "xyz", pick_hover, 420),
                (f"descend_{obj.id}", "xyz", pick_xyz, 380),
                (f"grasp_{obj.id}", "set_gripper", close_angle, 240),
                (f"lift_{obj.id}", "xyz", pick_hover, 380),
                (f"transit_{dest_lbl}", "xyz", place_hover, 520),
                (f"lower_{dest_lbl}", "xyz", dest_xyz, 380),
                (f"release_{dest_lbl}", "set_gripper", release_angle, 240),
                ("return_home", "named", "camera_clear" if observed_pick_xyz is not None else "home_ready", 440),
            ]
            carrying = False
            for s_lbl, s_type, s_val, s_dur in sub_plan:
                if s_type == "set_gripper":
                    releasing = carrying
                    carrying = (pinch or observed_pick_xyz is not None) and s_lbl == f"grasp_{obj.id}"
                    next_angles = {**sim_angles, "gripper": float(s_val)}
                    if observed_pick_xyz is not None:
                        gripper = rcd.joint_by_name("gripper")
                        delta = abs(s_val - sim_angles.get("gripper", gripper.home_deg))
                        s_dur = max(s_dur, int(delta / gripper.max_speed_deg_s * 1150))
                        checked, violations = _validate_transition(
                            runtime, sim_angles, next_angles, s_dur, s_lbl, samples=4
                        )
                        total_checked += checked
                        if violations:
                            all_violations.extend(violations)
                            return _reject("safety_violation", violations[0]["message"])
                    fk = _fk_compute(runtime, next_angles)
                    waypoints.append(
                        CompiledWaypoint(
                            step_index=idx, label=s_lbl, kind="set_gripper",
                            angles=next_angles, gripper_value=float(s_val),
                            expected_hold=obj.id if carrying else None,
                            expected_release=obj.id if releasing else None,
                            expected_bin=dest if releasing and observed_pick_xyz is None and isinstance(dest, str) and d_obj.shape == "bin" else None,
                            duration_ms=s_dur, tcp_xyz=fk.tcp_xyz,
                            min_z_m=fk.min_link_z_m, com_margin_mm=fk.com_margin_mm,
                        )
                    )
                    total_checked += 1
                    sim_angles = next_angles
                else:
                    if s_type == "xyz":
                        seed = {**sim_angles, "wrist_roll": 90.0} if pinch else sim_angles
                        ik = _ik_solve(runtime, s_val, seed)
                        if not ik.reachable:
                            all_violations.append({"step": s_lbl, "kind": "unreachable", "message": ik.reason})
                            return _reject("unreachable", f"Waypoint '{s_lbl}' unreachable: {ik.reason}")
                        goal = {**sim_angles, **ik.angles_deg}
                        # Keep gripper steady across arm transit
                        goal["gripper"] = sim_angles.get("gripper", 55.0)
                    else:
                        pose = rcd.named_pose_by_name(s_val)
                        goal = {**sim_angles, **(pose.angles_deg if pose else rcd.home_pose_dict())}
                    # Auto-scale waypoint duration so large transitions never trip slew_rate
                    min_safe_dur = s_dur
                    for j in rcd.actuated_joints:
                        delta = abs(goal.get(j.name, sim_angles.get(j.name, 0.0)) - sim_angles.get(j.name, 0.0))
                        needed_ms = int((delta / max(20.0, j.max_speed_deg_s)) * 1000.0 * 1.15)
                        if needed_ms > min_safe_dur:
                            min_safe_dur = needed_ms
                    s_dur = max(s_dur, min(2200, min_safe_dur))
                    checked, viols = _validate_transition(runtime, sim_angles, goal, s_dur, s_lbl, samples=4)
                    total_checked += checked
                    if viols:
                        all_violations.extend(viols)
                        return _reject("safety_violation", viols[0]["message"])
                    fk = _fk_compute(runtime, goal)
                    waypoints.append(
                        CompiledWaypoint(
                            step_index=idx, label=s_lbl, kind="move_joints",
                            expected_hold=obj.id if carrying else None,
                            angles={k: round(float(v), 2) for k, v in goal.items()},
                            duration_ms=s_dur, tcp_xyz=fk.tcp_xyz,
                            min_z_m=fk.min_link_z_m, com_margin_mm=fk.com_margin_mm,
                        )
                    )
                    sim_angles = goal
            continue

        # Standard single-goal motion steps: move_joints | move_xyz | named_pose
        if step.kind == "named_pose":
            pname = str(step.params.get("pose_name", ""))
            pose = rcd.named_pose_by_name(pname)
            if pose is None:
                return _reject("unreachable", f"Unknown named pose '{pname}'.")
            goal = {**sim_angles, **pose.angles_deg}
            dur = step.duration_ms or pose.duration_ms
        elif step.kind == "move_xyz":
            xyz = step.params.get("target_xyz", [0.22, 0.0, 0.14])
            ik = _ik_solve(runtime, [float(v) for v in xyz], sim_angles)
            if not ik.reachable:
                all_violations.append({"step": lbl, "kind": "unreachable", "message": ik.reason})
                return _reject("unreachable", ik.reason)
            goal = {**sim_angles, **ik.angles_deg}
            dur = max(rcd.safety.min_travel_ms, step.duration_ms)
        else:
            raw_ang = step.params.get("angles", {})
            goal = {**sim_angles, **{k: float(v) for k, v in raw_ang.items()}}
            dur = max(rcd.safety.min_travel_ms, step.duration_ms)

        checked, viols = _validate_transition(runtime, sim_angles, goal, dur, lbl, samples=5)
        total_checked += checked
        if viols:
            if step.kind == "move_joints" and req.auto_stabilize:
                rep = validate_pose(
                    rcd, goal, current_angles=sim_angles, duration_ms=dur,
                    battery_pct=runtime._effective_battery_pct(),  # noqa: SLF001
                    disabled_joints=runtime.disabled_joints,
                )
                if rep.suggested_safe_pose:
                    goal = {**sim_angles, **rep.suggested_safe_pose}
                    viols = []
            if viols:
                all_violations.extend(viols)
                return _reject("safety_violation", viols[0]["message"])

        fk = _fk_compute(runtime, goal)
        waypoints.append(
            CompiledWaypoint(
                step_index=idx,
                label=lbl,
                kind="move_joints",
                angles={k: round(float(v), 2) for k, v in goal.items()},
                duration_ms=dur,
                tcp_xyz=fk.tcp_xyz,
                min_z_m=fk.min_link_z_m,
                com_margin_mm=fk.com_margin_mm,
            )
        )
        sim_angles = goal

    digest = _digest_waypoints(rcd.id, rev, req.purpose, waypoints)
    job = CompiledJob(
        job_id=job_id,
        digest=digest,
        robot_id=rcd.id,
        purpose=req.purpose,
        compiled_at_revision=rev,
        valid=True,
        vision_pick=observed_pick_xyz is not None,
        waypoints=waypoints,
        checked_samples=total_checked,
    )
    runtime.compiled_jobs[job_id] = job
    return job


async def run_compiled_job(
    runtime: "SomaRuntime",
    job_id: str,
    expected_revision: Optional[int] = None,
    record_trace: bool = True,
    animate_steps: int = 6,
    on_waypoint: Callable[[CompiledWaypoint], None] | None = None,
) -> JobExecutionRecord:
    """Execute a previously compiled immutable job if fencing revision still matches."""
    job = runtime.compiled_jobs.get(job_id)
    if job is None:
        return JobExecutionRecord(
            job_id=job_id,
            digest="missing",
            purpose="unknown",
            outcome="failed",
            finished_unix_ns=time.time_ns(),
            error=f"Compiled job '{job_id}' not found.",
        )
    if not job.valid:
        rec = JobExecutionRecord(
            job_id=job.job_id,
            digest=job.digest,
            purpose=job.purpose,
            outcome="rejected_safety",
            finished_unix_ns=time.time_ns(),
            error=job.rejection_reason or "Job failed compilation.",
        )
        runtime.job_records.append(rec)
        return rec

    check_rev = expected_revision if expected_revision is not None else job.compiled_at_revision
    if check_rev != runtime.state_revision or job.compiled_at_revision != runtime.state_revision:
        rec = JobExecutionRecord(
            job_id=job.job_id,
            digest=job.digest,
            purpose=job.purpose,
            outcome="rejected_stale_revision",
            finished_unix_ns=time.time_ns(),
            error=(
                f"Fencing token mismatch: job compiled at rev #{job.compiled_at_revision}, "
                f"expected #{check_rev}, live state is rev #{runtime.state_revision}. "
                "Re-observe and re-compile after state change/E-STOP/fault."
            ),
        )
        runtime.job_records.append(rec)
        return rec

    if runtime._vision_lock.locked() and not job.vision_pick:
        return JobExecutionRecord(
            job_id=job.job_id, digest=job.digest, purpose=job.purpose,
            outcome="rejected_safety", error="Vision sorting is active.", finished_unix_ns=time.time_ns(),
        )
    if job.vision_pick:
        blocked = runtime.vision_block_reason(motion=True)
        if not runtime._vision_lock.locked() or on_waypoint is None:
            blocked = blocked or "Vision picks must run through the vision sorting loop."
        if blocked:
            return JobExecutionRecord(
                job_id=job.job_id, digest=job.digest, purpose=job.purpose,
                outcome="rejected_safety", error=blocked, finished_unix_ns=time.time_ns(),
            )

    trace = None
    if record_trace:
        trace = runtime.traces.start_trace(
            robot_id=runtime.active_rcd.id,
            robot_name=runtime.active_rcd.name,
            backend=runtime.physics_backend,
            purpose=f"[JOB {job.job_id}] {job.purpose}",
        )
    rec = JobExecutionRecord(
        job_id=job.job_id,
        digest=job.digest,
        purpose=job.purpose,
        outcome="running",
        trace_id=trace.trace_id if trace else runtime.traces.active_trace_id,
    )
    runtime.job_records.append(rec)
    if not job.vision_pick:
        runtime._estop_flag = False  # noqa: SLF001

    motion_options = {"vision_revision": check_rev} if job.vision_pick else {}
    try:
        for wp in job.waypoints:
            if job.vision_pick and runtime.state_revision != check_rev:
                rec.outcome = "cancelled_estop" if runtime._estop_flag else "rejected_stale_revision"
                rec.error = "Robot state changed during the vision pick."
                break
            if runtime._estop_flag:  # noqa: SLF001
                rec.outcome = "cancelled_estop"
                rec.error = "Interrupted by E-STOP."
                break
            if wp.kind == "wait":
                rec.step_outcomes.append({"label": wp.label, "status": "waited"})
                continue
            if wp.kind == "set_gripper" and wp.gripper_value is not None:
                res = await runtime.set_gripper(wp.gripper_value, duration_ms=wp.duration_ms, bump_rev=False, **motion_options)
                rec.step_outcomes.append(
                    {
                        "label": wp.label,
                        "status": "ok" if res.get("executed") else res.get("status"),
                        "grasped": res.get("grasped_object"),
                        "dropped_in_bin": res.get("dropped_in_bin"),
                    }
                )
            elif wp.angles is not None:
                res = await runtime.move_joints(
                    wp.angles, duration_ms=wp.duration_ms, animate_steps=animate_steps, bump_rev=False, **motion_options
                )
                rec.step_outcomes.append({"label": wp.label, "status": res.get("status")})
                if not res.get("executed"):
                    rec.outcome = "cancelled_estop" if res.get("status") == "estopped" else "failed"
                    rec.error = f"Step '{wp.label}' failed: {res.get('status')}"
                    break
            if job.vision_pick and not res.get("executed"):
                rec.outcome = "cancelled_estop" if runtime._estop_flag else "failed"
                rec.error = f"Step '{wp.label}' failed: {res.get('status')}"
                break
            if on_waypoint is not None:
                on_waypoint(wp)
            failure = None
            if wp.expected_hold and not any(
                o["id"] == wp.expected_hold and o["held"] for o in runtime.driver.get_workspace_objects()
            ):
                failure = f"Lost finger contact with {wp.expected_hold}"
            elif wp.expected_release and res.get("released_object") != wp.expected_release:
                failure = f"Release of {wp.expected_release} not confirmed"
            elif wp.expected_bin and res.get("dropped_in_bin") != wp.expected_bin:
                failure = f"Object missed {wp.expected_bin}"
            if failure:
                rec.step_outcomes[-1]["status"] = "failed"
                rec.outcome = "failed"
                rec.error = f"{wp.label}: {failure}"
                break
        else:
            rec.outcome = "completed"
    finally:
        rec.finished_unix_ns = time.time_ns()
        if trace is not None:
            runtime.traces.finish_trace(
                trace.trace_id,
                outcome=rec.outcome,
                packet_count=len(runtime.driver.get_packet_log(120)),
            )
        runtime._bump_revision(f"job:{job.job_id}:{rec.outcome}")  # noqa: SLF001
    return rec
