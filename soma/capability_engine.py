"""Dynamic capability evaluation, task feasibility reasoning, and prompt compiler.

Gives any AI agent a live, physically grounded understanding of what the active
robot can do right now, what degraded due to faults or battery, and what it
fundamentally lacks.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .kinematics import FKResult
from .schema import NonCapabilitySpec, RobotCapabilityDescriptor


class AffordanceStatus(BaseModel):
    name: str
    category: str
    description: str
    status: Literal["available", "degraded", "unavailable"]
    reason: str = "Ready"
    active_joint_groups: list[str] = Field(default_factory=list)


class CapabilitySnapshot(BaseModel):
    robot_id: str
    robot_name: str
    morphology: str
    active_dof: int
    total_dof: int
    battery_pct: float
    charging: bool
    servos_powered: bool
    affordances: list[AffordanceStatus]
    non_capabilities: list[NonCapabilitySpec]
    disabled_joints: list[str] = Field(default_factory=list)
    disabled_sensors: list[str] = Field(default_factory=list)
    envelope_summary: dict[str, dict] = Field(default_factory=dict)


class FeasibilityReport(BaseModel):
    task: str
    feasible: Literal["yes", "partial", "no"]
    matched_affordances: list[str] = Field(default_factory=list)
    blocking_non_capabilities: list[NonCapabilitySpec] = Field(default_factory=list)
    degraded_warnings: list[str] = Field(default_factory=list)
    explanation: str
    recommended_plan: str


def evaluate_capabilities(
    rcd: RobotCapabilityDescriptor,
    battery_pct: float = 100.0,
    charging: bool = False,
    servos_powered: bool = True,
    disabled_joints: Optional[set[str]] = None,
    disabled_sensors: Optional[set[str]] = None,
) -> CapabilitySnapshot:
    """Compute live affordance statuses taking faults and battery state into account."""
    d_joints = disabled_joints or set()
    d_sensors = disabled_sensors or set()

    groups = rcd.joint_groups()
    sensor_map = {s.name: s for s in rcd.sensors}

    active_dof = sum(1 for j in rcd.actuated_joints if j.name not in d_joints)
    total_dof = len(rcd.actuated_joints)

    group_health: dict[str, tuple[int, int]] = {}
    envelope_summary: dict[str, dict] = {}
    for gname, gjoints in groups.items():
        active_g = [j for j in gjoints if j.name not in d_joints]
        group_health[gname] = (len(active_g), len(gjoints))
        envelope_summary[gname] = {
            "active_dof": len(active_g),
            "total_dof": len(gjoints),
            "joints": [
                {
                    "name": j.name,
                    "id": j.hardware_id,
                    "safe_range": [j.safe_min_deg, j.safe_max_deg],
                    "unit": j.unit,
                    "faulted": j.name in d_joints,
                }
                for j in gjoints
            ],
        }

    affordance_statuses: list[AffordanceStatus] = []
    for aff in rcd.affordances:
        if (
            not charging
            and aff.min_battery_pct > 0
            and battery_pct < aff.min_battery_pct
            and aff.category != "telemetry"
        ):
            affordance_statuses.append(
                AffordanceStatus(
                    name=aff.name,
                    category=aff.category,
                    description=aff.description,
                    status="unavailable",
                    reason=(
                        f"Power bus at {battery_pct:.0f}% is below minimum "
                        f"{aff.min_battery_pct:.0f}% threshold."
                    ),
                )
            )
            continue

        missing_sensors = [
            sn for sn in aff.required_sensors
            if sn in d_sensors or (sn in sensor_map and not sensor_map[sn].available)
        ]
        if missing_sensors:
            affordance_statuses.append(
                AffordanceStatus(
                    name=aff.name,
                    category=aff.category,
                    description=aff.description,
                    status="unavailable",
                    reason=f"Required sensor(s) offline: {', '.join(missing_sensors)}.",
                )
            )
            continue

        active_groups: list[str] = []
        partial_reasons: list[str] = []
        zero_groups: list[str] = []
        for g in aff.required_joint_groups:
            act_c, tot_c = group_health.get(g, (0, 0))
            if act_c == tot_c and tot_c > 0:
                active_groups.append(g)
            elif act_c > 0:
                active_groups.append(g)
                partial_reasons.append(f"{g} degraded ({act_c}/{tot_c} DOF active)")
            else:
                zero_groups.append(g)

        if aff.required_joint_groups and not active_groups:
            affordance_statuses.append(
                AffordanceStatus(
                    name=aff.name,
                    category=aff.category,
                    description=aff.description,
                    status="unavailable",
                    reason=f"All required joint groups offline: {', '.join(zero_groups)}.",
                )
            )
        elif aff.name in ("upper_body_gesture", "expressive_choreography") and zero_groups:
            rem = ", ".join(active_groups)
            affordance_statuses.append(
                AffordanceStatus(
                    name=aff.name,
                    category=aff.category,
                    description=aff.description,
                    status="degraded",
                    reason=f"{', '.join(zero_groups)} offline — adapted to {rem} only.",
                    active_joint_groups=active_groups,
                )
            )
        elif zero_groups or partial_reasons:
            issues = partial_reasons + [f"{g} offline" for g in zero_groups]
            is_hard = aff.name in ("full_body_pose", "onboard_action_playback", "pick_and_place", "object_grasping") and bool(zero_groups)
            affordance_statuses.append(
                AffordanceStatus(
                    name=aff.name,
                    category=aff.category,
                    description=aff.description,
                    status="unavailable" if is_hard else "degraded",
                    reason="; ".join(issues),
                    active_joint_groups=active_groups,
                )
            )
        else:
            note = "Ready"
            if not servos_powered and aff.required_joint_groups:
                note = "Servos relaxed (will energize on command)"
            affordance_statuses.append(
                AffordanceStatus(
                    name=aff.name,
                    category=aff.category,
                    description=aff.description,
                    status="available",
                    reason=note,
                    active_joint_groups=active_groups,
                )
            )

    return CapabilitySnapshot(
        robot_id=rcd.id,
        robot_name=rcd.name,
        morphology=rcd.morphology,
        active_dof=active_dof,
        total_dof=total_dof,
        battery_pct=battery_pct,
        charging=charging,
        servos_powered=servos_powered,
        affordances=affordance_statuses,
        non_capabilities=list(rcd.non_capabilities),
        disabled_joints=sorted(d_joints),
        disabled_sensors=sorted(d_sensors),
        envelope_summary=envelope_summary,
    )


_TASK_INTENT_RULES: list[tuple[str, list[str], list[str], list[str]]] = [
    (
        "vision",
        ["see", "look at", "inspect", "camera", "watch", "identify", "find the", "where is", "what is on", "scan", "workspace"],
        ["workspace_perception", "environment_perception", "camera_pan_tilt"],
        ["vision"],
    ),
    (
        "pushing",
        ["push", "shove", "nudge", "bulldoze", "slide", "goal zone"],
        ["bumper_pushing", "planar_navigation"],
        ["locomotion"],
    ),
    (
        "grasping",
        ["pick up", "pick", "grab", "grasp", "hold", "lift the", "grip", "place", "drop", "cube", "block", "mug", "cup", "bottle", "fetch", "put"],
        ["object_grasping", "pick_and_place"],
        ["object_grasping"],
    ),
    (
        "locomotion_drive",
        ["walk", "drive", "navigate", "roll", "across the room", "reverse", "avoid obstacle", "patrol", "explore"],
        ["planar_navigation", "onboard_action_playback"],
        ["locomotion", "bipedal_balance_walking", "stairs_climbing"],
    ),
    (
        "head_turn",
        ["turn head", "look left", "look right", "nod", "shake head", "tilt camera", "pan camera"],
        ["camera_pan_tilt"],
        ["neck_pan_tilt"],
    ),
    (
        "gesture_reach",
        ["wave", "hello", "hi", "greet", "salute", "cheer", "hands up", "bow", "pose", "t-pose", "dance", "guard", "kung fu", "punch", "stand", "home", "rest", "lean", "reach", "point", "move to", "collision", "slam", "table floor", "hit table"],
        ["cartesian_reach", "upper_body_gesture", "full_body_pose", "expressive_choreography", "onboard_action_playback"],
        ["expressive_gesture"],
    ),
    (
        "teach",
        ["read pose", "read physical", "teach", "kinesthetic", "limp", "relax", "power off"],
        ["passive_pose_teaching"],
        ["active_torque_sensing"],
    ),
    (
        "leds",
        ["led", "light", "eyes", "blink", "flash"],
        ["eye_led_signaling"],
        [],
    ),
    (
        "audio",
        ["volume", "mute", "speaker", "sound", "unmute", "speak", "talk"],
        ["audio_volume_control"],
        ["audio_playback"],
    ),
    (
        "battery",
        ["battery", "charge", "voltage", "power level", "servo telemetry"],
        ["battery_telemetry", "servo_telemetry"],
        [],
    ),
]


def assess_task_feasibility(
    rcd: RobotCapabilityDescriptor,
    snapshot: CapabilitySnapshot,
    task_description: str,
) -> FeasibilityReport:
    """Determine if a natural-language task is feasible on this robot right now."""
    text = task_description.lower()
    aff_by_name = {a.name: a for a in snapshot.affordances}
    non_cap_by_name = {nc.capability: nc for nc in snapshot.non_capabilities}

    matched_affs: list[str] = []
    blockers: list[NonCapabilitySpec] = []
    warnings: list[str] = []
    triggered_intents: list[str] = []

    is_push_only = any(kw in text for kw in ("push", "shove", "nudge", "bulldoze", "slide")) and not any(
        kw in text for kw in ("pick up", "pick ", "grab", "grasp", "lift", "hold")
    )
    for intent, keywords, req_affs, nc_keys in _TASK_INTENT_RULES:
        if intent == "grasping" and is_push_only:
            continue
        if not any(kw in text for kw in keywords):
            continue
        triggered_intents.append(intent)
        usable = [aff_by_name[n] for n in req_affs if n in aff_by_name and aff_by_name[n].status != "unavailable"]
        degraded = [a for a in usable if a.status == "degraded"]
        unavailable = [aff_by_name[n] for n in req_affs if n in aff_by_name and aff_by_name[n].status == "unavailable"]

        if usable:
            for a in usable:
                if a.name not in matched_affs:
                    matched_affs.append(a.name)
            for a in degraded:
                warnings.append(f"{a.name}: {a.reason}")
        else:
            found_nc = False
            if unavailable:
                for u in unavailable:
                    warnings.append(f"{u.name} unavailable: {u.reason}")
                    blockers.append(
                        NonCapabilitySpec(
                            capability=u.name,
                            reason=u.reason,
                            suggested_alternative="Restore faulted joint/sensor or supply missing coordinates/power.",
                        )
                    )
                found_nc = True
            else:
                for nk in nc_keys:
                    if nk in non_cap_by_name:
                        nc = non_cap_by_name[nk]
                        if nc not in blockers:
                            blockers.append(nc)
                        found_nc = True
            if not found_nc:
                blockers.append(
                    NonCapabilitySpec(
                        capability=intent,
                        reason=f"{rcd.name} has no affordance for '{intent}'.",
                        suggested_alternative="Check introspect_robot() for supported affordances.",
                    )
                )

    if not triggered_intents:
        available_names = [a.name for a in snapshot.affordances if a.status != "unavailable"]
        return FeasibilityReport(
            task=task_description,
            feasible="partial" if available_names else "no",
            matched_affordances=available_names[:3],
            degraded_warnings=warnings,
            explanation=(
                f"Task intent did not map directly to a blocked capability on {rcd.name}. "
                f"Available affordances: {', '.join(available_names)}."
            ),
            recommended_plan="Inspect active joints/affordances and simulate any candidate pose before moving.",
        )

    if blockers and not matched_affs:
        reasons = "; ".join(f"{b.capability}: {b.reason}" for b in blockers)
        alts = "; ".join(b.suggested_alternative for b in blockers if b.suggested_alternative)
        return FeasibilityReport(
            task=task_description,
            feasible="no",
            matched_affordances=[],
            blocking_non_capabilities=blockers,
            degraded_warnings=warnings,
            explanation=f"Cannot perform this task on {rcd.name} — {reasons}",
            recommended_plan=alts or "Choose a task supported by this robot's active affordances.",
        )

    if blockers and matched_affs:
        reasons = "; ".join(f"{b.capability}: {b.reason}" for b in blockers)
        return FeasibilityReport(
            task=task_description,
            feasible="partial",
            matched_affordances=matched_affs,
            blocking_non_capabilities=blockers,
            degraded_warnings=warnings,
            explanation=(
                f"Partially feasible on {rcd.name}: can use {', '.join(matched_affs)}, "
                f"but blocked on {reasons}"
            ),
            recommended_plan="Execute only the supported sub-task and disclose missing hardware/sensor capabilities.",
        )

    status: Literal["yes", "partial"] = "partial" if warnings else "yes"
    warn_str = f" Note: {'; '.join(warnings)}" if warnings else ""
    return FeasibilityReport(
        task=task_description,
        feasible=status,
        matched_affordances=matched_affs,
        blocking_non_capabilities=[],
        degraded_warnings=warnings,
        explanation=f"Feasible on {rcd.name} using {', '.join(matched_affs)}.{warn_str}",
        recommended_plan="Run simulate_and_validate_pose or plan_cartesian_move first, then execute.",
    )


def compile_embodied_brief(
    rcd: RobotCapabilityDescriptor,
    snapshot: CapabilitySnapshot,
    fk: FKResult,
) -> str:
    """Generate a compact, LLM-ready Embodied World Model system brief."""
    lines: list[str] = [
        f"# Embodied Robot Brief: {rcd.name} ({rcd.morphology})",
        rcd.summary,
        "",
        f"- **Dimensions**: {rcd.dimensions_mm[0]:.0f}×{rcd.dimensions_mm[1]:.0f}×{rcd.dimensions_mm[2]:.0f} mm | **Mass**: {rcd.total_mass_kg:.2f} kg",
        f"- **Active DOF**: {snapshot.active_dof}/{snapshot.total_dof} | **Power**: {snapshot.battery_pct:.0f}%{' (charging)' if snapshot.charging else ''}",
    ]
    if rcd.safety.max_reach_m is not None:
        lines.append(
            f"- **Workspace Reach Radius**: {rcd.safety.max_reach_m * 1000:.0f} mm from shoulder pivot | "
            f"**Table Collision Floor**: z >= {rcd.safety.table_min_z_m * 1000:.0f} mm"
        )
    if fk.tcp_xyz is not None:
        lines.append(
            f"- **Current TCP**: ({fk.tcp_xyz[0]:.3f}, {fk.tcp_xyz[1]:.3f}, {fk.tcp_xyz[2]:.3f}) m"
        )
    if rcd.safety.require_balance_check:
        lines.append(
            f"- **Live Stability**: {'BALANCED' if fk.is_balanced else 'UNSTABLE'} "
            f"(CoM margin {fk.com_margin_mm:+.1f} mm, min safe {rcd.safety.min_com_margin_mm:+.1f} mm)"
        )
    if snapshot.disabled_joints:
        lines.append(f"- **Faulted/Offline Joints**: {', '.join(snapshot.disabled_joints)}")
    if snapshot.disabled_sensors:
        lines.append(f"- **Offline Sensors**: {', '.join(snapshot.disabled_sensors)}")

    lines.append("")
    lines.append("## Active Affordances")
    for aff in snapshot.affordances:
        tag = {"available": "OK", "degraded": "DEGRADED", "unavailable": "LOCKED"}[aff.status]
        lines.append(f"- [{tag}] **{aff.name}**: {aff.description} ({aff.reason})")

    lines.append("")
    lines.append("## Hard Physical Non-Capabilities (DO NOT HALLUCINATE)")
    for nc in snapshot.non_capabilities:
        lines.append(f"- **NO {nc.capability}**: {nc.reason} Alternative: {nc.suggested_alternative}")

    lines.append("")
    lines.append("## Actuated Joints (Safe Operating Bounds)")
    for j in rcd.actuated_joints:
        flag = " [FAULTED]" if j.name in snapshot.disabled_joints else ""
        lines.append(
            f"- `{j.name}` (ID {j.hardware_id}, {j.group}): [{j.safe_min_deg:.0f}, {j.safe_max_deg:.0f}]{j.unit}, home={j.home_deg:.0f}{j.unit}{flag} — {j.description}"
        )

    lines.append("")
    lines.append("## Safety Protocol")
    lines.append("1. Call `introspect_robot` and `assess_task_feasibility` before planning.")
    lines.append("2. Never claim to perform a listed non-capability or reach outside max_reach_m.")
    lines.append("3. Always validate poses or Cartesian targets before executing motion.")
    return "\n".join(lines)
