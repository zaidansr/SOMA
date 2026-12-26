"""3D Forward Kinematics, Inverse Kinematics, Balance & Tabletop Safety Gate.

Uses pure NumPy homogeneous transforms so any robot described by an RCD
(SO-101 manipulator arm, UBTECH Alpha 1S humanoid, rover, or imported URDF)
can be simulated, solved via DLS IK, and safety-checked in milliseconds prior
to execution.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from .schema import JointSpec, LinkSpec, RobotCapabilityDescriptor


class Segment3D(BaseModel):
    parent: str
    child: str
    start_xyz: list[float]
    end_xyz: list[float]
    role: str
    radius_m: float
    color_hint: Optional[str] = None


class FKResult(BaseModel):
    link_positions: dict[str, list[float]]
    joint_positions: dict[str, list[float]]
    segments: list[Segment3D]
    end_effectors: dict[str, list[float]]
    foot_polygons_world: list[list[list[float]]]
    com_xyz: list[float]
    support_polygon_xy: list[list[float]]
    com_margin_mm: float
    is_balanced: bool
    height_m: float
    tcp_xyz: Optional[list[float]] = None
    tcp_reach_m: float = 0.0
    min_link_z_m: float = 0.0


class IKResult(BaseModel):
    reachable: bool
    target_xyz: list[float]
    achieved_xyz: list[float]
    residual_mm: float
    distance_from_shoulder_m: float
    max_reach_m: Optional[float] = None
    angles_deg: dict[str, float] = Field(default_factory=dict)
    table_clearance_mm: float = 0.0
    reason: str = ""


class ConstraintViolation(BaseModel):
    kind: Literal[
        "unknown_joint",
        "faulted_joint",
        "joint_limit",
        "slew_rate",
        "duration_too_short",
        "low_battery",
        "balance_unstable",
        "self_collision",
        "table_collision",
    ]
    severity: Literal["error", "warning"] = "error"
    joint: Optional[str] = None
    message: str
    value: Optional[float] = None
    limit: Optional[float] = None


class ValidationReport(BaseModel):
    valid: bool
    violations: list[ConstraintViolation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    fk: FKResult
    suggested_safe_pose: Optional[dict[str, float]] = None


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Return 3x3 rotation matrix around unit axis by angle_rad."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=float)
    u = axis / norm
    kx, ky, kz = float(u[0]), float(u[1]), float(u[2])
    K = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=float,
    )
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _convex_hull_2d(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew's monotone chain 2D convex hull in counter-clockwise order."""
    unique = sorted(set((round(p[0], 6), round(p[1], 6)) for p in points))
    if len(unique) <= 2:
        return unique

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _point_to_segment_dist(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    cx, cy = ax + t * abx, ay + t * aby
    return math.hypot(px - cx, py - cy)


def _signed_distance_to_polygon(
    pt: tuple[float, float], poly: list[tuple[float, float]]
) -> float:
    """Positive inside polygon, negative outside (meters)."""
    n = len(poly)
    if n == 0:
        return -1.0
    if n == 1:
        return -math.hypot(pt[0] - poly[0][0], pt[1] - poly[0][1])
    if n == 2:
        return -_point_to_segment_dist(pt, poly[0], poly[1])

    min_edge_dist = min(
        _point_to_segment_dist(pt, poly[i], poly[(i + 1) % n]) for i in range(n)
    )
    inside = False
    x, y = pt
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        ):
            inside = not inside
        j = i
    return min_edge_dist if inside else -min_edge_dist


def _primary_tcp_name(rcd: RobotCapabilityDescriptor, fk: FKResult) -> Optional[str]:
    if "gripper_tcp" in fk.link_positions:
        return "gripper_tcp"
    for name in fk.end_effectors:
        if "tcp" in name or "tip" in name or "wrist" in name:
            return name
    if fk.end_effectors:
        return next(iter(fk.end_effectors.keys()))
    return None


def compute_fk(
    rcd: RobotCapabilityDescriptor, angles_deg: dict[str, float]
) -> FKResult:
    """Compute full 3D forward kinematics, CoM, TCP reach, and support polygon margin."""
    links_by_name: dict[str, LinkSpec] = {lnk.name: lnk for lnk in rcd.links}
    children_map: dict[str, list[JointSpec]] = {}
    for j in rcd.joints:
        children_map.setdefault(j.parent_link, []).append(j)

    transforms: dict[str, np.ndarray] = {rcd.root_link: np.eye(4, dtype=float)}
    joint_positions_raw: dict[str, np.ndarray] = {}

    queue: list[str] = [rcd.root_link]
    visited: set[str] = {rcd.root_link}
    while queue:
        parent = queue.pop(0)
        T_parent = transforms[parent]
        for j in children_map.get(parent, []):
            T_origin = np.eye(4, dtype=float)
            T_origin[:3, 3] = np.array(j.origin_xyz, dtype=float)
            T_joint = T_parent @ T_origin
            joint_positions_raw[j.name] = T_joint[:3, 3].copy()

            T_local = np.eye(4, dtype=float)
            if j.joint_type in ("revolute", "continuous"):
                val = float(angles_deg.get(j.name, j.home_deg))
                delta_deg = (val - float(j.home_deg)) * float(j.direction)
                # For manipulator arms using zero-neutral URDF limits, rotate by absolute angle
                if rcd.morphology == "manipulator_arm" and j.name != "gripper":
                    delta_deg = val * float(j.direction)
                R = _rodrigues(np.array(j.axis, dtype=float), math.radians(delta_deg))
                T_local[:3, :3] = R
            elif j.joint_type == "prismatic":
                val = float(angles_deg.get(j.name, j.home_deg))
                delta_m = (val - float(j.home_deg)) * 0.001 * float(j.direction)
                axis = np.array(j.axis, dtype=float)
                norm = float(np.linalg.norm(axis))
                if norm > 1e-9:
                    T_local[:3, 3] = (axis / norm) * delta_m

            T_child = T_joint @ T_local
            transforms[j.child_link] = T_child
            if j.child_link not in visited:
                visited.add(j.child_link)
                queue.append(j.child_link)

    raw_foot_polys: list[list[np.ndarray]] = []
    all_foot_pts_z: list[float] = []
    for lname, T in transforms.items():
        lnk = links_by_name.get(lname)
        if lnk is None or not lnk.foot_polygon_xy:
            continue
        sole_z = -float(lnk.length_m) if lnk.role == "foot" else 0.0
        poly_world: list[np.ndarray] = []
        for vx, vy in lnk.foot_polygon_xy:
            local_pt = np.array([vx, vy, sole_z, 1.0], dtype=float)
            wp = (T @ local_pt)[:3]
            poly_world.append(wp)
            all_foot_pts_z.append(float(wp[2]))
        raw_foot_polys.append(poly_world)

    # Fixed-base manipulator arms stay anchored at table plane z = 0.0
    if rcd.morphology == "bipedal_humanoid":
        if all_foot_pts_z:
            z_shift = -min(all_foot_pts_z)
        else:
            z_vals = [float(T[2, 3]) for T in transforms.values()]
            z_shift = -min(z_vals) if z_vals else 0.0
    else:
        z_shift = 0.0

    shift_vec = np.array([0.0, 0.0, z_shift], dtype=float)

    link_positions: dict[str, list[float]] = {}
    for lname, T in transforms.items():
        p = T[:3, 3] + shift_vec
        link_positions[lname] = [round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)]

    joint_positions: dict[str, list[float]] = {}
    for jname, p in joint_positions_raw.items():
        ps = p + shift_vec
        joint_positions[jname] = [round(float(ps[0]), 5), round(float(ps[1]), 5), round(float(ps[2]), 5)]

    segments: list[Segment3D] = []
    for j in rcd.joints:
        if j.parent_link not in transforms or j.child_link not in transforms:
            continue
        lnk = links_by_name.get(j.child_link)
        p_start = transforms[j.parent_link][:3, 3] + shift_vec
        p_end = transforms[j.child_link][:3, 3] + shift_vec
        segments.append(
            Segment3D(
                parent=j.parent_link,
                child=j.child_link,
                start_xyz=[round(float(x), 5) for x in p_start],
                end_xyz=[round(float(x), 5) for x in p_end],
                role=lnk.role if lnk else "limb",
                radius_m=float(lnk.radius_m) if lnk else 0.018,
                color_hint=lnk.color_hint if lnk else None,
            )
        )
        if lnk and lnk.role == "end_effector" and rcd.morphology == "bipedal_humanoid":
            tip_local = np.array([0.0, 0.0, -lnk.length_m, 1.0])
            p_tip = (transforms[j.child_link] @ tip_local)[:3] + shift_vec
            segments.append(
                Segment3D(
                    parent=j.child_link,
                    child=f"{j.child_link}_tip",
                    start_xyz=[round(float(x), 5) for x in p_end],
                    end_xyz=[round(float(x), 5) for x in p_tip],
                    role="end_effector",
                    radius_m=max(0.011, float(lnk.radius_m) * 0.85),
                    color_hint=lnk.color_hint or "#38bdf8",
                )
            )

    total_mass = 0.0
    com_accum = np.zeros(3, dtype=float)
    max_z = 0.0
    min_non_base_z = 99.0
    for lname, T in transforms.items():
        lnk = links_by_name.get(lname)
        if lnk is None:
            continue
        m = float(lnk.mass_kg)
        local_com = np.array([*lnk.com_offset_xyz, 1.0], dtype=float)
        world_com = (T @ local_com)[:3] + shift_vec
        com_accum += m * world_com
        total_mass += m
        pos = T[:3, 3] + shift_vec
        max_z = max(max_z, float(pos[2]) + float(lnk.radius_m))
        if lname != rcd.root_link and lnk.role not in ("foot", "wheel", "chassis"):
            min_non_base_z = min(min_non_base_z, float(pos[2]))

    com_world = com_accum / total_mass if total_mass > 1e-9 else np.zeros(3, dtype=float)

    foot_polygons_world: list[list[list[float]]] = []
    grounded_xy: list[tuple[float, float]] = []
    for poly in raw_foot_polys:
        shifted_poly = [p + shift_vec for p in poly]
        foot_polygons_world.append(
            [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)] for p in shifted_poly]
        )
        for p in shifted_poly:
            if float(p[2]) <= 0.022:
                grounded_xy.append((float(p[0]), float(p[1])))

    hull = _convex_hull_2d(grounded_xy)
    if hull:
        com_margin_m = _signed_distance_to_polygon((float(com_world[0]), float(com_world[1])), hull)
    else:
        com_margin_m = 0.0
    com_margin_mm = round(com_margin_m * 1000.0, 2)

    is_balanced = (
        com_margin_mm >= float(rcd.safety.min_com_margin_mm)
        if rcd.safety.require_balance_check
        else True
    )

    end_effectors: dict[str, list[float]] = {}
    for lname, T in transforms.items():
        lnk = links_by_name.get(lname)
        if lnk and lnk.role in ("end_effector", "gripper", "head"):
            pos = T[:3, 3] + shift_vec
            end_effectors[lname] = [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5)]

    tcp_xyz: Optional[list[float]] = None
    tcp_reach_m = 0.0
    if "gripper_tcp" in link_positions:
        tcp_xyz = link_positions["gripper_tcp"]
    elif end_effectors:
        tcp_xyz = next(iter(end_effectors.values()))
    if tcp_xyz is not None:
        pivot = link_positions.get("upper_arm_link") or link_positions.get("shoulder_link") or link_positions.get(rcd.root_link) or [0.0, 0.0, 0.0]
        tcp_reach_m = round(
            math.sqrt(
                (tcp_xyz[0] - pivot[0]) ** 2
                + (tcp_xyz[1] - pivot[1]) ** 2
                + (tcp_xyz[2] - pivot[2]) ** 2
            ),
            4,
        )

    return FKResult(
        link_positions=link_positions,
        joint_positions=joint_positions,
        segments=segments,
        end_effectors=end_effectors,
        foot_polygons_world=foot_polygons_world,
        com_xyz=[round(float(com_world[0]), 5), round(float(com_world[1]), 5), round(float(com_world[2]), 5)],
        support_polygon_xy=[[round(x, 5), round(y, 5)] for x, y in hull],
        com_margin_mm=com_margin_mm,
        is_balanced=is_balanced,
        height_m=round(max_z, 4),
        tcp_xyz=tcp_xyz,
        tcp_reach_m=tcp_reach_m,
        min_link_z_m=round(min_non_base_z if min_non_base_z < 90 else 0.0, 4),
    )


def solve_ik(
    rcd: RobotCapabilityDescriptor,
    target_xyz: list[float],
    current_angles: Optional[dict[str, float]] = None,
    disabled_joints: Optional[set[str]] = None,
    end_effector: Optional[str] = None,
    max_iters: int = 120,
) -> IKResult:
    """Numerical Jacobian Damped Least Squares 3D IK solver with reachability guard."""
    disabled = disabled_joints or set()
    target = np.array([float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])], dtype=float)
    base_angles = rcd.home_pose_dict()
    if current_angles:
        base_angles.update({k: float(v) for k, v in current_angles.items()})

    # Determine end-effector link
    fk0 = compute_fk(rcd, base_angles)
    ee_name = end_effector or _primary_tcp_name(rcd, fk0)
    if ee_name is None or ee_name not in fk0.link_positions:
        return IKResult(
            reachable=False,
            target_xyz=target.tolist(),
            achieved_xyz=[0.0, 0.0, 0.0],
            residual_mm=999.0,
            distance_from_shoulder_m=0.0,
            max_reach_m=rcd.safety.max_reach_m,
            reason=f"{rcd.name} has no reachable end-effector TCP.",
        )

    # Active IK joints (revolute arm joints excluding gripper jaws)
    arm_joints = [
        j for j in rcd.actuated_joints
        if j.joint_type == "revolute"
        and j.group == "arm"
        and j.name not in disabled
    ]
    if not arm_joints:
        return IKResult(
            reachable=False,
            target_xyz=target.tolist(),
            achieved_xyz=fk0.link_positions[ee_name],
            residual_mm=999.0,
            distance_from_shoulder_m=0.0,
            max_reach_m=rcd.safety.max_reach_m,
            reason="No active arm joints available for inverse kinematics.",
        )

    # Upfront geometric reach check from shoulder pivot
    base_origin = np.array(
        rcd.joints[0].origin_xyz if rcd.joints else [0.0, 0.0, 0.0], dtype=float
    )
    pan_joint = rcd.joint_by_name("shoulder_pan")
    lift_joint = rcd.joint_by_name("shoulder_lift")
    if pan_joint and lift_joint:
        bx, by, bz = pan_joint.origin_xyz
        pan_rad = math.atan2(target[1] - by, target[0] - bx)
        lx, _, lz = lift_joint.origin_xyz
        shoulder_pivot = np.array(
            [bx + lx * math.cos(pan_rad), by + lx * math.sin(pan_rad), bz + lz], dtype=float
        )
    else:
        shoulder_pivot = base_origin
        pan_rad = math.atan2(target[1], target[0])

    dist_from_shoulder = float(np.linalg.norm(target - shoulder_pivot))
    if rcd.safety.max_reach_m is not None and dist_from_shoulder > rcd.safety.max_reach_m:
        return IKResult(
            reachable=False,
            target_xyz=[round(float(x), 4) for x in target],
            achieved_xyz=fk0.link_positions[ee_name],
            residual_mm=round((dist_from_shoulder - rcd.safety.max_reach_m) * 1000.0, 1),
            distance_from_shoulder_m=round(dist_from_shoulder, 4),
            max_reach_m=rcd.safety.max_reach_m,
            reason=(
                f"Target is {dist_from_shoulder * 1000:.0f}mm from shoulder pivot, exceeding "
                f"{rcd.name} max reach of {rcd.safety.max_reach_m * 1000:.0f}mm. "
                "Base is stationary (no locomotion)."
            ),
        )

    if rcd.safety.enforce_table_clearance and target[2] < rcd.safety.table_min_z_m:
        return IKResult(
            reachable=False,
            target_xyz=[round(float(x), 4) for x in target],
            achieved_xyz=fk0.link_positions[ee_name],
            residual_mm=round((rcd.safety.table_min_z_m - target[2]) * 1000.0, 1),
            distance_from_shoulder_m=round(dist_from_shoulder, 4),
            max_reach_m=rcd.safety.max_reach_m,
            reason=(
                f"Target height z={target[2]*1000:.0f}mm penetrates tabletop collision floor "
                f"(min z={rcd.safety.table_min_z_m*1000:.0f}mm)."
            ),
        )

    # Multi-seed DLS IK so we cleanly avoid local minima
    seeds: list[dict[str, float]] = []
    seed_aim = dict(rcd.home_pose_dict())
    if pan_joint and pan_joint.name not in disabled:
        seed_aim[pan_joint.name] = max(
            pan_joint.safe_min_deg, min(pan_joint.safe_max_deg, math.degrees(pan_rad))
        )
    if lift_joint and lift_joint.name not in disabled:
        seed_aim[lift_joint.name] = 28.0
    seeds.append(seed_aim)

    seed_mid = dict(seed_aim)
    if rcd.joint_by_name("elbow_flex") and "elbow_flex" not in disabled:
        seed_mid["elbow_flex"] = 48.0
    if rcd.joint_by_name("wrist_flex") and "wrist_flex" not in disabled:
        seed_mid["wrist_flex"] = 42.0
    seeds.append(seed_mid)

    seed_high = dict(seed_aim)
    if lift_joint and lift_joint.name not in disabled:
        seed_high[lift_joint.name] = 45.0
    if rcd.joint_by_name("elbow_flex") and "elbow_flex" not in disabled:
        seed_high["elbow_flex"] = 30.0
    if rcd.joint_by_name("wrist_flex") and "wrist_flex" not in disabled:
        seed_high["wrist_flex"] = 55.0
    seeds.append(seed_high)

    seeds.append(dict(base_angles))

    eps_deg = 0.5
    lam = 0.004
    best_angles = dict(base_angles)
    best_err = 999.0
    best_fk = fk0

    # Keep gripper open/current while solving arm IK
    for seed in seeds:
        cand = dict(base_angles)
        for j in arm_joints:
            cand[j.name] = max(j.safe_min_deg, min(j.safe_max_deg, float(seed.get(j.name, j.home_deg))))
        for _ in range(max_iters):
            fk = compute_fk(rcd, cand)
            pos = np.array(fk.link_positions[ee_name], dtype=float)
            err_vec = target - pos
            err_norm = float(np.linalg.norm(err_vec))
            if err_norm < best_err:
                best_err = err_norm
                best_angles = dict(cand)
                best_fk = fk
            if err_norm < 0.002:
                break

            # Numerical Jacobian (3 x N) in meters/degree
            J = np.zeros((3, len(arm_joints)), dtype=float)
            for idx, j in enumerate(arm_joints):
                perturbed = dict(cand)
                perturbed[j.name] = min(j.safe_max_deg, cand[j.name] + eps_deg)
                actual_eps = perturbed[j.name] - cand[j.name]
                if abs(actual_eps) < 1e-4:
                    perturbed[j.name] = max(j.safe_min_deg, cand[j.name] - eps_deg)
                    actual_eps = perturbed[j.name] - cand[j.name]
                if abs(actual_eps) < 1e-4:
                    continue
                p_pert = np.array(compute_fk(rcd, perturbed).link_positions[ee_name], dtype=float)
                J[:, idx] = (p_pert - pos) / actual_eps

            # Damped least squares step (properly scaled for meters/deg Jacobian)
            JJT = J @ J.T + (lam * lam) * np.eye(3)
            dq = J.T @ np.linalg.solve(JJT, err_vec)
            max_step = float(np.max(np.abs(dq))) if len(dq) else 0.0
            if max_step > 15.0:
                dq *= 15.0 / max_step

            for idx, j in enumerate(arm_joints):
                cand[j.name] = max(j.safe_min_deg, min(j.safe_max_deg, cand[j.name] + float(dq[idx])))

        if best_err < 0.003:
            break

    rounded = {k: round(float(v), 1) for k, v in best_angles.items()}
    achieved = best_fk.link_positions[ee_name]
    clearance_mm = round((best_fk.min_link_z_m - rcd.safety.table_min_z_m) * 1000.0, 1)
    residual_mm = round(best_err * 1000.0, 1)
    reachable = residual_mm <= 22.0
    reason = (
        f"IK converged (residual {residual_mm:.1f}mm, clearance {clearance_mm:+.1f}mm above table floor)."
        if reachable
        else (
            f"Target could not be reached cleanly within joint limits (best residual {residual_mm:.1f}mm, "
            f"distance {dist_from_shoulder*1000:.0f}mm)."
        )
    )
    return IKResult(
        reachable=reachable,
        target_xyz=[round(float(x), 4) for x in target],
        achieved_xyz=achieved,
        residual_mm=residual_mm,
        distance_from_shoulder_m=round(dist_from_shoulder, 4),
        max_reach_m=rcd.safety.max_reach_m,
        angles_deg=rounded,
        table_clearance_mm=clearance_mm,
        reason=reason,
    )


def _auto_stabilize_pose(
    rcd: RobotCapabilityDescriptor,
    desired: dict[str, float],
    disabled_joints: set[str],
    current_angles: dict[str, float],
) -> dict[str, float]:
    """Clamp bounds, lift out of table collisions, and counterbalance CoM toward home."""
    home = rcd.home_pose_dict()
    pose = dict(home)
    for j in rcd.actuated_joints:
        if j.name in disabled_joints:
            pose[j.name] = float(current_angles.get(j.name, j.home_deg))
        elif j.name in desired:
            pose[j.name] = round(max(j.safe_min_deg, min(j.safe_max_deg, float(desired[j.name]))), 1)

    # Tabletop collision auto-recovery for manipulator arms
    if rcd.safety.enforce_table_clearance:
        safe_z = float(rcd.safety.table_min_z_m) + 0.015
        if compute_fk(rcd, pose).min_link_z_m < safe_z:
            for alpha in [i / 20.0 for i in range(1, 21)]:
                cand = dict(pose)
                for j in rcd.actuated_joints:
                    if j.name not in disabled_joints and j.group == "arm":
                        cand[j.name] = round(pose[j.name] * (1.0 - alpha) + home[j.name] * alpha, 1)
                if compute_fk(rcd, cand).min_link_z_m >= safe_z:
                    pose = cand
                    break

    if not rcd.safety.require_balance_check:
        return pose

    target_margin = float(rcd.safety.min_com_margin_mm) + 2.0
    if compute_fk(rcd, pose).com_margin_mm >= target_margin:
        return pose

    leg_joints = [
        j.name for j in rcd.actuated_joints
        if ("leg" in j.group or "hip" in j.name or "knee" in j.name or "ankle" in j.name)
        and j.name not in disabled_joints
    ]
    for alpha in [i / 20.0 for i in range(1, 21)]:
        cand = dict(pose)
        for jn in leg_joints:
            cand[jn] = round(pose[jn] * (1.0 - alpha) + home[jn] * alpha, 1)
        if compute_fk(rcd, cand).com_margin_mm >= target_margin:
            return cand

    for alpha in [i / 20.0 for i in range(1, 21)]:
        cand = dict(pose)
        for j in rcd.actuated_joints:
            if j.name not in disabled_joints:
                cand[j.name] = round(pose[j.name] * (1.0 - alpha) + home[j.name] * alpha, 1)
        if compute_fk(rcd, cand).com_margin_mm >= target_margin:
            return cand

    return home


def validate_pose(
    rcd: RobotCapabilityDescriptor,
    target_angles: dict[str, float],
    current_angles: Optional[dict[str, float]] = None,
    duration_ms: int = 600,
    battery_pct: float = 100.0,
    charging: bool = False,
    disabled_joints: Optional[set[str]] = None,
) -> ValidationReport:
    """Validate a candidate pose against limits, slew, battery, balance & table floor."""
    disabled = disabled_joints or set()
    home = rcd.home_pose_dict()
    curr = dict(home)
    if current_angles:
        curr.update({k: float(v) for k, v in current_angles.items()})

    merged = dict(curr)
    violations: list[ConstraintViolation] = []
    warnings: list[str] = []

    actuated_names = {j.name: j for j in rcd.actuated_joints}
    for jname, raw_val in target_angles.items():
        if jname not in actuated_names:
            violations.append(
                ConstraintViolation(
                    kind="unknown_joint",
                    joint=jname,
                    message=f"Unknown or non-actuated joint '{jname}' for {rcd.name}.",
                )
            )
            continue
        spec = actuated_names[jname]
        val = float(raw_val)
        if jname in disabled and abs(val - curr.get(jname, spec.home_deg)) > 1.0:
            violations.append(
                ConstraintViolation(
                    kind="faulted_joint",
                    joint=jname,
                    message=f"Joint '{jname}' (ID {spec.hardware_id}) is faulted/offline and cannot move.",
                    value=val,
                )
            )
            continue
        if val < spec.safe_min_deg or val > spec.safe_max_deg:
            violations.append(
                ConstraintViolation(
                    kind="joint_limit",
                    joint=jname,
                    message=(
                        f"Joint '{jname}' target {val:.1f}{spec.unit} violates safe envelope "
                        f"[{spec.safe_min_deg:.1f}, {spec.safe_max_deg:.1f}]{spec.unit}."
                    ),
                    value=val,
                    limit=spec.safe_max_deg if val > spec.safe_max_deg else spec.safe_min_deg,
                )
            )
        merged[jname] = val

    if duration_ms < rcd.safety.min_travel_ms:
        violations.append(
            ConstraintViolation(
                kind="duration_too_short",
                message=(
                    f"Travel duration {duration_ms}ms is faster than minimum safe "
                    f"{rcd.safety.min_travel_ms}ms."
                ),
                value=float(duration_ms),
                limit=float(rcd.safety.min_travel_ms),
            )
        )
    else:
        dt_s = max(0.05, duration_ms / 1000.0)
        for jname, val in target_angles.items():
            if jname not in actuated_names:
                continue
            spec = actuated_names[jname]
            delta = abs(float(val) - curr.get(jname, spec.home_deg))
            speed = delta / dt_s
            if delta > rcd.safety.max_joint_step_deg and duration_ms < 500:
                warnings.append(
                    f"Large step ({delta:.0f}{spec.unit}) on '{jname}'; consider slower duration_ms."
                )
            if speed > spec.max_speed_deg_s * 1.45 and delta > 18.0:
                violations.append(
                    ConstraintViolation(
                        kind="slew_rate",
                        joint=jname,
                        message=(
                            f"Joint '{jname}' speed {speed:.0f}{spec.unit}/s exceeds safe limit "
                            f"{spec.max_speed_deg_s:.0f}{spec.unit}/s."
                        ),
                        value=round(speed, 1),
                        limit=spec.max_speed_deg_s,
                    )
                )

    if not charging and battery_pct <= rcd.safety.min_battery_pct:
        violations.append(
            ConstraintViolation(
                kind="low_battery",
                message=(
                    f"Power bus at {battery_pct:.0f}% (<= {rcd.safety.min_battery_pct:.0f}% cutoff). "
                    "Motion locked to protect servos."
                ),
                value=battery_pct,
                limit=rcd.safety.min_battery_pct,
            )
        )

    fk = compute_fk(rcd, merged)
    if rcd.safety.require_balance_check and not fk.is_balanced:
        violations.append(
            ConstraintViolation(
                kind="balance_unstable",
                message=(
                    f"Predicted CoM margin is {fk.com_margin_mm:.1f}mm (minimum safe "
                    f"+{rcd.safety.min_com_margin_mm:.1f}mm). Robot would likely tip over!"
                ),
                value=fk.com_margin_mm,
                limit=rcd.safety.min_com_margin_mm,
            )
        )

    # Table-surface collision guard for manipulator arms
    if rcd.safety.enforce_table_clearance and fk.min_link_z_m < rcd.safety.table_min_z_m:
        violations.append(
            ConstraintViolation(
                kind="table_collision",
                message=(
                    f"Arm link dips to z={fk.min_link_z_m * 1000:.1f}mm, colliding with the tabletop "
                    f"safety floor (min z={rcd.safety.table_min_z_m * 1000:.1f}mm)!"
                ),
                value=round(fk.min_link_z_m * 1000.0, 1),
                limit=round(rcd.safety.table_min_z_m * 1000.0, 1),
            )
        )

    if rcd.morphology == "bipedal_humanoid" and "torso" in fk.link_positions:
        tx, ty, tz = fk.link_positions["torso"]
        for hand in ("r_forearm", "l_forearm"):
            if hand in fk.link_positions:
                hx, hy, hz = fk.link_positions[hand]
                dist_xy = math.hypot(hx - tx, hy - ty)
                if abs(hz - tz) < 0.055 and dist_xy < 0.042:
                    violations.append(
                        ConstraintViolation(
                            kind="self_collision",
                            joint=hand,
                            message=(
                                f"End-effector '{hand}' intrudes inside torso collision envelope "
                                f"({dist_xy*1000:.0f}mm)."
                            ),
                            value=round(dist_xy * 1000.0, 1),
                            limit=42.0,
                        )
                    )

    suggested: Optional[dict[str, float]] = None
    has_fixable = any(
        v.kind in ("joint_limit", "balance_unstable", "faulted_joint", "self_collision", "table_collision")
        for v in violations
    )
    if has_fixable:
        suggested = _auto_stabilize_pose(rcd, merged, disabled, curr)

    return ValidationReport(
        valid=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        fk=fk,
        suggested_safe_pose=suggested,
    )
