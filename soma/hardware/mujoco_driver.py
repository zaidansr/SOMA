"""Real MuJoCo rigid-body physics driver for the official LeRobot SO-101 CAD model.

Runs ALL MuJoCo simulation stepping and offscreen OpenGL rendering on a single
dedicated ThreadPoolExecutor(max_workers=1) so Windows WGL context thread-affinity
always remains valid. Exposes exact mj_forward FK, exact mj_jacSite DLS IK,
friction-driven two-finger grasping, live PNG and JPEG cameras (`sim_overview`,
`sim_wrist`, `sim_top`), and Feetech STS3215 wire-bus logging.
"""

from __future__ import annotations

import asyncio
import atexit
import io
import logging
import math
import random
import sys
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from ..game import _classify_zone
from ..kinematics import FKResult, IKResult, Segment3D
from ..schema import RobotCapabilityDescriptor, WorkspaceObjectSpec
from .base import DriverTelemetry, RobotDriver
from .camera_fallback import render_synthetic_camera_png
from .feetech_protocol import (
    BROADCAST_ID as FEETECH_BROADCAST,
    INST_SYNC_WRITE as FEETECH_SYNC_WRITE,
    INST_WRITE as FEETECH_WRITE,
    cmd_sync_write_positions,
    cmd_write_torque_enable,
    deg_to_ticks,
)

logger = logging.getLogger("soma.hardware.mujoco")

SO101_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
SO101_ARM_JOINTS = SO101_JOINT_NAMES[:5]
AVAILABLE_CAMERAS = ["sim_overview", "sim_wrist", "sim_top"]

_live_drivers: weakref.WeakSet[MujocoSO101Driver] = weakref.WeakSet()


def _close_live_drivers() -> None:
    if sys.is_finalizing():
        return
    for driver in list(_live_drivers):
        driver.close()


# WGL must be released before ThreadPoolExecutor joins the GL thread at exit.
# CPython runs threading exit callbacks in reverse registration order.
getattr(threading, "_register_atexit", atexit.register)(_close_live_drivers)

_SO101_SCENE_DIR = (
    Path(__file__).resolve().parent.parent.parent / "robots" / "mujoco" / "so101"
)
ENV_SCENES: dict[str, Path] = {
    "block_transfer": _SO101_SCENE_DIR / "soma_block_transfer.xml",
    "tabletop_blocks": _SO101_SCENE_DIR / "soma_so101_scene.xml",
    "marble_sort": _SO101_SCENE_DIR / "soma_so101_marble_game.xml",
}
_MARBLE_DEFAULT_SLOTS: tuple[tuple[float, float], ...] = (
    (0.210, 0.023),
    (0.245, 0.023),
    (0.280, 0.023),
    (0.210, -0.023),
    (0.245, -0.023),
    (0.280, -0.023),
)


def scene_path_for_env(env_id: str) -> Path:
    if env_id not in ENV_SCENES:
        raise ValueError(
            f"Unknown MuJoCo env_id '{env_id}'. Supported: {sorted(ENV_SCENES)}"
        )
    return ENV_SCENES[env_id]


def default_so101_scene_path() -> Path:
    return scene_path_for_env("tabletop_blocks")


def mujoco_available() -> bool:
    try:
        import mujoco  # noqa: F401

        return default_so101_scene_path().exists()
    except ImportError:
        return False


class MujocoSO101Driver(RobotDriver):
    """Real MuJoCo 3D rigid-body simulator driving the official SO-101 CAD meshes."""

    def __init__(
        self,
        rcd: RobotCapabilityDescriptor,
        env_id: str = "tabletop_blocks",
        initial_objects: Optional[list[WorkspaceObjectSpec]] = None,
        scene_path: Optional[Path] = None,
    ):
        super().__init__(rcd)
        import mujoco

        self._mj = mujoco
        self.env_id = env_id
        self._scene_path = scene_path or scene_path_for_env(env_id)
        if not self._scene_path.exists():
            raise FileNotFoundError(f"SO-101 MuJoCo scene not found: {self._scene_path}")

        if initial_objects is not None:
            self.workspace_objects = [
                obj.model_copy(deep=True) for obj in initial_objects
            ]
        self._initial_objects: list[WorkspaceObjectSpec] = [
            obj.model_copy(deep=True) for obj in self.workspace_objects
        ]

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-gl")
        self._renderer = None
        self._render_size: tuple[int, int] = (1600, 900)
        self._render_pixels: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._camera_frames: OrderedDict[tuple[str, int, int, str, int, bool, int], bytes] = OrderedDict()
        self._gl_failed = False
        self.sim_seq: int = 1

        self.model = mujoco.MjModel.from_xml_path(str(self._scene_path))
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)

        self._jnt_qpos: dict[str, int] = {}
        self._jnt_dof: dict[str, int] = {}
        self._act_id: dict[str, int] = {}
        for jn in SO101_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            self._jnt_qpos[jn] = int(self.model.jnt_qposadr[jid])
            self._jnt_dof[jn] = int(self.model.jnt_dofadr[jid])
            self._act_id[jn] = int(aid)

        self._tcp_site_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        )
        self._body_ids = {
            name: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            for name in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
        }

        self._dynamic_obj_ids: set[str] = set()
        self._obj_body_ids: dict[str, int] = {}
        self._freejoint_qpos: dict[str, int] = {}
        self._bin_body_ids: dict[str, int] = {}
        self.friction_grip = True
        self._pads = tuple(self.model.geom(name).id for name in ("fixed_pad", "moving_pad"))
        # Fixed finger clearance for the vertical approach.
        self.model.site_pos[self._tcp_site_id] = [0.0095 if env_id == "marble_sort" else 0.014, -0.0002, -0.097]
        # Current-limited jaw servo. Avoid forcing the mesh through the ball.
        actuator = self._act_id["gripper"]
        self.model.actuator_forcerange[actuator] = [-0.35, 0.35]
        self.model.actuator_gainprm[actuator, 0] = 12
        self.model.actuator_biasprm[actuator, 1:3] = [-12, -0.10]
        dof = self._jnt_dof["gripper"]
        self.model.dof_armature[dof] = 0.0005
        self.model.dof_damping[dof] = 0.03
        self.model.dof_frictionloss[dof] = 0.008

        # Dynamically discover all freejoint objects and static target bins/boxes
        for obj in self.workspace_objects:
            bid = self._register_body_if_present(obj.id)
            if bid >= 0 and obj.shape == "bin" and obj.id != "marble_tray":
                self._bin_body_ids[obj.id] = bid

        self._held_obj: Optional[str] = None

        self._telemetry = DriverTelemetry(
            connected=True,
            mode="mujoco",
            transport="mujoco_physics",
            address=f"mujoco://{self._scene_path.name}",
            battery_mv=7400,
            battery_pct=96.0,
            charging=False,
            servos_powered=True,
            leds_on=True,
            fw_version=f"mujoco-{mujoco.__version__}",
            hw_version="so101-cad-stl",
            hardware_armed=False,
            extra={"contacts": 0, "sim_time_s": 0.0, "env_id": self.env_id, "servos": {}},
        )
        self._closed = False
        self._reset_sim(randomize=False)
        _live_drivers.add(self)

    def _register_body_if_present(self, obj_id: str) -> int:
        mj = self._mj
        bid = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, obj_id))
        if bid < 0:
            return -1
        self._obj_body_ids[obj_id] = bid
        jnum = int(self.model.body_jntnum[bid])
        if jnum > 0:
            jadr = int(self.model.body_jntadr[bid])
            for offset in range(jnum):
                jid = jadr + offset
                if int(self.model.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_FREE):
                    self._dynamic_obj_ids.add(obj_id)
                    self._freejoint_qpos[obj_id] = int(self.model.jnt_qposadr[jid])
                    break
        return bid

    def _sample_marble_xy(self, count: int) -> list[tuple[float, float]]:
        # Leave room for open fingers between rows and along the tray walls.
        slots = [(x + random.uniform(-0.001, 0.001), y + random.uniform(-0.002, 0.002))
                 for x, y in _MARBLE_DEFAULT_SLOTS]
        random.shuffle(slots)
        return slots[:count]

    def _reset_sync(self, randomize: bool = False) -> None:
        self._reset_sim(randomize)
        self.sim_seq += 1

    def _reset_sim(self, randomize: bool) -> None:
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.workspace_objects = [
            obj.model_copy(deep=True) for obj in self._initial_objects
        ]
        self._held_obj = None

        if randomize and self.env_id == "marble_sort":
            marble_ids = sorted(
                oid for oid in self._dynamic_obj_ids if oid in self._freejoint_qpos
            )
            coords = self._sample_marble_xy(len(marble_ids))
            for oid, (mx, my) in zip(marble_ids, coords):
                qadr = self._freejoint_qpos[oid]
                self.data.qpos[qadr : qadr + 3] = [mx, my, 0.019]
                self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        home = self.rcd.home_pose_dict()
        for jn, deg in home.items():
            if jn in self._jnt_qpos:
                rad = math.radians(float(deg))
                self.data.qpos[self._jnt_qpos[jn]] = rad
                self.data.ctrl[self._act_id[jn]] = rad
        for _ in range(120):
            mj.mj_step(self.model, self.data)
        self._sync_state_from_sim()

    def _pinched_object(self) -> Optional[str]:
        # Observation only. The weaker pad sets the available pinch force.
        loads = {pad: {} for pad in self._pads}
        force = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            for pad, other in (contact.geom, contact.geom[::-1]):
                if pad not in loads:
                    continue
                body = self.model.geom_bodyid[other]
                self._mj.mj_contactForce(self.model, self.data, i, force)
                loads[pad][body] = loads[pad].get(body, 0.0) + force[0]
        self._pinch_force = 0.0
        held = None
        for oid in self._dynamic_obj_ids:
            body = self._obj_body_ids[oid]
            load = min(side.get(body, 0.0) for side in loads.values())
            if load > max(0.01, self._pinch_force):
                self._pinch_force = float(load)
                held = oid
        return held

    def _sync_state_from_sim(self) -> None:
        self._held_obj = self._pinched_object()
        for jn in SO101_JOINT_NAMES:
            self._angles[jn] = round(math.degrees(float(self.data.qpos[self._jnt_qpos[jn]])), 2)
        for obj in self.workspace_objects:
            bid = self._obj_body_ids.get(obj.id)
            if bid is not None and bid >= 0 and obj.id in self._dynamic_obj_ids:
                pos = self.data.xpos[bid]
                obj.position_xyz = [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)]
            obj.held = obj.id == self._held_obj

        self._telemetry.extra["contacts"] = int(self.data.ncon)
        self._telemetry.extra["sim_time_s"] = round(float(self.data.time), 3)
        servos: dict[str, Any] = {}
        for idx, jn in enumerate(SO101_JOINT_NAMES, start=1):
            ang = self._angles[jn]
            force_nm = float(self.data.actuator_force[self._act_id[jn]])
            servos[jn] = {
                "id": idx,
                "angle_deg": round(ang, 1),
                "ticks": deg_to_ticks(ang),
                "torque_nm": round(force_nm, 3),
                "load_pct": round(min(100.0, abs(force_nm) / self.model.actuator_forcerange[self._act_id[jn], 1] * 100.0), 1),
                "temp_c": round(29.0 + min(22.0, abs(force_nm) * 4.0), 1),
                "voltage_v": 7.4,
            }
        self._telemetry.extra["servos"] = servos

    def _build_fk_from_data(self, d) -> FKResult:
        chain = [
            ("base", "shoulder", "torso", 0.030, "#1e293b"),
            ("shoulder", "upper_arm", "limb", 0.024, "#facc15"),
            ("upper_arm", "lower_arm", "limb", 0.022, "#facc15"),
            ("lower_arm", "wrist", "limb", 0.020, "#1e293b"),
            ("wrist", "gripper", "gripper", 0.020, "#eab308"),
            ("gripper", "moving_jaw_so101_v1", "gripper", 0.012, "#1e293b"),
        ]
        link_pos = {name: [round(float(x), 5) for x in d.xpos[bid]] for name, bid in self._body_ids.items()}
        tcp = [round(float(x), 5) for x in d.site_xpos[self._tcp_site_id]]
        link_pos["gripper_tcp"] = tcp

        segments: list[Segment3D] = []
        for parent, child, role, radius, col in chain:
            segments.append(
                Segment3D(
                    parent=parent,
                    child=child,
                    start_xyz=link_pos[parent],
                    end_xyz=link_pos[child],
                    role=role,
                    radius_m=radius,
                    color_hint=col,
                )
            )
        segments.append(
            Segment3D(
                parent="gripper",
                child="gripper_tcp",
                start_xyz=link_pos["gripper"],
                end_xyz=tcp,
                role="end_effector",
                radius_m=0.010,
                color_hint="#22d3ee",
            )
        )

        # Compute minimum non-base link Z including TCP
        min_z = min(
            link_pos[k][2]
            for k in ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1", "gripper_tcp")
        )
        piv = link_pos["upper_arm"]
        reach = math.sqrt((tcp[0] - piv[0]) ** 2 + (tcp[1] - piv[1]) ** 2 + (tcp[2] - piv[2]) ** 2)

        return FKResult(
            link_positions=link_pos,
            joint_positions={
                "shoulder_pan": link_pos["shoulder"],
                "shoulder_lift": link_pos["upper_arm"],
                "elbow_flex": link_pos["lower_arm"],
                "wrist_flex": link_pos["wrist"],
                "wrist_roll": link_pos["gripper"],
                "gripper": link_pos["moving_jaw_so101_v1"],
            },
            segments=segments,
            end_effectors={"gripper_tcp": tcp},
            foot_polygons_world=[[[-0.07, -0.07, 0.0], [0.07, -0.07, 0.0], [0.07, 0.07, 0.0], [-0.07, 0.07, 0.0]]],
            com_xyz=[round(float(x), 5) for x in d.subtree_com[self._body_ids["base"]]],
            support_polygon_xy=[[-0.07, -0.07], [0.07, -0.07], [0.07, 0.07], [-0.07, 0.07]],
            com_margin_mm=50.0,
            is_balanced=True,
            height_m=round(max(p[2] for p in link_pos.values()) + 0.02, 4),
            tcp_xyz=tcp,
            tcp_reach_m=round(reach, 4),
            min_link_z_m=round(min_z, 4),
        )

    def compute_exact_fk(self, angles_deg: dict[str, float]) -> FKResult:
        """Fast scratch-buffer MuJoCo FK without disturbing live simulation state."""
        mj = self._mj
        self._ik_data.qpos[:] = self.data.qpos[:]
        for jn in SO101_JOINT_NAMES:
            if jn in angles_deg:
                self._ik_data.qpos[self._jnt_qpos[jn]] = math.radians(float(angles_deg[jn]))
        mj.mj_forward(self.model, self._ik_data)
        return self._build_fk_from_data(self._ik_data)

    def solve_exact_ik(
        self,
        target_xyz: list[float],
        current_angles: Optional[dict[str, float]] = None,
        disabled_joints: Optional[set[str]] = None,
        max_iters: int = 120,
    ) -> IKResult:
        """Exact MuJoCo analytic Jacobian (`mj_jacSite`) DLS 3D IK solver."""
        mj = self._mj
        disabled = disabled_joints or set()
        target = np.array([float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])], dtype=float)
        base_ang = dict(self.rcd.home_pose_dict())
        if current_angles:
            base_ang.update({k: float(v) for k, v in current_angles.items()})

        arm_joints = [j for j in SO101_ARM_JOINTS if j not in disabled]
        if not arm_joints:
            return IKResult(
                reachable=False,
                target_xyz=target.tolist(),
                achieved_xyz=[0.0, 0.0, 0.0],
                residual_mm=999.0,
                distance_from_shoulder_m=0.0,
                max_reach_m=self.rcd.safety.max_reach_m,
                reason="No active arm joints available for MuJoCo IK.",
            )

        pan_rad = math.atan2(-target[1], max(0.01, target[0] - 0.0388))
        shoulder_pivot = np.array([0.0388 + 0.030 * math.cos(pan_rad), -0.030 * math.sin(pan_rad), 0.1166])
        dist = float(np.linalg.norm(target - shoulder_pivot))
        if self.rcd.safety.max_reach_m is not None and dist > self.rcd.safety.max_reach_m:
            return IKResult(
                reachable=False,
                target_xyz=[round(float(x), 4) for x in target],
                achieved_xyz=self.compute_exact_fk(base_ang).tcp_xyz or [0.0, 0.0, 0.0],
                residual_mm=round((dist - self.rcd.safety.max_reach_m) * 1000.0, 1),
                distance_from_shoulder_m=round(dist, 4),
                max_reach_m=self.rcd.safety.max_reach_m,
                reason=(
                    f"Target is {dist * 1000:.0f}mm from shoulder pivot, exceeding "
                    f"{self.rcd.name} max reach of {self.rcd.safety.max_reach_m * 1000:.0f}mm. "
                    "Base is stationary (no locomotion)."
                ),
            )

        if self.rcd.safety.enforce_table_clearance and target[2] < self.rcd.safety.table_min_z_m:
            return IKResult(
                reachable=False,
                target_xyz=[round(float(x), 4) for x in target],
                achieved_xyz=self.compute_exact_fk(base_ang).tcp_xyz or [0.0, 0.0, 0.0],
                residual_mm=round((self.rcd.safety.table_min_z_m - target[2]) * 1000.0, 1),
                distance_from_shoulder_m=round(dist, 4),
                max_reach_m=self.rcd.safety.max_reach_m,
                reason=(
                    f"Target z={target[2]*1000:.0f}mm penetrates tabletop floor "
                    f"(min z={self.rcd.safety.table_min_z_m*1000:.0f}mm)."
                ),
            )

        dof_indices = [self._jnt_dof[j] for j in arm_joints]
        q_indices = [self._jnt_qpos[j] for j in arm_joints]
        limits = [
            (
                math.radians(self.rcd.joint_by_name(j).safe_min_deg),
                math.radians(self.rcd.joint_by_name(j).safe_max_deg),
            )
            for j in arm_joints
        ]

        seeds_deg = [
            {**base_ang, "shoulder_pan": math.degrees(pan_rad), "shoulder_lift": -10.0, "elbow_flex": 35.0, "wrist_flex": 65.0},
            {**base_ang, "shoulder_pan": math.degrees(pan_rad), "shoulder_lift": 10.0, "elbow_flex": 15.0, "wrist_flex": 60.0},
            {**base_ang, "shoulder_pan": math.degrees(pan_rad), "shoulder_lift": -35.0, "elbow_flex": 50.0, "wrist_flex": 55.0},
            dict(base_ang),
        ]

        jacp = np.zeros((3, self.model.nv), dtype=float)
        lam = 0.025
        best_err = 999.0
        best_deg = dict(base_ang)
        best_tcp = [0.0, 0.0, 0.0]
        best_min_z = 0.0

        for seed in seeds_deg:
            self._ik_data.qpos[:] = self.data.qpos[:]
            for jn in SO101_JOINT_NAMES:
                self._ik_data.qpos[self._jnt_qpos[jn]] = math.radians(float(seed.get(jn, 0.0)))
            for idx, qi in enumerate(q_indices):
                lo, hi = limits[idx]
                self._ik_data.qpos[qi] = float(np.clip(self._ik_data.qpos[qi], lo, hi))

            for _ in range(max_iters):
                mj.mj_forward(self.model, self._ik_data)
                pos = self._ik_data.site_xpos[self._tcp_site_id].copy()
                err = target - pos
                enorm = float(np.linalg.norm(err))
                if enorm < best_err:
                    best_err = enorm
                    best_tcp = [round(float(x), 4) for x in pos]
                    best_deg = {
                        jn: round(math.degrees(float(self._ik_data.qpos[self._jnt_qpos[jn]])), 2)
                        for jn in SO101_JOINT_NAMES
                    }
                    best_min_z = self._build_fk_from_data(self._ik_data).min_link_z_m
                if enorm < 0.0001:
                    break

                mj.mj_jacSite(self.model, self._ik_data, jacp, None, self._tcp_site_id)
                J = jacp[:, dof_indices]
                dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(3), err)
                step_max = float(np.max(np.abs(dq))) if len(dq) else 0.0
                if step_max > 0.22:
                    dq *= 0.22 / step_max
                for idx, qi in enumerate(q_indices):
                    lo, hi = limits[idx]
                    self._ik_data.qpos[qi] = float(np.clip(self._ik_data.qpos[qi] + dq[idx], lo, hi))
            if best_err < 0.003:
                break

        res_mm = round(best_err * 1000.0, 1)
        clr_mm = round((best_min_z - self.rcd.safety.table_min_z_m) * 1000.0, 1)
        reachable = res_mm <= 22.0
        reason = (
            f"MuJoCo IK converged (residual {res_mm:.1f}mm, clearance {clr_mm:+.1f}mm)."
            if reachable
            else f"MuJoCo IK could not reach target cleanly (residual {res_mm:.1f}mm, dist {dist*1000:.0f}mm)."
        )
        return IKResult(
            reachable=reachable,
            target_xyz=[round(float(x), 4) for x in target],
            achieved_xyz=best_tcp,
            residual_mm=res_mm,
            distance_from_shoulder_m=round(dist, 4),
            max_reach_m=self.rcd.safety.max_reach_m,
            angles_deg=best_deg,
            table_clearance_mm=clr_mm,
            reason=reason,
        )

    def _step_to_ctrl_sync(self, targets_deg: dict[str, float], duration_ms: int) -> None:
        mj = self._mj
        for jn, deg in targets_deg.items():
            if jn in self._act_id:
                self.data.ctrl[self._act_id[jn]] = math.radians(float(deg))
        n_steps = max(1, round(duration_ms / (1000 * self.model.opt.timestep)))
        mj.mj_step(self.model, self.data, nstep=n_steps)
        mj.mj_forward(self.model, self.data)
        self._sync_state_from_sim()
        self.sim_seq += 1

    def _read_camera_pixels(self, cam: str, width: int, height: int, fast: bool) -> np.ndarray:
        mj = self._mj
        max_width, max_height = self._render_size
        if self._renderer is None or width > max_width or height > max_height:
            self._close_renderer()
            max_width, max_height = max(max_width, width), max(max_height, height)
            framebuffer = self.model.vis.global_
            framebuffer.offwidth = max(framebuffer.offwidth, max_width)
            framebuffer.offheight = max(framebuffer.offheight, max_height)
            self._renderer = mj.Renderer(self.model, height=max_height, width=max_width)
            self._render_size = (max_width, max_height)

        size = (width, height)
        pixels = self._render_pixels.get(size)
        if pixels is None:
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            self._render_pixels[size] = pixels
            if len(self._render_pixels) > 4:
                self._render_pixels.popitem(last=False)
        else:
            self._render_pixels.move_to_end(size)

        renderer = self._renderer
        renderer.update_scene(self.data, camera=cam)
        # Preserve the whole workbench in narrow Studio viewports. Never
        # change the calibrated overhead camera used by vision.
        if cam == "sim_overview" and width < 0.8 * height:
            for eye in renderer._scene.camera:
                eye.frustum_top *= 0.8 * height / width
                eye.frustum_bottom *= 0.8 * height / width
        if renderer._gl_context:
            renderer._gl_context.make_current()
        viewport = mj.MjrRect(0, 0, width, height)
        flags = renderer._scene.flags
        saved_flags = flags.copy()
        try:
            if fast:
                flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
            mj.mjr_render(viewport, renderer._scene, renderer._mjr_context)
            mj.mjr_readPixels(pixels, None, viewport, renderer._mjr_context)
        finally:
            flags[:] = saved_flags
        return np.flipud(pixels) if renderer._gl_context else pixels

    def _render_sync(
        self, camera_name: str, width: int, height: int, fmt: str, quality: int, fast: bool
    ) -> bytes:
        if self._closed:
            raise RuntimeError("MuJoCo driver is closed")
        if width <= 0 or height <= 0:
            raise ValueError("Camera dimensions must be positive")

        # Simulation changes, cache access and rendering are serialized on the GL worker.
        cam = camera_name if camera_name in AVAILABLE_CAMERAS else "sim_overview"
        key = (cam, width, height, fmt, quality, fast, self.sim_seq)
        cached = self._camera_frames.get(key)
        if cached is not None:
            self._camera_frames.move_to_end(key)
            return cached

        if not self._gl_failed:
            try:
                rgb = self._read_camera_pixels(cam, width, height, fast)
            except Exception as exc:
                logger.warning("MuJoCo OpenGL render failed (%s); falling back to Pillow.", exc)
                self._gl_failed = True
            else:
                buf = io.BytesIO()
                options = {"quality": quality} if fmt == "JPEG" else {"compress_level": 1}
                Image.fromarray(rgb).save(buf, format=fmt, **options)
                frame = buf.getvalue()

        if self._gl_failed:
            fk = self._build_fk_from_data(self.data)
            frame = render_synthetic_camera_png(
                self.rcd, fk, self.get_workspace_objects(), cam, width, height
            )
            if fmt == "JPEG":
                buf = io.BytesIO()
                with Image.open(io.BytesIO(frame)) as image:
                    image.convert("RGB").save(buf, format="JPEG", quality=quality)
                frame = buf.getvalue()

        self._camera_frames[key] = frame
        if len(self._camera_frames) > 16:
            self._camera_frames.popitem(last=False)
        return frame

    async def render_camera_png(
        self, camera_name: str = "sim_overview", width: int = 480, height: int = 360
    ) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._render_sync, camera_name, width, height, "PNG", 0, True
        )

    async def render_camera_jpeg(
        self,
        camera_name: str = "sim_overview",
        width: int = 480,
        height: int = 360,
        quality: int = 82,
        fast: bool = True,
    ) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._render_sync, camera_name, width, height, "JPEG", quality, fast
        )

    def reset_workspace(self, randomize: bool = False) -> None:
        fut = self._executor.submit(self._reset_sync, randomize)
        fut.result(timeout=5.0)

    def update_held_object(self, tcp_xyz: Optional[list[float]]) -> None:
        # MuJoCo contacts alone determine object motion.
        return

    async def connect(self, **kwargs) -> None:
        self._telemetry.connected = True

    async def disconnect(self) -> None:
        self._telemetry.connected = False
        self.close()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True

        def _cleanup():
            try:
                self._close_renderer()
            finally:
                self._camera_frames.clear()
                self._render_pixels.clear()

        try:
            self._executor.submit(_cleanup).result()
        except Exception:
            pass
        try:
            self._executor.shutdown(wait=True)
        except Exception:
            pass
        _live_drivers.discard(self)

    async def set_joints(self, angles: dict[str, float], duration_ms: int = 500) -> dict:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._step_to_ctrl_sync, angles, duration_ms)
        self._telemetry.servos_powered = True
        pairs = [
            (j.hardware_id, self._angles.get(j.name, j.home_deg))
            for j in sorted(self.rcd.actuated_joints, key=lambda x: x.hardware_id)
        ]
        spd = max(180, min(2400, round(600000.0 / max(180, duration_ms))))
        pkt = cmd_sync_write_positions(pairs, speed_ticks=spd)
        self._record_packet(
            "tx",
            "mujoco_sts3215",
            FEETECH_SYNC_WRITE,
            pkt,
            f"[MJ] STS3215 SYNC_WRITE 6ch | ncon={self.data.ncon} t={self.data.time:.2f}s",
            cmd_name="SYNC_WRITE_POS",
        )
        return {"status": "ok", "mode": "mujoco", "angles": self.current_angles}

    async def set_single_joint(self, joint_name: str, angle: float, duration_ms: int = 400) -> dict:
        return await self.set_joints({joint_name: angle}, duration_ms=duration_ms)

    async def set_gripper(self, value: float, tcp_xyz: Optional[list[float]] = None) -> dict:
        mj = self._mj
        target = max(0.0, min(95.0, float(value)))
        closed = target <= 15.0
        grasped_obj: Optional[str] = None
        released_obj: Optional[str] = None
        dropped_in_bin: Optional[str] = None

        def _do_grip():
            nonlocal grasped_obj, released_obj, dropped_in_bin
            self.data.ctrl[self._act_id["gripper"]] = math.radians(target)
            previous = self._held_obj
            mj.mj_step(self.model, self.data, nstep=150 if closed else 200)
            mj.mj_forward(self.model, self.data)
            self._sync_state_from_sim()
            self.sim_seq += 1
            grasped_obj = self._held_obj
            if previous and not self._held_obj:
                released_obj = previous
                pos = self.data.xpos[self._obj_body_ids[previous]]
                if self.env_id == "marble_sort":
                    zone = _classify_zone(*pos)
                    if zone in self._bin_body_ids:
                        dropped_in_bin = zone
                else:
                    for name, body in self._bin_body_ids.items():
                        delta = pos - self.data.xpos[body]
                        half_x = 0.072 if self.env_id == "block_transfer" else 0.040
                        if abs(delta[0]) < half_x and abs(delta[1]) < 0.040 and 0 < delta[2] < 0.032:
                            dropped_in_bin = name

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, _do_grip)
        return {
            "status": "ok",
            "joint": "gripper",
            "value": round(target, 1),
            "unit": "deg",
            "closed": closed,
            "force_n": round(self._pinch_force, 2),
            "grasped_object": grasped_obj,
            "released_object": released_obj,
            "dropped_in_bin": dropped_in_bin,
        }

    async def read_joints(self) -> dict[str, float]:
        self._sync_state_from_sim()
        return self.current_angles

    async def stop(self) -> None:
        self._telemetry.last_action = "stop"
        pkt = cmd_write_torque_enable(FEETECH_BROADCAST, False)
        self._record_packet(
            "tx", "mujoco_sts3215", FEETECH_WRITE, pkt,
            "[MJ] STS3215 BROADCAST TORQUE_DISABLE (ESTOP)",
            cmd_name="TORQUE_DISABLE",
        )

    async def power_off_servos(self) -> None:
        self._telemetry.servos_powered = False
        pkt = cmd_write_torque_enable(FEETECH_BROADCAST, False)
        self._record_packet(
            "tx", "mujoco_sts3215", FEETECH_WRITE, pkt,
            "[MJ] STS3215 TORQUE_DISABLE",
            cmd_name="TORQUE_DISABLE",
        )

    async def play_action(self, name: str) -> dict:
        return {"status": "unsupported", "message": "Use compiled jobs or pick_and_place on SO-101."}

    async def set_leds(self, on: bool) -> None:
        self._telemetry.leds_on = bool(on)

    async def set_volume(self, level: int) -> None:
        self._telemetry.volume = max(0, min(255, int(level)))

    async def read_battery(self) -> dict:
        return {"voltage_mv": 7400, "percent": self._telemetry.battery_pct, "charging": False}

    async def read_sensors(self) -> dict:
        self._sync_state_from_sim()
        return {
            "backend": "mujoco",
            "sim_time_s": self._telemetry.extra.get("sim_time_s", 0.0),
            "contacts": int(self.data.ncon),
            "servos": self._telemetry.extra.get("servos", {}),
            "holding": self._held_obj,
            "objects": self.get_workspace_objects(),
        }

    def get_telemetry(self) -> DriverTelemetry:
        return self._telemetry.model_copy(deep=True)
