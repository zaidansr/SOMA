"""Real MuJoCo 3D driver for the SO-101-themed SOMA 2-WD Lidar Rover."""

from __future__ import annotations

import asyncio
import atexit
import io
import logging
import math
import sys
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from ..schema import RobotCapabilityDescriptor
from .base import DriverTelemetry, RobotDriver
from .camera_fallback import render_synthetic_camera_png
from ..kinematics import compute_fk

logger = logging.getLogger("soma.hardware.mujoco_rover")

ROVER_JOINT_NAMES = ("left_wheel", "right_wheel", "mast_pan", "mast_tilt")
AVAILABLE_CAMERAS = ("sim_overview", "sim_wrist", "sim_top")
_FRAME_CACHE_MAX = 16


def rover_scene_path() -> Path:
    return Path(__file__).resolve().parents[2] / "robots" / "mujoco" / "rover" / "soma_rover_scene.xml"


def mujoco_rover_available() -> bool:
    try:
        import mujoco  # noqa: F401

        return rover_scene_path().exists()
    except ImportError:
        return False


class MujocoRoverDriver(RobotDriver):
    """Real MuJoCo 3D physics & camera driver for the SOMA 2-WD Lidar Rover."""

    def __init__(self, rcd: RobotCapabilityDescriptor, scene_path: Optional[Path] = None):
        super().__init__(rcd)
        import mujoco

        self._mj = mujoco
        self._scene_path = scene_path or rover_scene_path()
        if not self._scene_path.exists():
            raise FileNotFoundError(f"Rover MuJoCo scene not found: {self._scene_path}")

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-rover-gl")
        self._renderer = None
        self._render_size: tuple[int, int] = (960, 720)
        self._render_pixels: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._camera_frames: OrderedDict[tuple[str, int, int, str, int, bool, int], bytes] = OrderedDict()
        self._gl_failed = False
        self.sim_seq: int = 1

        self.model = mujoco.MjModel.from_xml_path(str(self._scene_path))
        self.data = mujoco.MjData(self.model)

        self._jnt_qpos: dict[str, int] = {}
        self._act_id: dict[str, int] = {}
        for jn in ("rover_x", "rover_y", "rover_yaw", *ROVER_JOINT_NAMES):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            self._jnt_qpos[jn] = int(self.model.jnt_qposadr[jid])
            self._act_id[jn] = int(aid)

        self._pose_xy_yaw = [0.0, 0.0, 0.0]
        self._prop_body_ids = {
            name: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            for name in ("red_cube", "cyan_block", "green_goal_zone")
        }
        self._telemetry = DriverTelemetry(
            connected=True,
            mode="mujoco",
            transport="mujoco_physics",
            address=f"mujoco://{self._scene_path.name}",
            battery_mv=11400,
            battery_pct=94.0,
            charging=False,
            servos_powered=True,
            leds_on=True,
            fw_version=f"mujoco-{mujoco.__version__}",
            hw_version="soma-rover-2wd-so101",
            hardware_armed=False,
            extra={"contacts": 0, "sim_time_s": 0.0, "rover_pose": [0.0, 0.0, 0.0]},
        )
        self._closed = False
        self._reset_sync()
        ref = weakref.ref(self)

        def _atexit_close(r=ref) -> None:
            if sys.is_finalizing():
                return
            inst = r()
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass

        atexit.register(_atexit_close)

    def _bump_sim_seq(self) -> None:
        self.sim_seq += 1

    def _reset_sync(self) -> None:
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self._pose_xy_yaw = [0.0, 0.0, 0.0]
        for jn in ROVER_JOINT_NAMES:
            self._angles[jn] = 0.0
        for _ in range(30):
            mj.mj_step(self.model, self.data)
        self._sync_state_from_sim()
        self._bump_sim_seq()

    def _sync_state_from_sim(self) -> None:
        for jn in ROVER_JOINT_NAMES:
            self._angles[jn] = round(math.degrees(float(self.data.qpos[self._jnt_qpos[jn]])), 2)
        self._pose_xy_yaw = [
            round(float(self.data.qpos[self._jnt_qpos["rover_x"]]), 4),
            round(float(self.data.qpos[self._jnt_qpos["rover_y"]]), 4),
            round(float(self.data.qpos[self._jnt_qpos["rover_yaw"]]), 4),
        ]
        self._telemetry.extra["contacts"] = int(self.data.ncon)
        self._telemetry.extra["sim_time_s"] = round(float(self.data.time), 3)
        self._telemetry.extra["rover_pose"] = list(self._pose_xy_yaw)
        red_bid = self._prop_body_ids.get("red_cube", -1)
        if red_bid >= 0:
            rp = self.data.xpos[red_bid]
            self._telemetry.extra["red_cube_xyz"] = [round(float(rp[0]), 3), round(float(rp[1]), 3), round(float(rp[2]), 3)]

    def _step_to_ctrl_sync(self, targets_deg: dict[str, float], duration_ms: int) -> None:
        mj = self._mj
        prev_l = self._angles.get("left_wheel", 0.0)
        prev_r = self._angles.get("right_wheel", 0.0)
        new_l = float(targets_deg.get("left_wheel", prev_l))
        new_r = float(targets_deg.get("right_wheel", prev_r))

        # Differential-drive odometry from wheel deltas (wheel radius = 0.055m, track = 0.236m)
        dl = math.radians(new_l - prev_l) * 0.055
        dr = math.radians(new_r - prev_r) * 0.055
        ds = 0.5 * (dl + dr)
        dyaw = (dr - dl) / 0.236

        x0, y0, yaw0 = self._pose_xy_yaw
        yaw1 = yaw0 + dyaw
        x1 = max(-1.2, min(1.2, x0 + ds * math.cos(yaw0 + 0.5 * dyaw)))
        y1 = max(-1.2, min(1.2, y0 + ds * math.sin(yaw0 + 0.5 * dyaw)))

        self.data.ctrl[self._act_id["rover_x"]] = x1
        self.data.ctrl[self._act_id["rover_y"]] = y1
        self.data.ctrl[self._act_id["rover_yaw"]] = yaw1
        for jn in ROVER_JOINT_NAMES:
            if jn in targets_deg:
                self.data.ctrl[self._act_id[jn]] = math.radians(float(targets_deg[jn]))

        n_steps = max(12, min(120, round(duration_ms / 8.0)))
        for _ in range(n_steps):
            mj.mj_step(self.model, self.data)
        self._sync_state_from_sim()
        self._bump_sim_seq()

    def _ensure_renderer_sync(self, width: int, height: int):
        mj = self._mj
        req_w = max(self._render_size[0], width)
        req_h = max(self._render_size[1], height)
        if self._renderer is None or (req_w, req_h) != self._render_size:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
            self._renderer = mj.Renderer(self.model, height=req_h, width=req_w)
            self._render_size = (req_w, req_h)
        return self._renderer

    def _read_camera_pixels(self, cam: str, width: int, height: int, fast: bool) -> np.ndarray:
        mj = self._mj
        renderer = self._ensure_renderer_sync(width, height)
        renderer.update_scene(self.data, camera=cam)
        if fast:
            renderer._scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            renderer._scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        else:
            renderer._scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
            renderer._scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        renderer._gl_context.make_current()
        vp = mj.MjrRect(0, 0, width, height)
        mj.mjr_render(vp, renderer._scene, renderer._mjr_context)
        key = (width, height)
        buf = self._render_pixels.get(key)
        if buf is None:
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._render_pixels[key] = buf
            if len(self._render_pixels) > 6:
                self._render_pixels.popitem(last=False)
        mj.mjr_readPixels(buf, None, vp, renderer._mjr_context)
        return np.flipud(buf)

    def _render_encoded_sync(
        self, camera_name: str, width: int, height: int, fmt: str, quality: int, fast: bool
    ) -> bytes:
        cam = camera_name if camera_name in AVAILABLE_CAMERAS else "sim_overview"
        cache_key = (cam, width, height, fmt, quality, fast, self.sim_seq)
        cached = self._camera_frames.get(cache_key)
        if cached is not None:
            self._camera_frames.move_to_end(cache_key)
            return cached

        if self._gl_failed:
            fk = compute_fk(self.rcd, self.current_angles)
            png = render_synthetic_camera_png(self.rcd, fk, self.get_workspace_objects(), cam, width, height)
            if fmt == "JPEG":
                im = Image.open(io.BytesIO(png)).convert("RGB")
                out = io.BytesIO()
                im.save(out, format="JPEG", quality=quality)
                data = out.getvalue()
            else:
                data = png
        else:
            try:
                rgb = self._read_camera_pixels(cam, width, height, fast=fast)
                out = io.BytesIO()
                if fmt == "JPEG":
                    Image.fromarray(rgb).save(out, format="JPEG", quality=quality)
                else:
                    Image.fromarray(rgb).save(out, format="PNG", compress_level=1)
                data = out.getvalue()
            except Exception as exc:
                logger.warning("Rover MuJoCo OpenGL render failed (%s); falling back to Pillow.", exc)
                self._gl_failed = True
                fk = compute_fk(self.rcd, self.current_angles)
                data = render_synthetic_camera_png(self.rcd, fk, self.get_workspace_objects(), cam, width, height)

        self._camera_frames[cache_key] = data
        while len(self._camera_frames) > _FRAME_CACHE_MAX:
            self._camera_frames.popitem(last=False)
        return data

    async def render_camera_png(
        self, camera_name: str = "sim_overview", width: int = 480, height: int = 360, fast: bool = False
    ) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._render_encoded_sync, camera_name, width, height, "PNG", 1, fast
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
            self._executor, self._render_encoded_sync, camera_name, width, height, "JPEG", quality, fast
        )

    def reset_workspace(self, randomize: bool = False) -> None:
        self._executor.submit(self._reset_sync).result(timeout=5.0)

    async def connect(self, **kwargs) -> None:
        self._telemetry.connected = True

    async def disconnect(self) -> None:
        self._telemetry.connected = False
        self.close()

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True

        def _cleanup():
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
                self._renderer = None

        try:
            self._executor.submit(_cleanup).result(timeout=3.0)
        except Exception:
            pass
        try:
            self._executor.shutdown(wait=True)
        except Exception:
            pass

    async def set_joints(self, angles: dict[str, float], duration_ms: int = 500) -> dict:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._step_to_ctrl_sync, angles, duration_ms)
        self._telemetry.servos_powered = True
        self._record_packet(
            "tx",
            "mujoco_rover",
            0x02,
            bytes([0xAA, 0x02, 0x04]),
            f"[MJ] ROVER_DRIVE pose=({self._pose_xy_yaw[0]:.2f}, {self._pose_xy_yaw[1]:.2f}, {math.degrees(self._pose_xy_yaw[2]):.0f}deg)",
            cmd_name="ROVER_DRIVE",
        )
        return {"status": "ok", "angles": self.current_angles, "rover_pose": list(self._pose_xy_yaw)}

    async def set_single_joint(self, name: str, angle_deg: float, duration_ms: int = 400) -> dict:
        return await self.set_joints({name: float(angle_deg)}, duration_ms=duration_ms)

    async def read_joints(self) -> dict[str, float]:
        self._sync_state_from_sim()
        return self.current_angles

    async def stop(self) -> None:
        self._telemetry.last_action = "stop"

    async def power_off_servos(self) -> None:
        self._telemetry.servos_powered = False

    async def play_action(self, name: str) -> dict:
        return {"status": "unsupported", "message": "Use drive_rover or camera mast controls on Rover."}

    async def set_leds(self, on: bool) -> None:
        self._telemetry.leds_on = bool(on)

    async def set_volume(self, level: int) -> None:
        self._telemetry.volume = max(0, min(255, int(level)))

    async def read_battery(self) -> dict:
        return {"voltage_mv": 11400, "percent": self._telemetry.battery_pct, "charging": False}

    def _step_drive_chunk_sync(self, linear_mps: float, angular_rps: float, dt: float) -> None:
        mj = self._mj
        x0 = float(self.data.ctrl[self._act_id["rover_x"]])
        y0 = float(self.data.ctrl[self._act_id["rover_y"]])
        yaw0 = float(self.data.ctrl[self._act_id["rover_yaw"]])
        dyaw = angular_rps * dt
        yaw1 = yaw0 + dyaw
        ds = linear_mps * dt
        x1 = max(-1.35, min(1.35, x0 + ds * math.cos(yaw0 + 0.5 * dyaw)))
        y1 = max(-1.35, min(1.35, y0 + ds * math.sin(yaw0 + 0.5 * dyaw)))

        # Spin wheels proportionally to differential velocity
        wl = (linear_mps - angular_rps * 0.118) / 0.055
        wr = (linear_mps + angular_rps * 0.118) / 0.055
        self.data.ctrl[self._act_id["rover_x"]] = x1
        self.data.ctrl[self._act_id["rover_y"]] = y1
        self.data.ctrl[self._act_id["rover_yaw"]] = yaw1
        self.data.ctrl[self._act_id["left_wheel"]] = float(self.data.qpos[self._jnt_qpos["left_wheel"]]) + wl * dt
        self.data.ctrl[self._act_id["right_wheel"]] = float(self.data.qpos[self._jnt_qpos["right_wheel"]]) + wr * dt

        n_steps = max(4, min(40, round(dt / self.model.opt.timestep)))
        for _ in range(n_steps):
            mj.mj_step(self.model, self.data)
        self._sync_state_from_sim()
        self._bump_sim_seq()

    async def drive_velocity(
        self,
        linear_mps: float,
        angular_rps: float = 0.0,
        duration_s: float = 1.0,
        on_step=None,
    ) -> dict:
        loop = asyncio.get_running_loop()
        dur = max(0.1, min(4.0, float(duration_s)))
        chunks = max(6, min(48, round(dur * 24)))
        dt = dur / chunks
        for _ in range(chunks):
            await loop.run_in_executor(self._executor, self._step_drive_chunk_sync, float(linear_mps), float(angular_rps), dt)
            if on_step is not None:
                on_step()
            await asyncio.sleep(0.012)
        self._telemetry.servos_powered = True
        self._record_packet(
            "tx",
            "mujoco_rover",
            0x02,
            bytes([0xAA, 0x02, 0x04]),
            f"[MJ] ROVER_DRIVE v={linear_mps:.2f}m/s w={angular_rps:.2f}rad/s -> pose=({self._pose_xy_yaw[0]:.2f}, {self._pose_xy_yaw[1]:.2f})",
            cmd_name="ROVER_DRIVE",
        )
        return {
            "status": "ok",
            "linear_mps": round(float(linear_mps), 3),
            "angular_rps": round(float(angular_rps), 3),
            "duration_s": round(dur, 2),
            "rover_pose": list(self._pose_xy_yaw),
            "red_cube_xyz": self._telemetry.extra.get("red_cube_xyz"),
        }

    async def read_sensors(self) -> dict:
        mj = self._mj
        self._sync_state_from_sim()
        x, y, yaw = self._pose_xy_yaw
        origin = np.array([x, y, 0.045], dtype=np.float64)
        chassis_bid = int(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "chassis"))
        sectors: dict[str, float] = {}
        for label, offset_rad in (("front", 0.0), ("left", math.pi / 2), ("right", -math.pi / 2), ("rear", math.pi)):
            ang = yaw + offset_rad
            vec = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            geomid = np.array([-1], dtype=np.int32)
            dist = float(mj.mj_ray(self.model, self.data, origin, vec, None, 1, chassis_bid, geomid))
            sectors[label] = round(dist, 2) if 0.0 < dist < 6.0 else 6.0
        red_xyz = self._telemetry.extra.get("red_cube_xyz")
        return {
            "backend": "mujoco",
            "sim_time_s": self._telemetry.extra.get("sim_time_s", 0.0),
            "rover_pose": list(self._pose_xy_yaw),
            "lidar_sectors_m": sectors,
            "lidar_min_clearance_m": min(sectors.values()),
            "cliff_detected": False,
            "red_cube_xyz": red_xyz,
            "camera_fov_summary": (
                f"LiDAR front={sectors['front']:.2f}m, left={sectors['left']:.2f}m, "
                f"right={sectors['right']:.2f}m, rear={sectors['rear']:.2f}m · "
                f"red_cube at {red_xyz}"
            ),
        }

    def get_telemetry(self) -> DriverTelemetry:
        return self._telemetry.model_copy(deep=True)
