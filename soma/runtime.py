"""Unified SOMA runtime coordinating RCDs, MuJoCo/kinematic drivers, jobs, traces & events."""

from __future__ import annotations

import asyncio
import io
import math
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from PIL import Image

from .capability_engine import (
    CapabilitySnapshot,
    FeasibilityReport,
    assess_task_feasibility,
    compile_embodied_brief,
    evaluate_capabilities,
)
from . import vision_sort
from .game import (
    MARBLE_SORT_OBJECTS,
    GameState,
    evaluate_game_state,
    next_unsorted_marble,
    target_box_for_color,
)
from .hardware.alpha1s_driver import Alpha1SDriver
from .hardware.base import PacketLogEntry, RobotDriver, SimulatedDriver
from .hardware.camera_fallback import render_synthetic_camera_png
from .hardware.mujoco_driver import MujocoSO101Driver, mujoco_available
from .hardware.mujoco_rover_driver import MujocoRoverDriver, mujoco_rover_available
from .importers import import_manifest_text
from .jobs import (
    CompiledJob,
    JobExecutionRecord,
    JobRequest,
    compile_job,
    run_compiled_job,
)
from .kinematics import (
    FKResult,
    IKResult,
    ValidationReport,
    compute_fk,
    solve_ik,
    validate_pose,
)
from .schema import RobotCapabilityDescriptor
from .traces import TraceRecorder


def _default_robots_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "robots"


def _ease_in_out(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


class SomaRuntime:
    """Single source of truth shared by CLI, MCP server, REST API, WebSocket & Agent."""

    def __init__(
        self,
        robots_dir: Optional[Path] = None,
        default_robot_id: str = "so101_arm",
        default_env: Literal["tabletop_blocks", "marble_sort", "block_transfer"] = "tabletop_blocks",
        prefer_mujoco: bool = True,
    ):
        self.robots_dir = robots_dir or _default_robots_dir()
        self.registry: dict[str, RobotCapabilityDescriptor] = {}
        self._load_builtin_robots()

        if default_robot_id not in self.registry:
            default_robot_id = next(iter(self.registry.keys()))

        self.active_rcd: RobotCapabilityDescriptor = self.registry[default_robot_id]
        self.env_id: Literal["tabletop_blocks", "marble_sort", "block_transfer"] = (
            default_env if self.active_rcd.id == "so101_arm" else "tabletop_blocks"
        )
        self.game_started_at: Optional[float] = None
        self.game_moves_attempted: int = 0
        self.game_moves_succeeded: int = 0

        self.mujoco_supported = mujoco_available()
        self.physics_backend: Literal["mujoco", "kinematic"] = (
            "mujoco"
            if (prefer_mujoco and self.active_rcd.id == "so101_arm" and self.mujoco_supported)
            else "kinematic"
        )
        self.driver: RobotDriver = self._make_driver(self.active_rcd, self.physics_backend)

        self.disabled_joints: set[str] = set()
        self.disabled_sensors: set[str] = set()
        self.simulated_battery_pct: Optional[float] = None
        self.preview_angles: Optional[dict[str, float]] = None
        self.last_validation: Optional[ValidationReport] = None
        self.state_revision: int = 1
        self.tool_profile: Literal["direct", "compiled_jobs", "readonly"] = "direct"

        self.compiled_jobs: dict[str, CompiledJob] = {}
        self.job_records: list[JobExecutionRecord] = []
        self.traces = TraceRecorder(maxlen=25)

        self._estop_flag = False
        self._motion_lock = asyncio.Lock()
        self._vision_lock = asyncio.Lock()
        self.vision_status = vision_sort.initial_status()
        self._subscribers: list[Callable[[dict[str, Any]], Any]] = []
        self._frame_seq: int = 1
        self._driver_frame_seq = getattr(self.driver, "sim_seq", None)
        self._frame_waiters: set[asyncio.Event] = set()
        self._frame_waiter_loops: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}
        self._hook_driver_packets()

    def _make_driver(
        self, rcd: RobotCapabilityDescriptor, backend: Literal["mujoco", "kinematic"]
    ) -> RobotDriver:
        init_objs = (
            MARBLE_SORT_OBJECTS
            if (rcd.id == "so101_arm" and self.env_id == "marble_sort")
            else None
        )
        if rcd.id == "so101_arm" and self.env_id == "block_transfer":
            init_objs = [obj.model_copy(deep=True) for obj in rcd.default_workspace_objects
                         if obj.id != "distant_mug"]
            for obj in init_objs:
                if obj.id == "green_bin":
                    obj.position_xyz = [0.18, -0.17, 0.015]
                    obj.size_m = [0.16, 0.096, 0.032]
        if backend == "mujoco" and rcd.id == "so101_arm" and self.mujoco_supported:
            try:
                return MujocoSO101Driver(
                    rcd, env_id=self.env_id, initial_objects=init_objs
                )
            except Exception:
                self.physics_backend = "kinematic"
        if backend == "mujoco" and rcd.id == "rover_2wd" and mujoco_rover_available():
            try:
                return MujocoRoverDriver(rcd)
            except Exception:
                self.physics_backend = "kinematic"
        return SimulatedDriver(rcd, initial_objects=init_objs)

    def _bump_revision(self, reason: str = "") -> int:
        self.state_revision += 1
        return self.state_revision

    def _load_builtin_robots(self) -> None:
        if not self.robots_dir.exists():
            return
        for path in sorted(self.robots_dir.glob("*.yaml")):
            try:
                rcd = RobotCapabilityDescriptor.load_yaml(path)
                self.registry[rcd.id] = rcd
            except Exception:
                continue

    def _hook_driver_packets(self) -> None:
        def _on_pkt(entry: PacketLogEntry) -> None:
            self._emit({"type": "packet", "packet": entry.model_dump()})

        self.driver.set_packet_callback(_on_pkt)

    def subscribe(self, callback: Callable[[dict[str, Any]], Any]) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], Any]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def register_frame_waiter(self) -> asyncio.Event:
        event = asyncio.Event()
        try:
            self._frame_waiter_loops[event] = asyncio.get_running_loop()
        except RuntimeError:
            pass
        self._frame_waiters.add(event)
        return event

    def unregister_frame_waiter(self, event: asyncio.Event) -> None:
        self._frame_waiters.discard(event)
        self._frame_waiter_loops.pop(event, None)

    def notify_frame_dirty(self) -> None:
        self._driver_frame_seq = getattr(self.driver, "sim_seq", None)
        self._frame_seq += 1
        if not self._frame_waiters:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        for event in tuple(self._frame_waiters):
            loop = self._frame_waiter_loops.get(event)
            if loop is None or loop is running_loop:
                event.set()
            else:
                try:
                    loop.call_soon_threadsafe(event.set)
                except RuntimeError:
                    # The waiter loop may have closed before disconnect cleanup.
                    pass

    def get_sim_seq(self) -> int:
        # The runtime sequence also covers previews and driver replacements.
        if getattr(self.driver, "sim_seq", None) != self._driver_frame_seq:
            self.notify_frame_dirty()
        return self._frame_seq

    def _emit(self, event: dict[str, Any]) -> None:
        for cb in list(self._subscribers):
            try:
                res = cb(event)
                if asyncio.iscoroutine(res):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(res)
                    except RuntimeError:
                        pass
            except Exception:
                pass

    def _effective_battery_pct(self) -> float:
        if self.simulated_battery_pct is not None:
            return float(self.simulated_battery_pct)
        return float(self.driver.get_telemetry().battery_pct)

    def compute_fk_active(self, angles: Optional[dict[str, float]] = None) -> FKResult:
        ang = angles or self.driver.current_angles
        if isinstance(self.driver, MujocoSO101Driver):
            return self.driver.compute_exact_fk(ang)
        return compute_fk(self.active_rcd, ang)

    def solve_ik_active(
        self, target_xyz: list[float], seed_angles: Optional[dict[str, float]] = None
    ) -> IKResult:
        seed = seed_angles or self.driver.current_angles
        if isinstance(self.driver, MujocoSO101Driver):
            return self.driver.solve_exact_ik(
                target_xyz=target_xyz,
                current_angles=seed,
                disabled_joints=self.disabled_joints,
            )
        return solve_ik(
            self.active_rcd,
            target_xyz=target_xyz,
            current_angles=seed,
            disabled_joints=self.disabled_joints,
        )

    def list_cameras(self) -> list[dict[str, Any]]:
        if self.active_rcd.id == "so101_arm":
            cam_ok = "wrist_camera" not in self.disabled_sensors
            return [
                {"name": "sim_overview", "label": "Overview (3/4)", "available": True},
                {"name": "sim_wrist", "label": "Wrist RGB Camera", "available": cam_ok},
                {"name": "sim_top", "label": "Overhead Top-Down", "available": True},
            ]
        if self.active_rcd.id == "rover_2wd":
            cam_ok = "rgb_camera" not in self.disabled_sensors
            return [
                {"name": "sim_overview", "label": "Overview (3/4)", "available": True},
                {"name": "sim_wrist", "label": "Rover Front Camera", "available": cam_ok},
                {"name": "sim_top", "label": "Overhead Top-Down", "available": True},
            ]
        return [
            {"name": "sim_overview", "label": "Overview (3/4)", "available": True},
            {"name": "sim_top", "label": "Overhead Top-Down", "available": True},
        ]

    async def capture_camera(
        self, camera_name: str = "sim_overview", width: int = 480, height: int = 360
    ) -> tuple[bytes, dict[str, Any]]:
        if camera_name == "sim_wrist" and self.active_rcd.id == "so101_arm" and "wrist_camera" in self.disabled_sensors:
            raise RuntimeError("wrist_camera is offline/faulted — cannot capture sim_wrist image.")
        if camera_name == "sim_wrist" and self.active_rcd.id == "rover_2wd" and "rgb_camera" in self.disabled_sensors:
            raise RuntimeError("rgb_camera is offline/faulted — cannot capture rover front camera image.")
        if isinstance(self.driver, (MujocoSO101Driver, MujocoRoverDriver)):
            png = await self.driver.render_camera_png(camera_name, width=width, height=height)
            source = "mujoco_gl" if not self.driver._gl_failed else "pillow_fallback"  # noqa: SLF001
        else:
            fk = self.compute_fk_active()
            png = render_synthetic_camera_png(
                self.active_rcd, fk, self.driver.get_workspace_objects(), camera_name, width, height
            )
            source = "synthetic_pillow"
        meta = {
            "camera_name": camera_name,
            "width": width,
            "height": height,
            "bytes": len(png),
            "source": source,
            "revision": self.state_revision,
            "robot_id": self.active_rcd.id,
        }
        return png, meta

    async def capture_camera_jpeg(
        self, camera_name: str = "sim_overview", width: int = 480, height: int = 360, quality: int = 82, *, fast: bool = True
    ) -> tuple[bytes, dict[str, Any]]:
        if camera_name == "sim_wrist" and self.active_rcd.id == "so101_arm" and "wrist_camera" in self.disabled_sensors:
            raise RuntimeError("wrist_camera is offline/faulted; cannot capture sim_wrist image.")
        if camera_name == "sim_wrist" and self.active_rcd.id == "rover_2wd" and "rgb_camera" in self.disabled_sensors:
            raise RuntimeError("rgb_camera is offline/faulted; cannot capture rover front camera image.")
        driver = self.driver
        rcd = self.active_rcd
        revision = self.state_revision
        if isinstance(driver, (MujocoSO101Driver, MujocoRoverDriver)) and hasattr(driver, "render_camera_jpeg"):
            jpeg = await driver.render_camera_jpeg(
                camera_name, width=width, height=height, quality=quality, fast=fast
            )
            source = "mujoco_gl" if not driver._gl_failed else "pillow_fallback"  # noqa: SLF001
        else:
            fk = self.compute_fk_active()
            workspace_objects = driver.get_workspace_objects()

            def render_jpeg() -> bytes:
                png = render_synthetic_camera_png(rcd, fk, workspace_objects, camera_name, width, height)
                with Image.open(io.BytesIO(png)) as img, io.BytesIO() as output:
                    img.convert("RGB").save(output, format="JPEG", quality=quality)
                    return output.getvalue()

            jpeg = await asyncio.to_thread(render_jpeg)
            source = "synthetic_pillow"
        return jpeg, {
            "camera_name": camera_name,
            "width": width,
            "height": height,
            "bytes": len(jpeg),
            "source": source,
            "revision": revision,
            "robot_id": rcd.id,
        }

    async def set_physics_backend(self, backend: Literal["mujoco", "kinematic"]) -> dict[str, Any]:
        can_mj = (
            (self.active_rcd.id == "so101_arm" and self.mujoco_supported)
            or (self.active_rcd.id == "rover_2wd" and mujoco_rover_available())
        )
        if backend == "mujoco" and not can_mj:
            backend = "kinematic"
        await self.driver.disconnect()
        self.physics_backend = backend
        self.driver = self._make_driver(self.active_rcd, backend)
        self.preview_angles = None
        self._hook_driver_packets()
        self._bump_revision(f"backend:{backend}")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "capability_changed", "snapshot": snap})
        return snap

    def set_tool_profile(self, profile: Literal["direct", "compiled_jobs", "readonly"]) -> dict[str, Any]:
        if profile not in ("direct", "compiled_jobs", "readonly"):
            raise ValueError(f"Unknown tool profile '{profile}'")
        self.tool_profile = profile
        self._bump_revision(f"profile:{profile}")
        snap = self.get_snapshot()
        self._emit({"type": "capability_changed", "snapshot": snap})
        return snap

    def list_robots(self) -> list[dict[str, Any]]:
        order = {"so101_arm": 0, "rover_2wd": 1}
        items = sorted(self.registry.values(), key=lambda r: (order.get(r.id, 10), r.name))
        return [
            {
                "id": r.id,
                "name": r.name,
                "morphology": r.morphology,
                "dof": len(r.actuated_joints),
                "manufacturer": r.manufacturer,
                "active": r.id == self.active_rcd.id,
                "summary": r.summary,
            }
            for r in items
        ]

    def get_game_state(self, workspace_objects: Optional[list[dict[str, Any]]] = None) -> GameState:
        return evaluate_game_state(
            env_id=self.env_id if self.active_rcd.id == "so101_arm" else "tabletop_blocks",
            workspace_objects=self.driver.get_workspace_objects() if workspace_objects is None else workspace_objects,
            started_at=self.game_started_at,
            moves_attempted=self.game_moves_attempted,
            moves_succeeded=self.game_moves_succeeded,
        )

    async def set_environment(
        self, env_id: Literal["tabletop_blocks", "marble_sort", "block_transfer"]
    ) -> dict[str, Any]:
        if env_id not in ("tabletop_blocks", "marble_sort", "block_transfer"):
            raise ValueError(f"Unknown env_id '{env_id}'")
        await self.driver.disconnect()
        self.env_id = env_id if self.active_rcd.id == "so101_arm" else "tabletop_blocks"
        self.game_started_at = None
        self.game_moves_attempted = 0
        self.game_moves_succeeded = 0
        self.preview_angles = None
        self.driver = self._make_driver(self.active_rcd, self.physics_backend)
        self._hook_driver_packets()
        self._bump_revision(f"env:{self.env_id}")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "capability_changed", "snapshot": snap})
        return snap

    def reset_game(self, randomize: bool = False) -> dict[str, Any]:
        self.driver.reset_workspace(randomize=randomize)
        self.game_started_at = None
        self.game_moves_attempted = 0
        self.game_moves_succeeded = 0
        self.preview_angles = None
        self._bump_revision(f"game_reset:{randomize}")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "state_update", "snapshot": snap})
        return snap

    async def sort_one_marble(
        self,
        color: Literal["green", "blue", "any"] = "any",
        record_trace: bool = True,
        animate_steps: int = 5,
    ) -> dict[str, Any]:
        if self.active_rcd.id != "so101_arm" or self.env_id != "marble_sort":
            return {
                "executed": False,
                "status": "wrong_environment",
                "reason": "Switch SO-101 environment to 'marble_sort' first.",
                "game_state": self.get_game_state().model_dump(),
            }
        gs = self.get_game_state()
        marble = next_unsorted_marble(gs, color=color)
        if marble is None:
            return {
                "executed": False,
                "status": "already_sorted",
                "reason": f"All '{color}' marbles are already sorted into their matching boxes!",
                "game_state": gs.model_dump(),
            }
        if self.game_started_at is None:
            self.game_started_at = time.time()
        self.game_moves_attempted += 1
        dest_box = target_box_for_color(marble.color_tag)
        req = JobRequest(
            purpose=f"Sort {marble.id} into {dest_box}",
            expected_revision=self.state_revision,
            steps=[
                {
                    "kind": "pick_and_place",
                    "params": {"object_id": marble.id, "destination": dest_box},
                    "label": f"sort_{marble.id}",
                }
            ],
        )
        job = self.compile_job_request(req)
        if not job.valid:
            return {
                "executed": False,
                "status": job.rejection_code or "failed",
                "reason": job.rejection_reason,
                "marble_id": marble.id,
                "game_state": self.get_game_state().model_dump(),
            }
        rec = await run_compiled_job(
            self,
            job.job_id,
            expected_revision=job.compiled_at_revision,
            record_trace=record_trace,
            animate_steps=animate_steps,
        )
        if rec.outcome == "completed":
            self.game_moves_succeeded += 1
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return {
            "executed": rec.outcome == "completed",
            "status": "ok" if rec.outcome == "completed" else rec.outcome,
            "marble_id": marble.id,
            "color": marble.color_tag,
            "destination": dest_box,
            "job_id": job.job_id,
            "digest": job.digest,
            "trace_id": rec.trace_id,
            "error": rec.error,
            "game_state": self.get_game_state().model_dump(),
        }

    async def sort_all_marbles(
        self, order: Literal["green_first", "blue_first", "alternating"] = "green_first"
    ) -> dict[str, Any]:
        if self._vision_lock.locked():
            return {"executed": False, "status": "vision_busy"}
        if self.active_rcd.id != "so101_arm" or self.env_id != "marble_sort":
            return {
                "executed": False,
                "status": "wrong_environment",
                "reason": "Switch SO-101 environment to 'marble_sort' first.",
                "game_state": self.get_game_state().model_dump(),
            }
        trace = self.traces.start_trace(
            self.active_rcd.id,
            self.active_rcd.name,
            self.physics_backend,
            f"Sort All Marbles ({order})",
        )
        sorted_log: list[dict[str, Any]] = []
        self._estop_flag = False
        try:
            for step_i in range(10):
                if self._estop_flag:
                    break
                gs_now = self.get_game_state()
                if gs_now.status == "victory":
                    break
                if order == "green_first":
                    pref: Literal["green", "blue", "any"] = "green" if next_unsorted_marble(gs_now, "green") else "blue"
                elif order == "blue_first":
                    pref = "blue" if next_unsorted_marble(gs_now, "blue") else "green"
                else:
                    pref = "green" if step_i % 2 == 0 else "blue"
                    if not next_unsorted_marble(gs_now, pref):
                        pref = "any"
                res = await self.sort_one_marble(color=pref, record_trace=False, animate_steps=3)
                sorted_log.append(
                    {
                        "marble_id": res.get("marble_id"),
                        "destination": res.get("destination"),
                        "status": res.get("status"),
                        "job_id": res.get("job_id"),
                    }
                )
                if not res.get("executed"):
                    break
            final_gs = self.get_game_state()
            return {
                "executed": final_gs.status == "victory",
                "status": "victory" if final_gs.status == "victory" else "partial",
                "trace_id": trace.trace_id,
                "sorted_log": sorted_log,
                "game_state": final_gs.model_dump(),
            }
        finally:
            final_gs = self.get_game_state()
            self.traces.finish_trace(
                trace.trace_id,
                outcome="victory" if final_gs.status == "victory" else "partial",
                packet_count=len(self.driver.get_packet_log(120)),
            )
            self._emit({"type": "state_update", "snapshot": self.get_snapshot()})

    async def switch_robot(self, robot_id: str) -> dict[str, Any]:
        if robot_id not in self.registry:
            raise ValueError(f"Unknown robot_id '{robot_id}'")
        await self.driver.disconnect()
        self.active_rcd = self.registry[robot_id]
        can_mj = (
            (robot_id == "so101_arm" and self.mujoco_supported)
            or (robot_id == "rover_2wd" and mujoco_rover_available())
        )
        self.physics_backend = "mujoco" if can_mj else "kinematic"
        self.driver = self._make_driver(self.active_rcd, self.physics_backend)
        self.disabled_joints.clear()
        self.disabled_sensors.clear()
        self.simulated_battery_pct = None
        self.game_started_at = None
        self.game_moves_attempted = 0
        self.game_moves_succeeded = 0
        self.preview_angles = None
        self.last_validation = None
        self._estop_flag = False
        self._hook_driver_packets()
        self._bump_revision(f"switch:{robot_id}")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "robot_switched", "snapshot": snap})
        self._emit({"type": "capability_changed", "snapshot": snap})
        return snap

    async def register_imported_robot(self, content: str, filename: str = "") -> dict[str, Any]:
        rcd = import_manifest_text(content, filename=filename)
        self.registry[rcd.id] = rcd
        return await self.switch_robot(rcd.id)

    def reset_workspace(self, randomize: bool = False) -> dict[str, Any]:
        return self.reset_game(randomize=randomize)

    async def connect_hardware(
        self,
        transport: str = "simulated",
        address: str = "",
        baud: int = 115200,
        arm_immediately: bool = False,
    ) -> dict[str, Any]:
        await self.driver.disconnect()
        if transport == "simulated" or self.active_rcd.hardware.protocol != "alpha1s_v2":
            self.driver = self._make_driver(self.active_rcd, self.physics_backend)
        else:
            drv = Alpha1SDriver(
                self.active_rcd, transport_name=transport, address=address, baud=baud
            )
            await drv.connect(arm_immediately=arm_immediately)
            self.driver = drv
        self._hook_driver_packets()
        self._bump_revision(f"connect:{transport}")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "state_update", "snapshot": snap})
        return snap

    async def disconnect_hardware(self) -> dict[str, Any]:
        await self.driver.disconnect()
        self.driver = self._make_driver(self.active_rcd, self.physics_backend)
        self._hook_driver_packets()
        self._bump_revision("disconnect")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "state_update", "snapshot": snap})
        return snap

    async def set_hardware_armed(self, armed: bool) -> dict[str, Any]:
        await self.driver.set_armed(armed)
        self._bump_revision(f"arm:{armed}")
        snap = self.get_snapshot()
        self._emit({"type": "state_update", "snapshot": snap})
        return snap

    def get_capabilities(self) -> CapabilitySnapshot:
        tel = self.driver.get_telemetry()
        return evaluate_capabilities(
            self.active_rcd,
            battery_pct=self._effective_battery_pct(),
            charging=tel.charging,
            servos_powered=tel.servos_powered,
            disabled_joints=self.disabled_joints,
            disabled_sensors=self.disabled_sensors,
        )

    def get_fk(self, angles: Optional[dict[str, float]] = None) -> FKResult:
        return self.compute_fk_active(angles)

    def get_embodied_brief(self) -> str:
        brief = compile_embodied_brief(self.active_rcd, self.get_capabilities(), self.get_fk())
        extra = (
            f"\n\n## Runtime Control State\n"
            f"- **Physics Backend**: `{self.physics_backend}`\n"
            f"- **Revision Fencing Token**: `rev #{self.state_revision}`\n"
            f"- **MCP Tool Profile**: `{self.tool_profile}`\n"
        )
        return brief + extra

    def assess_task(self, task_description: str) -> FeasibilityReport:
        return assess_task_feasibility(self.active_rcd, self.get_capabilities(), task_description)

    def get_frame_delta(self) -> dict[str, Any]:
        angles = self.driver.current_angles
        workspace_objects = self.driver.get_workspace_objects()
        extra = self.driver.get_telemetry().extra
        return {
            "angles": angles,
            "fk": self.compute_fk_active(angles).model_dump(),
            "workspace_objects": workspace_objects,
            "game_state": self.get_game_state(workspace_objects).model_dump(),
            "preview_fk": (
                self.compute_fk_active(self.preview_angles).model_dump()
                if self.preview_angles is not None
                else None
            ),
            "contacts": int(extra.get("contacts", 0)),
            "sim_time_s": float(extra.get("sim_time_s", 0.0)),
            "state_revision": self.state_revision,
            "robot_id": self.active_rcd.id,
            "env_id": self.env_id if self.active_rcd.id == "so101_arm" else "tabletop_blocks",
            "sim_frame_seq": self.get_sim_seq(),
        }

    def get_snapshot(self) -> dict[str, Any]:
        angles = self.driver.current_angles
        fk = self.compute_fk_active(angles)
        preview_fk = (
            self.compute_fk_active(self.preview_angles).model_dump()
            if self.preview_angles is not None
            else None
        )
        tel = self.driver.get_telemetry()
        if self.simulated_battery_pct is not None:
            tel.battery_pct = float(self.simulated_battery_pct)
        caps = evaluate_capabilities(
            self.active_rcd,
            battery_pct=tel.battery_pct,
            charging=tel.charging,
            servos_powered=tel.servos_powered,
            disabled_joints=self.disabled_joints,
            disabled_sensors=self.disabled_sensors,
        )
        return {
            "timestamp": time.time(),
            "state_revision": self.state_revision,
            "sim_frame_seq": self.get_sim_seq(),
            "tool_profile": self.tool_profile,
            "vision": self.vision_status,
            "env_id": self.env_id if self.active_rcd.id == "so101_arm" else "tabletop_blocks",
            "game_state": self.get_game_state().model_dump(),
            "physics_backend": self.physics_backend,
            "mujoco_available": self.mujoco_supported,
            "cameras": self.list_cameras(),
            "robot": {
                "id": self.active_rcd.id,
                "name": self.active_rcd.name,
                "manufacturer": self.active_rcd.manufacturer,
                "morphology": self.active_rcd.morphology,
                "summary": self.active_rcd.summary,
                "dimensions_mm": self.active_rcd.dimensions_mm,
                "total_mass_kg": self.active_rcd.total_mass_kg,
                "joints": [j.model_dump() for j in self.active_rcd.actuated_joints],
                "sensors": [s.model_dump() for s in self.active_rcd.sensors],
                "named_poses": [p.model_dump() for p in self.active_rcd.named_poses],
                "safety": self.active_rcd.safety.model_dump(),
                "hardware": self.active_rcd.hardware.model_dump(),
            },
            "angles": angles,
            "fk": fk.model_dump(),
            "preview_angles": self.preview_angles,
            "preview_fk": preview_fk,
            "workspace_objects": self.driver.get_workspace_objects(),
            "capabilities": caps.model_dump(),
            "telemetry": tel.model_dump(),
            "faults": {
                "disabled_joints": sorted(self.disabled_joints),
                "disabled_sensors": sorted(self.disabled_sensors),
                "simulated_battery_pct": self.simulated_battery_pct,
            },
            "packet_log": [p.model_dump() for p in self.driver.get_packet_log(35)],
            "last_validation": self.last_validation.model_dump() if self.last_validation else None,
            "recent_jobs": [j.model_dump() for j in self.job_records[-8:]],
            "recent_traces": self.traces.list_summaries()[:10],
        }

    def set_faults(
        self,
        disabled_joints: Optional[list[str]] = None,
        disabled_sensors: Optional[list[str]] = None,
        simulated_battery_pct: Optional[float] = None,
        clear_battery_override: bool = False,
    ) -> dict[str, Any]:
        if disabled_joints is not None:
            valid_j = {j.name for j in self.active_rcd.actuated_joints}
            self.disabled_joints = {jn for jn in disabled_joints if jn in valid_j}
        if disabled_sensors is not None:
            valid_s = {s.name for s in self.active_rcd.sensors}
            self.disabled_sensors = {sn for sn in disabled_sensors if sn in valid_s}
        if clear_battery_override:
            self.simulated_battery_pct = None
        elif simulated_battery_pct is not None:
            self.simulated_battery_pct = max(0.0, min(100.0, float(simulated_battery_pct)))
        self._bump_revision("faults_changed")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "capability_changed", "snapshot": snap})
        return snap

    def vision_block_reason(self, *, motion: bool = False) -> str | None:
        return vision_sort.block_reason(self, motion=motion)

    async def observe_marbles(self) -> dict[str, Any]:
        return await vision_sort.observe(self)

    async def vision_sort_marbles(self, color: str = "any", limit: int = 6) -> dict[str, Any]:
        return await vision_sort.sort_marbles(self, color, limit)

    def compile_job_request(self, req: JobRequest) -> CompiledJob:
        return compile_job(self, req)

    async def run_job(self, job_id: str, expected_revision: Optional[int] = None) -> JobExecutionRecord:
        rec = await run_compiled_job(self, job_id, expected_revision=expected_revision)
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return rec

    def simulate_pose(self, target_angles: dict[str, float], duration_ms: int = 500) -> ValidationReport:
        tel = self.driver.get_telemetry()
        report = validate_pose(
            self.active_rcd,
            target_angles=target_angles,
            current_angles=self.driver.current_angles,
            duration_ms=duration_ms,
            battery_pct=self._effective_battery_pct(),
            charging=tel.charging,
            disabled_joints=self.disabled_joints,
        )
        merged = dict(self.driver.current_angles)
        for k, v in target_angles.items():
            if self.active_rcd.joint_by_name(k):
                merged[k] = float(v)
        # Keep FK accurate with MuJoCo when active
        if isinstance(self.driver, MujocoSO101Driver):
            exact_fk = self.driver.compute_exact_fk(merged)
            report.fk = exact_fk
            if self.active_rcd.safety.enforce_table_clearance and exact_fk.min_link_z_m < self.active_rcd.safety.table_min_z_m:
                if not any(v.kind == "table_collision" for v in report.violations):
                    from .kinematics import ConstraintViolation

                    report.violations.append(
                        ConstraintViolation(
                            kind="table_collision",
                            message=(
                                f"Arm dips to z={exact_fk.min_link_z_m * 1000:.1f}mm, colliding with "
                                f"tabletop floor (min z={self.active_rcd.safety.table_min_z_m * 1000:.1f}mm)!"
                            ),
                            value=round(exact_fk.min_link_z_m * 1000.0, 1),
                            limit=round(self.active_rcd.safety.table_min_z_m * 1000.0, 1),
                        )
                    )
                    report.valid = False
                    if report.suggested_safe_pose is None:
                        report.suggested_safe_pose = self.active_rcd.home_pose_dict()

        self.last_validation = report
        self.preview_angles = merged
        self.notify_frame_dirty()
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return report

    def plan_cartesian_move(self, target_xyz: list[float], end_effector: Optional[str] = None) -> dict[str, Any]:
        ik: IKResult = self.solve_ik_active(target_xyz, self.driver.current_angles)
        validation = None
        if ik.reachable:
            validation = self.simulate_pose(ik.angles_deg, duration_ms=650).model_dump()
        else:
            self.preview_angles = None
            self.last_validation = None
            self.notify_frame_dirty()
            self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return {"ik": ik.model_dump(), "validation": validation}

    async def move_joints(
        self,
        target_angles: dict[str, float],
        duration_ms: int = 600,
        auto_stabilize: bool = False,
        dry_run: bool = False,
        animate_steps: int = 12,
        bump_rev: bool = True,
        vision_revision: int | None = None,
    ) -> dict[str, Any]:
        if self._vision_lock.locked() and vision_revision is None and not dry_run:
            return {"executed": False, "status": "vision_busy"}
        tel = self.driver.get_telemetry()
        report = validate_pose(
            self.active_rcd,
            target_angles=target_angles,
            current_angles=self.driver.current_angles,
            duration_ms=duration_ms,
            battery_pct=self._effective_battery_pct(),
            charging=tel.charging,
            disabled_joints=self.disabled_joints,
        )
        merged_cand = {**self.driver.current_angles, **{k: float(v) for k, v in target_angles.items() if self.active_rcd.joint_by_name(k)}}
        if isinstance(self.driver, MujocoSO101Driver):
            exact_fk = self.driver.compute_exact_fk(merged_cand)
            report.fk = exact_fk
            if self.active_rcd.safety.enforce_table_clearance and exact_fk.min_link_z_m < self.active_rcd.safety.table_min_z_m:
                if not any(v.kind == "table_collision" for v in report.violations):
                    from .kinematics import ConstraintViolation

                    report.violations.append(
                        ConstraintViolation(
                            kind="table_collision",
                            message=(
                                f"Arm dips to z={exact_fk.min_link_z_m * 1000:.1f}mm, colliding with "
                                f"tabletop floor (min z={self.active_rcd.safety.table_min_z_m * 1000:.1f}mm)!"
                            ),
                        )
                    )
                    report.valid = False
                    report.suggested_safe_pose = self.active_rcd.home_pose_dict()

        self.last_validation = report
        stabilized = False
        applied_target = dict(target_angles)

        if not report.valid:
            if auto_stabilize and report.suggested_safe_pose:
                applied_target = dict(report.suggested_safe_pose)
                stabilized = True
                report = validate_pose(
                    self.active_rcd,
                    target_angles=applied_target,
                    current_angles=self.driver.current_angles,
                    duration_ms=max(duration_ms, self.active_rcd.safety.min_travel_ms),
                    battery_pct=self._effective_battery_pct(),
                    charging=tel.charging,
                    disabled_joints=self.disabled_joints,
                )
                if isinstance(self.driver, MujocoSO101Driver):
                    report.fk = self.driver.compute_exact_fk({**self.driver.current_angles, **applied_target})
                self.last_validation = report
                if not report.valid:
                    return {
                        "executed": False,
                        "status": "blocked_safety",
                        "violations": [v.model_dump() for v in report.violations],
                        "fk": report.fk.model_dump(),
                        "suggested_safe_pose": report.suggested_safe_pose,
                    }
            else:
                self.preview_angles = merged_cand
                self.notify_frame_dirty()
                self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
                return {
                    "executed": False,
                    "status": "blocked_safety",
                    "violations": [v.model_dump() for v in report.violations],
                    "fk": report.fk.model_dump(),
                    "suggested_safe_pose": report.suggested_safe_pose,
                }

        if dry_run:
            self.preview_angles = {**self.driver.current_angles, **applied_target}
            self.notify_frame_dirty()
            self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
            return {
                "executed": False,
                "status": "preview_only",
                "auto_stabilized": stabilized,
                "fk": report.fk.model_dump(),
            }

        async with self._motion_lock:
            if vision_revision is not None:
                if self._estop_flag:
                    return {"executed": False, "status": "estopped"}
                if self.state_revision != vision_revision:
                    return {"executed": False, "status": "stale_revision"}
            else:
                self._estop_flag = False
            start = self.driver.current_angles
            goal = {**start, **{k: float(v) for k, v in applied_target.items() if k in start}}
            is_mj = isinstance(self.driver, MujocoSO101Driver)
            is_sim = self.driver.get_telemetry().mode in ("simulated", "mujoco")
            # Pace visible motion against a monotonic clock. Headless jobs can
            # advance the same physics without waiting for wall time.
            realtime = is_mj and bool(self._frame_waiters)
            if is_mj:
                steps = max(2, round(duration_ms / 33.333))
                step_sleep = 0.008
            elif is_sim:
                steps = max(2, animate_steps)
                step_sleep = max(0.012, min(0.04, (duration_ms / 1000.0) / steps))
            else:
                steps = max(1, min(4, round(duration_ms / 260)))
                step_sleep = 0.18
            self.preview_angles = None
            motion_start = time.monotonic()
            dispatch_res: dict[str, Any] = {}
            for i in range(1, steps + 1):
                if self._estop_flag or (vision_revision is not None and self.state_revision != vision_revision):
                    break
                alpha = _ease_in_out(i / steps)
                interp = {k: round(start[k] + (goal[k] - start[k]) * alpha, 2) for k in goal}
                if is_mj:
                    # Round cumulative time to whole physics ticks to avoid drift.
                    tick_ms = self.driver.model.opt.timestep * 1000
                    ticks = duration_ms / tick_ms / steps
                    slice_ms = (round(i * ticks) - round((i - 1) * ticks)) * tick_ms
                    dispatch_res = await self.driver.set_joints(interp, duration_ms=round(slice_ms))
                elif i == steps or not is_sim:
                    dispatch_res = await self.driver.set_joints(interp, duration_ms=max(180, round(duration_ms / steps)))
                else:
                    self.driver._angles.update(interp)  # noqa: SLF001

                if vision_revision is not None and self.state_revision != vision_revision:
                    break
                if not is_mj or self.traces.active_trace_id:
                    fk_now = self.compute_fk_active(self.driver.current_angles)
                    self.driver.update_held_object(fk_now.tcp_xyz)
                    if self.traces.active_trace_id:
                        self.traces.record_frame(
                            angles=self.driver.current_angles,
                            tcp_xyz=fk_now.tcp_xyz,
                            workspace_objects=self.driver.get_workspace_objects(),
                            segments=[s.model_dump() for s in fk_now.segments],
                            contacts=int(self.driver.get_telemetry().extra.get("contacts", 0)),
                        )
                if self._estop_flag:
                    break
                if i < steps:
                    self.notify_frame_dirty()
                    self._emit({"type": "frame_update", "frame": self.get_frame_delta()})
                    if realtime:
                        deadline = motion_start + i * duration_ms / (1000 * steps)
                        await asyncio.sleep(max(0, deadline - time.monotonic()))
                    else:
                        await asyncio.sleep(step_sleep)
                elif not is_mj:
                    await asyncio.sleep(step_sleep)

            if bump_rev and not self._estop_flag:
                self._bump_revision("move_joints")
            self.notify_frame_dirty()
            snapshot = self.get_snapshot()
            self._emit({"type": "state_update", "snapshot": snapshot})
            if self._estop_flag:
                return {"executed": False, "status": "estopped"}

            if vision_revision is not None and self.state_revision != vision_revision:
                return {"executed": False, "status": "stale_revision"}

            return {
                "executed": True,
                "status": "auto_stabilized" if stabilized else "ok",
                "auto_stabilized": stabilized,
                "dispatch": dispatch_res,
                "angles": snapshot["angles"],
                "fk": snapshot["fk"],
            }

    async def move_to_xyz(self, target_xyz: list[float], duration_ms: int = 700) -> dict[str, Any]:
        ik = self.solve_ik_active(target_xyz, self.driver.current_angles)
        if not ik.reachable:
            if self.preview_angles is not None or self.last_validation is not None:
                self.preview_angles = None
                self.last_validation = None
                self.notify_frame_dirty()
                self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
            return {"executed": False, "status": "unreachable", "ik": ik.model_dump()}
        move_res = await self.move_joints(ik.angles_deg, duration_ms=duration_ms)
        move_res["ik"] = ik.model_dump()
        return move_res

    async def execute_sequence(
        self, keyframes: list[dict[str, Any]], auto_stabilize: bool = False
    ) -> dict[str, Any]:
        if not keyframes:
            return {"executed": False, "status": "empty_sequence"}
        trace = self.traces.start_trace(
            self.active_rcd.id, self.active_rcd.name, self.physics_backend, "execute_sequence"
        )
        results = []
        try:
            sim_curr = self.driver.current_angles
            tel = self.driver.get_telemetry()
            planned = []
            for idx, kf in enumerate(keyframes):
                ang = kf.get("angles", {})
                dur = int(kf.get("duration_ms", 500))
                label = str(kf.get("label", f"step_{idx + 1}"))
                rep = validate_pose(
                    self.active_rcd, ang, current_angles=sim_curr, duration_ms=dur,
                    battery_pct=self._effective_battery_pct(), charging=tel.charging,
                    disabled_joints=self.disabled_joints,
                )
                if not rep.valid:
                    if auto_stabilize and rep.suggested_safe_pose:
                        ang = rep.suggested_safe_pose
                    else:
                        return {
                            "executed": False, "status": "blocked_safety",
                            "failed_step": label,
                            "violations": [v.model_dump() for v in rep.violations],
                            "suggested_safe_pose": rep.suggested_safe_pose,
                        }
                sim_curr = {**sim_curr, **ang}
                planned.append((ang, dur, label))

            for ang, dur, label in planned:
                if self._estop_flag:
                    return {"executed": False, "status": "estopped", "completed_steps": results}
                res = await self.move_joints(ang, duration_ms=dur, auto_stabilize=auto_stabilize, animate_steps=6, bump_rev=False)
                results.append({"label": label, "status": res.get("status")})
                if not res.get("executed"):
                    return {"executed": False, "status": res.get("status"), "completed_steps": results}
            return {"executed": True, "status": "ok", "completed_steps": results}
        finally:
            self.traces.finish_trace(trace.trace_id, outcome="completed" if results else "aborted")
            self._bump_revision("execute_sequence")
            self._emit({"type": "state_update", "snapshot": self.get_snapshot()})

    async def play_named_pose(self, pose_name: str, duration_ms: Optional[int] = None) -> dict[str, Any]:
        pose = self.active_rcd.named_pose_by_name(pose_name)
        if pose is None:
            avail = [p.name for p in self.active_rcd.named_poses]
            return {"executed": False, "status": "unknown_pose", "message": f"Unknown pose '{pose_name}'. Available: {avail}"}
        return await self.move_joints(pose.angles_deg, duration_ms=duration_ms or pose.duration_ms)

    async def set_gripper(
        self, value: float, duration_ms: int = 350, bump_rev: bool = True,
        vision_revision: int | None = None,
    ) -> dict[str, Any]:
        if self._vision_lock.locked() and vision_revision is None:
            return {"executed": False, "status": "vision_busy"}
        if vision_revision is not None:
            if self._estop_flag:
                return {"executed": False, "status": "estopped"}
            if self.state_revision != vision_revision:
                return {"executed": False, "status": "stale_revision"}
        gjoint = self.active_rcd.joint_by_name("gripper") or self.active_rcd.joint_by_name("gripper_aperture")
        if gjoint is None:
            return {"executed": False, "status": "unsupported", "message": "No gripper on active robot."}
        if gjoint.name in self.disabled_joints:
            return {"executed": False, "status": "faulted_joint", "message": f"Joint '{gjoint.name}' is faulted/offline."}
        if self._effective_battery_pct() <= self.active_rcd.safety.min_battery_pct:
            return {"executed": False, "status": "low_battery", "message": "Power bus below cutoff."}

        target = max(gjoint.safe_min_deg, min(gjoint.safe_max_deg, float(value)))
        if not isinstance(self.driver, MujocoSO101Driver):
            move_res = await self.move_joints({gjoint.name: target}, duration_ms=max(duration_ms, self.active_rcd.safety.min_travel_ms), animate_steps=5, bump_rev=False, vision_revision=vision_revision)
            if move_res.get("status") == "estopped" or (vision_revision is not None and not move_res.get("executed")):
                return move_res
        fk_now = self.compute_fk_active(self.driver.current_angles)
        grip_res = await self.driver.set_gripper(target, tcp_xyz=fk_now.tcp_xyz)
        if vision_revision is not None:
            if self._estop_flag:
                return {"executed": False, "status": "estopped"}
            if self.state_revision != vision_revision:
                return {"executed": False, "status": "stale_revision"}
        self.driver.update_held_object(fk_now.tcp_xyz)
        fk_after = self.compute_fk_active(self.driver.current_angles)
        self.traces.record_frame(
            angles=self.driver.current_angles,
            tcp_xyz=fk_after.tcp_xyz,
            workspace_objects=self.driver.get_workspace_objects(),
            segments=[s.model_dump() for s in fk_after.segments],
            contacts=int(self.driver.get_telemetry().extra.get("contacts", 0)),
            note=f"gripper->{target:.0f}°",
        )
        if bump_rev:
            self._bump_revision("set_gripper")
        self.notify_frame_dirty()
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        grip_res["executed"] = True
        return grip_res

    def _find_workspace_obj(self, obj_id_or_label: str):
        low = obj_id_or_label.strip().lower()
        for o in self.driver.workspace_objects:
            if o.id.lower() == low or low in o.label.lower() or low in o.id.lower():
                return o
        return None

    async def inspect_workspace(self) -> dict[str, Any]:
        if "wrist_camera" in self.disabled_sensors:
            return {"available": False, "reason": "wrist_camera is offline/faulted. Cannot visually inspect workspace."}
        fk = self.get_fk()
        items = []
        for obj in self.driver.workspace_objects:
            px, py, pz = obj.position_xyz
            dist = math.sqrt((px - 0.069) ** 2 + py ** 2 + (pz - 0.116) ** 2)
            max_r = self.active_rcd.safety.max_reach_m
            items.append(
                {
                    "id": obj.id,
                    "label": obj.label,
                    "shape": obj.shape,
                    "position_xyz": obj.position_xyz,
                    "size_m": obj.size_m,
                    "color": obj.color,
                    "graspable": obj.graspable,
                    "held": obj.held,
                    "distance_from_shoulder_m": round(dist, 3),
                    "within_reach": (dist <= max_r) if max_r is not None else True,
                }
            )
        return {
            "available": True,
            "camera": "wrist_camera",
            "backend": self.physics_backend,
            "revision": self.state_revision,
            "max_reach_m": self.active_rcd.safety.max_reach_m,
            "current_tcp_xyz": fk.tcp_xyz,
            "objects": items,
        }

    async def pick_and_place(
        self, object_id: str, destination: str | list[float] = "green_bin"
    ) -> dict[str, Any]:
        req = JobRequest(
            purpose=f"Pick {object_id} and place in {destination}",
            expected_revision=self.state_revision,
            steps=[
                {
                    "kind": "pick_and_place",
                    "params": {"object_id": object_id, "destination": destination},
                    "label": f"pick_place_{object_id}",
                }
            ],
        )
        job = self.compile_job_request(req)
        if not job.valid:
            return {
                "executed": False,
                "status": job.rejection_code or "unreachable",
                "reason": job.rejection_reason,
                "job_id": job.job_id,
            }
        rec = await self.run_job(job.job_id, expected_revision=job.compiled_at_revision)
        obj = self._find_workspace_obj(object_id)
        dropped = next((s.get("dropped_in_bin") for s in rec.step_outcomes if s.get("dropped_in_bin")), None)
        return {
            "executed": rec.outcome == "completed",
            "status": "ok" if rec.outcome == "completed" else rec.outcome,
            "job_id": job.job_id,
            "digest": job.digest,
            "trace_id": rec.trace_id,
            "object_id": object_id,
            "destination": str(destination),
            "dropped_in_bin": dropped,
            "final_object_pos": obj.position_xyz if obj else None,
            "reason": rec.error,
        }

    async def play_onboard_action(self, action_name: str) -> dict[str, Any]:
        res = await self.driver.play_action(action_name)
        self._bump_revision("play_action")
        self.notify_frame_dirty()
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return res

    async def kinesthetic_read_pose(self) -> dict[str, Any]:
        angles = await self.driver.read_joints()
        self.notify_frame_dirty()
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return {"status": "ok", "angles": angles}

    async def set_leds(self, on: bool) -> dict[str, Any]:
        await self.driver.set_leds(on)
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return {"status": "ok", "leds_on": bool(on)}

    async def drive_rover(
        self, linear_mps: float, angular_rps: float = 0.0, duration_s: float = 1.0
    ) -> dict[str, Any]:
        if self.active_rcd.morphology != "differential_rover":
            return {"executed": False, "status": "unsupported", "reason": f"{self.active_rcd.name} has no wheels."}

        def _on_step() -> None:
            self.notify_frame_dirty()
            self._emit({"type": "frame_update", "frame": self.get_frame_delta()})

        if isinstance(self.driver, MujocoRoverDriver):
            res = await self.driver.drive_velocity(linear_mps, angular_rps, duration_s, on_step=_on_step)
        else:
            res = await self.driver.drive_velocity(linear_mps, angular_rps, duration_s)
        self._bump_revision("drive_rover")
        self.notify_frame_dirty()
        self._emit({"type": "state_update", "snapshot": self.get_snapshot()})
        return {"executed": True, **res}

    async def read_sensors(self) -> dict[str, Any]:
        return await self.driver.read_sensors()

    async def emergency_stop(self) -> dict[str, Any]:
        self._estop_flag = True
        self.preview_angles = None
        await self.driver.stop()
        await self.driver.power_off_servos()
        self._bump_revision("estop")
        self.notify_frame_dirty()
        snap = self.get_snapshot()
        self._emit({"type": "estop", "snapshot": snap})
        return {
            "status": "estop_engaged",
            "servos_powered": False,
            "state_revision": self.state_revision,
        }
