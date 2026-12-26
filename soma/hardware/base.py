"""Abstract robot driver interface and universal digital twin driver."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ..schema import RobotCapabilityDescriptor, WorkspaceObjectSpec
from .alpha1s_protocol import (
    CMD_NAMES,
    cmd_exec_action,
    cmd_multi_servo,
    cmd_play_stop,
    cmd_read_battery,
    cmd_servo_led,
    cmd_servo_power_off,
    cmd_single_servo,
    cmd_volume,
    format_hex,
    ms_to_travel_units,
)
from .feetech_protocol import (
    BROADCAST_ID as FEETECH_BROADCAST,
    INST_SYNC_WRITE as FEETECH_SYNC_WRITE,
    INST_WRITE as FEETECH_WRITE,
    cmd_sync_write_positions,
    cmd_write_torque_enable,
    deg_to_ticks,
)


class PacketLogEntry(BaseModel):
    timestamp: float = Field(default_factory=time.time)
    direction: str  # "tx" | "rx"
    transport: str
    cmd_name: str
    hex_str: str
    summary: str


class DriverTelemetry(BaseModel):
    connected: bool = False
    mode: str = "simulated"  # "simulated" | "hardware"
    transport: str = "simulated"
    address: str = "digital-twin"
    battery_mv: int = 7400
    battery_pct: float = 95.0
    charging: bool = False
    servos_powered: bool = True
    leds_on: bool = True
    volume: int = 128
    fw_version: str = "twin-v0.1"
    hw_version: str = "virtual"
    hardware_armed: bool = False
    last_action: Optional[str] = None
    extra: dict = Field(default_factory=dict)


class RobotDriver(ABC):
    """Common async driver contract for real hardware and digital twins."""

    def __init__(
        self,
        rcd: RobotCapabilityDescriptor,
        initial_objects: Optional[list[WorkspaceObjectSpec]] = None,
    ):
        self.rcd = rcd
        self._angles: dict[str, float] = rcd.home_pose_dict()
        self._packet_log: deque[PacketLogEntry] = deque(maxlen=120)
        self._on_packet: Optional[Callable[[PacketLogEntry], None]] = None
        src_objs = initial_objects if initial_objects is not None else rcd.default_workspace_objects
        self._initial_objects: list[WorkspaceObjectSpec] = [o.model_copy(deep=True) for o in src_objs]
        self.workspace_objects: list[WorkspaceObjectSpec] = [o.model_copy(deep=True) for o in src_objs]

    def set_packet_callback(self, cb: Optional[Callable[[PacketLogEntry], None]]) -> None:
        self._on_packet = cb

    def _record_packet(
        self,
        direction: str,
        transport: str,
        cmd_code: int,
        frame: bytes,
        summary: str,
        cmd_name: Optional[str] = None,
    ) -> None:
        entry = PacketLogEntry(
            direction=direction,
            transport=transport,
            cmd_name=cmd_name or CMD_NAMES.get(cmd_code, f"0x{cmd_code:02X}"),
            hex_str=format_hex(frame),
            summary=summary,
        )
        self._packet_log.append(entry)
        if self._on_packet:
            self._on_packet(entry)

    @property
    def current_angles(self) -> dict[str, float]:
        return dict(self._angles)

    def get_packet_log(self, limit: int = 40) -> list[PacketLogEntry]:
        items = list(self._packet_log)
        return items[-limit:]

    def reset_workspace(self, randomize: bool = False) -> None:
        import random

        self.workspace_objects = [o.model_copy(deep=True) for o in self._initial_objects]
        if randomize:
            spheres = [o for o in self.workspace_objects if o.shape == "sphere"]
            if spheres:
                slots = [
                    [0.212, 0.030, 0.019], [0.247, -0.030, 0.019], [0.282, 0.022, 0.019],
                    [0.212, -0.030, 0.019], [0.247, 0.030, 0.019], [0.282, -0.022, 0.019],
                ]
                random.shuffle(slots)
                for obj, slot in zip(spheres, slots):
                    obj.position_xyz = list(slot)
                    obj.held = False

    def update_held_object(self, tcp_xyz: Optional[list[float]]) -> None:
        if tcp_xyz is None:
            return
        for obj in self.workspace_objects:
            if obj.held:
                obj.position_xyz = [
                    round(float(tcp_xyz[0]), 4),
                    round(float(tcp_xyz[1]), 4),
                    round(max(obj.size_m[2] * 0.5, float(tcp_xyz[2]) - 0.008), 4),
                ]

    def get_workspace_objects(self) -> list[dict]:
        return [o.model_dump() for o in self.workspace_objects]

    @abstractmethod
    async def connect(self, **kwargs) -> None: ...

    @abstractmethod
    async def disconnect(self) -> None: ...

    @abstractmethod
    async def set_joints(
        self, angles: dict[str, float], duration_ms: int = 500
    ) -> dict: ...

    @abstractmethod
    async def set_single_joint(
        self, joint_name: str, angle: float, duration_ms: int = 400
    ) -> dict: ...

    @abstractmethod
    async def read_joints(self) -> dict[str, float]: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def power_off_servos(self) -> None: ...

    @abstractmethod
    async def play_action(self, name: str) -> dict: ...

    @abstractmethod
    async def set_leds(self, on: bool) -> None: ...

    @abstractmethod
    async def set_volume(self, level: int) -> None: ...

    @abstractmethod
    async def read_battery(self) -> dict: ...

    @abstractmethod
    def get_telemetry(self) -> DriverTelemetry: ...

    async def set_armed(self, armed: bool) -> None:
        """Override in real hardware drivers."""

    async def set_gripper(
        self, value: float, tcp_xyz: Optional[list[float]] = None
    ) -> dict:
        """Close/open gripper and run proximity grasp/release physics."""
        gjoint = self.rcd.joint_by_name("gripper") or self.rcd.joint_by_name("gripper_aperture")
        if gjoint is None:
            return {"status": "unsupported", "message": "No gripper joint on this robot."}
        target = max(gjoint.safe_min_deg, min(gjoint.safe_max_deg, float(value)))
        self._angles[gjoint.name] = round(target, 1)

        closed = target <= 26.0
        grasped_obj: Optional[str] = None
        released_obj: Optional[str] = None
        dropped_in_bin: Optional[str] = None

        if closed and tcp_xyz is not None:
            # Latch nearest graspable object within 75mm of TCP if not already holding one
            already = next((o for o in self.workspace_objects if o.held), None)
            if already:
                grasped_obj = already.id
            else:
                best_obj = None
                best_d = 0.075
                for obj in self.workspace_objects:
                    if not obj.graspable:
                        continue
                    d = math.sqrt(
                        (obj.position_xyz[0] - tcp_xyz[0]) ** 2
                        + (obj.position_xyz[1] - tcp_xyz[1]) ** 2
                        + (obj.position_xyz[2] - tcp_xyz[2]) ** 2
                    )
                    if d < best_d:
                        best_d = d
                        best_obj = obj
                if best_obj is not None:
                    best_obj.held = True
                    grasped_obj = best_obj.id
        elif not closed:
            for obj in self.workspace_objects:
                if obj.held:
                    obj.held = False
                    released_obj = obj.id
                    # Snap onto table surface or into bin if hovering over a bin
                    z_rest = obj.size_m[2] * 0.5
                    for b in self.workspace_objects:
                        if b.shape == "bin" and b.id != "marble_tray":
                            dx = abs(obj.position_xyz[0] - b.position_xyz[0])
                            dy = abs(obj.position_xyz[1] - b.position_xyz[1])
                            if dx <= b.size_m[0] * 0.65 and dy <= b.size_m[1] * 0.65:
                                z_rest = b.size_m[2] * 0.25 + obj.size_m[2] * 0.5
                                if obj.shape != "sphere":
                                    obj.position_xyz[0] = b.position_xyz[0]
                                    obj.position_xyz[1] = b.position_xyz[1]
                                dropped_in_bin = b.id
                                break
                    obj.position_xyz[2] = round(z_rest, 4)

        force_n = round(6.4 if grasped_obj else max(0.0, (25.0 - target) * 0.14), 2)
        return {
            "status": "ok",
            "joint": gjoint.name,
            "value": round(target, 1),
            "unit": gjoint.unit,
            "closed": closed,
            "force_n": force_n,
            "grasped_object": grasped_obj,
            "released_object": released_obj,
            "dropped_in_bin": dropped_in_bin,
        }

    async def drive_velocity(
        self, linear_mps: float, angular_rps: float, duration_s: float
    ) -> dict:
        return {"status": "unsupported"}

    async def read_sensors(self) -> dict:
        return {"sensors": [s.name for s in self.rcd.sensors if s.available]}


class SimulatedDriver(RobotDriver):
    """Universal zero-hardware digital twin driver for any SOMA robot."""

    def __init__(
        self,
        rcd: RobotCapabilityDescriptor,
        initial_objects: Optional[list[WorkspaceObjectSpec]] = None,
    ):
        super().__init__(rcd, initial_objects=initial_objects)
        proto = rcd.hardware.protocol
        fw = {
            "feetech_sts3215": "sim-sts3215-v1.0",
            "alpha1s_v2": "twin-alpha1s-v2",
        }.get(proto, "twin-v0.1")
        mv = 7400 if proto == "feetech_sts3215" else (8120 if proto == "alpha1s_v2" else 12400)
        self._telemetry = DriverTelemetry(
            connected=True,
            mode="simulated",
            transport="simulated",
            address=f"twin://{rcd.id}",
            battery_mv=mv,
            battery_pct=96.0,
            charging=False,
            servos_powered=True,
            leds_on=True,
            fw_version=fw,
            hw_version="virtual-body",
            hardware_armed=False,
            extra={"rover_pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "servos": {}},
        )
        self._refresh_servo_telemetry()

    def _ordered_joints(self):
        return sorted(self.rcd.actuated_joints, key=lambda j: j.hardware_id)

    def _ordered_alpha_angles(self) -> list[int]:
        return [round(self._angles.get(j.name, j.home_deg)) for j in self._ordered_joints()]

    def _refresh_servo_telemetry(self) -> None:
        if self.rcd.hardware.protocol != "feetech_sts3215":
            return
        holding = any(o.held for o in self.workspace_objects)
        servos = {}
        for j in self._ordered_joints():
            ang = self._angles.get(j.name, j.home_deg)
            load = 28.0 if (holding and j.name == "gripper") else (14.5 if holding else 4.2)
            servos[j.name] = {
                "id": j.hardware_id,
                "angle_deg": round(ang, 1),
                "ticks": deg_to_ticks(ang),
                "load_pct": load if self._telemetry.servos_powered else 0.0,
                "temp_c": 34.0 if holding else 29.0,
                "voltage_v": 7.4,
            }
        self._telemetry.extra["servos"] = servos

    async def connect(self, **kwargs) -> None:
        self._telemetry.connected = True

    async def disconnect(self) -> None:
        self._telemetry.connected = False

    async def set_joints(self, angles: dict[str, float], duration_ms: int = 500) -> dict:
        for k, v in angles.items():
            if k in self._angles:
                self._angles[k] = round(float(v), 2)
        self._telemetry.servos_powered = True
        self._refresh_servo_telemetry()

        proto = self.rcd.hardware.protocol
        if proto == "feetech_sts3215":
            pairs = [(j.hardware_id, self._angles.get(j.name, j.home_deg)) for j in self._ordered_joints()]
            spd = max(180, min(2400, round(600000.0 / max(180, duration_ms))))
            pkt = cmd_sync_write_positions(pairs, speed_ticks=spd)
            self._record_packet(
                "tx", "sts3215_sim", FEETECH_SYNC_WRITE, pkt,
                f"[SIM] STS3215 SYNC_WRITE {len(pairs)} servos @ {spd} ticks/s",
                cmd_name="SYNC_WRITE_POS",
            )
        elif proto == "alpha1s_v2" and len(self.rcd.actuated_joints) == 16:
            frame = cmd_multi_servo(
                self._ordered_alpha_angles(), run_time=ms_to_travel_units(duration_ms)
            )
            self._record_packet(
                "tx", "simulated", 0x23, frame,
                f"[TWIN] MULTI_SERVO 16ch t={duration_ms}ms",
            )
        return {"status": "ok", "mode": "simulated", "angles": self.current_angles}

    async def set_single_joint(
        self, joint_name: str, angle: float, duration_ms: int = 400
    ) -> dict:
        if joint_name in self._angles:
            self._angles[joint_name] = round(float(angle), 2)
        self._telemetry.servos_powered = True
        self._refresh_servo_telemetry()
        spec = self.rcd.joint_by_name(joint_name)
        if spec and self.rcd.hardware.protocol == "feetech_sts3215":
            pkt = cmd_sync_write_positions([(spec.hardware_id, angle)], speed_ticks=900)
            self._record_packet(
                "tx", "sts3215_sim", FEETECH_SYNC_WRITE, pkt,
                f"[SIM] STS3215 ID={spec.hardware_id} ({joint_name}) -> {angle:.1f}° ({deg_to_ticks(angle)} ticks)",
                cmd_name="WRITE_GOAL_POS",
            )
        elif spec and self.rcd.hardware.protocol == "alpha1s_v2" and 1 <= spec.hardware_id <= 16:
            frame = cmd_single_servo(
                spec.hardware_id, angle, run_time=ms_to_travel_units(duration_ms)
            )
            self._record_packet(
                "tx", "simulated", 0x22, frame,
                f"[TWIN] SINGLE_SERVO id={spec.hardware_id} ({joint_name}) -> {angle:.0f}°",
            )
        return {"status": "ok", "mode": "simulated", "joint": joint_name, "angle": angle}

    async def read_joints(self) -> dict[str, float]:
        return self.current_angles

    async def stop(self) -> None:
        self._telemetry.last_action = "stop"
        proto = self.rcd.hardware.protocol
        if proto == "feetech_sts3215":
            pkt = cmd_write_torque_enable(FEETECH_BROADCAST, False)
            self._record_packet(
                "tx", "sts3215_sim", FEETECH_WRITE, pkt,
                "[SIM] STS3215 BROADCAST TORQUE_DISABLE (ESTOP)",
                cmd_name="TORQUE_DISABLE",
            )
        elif proto == "alpha1s_v2":
            self._record_packet("tx", "simulated", 0x05, cmd_play_stop(), "[TWIN] PLAY_STOP")

    async def power_off_servos(self) -> None:
        self._telemetry.servos_powered = False
        self._refresh_servo_telemetry()
        proto = self.rcd.hardware.protocol
        if proto == "feetech_sts3215":
            pkt = cmd_write_torque_enable(FEETECH_BROADCAST, False)
            self._record_packet(
                "tx", "sts3215_sim", FEETECH_WRITE, pkt,
                "[SIM] STS3215 TORQUE_DISABLE (limp)",
                cmd_name="TORQUE_DISABLE",
            )
        elif proto == "alpha1s_v2":
            self._record_packet(
                "tx", "simulated", 0x0C, cmd_servo_power_off(), "[TWIN] SERVO_POWER_OFF (limp)"
            )

    async def play_action(self, name: str) -> dict:
        self._telemetry.last_action = name
        self._telemetry.servos_powered = True
        if self.rcd.hardware.protocol == "alpha1s_v2":
            self._record_packet(
                "tx", "simulated", 0x03, cmd_exec_action(name),
                f"[TWIN] ACTION_LIST_EXEC '{name}'",
            )
        return {"status": "ok", "mode": "simulated", "action": name}

    async def set_leds(self, on: bool) -> None:
        self._telemetry.leds_on = bool(on)
        if self.rcd.hardware.protocol == "alpha1s_v2":
            self._record_packet(
                "tx", "simulated", 0x0D, cmd_servo_led(on),
                f"[TWIN] SERVO_LED {'ON' if on else 'OFF'}",
            )

    async def set_volume(self, level: int) -> None:
        self._telemetry.volume = max(0, min(255, int(level)))
        if self.rcd.hardware.protocol == "alpha1s_v2":
            self._record_packet(
                "tx", "simulated", 0x0B, cmd_volume(self._telemetry.volume),
                f"[TWIN] VOLUME {self._telemetry.volume}",
            )

    async def read_battery(self) -> dict:
        if self.rcd.hardware.protocol == "alpha1s_v2":
            self._record_packet("tx", "simulated", 0x18, cmd_read_battery(), "[TWIN] READ_BATTERY")
        return {
            "voltage_mv": self._telemetry.battery_mv,
            "percent": self._telemetry.battery_pct,
            "charging": self._telemetry.charging,
        }

    async def drive_velocity(
        self, linear_mps: float, angular_rps: float, duration_s: float
    ) -> dict:
        pose = self._telemetry.extra.setdefault("rover_pose", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        yaw_rad = math.radians(pose["yaw_deg"])
        yaw_new = yaw_rad + angular_rps * duration_s
        x_new = pose["x"] + linear_mps * duration_s * math.cos(yaw_rad)
        y_new = pose["y"] + linear_mps * duration_s * math.sin(yaw_rad)
        pose["x"] = round(x_new, 3)
        pose["y"] = round(y_new, 3)
        pose["yaw_deg"] = round(math.degrees(yaw_new) % 360.0, 1)
        wheel_deg = math.degrees((linear_mps * duration_s) / 0.055)
        if "left_wheel" in self._angles and "right_wheel" in self._angles:
            diff = math.degrees((angular_rps * duration_s * 0.12) / 0.055)
            self._angles["left_wheel"] = round((self._angles["left_wheel"] + wheel_deg - diff) % 360.0, 1)
            self._angles["right_wheel"] = round((self._angles["right_wheel"] + wheel_deg + diff) % 360.0, 1)
        return {"status": "ok", "pose": dict(pose), "linear_mps": linear_mps, "angular_rps": angular_rps}

    async def read_sensors(self) -> dict:
        if self.rcd.morphology == "differential_rover":
            pose = self._telemetry.extra.get("rover_pose", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
            pan = self._angles.get("mast_pan", 0.0)
            front_dist = max(0.35, round(2.2 - abs(pose["x"]) * 0.6, 2))
            return {
                "lidar_sectors_m": {
                    "front": front_dist,
                    "left": 1.65,
                    "right": 1.42,
                    "rear": 2.1,
                },
                "cliff_detected": False,
                "camera_fov_summary": (
                    f"Mast aimed at pan={pan:+.0f}°; clear desk/floor corridor "
                    f"{front_dist:.2f}m ahead."
                ),
                "rover_pose": pose,
            }
        if self.rcd.morphology == "manipulator_arm":
            self._refresh_servo_telemetry()
            return {
                "servos": self._telemetry.extra.get("servos", {}),
                "holding": next((o.id for o in self.workspace_objects if o.held), None),
                "objects": self.get_workspace_objects(),
            }
        return {
            "battery_pct": self._telemetry.battery_pct,
            "servos_powered": self._telemetry.servos_powered,
            "note": "No camera/LiDAR/force sensors on this robot.",
        }

    def get_telemetry(self) -> DriverTelemetry:
        self._refresh_servo_telemetry()
        return self._telemetry.model_copy(deep=True)
