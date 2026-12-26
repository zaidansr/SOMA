"""Core Robot Capability Descriptor (RCD) schema for SOMA.

Defines the typed physical, kinematic, sensory, affordance, safety, workspace,
and hardware self-model that allows AI agents to natively discover and reason
about any robot's real capabilities and hard physical limits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class LinkSpec(BaseModel):
    """Physical rigid link within the robot's kinematic tree."""

    name: str
    mass_kg: float = Field(default=0.05, ge=0.0)
    com_offset_xyz: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    length_m: float = Field(default=0.05, ge=0.0)
    radius_m: float = Field(default=0.02, ge=0.002)
    role: Literal[
        "torso",
        "head",
        "limb",
        "end_effector",
        "foot",
        "chassis",
        "wheel",
        "gripper",
    ] = "limb"
    color_hint: Optional[str] = None
    foot_polygon_xy: Optional[list[list[float]]] = None


class JointSpec(BaseModel):
    """Actuated or fixed joint connecting a parent link to a child link."""

    name: str
    hardware_id: int = Field(default=0, ge=0)
    group: str = "body"
    parent_link: str
    child_link: str
    origin_xyz: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    axis: list[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0])
    joint_type: Literal["revolute", "prismatic", "continuous", "fixed"] = "revolute"
    min_deg: float = 0.0
    max_deg: float = 180.0
    safe_min_deg: float = 0.0
    safe_max_deg: float = 180.0
    home_deg: float = 90.0
    direction: float = 1.0
    max_speed_deg_s: float = 180.0
    unit: str = "deg"
    description: str = ""


class SensorSpec(BaseModel):
    """Physical sensor or telemetry source present on the robot."""

    name: str
    sensor_type: str
    available: bool = True
    notes: str = ""


class AffordanceSpec(BaseModel):
    """High-level physical capability the robot can perform."""

    name: str
    category: Literal[
        "manipulation",
        "locomotion",
        "expression",
        "perception",
        "interaction",
        "telemetry",
    ]
    description: str
    required_joint_groups: list[str] = Field(default_factory=list)
    required_sensors: list[str] = Field(default_factory=list)
    min_battery_pct: float = 15.0
    requires_balance: bool = False


class NonCapabilitySpec(BaseModel):
    """Explicit statement of something this robot physically CANNOT do."""

    capability: str
    reason: str
    suggested_alternative: str = ""


class NamedPoseSpec(BaseModel):
    """Calibrated safe pose or keyframe reference."""

    name: str
    description: str
    angles_deg: dict[str, float]
    duration_ms: int = 500
    tags: list[str] = Field(default_factory=list)


class WorkspaceObjectSpec(BaseModel):
    """Interactive physical object inside or outside the robot's workspace."""

    id: str
    label: str
    shape: Literal["cube", "cylinder", "bin", "cup", "sphere"] = "cube"
    position_xyz: list[float]
    size_m: list[float]
    color: str = "#ef4444"
    color_tag: Optional[str] = None
    graspable: bool = True
    held: bool = False


class SafetySpec(BaseModel):
    """Physical safety envelope enforced prior to hardware dispatch."""

    require_balance_check: bool = True
    min_com_margin_mm: float = 5.0
    table_min_z_m: float = 0.015
    enforce_table_clearance: bool = False
    max_reach_m: Optional[float] = None
    min_battery_pct: float = 18.0
    max_joint_step_deg: float = 90.0
    min_travel_ms: int = 200
    allow_hardware_estop: bool = True


class HardwareSpec(BaseModel):
    """Physical transport & protocol metadata."""

    protocol: Literal[
        "feetech_sts3215",
        "alpha1s_v2",
        "simulated_arm",
        "simulated_rover",
        "generic_urdf",
    ] = "generic_urdf"
    transports: list[str] = Field(default_factory=lambda: ["simulated"])
    usb_vid: Optional[int] = None
    usb_pids: list[int] = Field(default_factory=list)
    baud_rate: int = 115200
    rfcomm_channel: int = 6
    onboard_actions: list[str] = Field(default_factory=list)


class RobotCapabilityDescriptor(BaseModel):
    """Complete self-describing capability manifest for any robot."""

    id: str
    name: str
    manufacturer: str = "Unknown"
    morphology: Literal[
        "bipedal_humanoid",
        "manipulator_arm",
        "differential_rover",
        "custom",
    ] = "custom"
    summary: str = ""
    dimensions_mm: list[float] = Field(default_factory=lambda: [200.0, 200.0, 200.0])
    total_mass_kg: float = 1.0
    root_link: str
    links: list[LinkSpec] = Field(default_factory=list)
    joints: list[JointSpec] = Field(default_factory=list)
    sensors: list[SensorSpec] = Field(default_factory=list)
    affordances: list[AffordanceSpec] = Field(default_factory=list)
    non_capabilities: list[NonCapabilitySpec] = Field(default_factory=list)
    named_poses: list[NamedPoseSpec] = Field(default_factory=list)
    default_workspace_objects: list[WorkspaceObjectSpec] = Field(default_factory=list)
    safety: SafetySpec = Field(default_factory=SafetySpec)
    hardware: HardwareSpec = Field(default_factory=HardwareSpec)

    @property
    def actuated_joints(self) -> list[JointSpec]:
        return [j for j in self.joints if j.joint_type != "fixed"]

    def joint_by_name(self, name: str) -> Optional[JointSpec]:
        for j in self.joints:
            if j.name == name:
                return j
        return None

    def joint_by_hardware_id(self, hw_id: int) -> Optional[JointSpec]:
        for j in self.joints:
            if j.hardware_id == hw_id and j.joint_type != "fixed":
                return j
        return None

    def link_by_name(self, name: str) -> Optional[LinkSpec]:
        for link in self.links:
            if link.name == name:
                return link
        return None

    def named_pose_by_name(self, name: str) -> Optional[NamedPoseSpec]:
        low = name.strip().lower()
        for pose in self.named_poses:
            if pose.name.lower() == low:
                return pose
        return None

    def home_pose_dict(self) -> dict[str, float]:
        return {j.name: float(j.home_deg) for j in self.actuated_joints}

    def home_pose_list(self) -> list[float]:
        ordered = sorted(self.actuated_joints, key=lambda j: j.hardware_id)
        return [float(j.home_deg) for j in ordered]

    def joint_groups(self) -> dict[str, list[JointSpec]]:
        groups: dict[str, list[JointSpec]] = {}
        for j in self.actuated_joints:
            groups.setdefault(j.group, []).append(j)
        return groups

    @classmethod
    def load_yaml(cls, path: str | Path) -> "RobotCapabilityDescriptor":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(
            self.model_dump(mode="json", exclude_none=True),
            sort_keys=False,
            allow_unicode=True,
        )
