"""Universal robot description importers for SOMA.

Compiles ROS URDF XML, UBTECH Alpha1s_2.xml motor configs, or raw RCD
YAML/JSON manifests into validated RobotCapabilityDescriptor instances.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import yaml

from .schema import (
    AffordanceSpec,
    HardwareSpec,
    JointSpec,
    LinkSpec,
    NamedPoseSpec,
    NonCapabilitySpec,
    RobotCapabilityDescriptor,
    SafetySpec,
    SensorSpec,
)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip().lower()).strip("_")
    return slug or "imported_robot"


def _parse_floats(raw: Optional[str], default: list[float]) -> list[float]:
    if not raw:
        return list(default)
    parts = [float(x) for x in raw.replace(",", " ").split() if x.strip()]
    return parts if len(parts) == len(default) else list(default)


def _infer_group(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("grip", "finger", "jaw")):
        return "gripper"
    if any(k in low for k in ("wheel", "drive")):
        return "drive"
    if any(k in low for k in ("r_", "right")) and any(
        k in low for k in ("arm", "shoulder", "elbow", "wrist")
    ):
        return "right_arm"
    if any(k in low for k in ("l_", "left")) and any(
        k in low for k in ("arm", "shoulder", "elbow", "wrist")
    ):
        return "left_arm"
    if any(k in low for k in ("r_", "right")) and any(
        k in low for k in ("hip", "knee", "ankle", "leg")
    ):
        return "right_leg"
    if any(k in low for k in ("l_", "left")) and any(
        k in low for k in ("hip", "knee", "ankle", "leg")
    ):
        return "left_leg"
    if any(k in low for k in ("cam", "mast", "pan", "tilt", "head")):
        return "camera_mast"
    return "arm"


def _infer_role(name: str, is_root: bool, is_leaf: bool) -> str:
    low = name.lower()
    if "foot" in low or "sole" in low:
        return "foot"
    if "head" in low:
        return "head"
    if "wheel" in low:
        return "wheel"
    if any(k in low for k in ("grip", "jaw", "finger")):
        return "gripper"
    if is_root:
        return "chassis" if any(k in low for k in ("base", "chassis")) else "torso"
    if is_leaf:
        return "end_effector"
    return "limb"


def import_urdf_xml(
    xml_text: str, robot_id: Optional[str] = None
) -> RobotCapabilityDescriptor:
    """Compile a standard ROS URDF XML string into an RCD manifest."""
    root = ET.fromstring(xml_text)
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root tag for URDF, got <{root.tag}>")

    name = root.attrib.get("name", "URDF Robot")
    rid = _slugify(robot_id or name)

    raw_links = root.findall("link")
    raw_joints = root.findall("joint")
    if not raw_links:
        raise ValueError("URDF contains no <link> definitions")

    child_names: set[str] = set()
    parent_names: set[str] = set()
    for j in raw_joints:
        p = j.find("parent")
        c = j.find("child")
        if p is not None and "link" in p.attrib:
            parent_names.add(p.attrib["link"])
        if c is not None and "link" in c.attrib:
            child_names.add(c.attrib["link"])

    root_candidates = [
        lnk.attrib["name"]
        for lnk in raw_links
        if lnk.attrib.get("name") not in child_names
    ]
    root_link = root_candidates[0] if root_candidates else raw_links[0].attrib["name"]

    links: list[LinkSpec] = []
    total_mass = 0.0
    for lnk in raw_links:
        lname = lnk.attrib["name"]
        mass = 0.1
        com_xyz = [0.0, 0.0, 0.0]
        inertial = lnk.find("inertial")
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None and "value" in mass_el.attrib:
                mass = max(0.01, float(mass_el.attrib["value"]))
            orig = inertial.find("origin")
            if orig is not None:
                com_xyz = _parse_floats(orig.attrib.get("xyz"), [0.0, 0.0, 0.0])

        length_m = 0.12
        radius_m = 0.025
        visual = lnk.find("visual")
        if visual is not None:
            geom = visual.find("geometry")
            if geom is not None:
                cyl = geom.find("cylinder")
                box = geom.find("box")
                sph = geom.find("sphere")
                if cyl is not None:
                    length_m = float(cyl.attrib.get("length", 0.12))
                    radius_m = float(cyl.attrib.get("radius", 0.025))
                elif box is not None:
                    dims = _parse_floats(box.attrib.get("size"), [0.1, 0.1, 0.1])
                    length_m = max(dims)
                    radius_m = max(0.015, min(dims) * 0.5)
                elif sph is not None:
                    r = float(sph.attrib.get("radius", 0.04))
                    length_m = r * 2.0
                    radius_m = r

        role = _infer_role(
            lname,
            is_root=(lname == root_link),
            is_leaf=(lname not in parent_names),
        )
        foot_poly = None
        if role == "foot":
            foot_poly = [[-0.06, -0.035], [0.06, -0.035], [0.06, 0.035], [-0.06, 0.035]]
        elif role == "chassis" and lname == root_link:
            foot_poly = [[-0.12, -0.12], [0.12, -0.12], [0.12, 0.12], [-0.12, 0.12]]

        total_mass += mass
        links.append(
            LinkSpec(
                name=lname,
                mass_kg=round(mass, 4),
                com_offset_xyz=com_xyz,
                length_m=round(length_m, 4),
                radius_m=round(radius_m, 4),
                role=role,  # type: ignore[arg-type]
                foot_polygon_xy=foot_poly,
            )
        )

    joints: list[JointSpec] = []
    hw_id = 1
    for j in raw_joints:
        jname = j.attrib["name"]
        jtype_raw = j.attrib.get("type", "revolute").lower()
        if jtype_raw not in ("revolute", "prismatic", "continuous", "fixed"):
            jtype_raw = "revolute"
        p = j.find("parent")
        c = j.find("child")
        if p is None or c is None:
            continue
        parent_link = p.attrib["link"]
        child_link = c.attrib["link"]
        orig = j.find("origin")
        origin_xyz = _parse_floats(
            orig.attrib.get("xyz") if orig is not None else None, [0.0, 0.0, 0.0]
        )
        axis_el = j.find("axis")
        axis = _parse_floats(
            axis_el.attrib.get("xyz") if axis_el is not None else None, [0.0, 1.0, 0.0]
        )
        lim = j.find("limit")
        if jtype_raw == "prismatic":
            min_v = float(lim.attrib.get("lower", 0.0)) * 1000.0 if lim is not None else 0.0
            max_v = float(lim.attrib.get("upper", 0.08)) * 1000.0 if lim is not None else 80.0
            unit = "mm"
        elif jtype_raw == "continuous":
            min_v, max_v, unit = -360.0, 360.0, "deg"
        elif jtype_raw == "fixed":
            min_v, max_v, unit = 0.0, 0.0, "deg"
        else:
            lo = float(lim.attrib.get("lower", -math.pi / 2)) if lim is not None else -90.0
            hi = float(lim.attrib.get("upper", math.pi / 2)) if lim is not None else 90.0
            min_v = round(math.degrees(lo), 1)
            max_v = round(math.degrees(hi), 1)
            unit = "deg"

        home = round((min_v + max_v) / 2.0, 1)
        if min_v <= 0.0 <= max_v:
            home = 0.0

        margin = (max_v - min_v) * 0.03 if max_v > min_v else 0.0
        safe_min = round(min_v + margin, 1)
        safe_max = round(max_v - margin, 1)
        if safe_min > safe_max:
            safe_min, safe_max = min_v, max_v
        assigned_id = 0 if jtype_raw == "fixed" else hw_id
        if jtype_raw != "fixed":
            hw_id += 1

        joints.append(
            JointSpec(
                name=jname,
                hardware_id=assigned_id,
                group=_infer_group(jname),
                parent_link=parent_link,
                child_link=child_link,
                origin_xyz=origin_xyz,
                axis=axis,
                joint_type=jtype_raw,  # type: ignore[arg-type]
                min_deg=min_v,
                max_deg=max_v,
                safe_min_deg=safe_min,
                safe_max_deg=safe_max,
                home_deg=home,
                direction=1.0,
                max_speed_deg_s=120.0,
                unit=unit,
                description=f"URDF {jtype_raw} joint '{jname}' connecting {parent_link} -> {child_link}.",
            )
        )

    groups = {j.group for j in joints if j.joint_type != "fixed"}
    has_legs = "right_leg" in groups or "left_leg" in groups
    has_drive = "drive" in groups
    has_gripper = "gripper" in groups

    if has_legs:
        morphology = "bipedal_humanoid"
    elif has_drive:
        morphology = "differential_rover"
    elif joints:
        morphology = "manipulator_arm"
    else:
        morphology = "custom"

    affordances: list[AffordanceSpec] = []
    non_caps: list[NonCapabilitySpec] = []
    if has_drive:
        affordances.append(
            AffordanceSpec(
                name="planar_navigation",
                category="locomotion",
                description="Drive using imported wheel actuators.",
                required_joint_groups=["drive"],
            )
        )
    if groups - {"drive"}:
        affordances.append(
            AffordanceSpec(
                name="cartesian_reach" if not has_legs else "full_body_pose",
                category="manipulation" if not has_legs else "expression",
                description="Command imported articulated joints within safe URDF limits.",
                required_joint_groups=sorted(groups - {"drive"}),
                requires_balance=has_legs,
            )
        )
    if has_gripper:
        affordances.append(
            AffordanceSpec(
                name="object_grasping",
                category="manipulation",
                description="Actuate imported gripper joint.",
                required_joint_groups=["gripper"],
            )
        )
    else:
        non_caps.append(
            NonCapabilitySpec(
                capability="object_grasping",
                reason="No gripper or finger joints found in the imported URDF.",
                suggested_alternative="Use end-effector positioning or gesturing only.",
            )
        )

    non_caps.append(
        NonCapabilitySpec(
            capability="vision",
            reason="Standard URDF kinematics file declares no camera sensor stream.",
            suggested_alternative="Attach a camera sensor spec to enable perception tools.",
        )
    )

    home_angles = {j.name: j.home_deg for j in joints if j.joint_type != "fixed"}
    return RobotCapabilityDescriptor(
        id=rid,
        name=name,
        manufacturer="Imported URDF",
        morphology=morphology,  # type: ignore[arg-type]
        summary=f"Auto-compiled from ROS URDF ({len(links)} links, {hw_id - 1} actuated joints).",
        dimensions_mm=[250.0, 250.0, 400.0],
        total_mass_kg=round(total_mass, 3),
        root_link=root_link,
        links=links,
        joints=joints,
        sensors=[
            SensorSpec(
                name="virtual_state",
                sensor_type="battery",
                available=True,
                notes="Synthetic telemetry for compiled URDF twin.",
            )
        ],
        affordances=affordances,
        non_capabilities=non_caps,
        named_poses=[
            NamedPoseSpec(
                name="home",
                description="Neutral URDF reference pose.",
                angles_deg=home_angles,
                duration_ms=600,
                tags=["neutral", "reset"],
            )
        ],
        safety=SafetySpec(
            require_balance_check=has_legs,
            min_com_margin_mm=5.0 if has_legs else -100.0,
        ),
        hardware=HardwareSpec(protocol="generic_urdf", transports=["simulated"]),
    )


def import_ubtech_xml(
    xml_text: str, robot_id: str = "ubtech_alpha_xml"
) -> RobotCapabilityDescriptor:
    """Compile a UBTECH Alpha1s_2.xml <Motors> configuration into an RCD."""
    root = ET.fromstring(xml_text)
    motors = root.findall("Motor")
    if not motors:
        raise ValueError("UBTECH XML contains no <Motor> entries")

    links: list[LinkSpec] = [
        LinkSpec(name="torso", mass_kg=0.75, length_m=0.14, radius_m=0.055, role="torso"),
    ]
    joints: list[JointSpec] = []
    home_angles: dict[str, float] = {}

    for m in motors:
        mid = int(m.findtext("ID", "0"))
        axis = _parse_floats(m.findtext("Axis"), [0.0, 1.0, 0.0])
        init_angle = float(m.findtext("InitAngle", "90"))
        if mid in (1, 2, 3):
            group = "right_arm"
            parent = "torso" if mid == 1 else f"motor_{mid - 1}_link"
            orig = [0.0, -0.078, 0.02] if mid == 1 else [0.0, 0.0, -0.068]
        elif mid in (4, 5, 6):
            group = "left_arm"
            parent = "torso" if mid == 4 else f"motor_{mid - 1}_link"
            orig = [0.0, 0.078, 0.02] if mid == 4 else [0.0, 0.0, -0.068]
        elif mid in (7, 8, 9, 10, 11):
            group = "right_leg"
            parent = "torso" if mid == 7 else f"motor_{mid - 1}_link"
            orig = [0.0, -0.044, -0.08] if mid == 7 else [0.0, 0.0, -0.048]
        else:
            group = "left_leg"
            parent = "torso" if mid == 12 else f"motor_{mid - 1}_link"
            orig = [0.0, 0.044, -0.08] if mid == 12 else [0.0, 0.0, -0.048]

        child = f"motor_{mid}_link"
        jname = f"{group}_s{mid}"
        role = "foot" if mid in (11, 16) else ("end_effector" if mid in (3, 6) else "limb")
        links.append(
            LinkSpec(
                name=child,
                mass_kg=0.055,
                length_m=0.055,
                radius_m=0.02,
                role=role,  # type: ignore[arg-type]
                foot_polygon_xy=(
                    [[-0.055, -0.032], [0.058, -0.032], [0.058, 0.032], [-0.055, 0.032]]
                    if role == "foot"
                    else None
                ),
            )
        )
        joints.append(
            JointSpec(
                name=jname,
                hardware_id=mid,
                group=group,
                parent_link=parent,
                child_link=child,
                origin_xyz=orig,
                axis=axis,
                joint_type="revolute",
                min_deg=0.0,
                max_deg=180.0,
                safe_min_deg=5.0,
                safe_max_deg=175.0,
                home_deg=init_angle,
                direction=1.0,
                description=f"UBTECH motor ID {mid} ({group}), neutral init={init_angle}°.",
            )
        )
        home_angles[jname] = init_angle

    return RobotCapabilityDescriptor(
        id=_slugify(robot_id),
        name="UBTECH Alpha XML Import",
        manufacturer="UBTECH Robotics",
        morphology="bipedal_humanoid",
        summary=f"Auto-compiled directly from UBTECH <Motors> XML ({len(joints)} servos).",
        dimensions_mm=[113.0, 196.0, 398.0],
        total_mass_kg=1.63,
        root_link="torso",
        links=links,
        joints=joints,
        sensors=[
            SensorSpec(
                name="battery_monitor",
                sensor_type="battery",
                available=True,
                notes="Battery telemetry via opcode 0x18.",
            )
        ],
        affordances=[
            AffordanceSpec(
                name="upper_body_gesture",
                category="expression",
                description="Expressive arm gestures compiled from UBTECH XML.",
                required_joint_groups=["right_arm", "left_arm"],
                requires_balance=True,
            ),
            AffordanceSpec(
                name="full_body_pose",
                category="expression",
                description="Full-body multi-servo pose commands.",
                required_joint_groups=["right_arm", "left_arm", "right_leg", "left_leg"],
                requires_balance=True,
            ),
        ],
        non_capabilities=[
            NonCapabilitySpec(
                capability="vision",
                reason="No camera present in UBTECH motor XML specification.",
                suggested_alternative="Use external perception.",
            ),
            NonCapabilitySpec(
                capability="object_grasping",
                reason="No gripper/fingers present in UBTECH motor XML.",
                suggested_alternative="Gesture or point instead.",
            ),
        ],
        named_poses=[
            NamedPoseSpec(
                name="init_pose",
                description="Neutral InitAngle pose extracted from XML.",
                angles_deg=home_angles,
                duration_ms=700,
                tags=["neutral", "reset"],
            )
        ],
        safety=SafetySpec(require_balance_check=True, min_com_margin_mm=5.0),
        hardware=HardwareSpec(
            protocol="alpha1s_v2",
            transports=["usb_serial", "rfcomm", "ble", "simulated"],
            usb_vid=0x0483,
            usb_pids=[0x5740, 0x5750],
            baud_rate=115200,
            rfcomm_channel=6,
        ),
    )


def import_manifest_text(
    content: str, filename: str = ""
) -> RobotCapabilityDescriptor:
    """Auto-detect YAML, JSON, URDF XML, or UBTECH XML and compile to RCD."""
    stripped = content.strip()
    if not stripped:
        raise ValueError("Empty manifest content")

    low_name = filename.lower()
    if stripped.startswith("<") or low_name.endswith((".urdf", ".xml")):
        root = ET.fromstring(stripped)
        if root.tag == "robot":
            stem = Path(filename).stem if filename else None
            return import_urdf_xml(stripped, robot_id=stem)
        if root.tag == "Motors":
            stem = Path(filename).stem if filename else "ubtech_alpha_xml"
            return import_ubtech_xml(stripped, robot_id=stem)
        raise ValueError(f"Unsupported XML root tag: <{root.tag}> (expected <robot> or <Motors>)")

    if stripped.startswith("{") or low_name.endswith(".json"):
        data = json.loads(stripped)
        return RobotCapabilityDescriptor.model_validate(data)

    data = yaml.safe_load(stripped)
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML mapping representing a RobotCapabilityDescriptor")
    return RobotCapabilityDescriptor.model_validate(data)
