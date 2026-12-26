"""Kinematics, 3D IK, reachability, tabletop collision & CoM balance tests."""

from pathlib import Path

from soma.kinematics import compute_fk, solve_ik, validate_pose
from soma.schema import RobotCapabilityDescriptor

ROBOTS = Path(__file__).resolve().parent.parent / "robots"


def test_so101_named_poses_and_reach():
    so = RobotCapabilityDescriptor.load_yaml(ROBOTS / "so101_arm.yaml")
    for pose in so.named_poses:
        rep = validate_pose(so, pose.angles_deg, current_angles=pose.angles_deg, duration_ms=650)
        assert rep.valid, f"SO-101 pose '{pose.name}' failed: {rep.violations}"
        assert rep.fk.tcp_xyz is not None
        assert rep.fk.min_link_z_m >= so.safety.table_min_z_m


def test_so101_ik_reachable_objects_and_distant_refusal():
    so = RobotCapabilityDescriptor.load_yaml(ROBOTS / "so101_arm.yaml")
    for obj_id in ("red_cube", "cyan_block", "green_bin"):
        obj = next(o for o in so.default_workspace_objects if o.id == obj_id)
        target = [obj.position_xyz[0], obj.position_xyz[1], obj.position_xyz[2] + (0.045 if obj.shape == "bin" else 0.005)]
        ik = solve_ik(so, target)
        assert ik.reachable, f"{obj_id} should be reachable: {ik}"
        assert ik.residual_mm < 10.0, f"{obj_id} residual too high: {ik.residual_mm}mm"

    mug = next(o for o in so.default_workspace_objects if o.id == "distant_mug")
    ik_mug = solve_ik(so, mug.position_xyz)
    assert not ik_mug.reachable
    assert "410mm" in ik_mug.reason


def test_so101_table_collision_gate_and_recovery():
    so = RobotCapabilityDescriptor.load_yaml(ROBOTS / "so101_arm.yaml")
    unsafe = {"shoulder_pan": 0.0, "shoulder_lift": 82.0, "elbow_flex": 68.0, "wrist_flex": 45.0, "wrist_roll": 0.0}
    rep = validate_pose(so, unsafe, duration_ms=650)
    assert not rep.valid
    assert any(v.kind == "table_collision" for v in rep.violations)
    assert rep.suggested_safe_pose is not None
    rec = validate_pose(so, rep.suggested_safe_pose, duration_ms=650)
    assert rec.valid, f"Recovered pose still invalid: {rec.violations}"


def test_rover_fk_valid():
    rover = RobotCapabilityDescriptor.load_yaml(ROBOTS / "rover_2wd.yaml")
    fk = compute_fk(rover, rover.home_pose_dict())
    assert len(fk.segments) == 4
    assert fk.is_balanced
