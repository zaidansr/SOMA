"""Tests for dynamic capability engine, MCP tool synthesis, and URDF/XML compilers."""

import asyncio

from soma.importers import import_ubtech_xml, import_urdf_xml
from soma.mcp_server import SomaMCPServer
from soma.runtime import SomaRuntime


def test_dynamic_mcp_tools_so101_and_fault_mutation():
    async def _run():
        rt = SomaRuntime(default_robot_id="so101_arm")
        mcp = SomaMCPServer(rt)
        tools = {t["name"] for t in mcp.synthesize_tools()}
        assert {"set_gripper", "pick_and_place_object", "inspect_workspace", "plan_cartesian_move"} <= tools
        assert "drive_rover" not in tools
        assert "play_onboard_action" not in tools

        # Disable wrist_camera -> inspect_workspace vanishes live!
        rt.set_faults(disabled_sensors=["wrist_camera"])
        tools_no_cam = {t["name"] for t in mcp.synthesize_tools()}
        assert "inspect_workspace" not in tools_no_cam

        # Disable gripper -> grasping & pick_and_place vanish live!
        rt.set_faults(disabled_joints=["gripper"], disabled_sensors=[])
        tools_no_grip = {t["name"] for t in mcp.synthesize_tools()}
        assert "set_gripper" not in tools_no_grip
        assert "pick_and_place_object" not in tools_no_grip
        move_tool = next(t for t in mcp.synthesize_tools() if t["name"] == "move_joints")
        assert "gripper" not in move_tool["inputSchema"]["properties"]["angles"]["properties"]

        # Hot-swap to rover_2wd (now runs in MuJoCo 3D!)
        await rt.switch_robot("rover_2wd")
        rover_tools = {t["name"] for t in mcp.synthesize_tools()}
        assert {"drive_rover", "read_environment_sensors"} <= rover_tools
        assert "set_gripper" not in rover_tools
        assert "ubtech_alpha_1s" not in rt.registry
        await rt.driver.disconnect()

    asyncio.run(_run())


def test_task_feasibility_refusals():
    rt = SomaRuntime(default_robot_id="so101_arm")
    assert rt.assess_task("Pick up the red cube").feasible == "yes"
    assert rt.assess_task("Drive across the room").feasible == "no"

    rt.set_faults(disabled_sensors=["wrist_camera"])
    assert rt.assess_task("Inspect the tabletop").feasible == "no"


def test_battery_threshold_boundary():
    async def _run():
        rt = SomaRuntime(default_robot_id="so101_arm", prefer_mujoco=False)
        try:
            # At exact 5%: workspace_perception (min 5%) stays available; cartesian_reach (min 12%) blocks
            rt.set_faults(simulated_battery_pct=5.0)
            affs_5 = {a["name"]: a for a in rt.get_snapshot()["capabilities"]["affordances"]}
            assert affs_5["workspace_perception"]["status"] == "available"
            assert affs_5["cartesian_reach"]["status"] == "unavailable"
            assert affs_5["pick_and_place"]["status"] == "unavailable"

            # At 4%: workspace_perception blocks with truthful threshold message
            rt.set_faults(simulated_battery_pct=4.0)
            affs_4 = {a["name"]: a for a in rt.get_snapshot()["capabilities"]["affordances"]}
            assert affs_4["workspace_perception"]["status"] == "unavailable"
            assert "4%" in affs_4["workspace_perception"]["reason"]
            assert "5%" in affs_4["workspace_perception"]["reason"]
        finally:
            await rt.driver.disconnect()

    asyncio.run(_run())


def test_urdf_and_ubtech_xml_importers():
    urdf = """<robot name="mini_arm">
      <link name="base_link"><inertial><mass value="0.8"/></inertial></link>
      <link name="arm_1"><inertial><mass value="0.2"/></inertial></link>
      <link name="tip"><inertial><mass value="0.1"/></inertial></link>
      <joint name="j1" type="revolute">
        <parent link="base_link"/><child link="arm_1"/>
        <origin xyz="0 0 0.08"/><axis xyz="0 0 1"/>
        <limit lower="-1.5" upper="1.5"/>
      </joint>
      <joint name="j2" type="revolute">
        <parent link="arm_1"/><child link="tip"/>
        <origin xyz="0 0 0.14"/><axis xyz="0 1 0"/>
        <limit lower="-1.0" upper="1.0"/>
      </joint>
    </robot>"""
    rcd = import_urdf_xml(urdf)
    assert rcd.id == "mini_arm"
    assert len(rcd.actuated_joints) == 2

    uxml = """<Motors>
      <Motor><ID>1</ID><Axis>1,0,0</Axis><InitAngle>90</InitAngle></Motor>
      <Motor><ID>4</ID><Axis>-1,0,0</Axis><InitAngle>90</InitAngle></Motor>
    </Motors>"""
    urcd = import_ubtech_xml(uxml)
    assert len(urcd.actuated_joints) == 2
