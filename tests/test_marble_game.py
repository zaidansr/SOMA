"""Automated tests for the SO-101 Marble Sorting Game Environment."""

import asyncio

from fastapi.testclient import TestClient

from soma.game import MARBLE_SORT_OBJECTS, _classify_zone
from soma.hardware.mujoco_driver import MujocoSO101Driver, mujoco_available
from soma.schema import RobotCapabilityDescriptor
from soma.web.server import create_app


def _close_app_driver(app) -> None:
    drv = getattr(getattr(app.state, "runtime", None), "driver", None)
    if drv is not None and hasattr(drv, "close"):
        drv.close()


def test_marble_must_be_inside_walls_and_at_floor_height():
    assert _classify_zone(0.185, 0.185, 0.021) == "green_box"
    assert _classify_zone(0.185, 0.185, 0.052) == "outside"
    assert _classify_zone(0.230, -0.185, 0.021) == "outside"


def test_mujoco_marble_arena_loads_and_ik():
    assert mujoco_available(), "MuJoCo SO-101 assets must be present"
    rcd = RobotCapabilityDescriptor.load_yaml("robots/so101_arm.yaml")
    drv = MujocoSO101Driver(
        rcd,
        env_id="marble_sort",
        initial_objects=MARBLE_SORT_OBJECTS,
    )
    try:
        expected_marbles = {
            "green_ball_1",
            "green_ball_2",
            "green_ball_3",
            "blue_ball_1",
            "blue_ball_2",
            "blue_ball_3",
        }
        spheres = [o for o in drv.workspace_objects if o.shape == "sphere"]
        discovered_ids = {o.id for o in spheres}
        assert discovered_ids == expected_marbles, f"Unexpected marbles: {discovered_ids}"

        for obj in spheres:
            ik = drv.solve_exact_ik(obj.position_xyz)
            assert ik.reachable, f"{obj.id} unreachable at {obj.position_xyz}: {ik}"
            assert ik.residual_mm < 5.0, f"{obj.id} residual too high: {ik.residual_mm:.2f} mm"

        for box_name, target in (
            ("green_box", [0.185, 0.185, 0.052]),
            ("blue_box", [0.185, -0.185, 0.052]),
        ):
            ik = drv.solve_exact_ik(target)
            assert ik.reachable, f"{box_name} unreachable at {target}: {ik}"
            assert ik.residual_mm < 5.0, f"{box_name} residual too high: {ik.residual_mm:.2f} mm"

        async def _cams():
            ov = await drv.render_camera_png("sim_overview", 320, 240)
            wr = await drv.render_camera_png("sim_wrist", 320, 240)
            assert ov[:8] == b"\x89PNG\r\n\x1a\n" and len(ov) > 5000
            assert wr[:8] == b"\x89PNG\r\n\x1a\n" and len(wr) > 5000

        asyncio.run(_cams())
    finally:
        drv.close()


def test_sort_single_green_ball_into_green_box():
    app = create_app(default_env="marble_sort")
    with TestClient(app) as client:
        resp = client.post(
            "/api/agent/run",
            json={"prompt": "Put a green ball from the box into the green box"},
        )
        assert resp.status_code == 200, resp.text
        run = resp.json()
        assert run["hardware_dispatched"] is True

        state_resp = client.get("/api/game/state")
        assert state_resp.status_code == 200
        state = state_resp.json()
        assert state["green_sorted"] == 1
        assert state["blue_sorted"] == 0
        assert state["misplaced"] == 0
        assert state["score"] >= 100
        assert state["status"] == "playing"

        green_in_box = [
            m
            for m in state["marble_statuses"]
            if m["id"].startswith("green_ball_") and m["zone"] == "green_box"
        ]
        assert len(green_in_box) == 1


def test_sort_all_green_and_blue_balls_victory():
    app = create_app(default_env="marble_sort")
    with TestClient(app) as client:
        resp = client.post(
            "/api/agent/run",
            json={"prompt": "Sort all the blue and green balls into their matching boxes"},
        )
        assert resp.status_code == 200, resp.text
        run = resp.json()
        assert run["hardware_dispatched"] is True
        assert run["trace_id"] is not None

        state_resp = client.get("/api/game/state")
        assert state_resp.status_code == 200
        state = state_resp.json()
        assert state["green_sorted"] == 3
        assert state["blue_sorted"] == 3
        assert state["misplaced"] == 0
        assert state["status"] == "victory"
        assert state["score"] == 800
        assert state["progress_pct"] == 100.0

        trace_resp = client.get(f"/api/traces/{run['trace_id']}")
        assert trace_resp.status_code == 200
        trace = trace_resp.json()
        assert len(trace["frames"]) >= 12


def test_frictionless_pads_lose_marble_on_lift():
    app = create_app(default_env="marble_sort")
    with TestClient(app) as client:
        driver = app.state.runtime.driver
        assert driver.model.neq == 0
        for name in ("fixed_pad", "moving_pad"):
            driver.model.geom(name).friction[:] = 0
        result = client.post("/api/game/sort-one", json={"color": "green"}).json()
        assert not result["executed"]
        assert "Lost finger contact" in result["error"]
        assert result["game_state"]["moves_succeeded"] == 0
        assert result["game_state"]["score"] == 0
        assert not any(obj.held for obj in driver.workspace_objects)


def test_shuffle_reset_and_mcp_game_tools():
    app = create_app(default_env="marble_sort")
    with TestClient(app) as client:
        tools_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
        assert "get_game_state" in tool_names
        assert "sort_one_marble" in tool_names
        assert "sort_all_marbles" in tool_names

        prof_resp = client.post("/api/mcp/profile", json={"profile": "readonly"})
        assert prof_resp.status_code == 200
        ro_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert ro_resp.status_code == 200
        ro_names = {t["name"] for t in ro_resp.json()["result"]["tools"]}
        assert "get_game_state" in ro_names
        assert "sort_one_marble" not in ro_names
        assert "sort_all_marbles" not in ro_names

        reset_resp = client.post("/api/game/reset", json={"randomize": True})
        assert reset_resp.status_code == 200
        game = client.get("/api/game/state").json()
        assert game["green_sorted"] == 0
        assert game["blue_sorted"] == 0
        assert game["remaining_in_tray"] == 6
        assert game["status"] == "ready"


def test_hotswap_resets_game_counters_and_unreachable_ik_clears_preview():
    app = create_app(default_env="marble_sort")
    with TestClient(app) as client:
        # Sort 1 green marble -> counters increment
        sort_res = client.post("/api/game/sort-one", json={"color": "green"}).json()
        assert sort_res["executed"] is True
        gs_before = client.get("/api/game/state").json()
        assert gs_before["green_sorted"] == 1
        assert gs_before["moves_attempted"] == 1
        assert gs_before["moves_succeeded"] == 1

        # Hot-swap to rover and back -> counters and arena reset together
        assert client.post("/api/robots/select", json={"robot_id": "rover_2wd"}).status_code == 200
        assert client.post("/api/robots/select", json={"robot_id": "so101_arm"}).status_code == 200
        gs_after = client.get("/api/game/state").json()
        assert gs_after["green_sorted"] == 0
        assert gs_after["moves_attempted"] == 0
        assert gs_after["moves_succeeded"] == 0
        assert gs_after["remaining_in_tray"] == 6
        assert gs_after["score"] == 0
        assert gs_after["status"] == "ready"

        # Reachable IK preview sets preview_fk, unreachable IK clears it
        ok_ik = client.post("/api/robot/move-xyz", json={"target_xyz": [0.24, 0.05, 0.12], "dry_run": True}).json()
        assert ok_ik["ik"]["reachable"] is True
        assert client.get("/api/state").json()["preview_fk"] is not None

        bad_ik = client.post("/api/robot/move-xyz", json={"target_xyz": [0.90, 0.0, 0.10], "dry_run": True}).json()
        assert bad_ik["ik"]["reachable"] is False
        assert client.get("/api/state").json()["preview_fk"] is None
