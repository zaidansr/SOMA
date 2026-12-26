"""Tests for real MuJoCo SO-101 physics, mj_jacSite IK, friction grasping, and MCP camera images."""

import asyncio
import base64
import struct
from io import BytesIO

from PIL import Image

from fastapi.testclient import TestClient

from soma.hardware.mujoco_driver import MujocoSO101Driver, mujoco_available
from soma.mcp_server import SomaMCPServer
from soma.runtime import SomaRuntime
from soma.schema import RobotCapabilityDescriptor
from soma.web.server import create_app


def test_mujoco_so101_ik_and_cameras():
    assert mujoco_available(), "MuJoCo SO-101 assets must be present"
    rcd = RobotCapabilityDescriptor.load_yaml("robots/so101_arm.yaml")
    drv = MujocoSO101Driver(rcd)
    try:
        assert drv.get_telemetry().extra["sim_time_s"] > 0.0

        # Exact analytic Jacobian IK accuracy
        for oid in ("red_cube", "cyan_block", "green_bin"):
            obj = next(o for o in drv.workspace_objects if o.id == oid)
            tgt = [obj.position_xyz[0], obj.position_xyz[1], obj.position_xyz[2] + (0.055 if obj.shape == "bin" else 0.008)]
            ik = drv.solve_exact_ik(tgt)
            assert ik.reachable, f"{oid} unreachable in MuJoCo: {ik}"
            assert ik.residual_mm < 5.0

        mug = next(o for o in drv.workspace_objects if o.id == "distant_mug")
        assert not drv.solve_exact_ik(mug.position_xyz).reachable

        # Real PNG camera snapshots
        async def _cams():
            ov = await drv.render_camera_png("sim_overview", 320, 240)
            wr = await drv.render_camera_png("sim_wrist", 320, 240)
            assert ov[:8] == b"\x89PNG\r\n\x1a\n" and len(ov) > 5000
            assert wr[:8] == b"\x89PNG\r\n\x1a\n" and len(wr) > 5000

        asyncio.run(_cams())
    finally:
        drv.close()


def test_mcp_camera_snapshot_image_block():
    app = create_app(default_robot_id="so101_arm")
    with TestClient(app) as client:
        r = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "camera_snapshot", "arguments": {"camera_name": "sim_overview"}},
            },
        ).json()
        content = r["result"]["content"]
        assert content[0]["type"] == "image"
        assert content[0]["mimeType"] == "image/png"
        raw = base64.b64decode(content[0]["data"])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        # REST camera endpoints
        ov_http = client.get("/api/camera/sim_overview.png")
        assert ov_http.status_code == 200 and ov_http.headers["content-type"] == "image/png"
        wr_http = client.get("/api/camera/sim_wrist.png")
        assert wr_http.status_code == 200 and wr_http.headers["content-type"] == "image/png"

        # Disable wrist_camera -> sim_wrist returns 503
        client.post("/api/faults", json={"disabled_sensors": ["wrist_camera"]})
        assert client.get("/api/camera/sim_wrist.png").status_code == 503


def test_fast_jpeg_endpoint_ws_camera_and_frame_delta():
    app = create_app(default_robot_id="so101_arm", default_env="marble_sort")
    with TestClient(app) as client:
        # 1. REST JPEG endpoint + cache hit at same sim_seq
        r1 = client.get("/api/camera/sim_overview.jpg?w=480&h=360&q=82")
        assert r1.status_code == 200
        assert r1.headers["content-type"] == "image/jpeg"
        assert r1.headers["cache-control"] == "no-store"
        assert r1.content[:2] == b"\xff\xd8" and len(r1.content) > 2000

        drv = app.state.runtime.driver
        seq_before = drv.sim_seq
        r2 = client.get("/api/camera/sim_overview.jpg?w=480&h=360&q=82")
        assert r2.status_code == 200 and r2.content == r1.content
        assert drv.sim_seq == seq_before
        assert len(getattr(drv, "_camera_frames", {})) >= 1

        # 2. Wrist JPEG 503 when disabled, 200 when cleared
        client.post("/api/faults", json={"disabled_sensors": ["wrist_camera"]})
        assert client.get("/api/camera/sim_wrist.jpg?w=240&h=180&q=82").status_code == 503
        client.post("/api/faults", json={"disabled_sensors": []})
        wr = client.get("/api/camera/sim_wrist.jpg?w=240&h=180&q=82")
        assert wr.status_code == 200 and wr.content[:2] == b"\xff\xd8"

        # 3. Compact frame delta structure (no robot / capabilities bloat)
        delta = app.state.runtime.get_frame_delta()
        for key in ("angles", "fk", "workspace_objects", "game_state", "sim_frame_seq", "contacts", "sim_time_s"):
            assert key in delta
        assert "robot" not in delta
        assert "capabilities" not in delta

        # 4. Binary WS /ws/camera streaming (>BII header + JPEG payload + ack)
        with client.websocket_connect("/ws/camera") as ws:
            ws.send_json(
                {
                    "type": "config",
                    "active": True,
                    "epoch": 1,
                    "overview": [480, 360],
                    "settled_overview": [960, 720],
                    "wrist": [240, 180],
                    "wrist_divider": 2,
                    "quality": 82,
                }
            )
            seen_cams = set()
            for _ in range(2):
                pkt = ws.receive_bytes()
                assert len(pkt) > 100
                cam_id, epoch, seq = struct.unpack(">BII", pkt[:9])
                assert epoch == 1
                assert cam_id in (0, 1)
                assert pkt[9:11] == b"\xff\xd8"
                seen_cams.add(cam_id)
                ws.send_json({"type": "ack", "epoch": epoch, "seq": seq})
            assert seen_cams == {0, 1}
            refined = ws.receive_bytes()
            assert struct.unpack(">BII", refined[:9]) == (0, 1, 3)
            with Image.open(BytesIO(refined[9:])) as frame:
                assert frame.size == (960, 720)
