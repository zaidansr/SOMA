"""End-to-end tests for FastAPI server, HTTP MCP endpoint, and SO-101 Local Embodied Agent."""

from fastapi.testclient import TestClient

from soma.web.server import create_app


def test_server_endpoints_and_mcp_http():
    app = create_app(default_robot_id="so101_arm")
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        st = client.get("/api/state").json()
        assert st["robot"]["id"] == "so101_arm"
        assert len(st["workspace_objects"]) == 4

        # MCP JSON-RPC handshake
        init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).json()
        assert init["result"]["serverInfo"]["name"] == "soma-mcp"

        tl = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()
        names = {t["name"] for t in tl["result"]["tools"]}
        assert "pick_and_place_object" in names
        assert "inspect_workspace" in names

        # Resource read
        res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "soma://robot/embodiment-brief"}}).json()
        assert "SO-101" in res["result"]["contents"][0]["text"]


def test_agent_pick_and_place_and_physical_refusals():
    app = create_app(default_robot_id="so101_arm")
    with TestClient(app) as client:
        # 1. Pick red cube -> green bin succeeds and moves object!
        r1 = client.post("/api/agent/run", json={"prompt": "Pick up the red cube and put it in the green bin"}).json()
        assert r1["hardware_dispatched"] is True
        assert "green_bin" in r1["final_response"]
        st = client.get("/api/state").json()
        red = next(o for o in st["workspace_objects"] if o["id"] == "red_cube")
        gbin = next(o for o in st["workspace_objects"] if o["id"] == "green_bin")
        assert abs(red["position_xyz"][0] - gbin["position_xyz"][0]) < 0.05
        assert abs(red["position_xyz"][1] - gbin["position_xyz"][1]) < 0.05

        # 2. Purple mug is outside 410mm reach ring -> MUST refuse!
        r2 = client.post("/api/agent/run", json={"prompt": "Pick up the purple mug"}).json()
        assert r2["hardware_dispatched"] is False
        assert "410mm" in r2["final_response"]

        # 3. Fixed base cannot drive -> MUST refuse!
        r3 = client.post("/api/agent/run", json={"prompt": "Drive across the room"}).json()
        assert r3["hardware_dispatched"] is False
        assert "cannot" in r3["final_response"].lower()

        # 4. Table collision safety gate blocks & recovers!
        r4 = client.post("/api/agent/run", json={"prompt": "Test table collision safety gate"}).json()
        assert any(s["verdict"] == "blocked" for s in r4["steps"])
        assert "BLOCKED" in r4["final_response"]

        # 5. Disable wrist_camera -> honest vision refusal!
        client.post("/api/faults", json={"disabled_sensors": ["wrist_camera"]})
        r5 = client.post("/api/agent/run", json={"prompt": "Inspect the tabletop workspace"}).json()
        assert "wrist_camera" in r5["final_response"]
        assert r5["hardware_dispatched"] is False
