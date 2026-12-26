"""Exercise Studio integration without using a subscription in CI."""
from fastapi.testclient import TestClient

from soma import codex_bridge
from soma.web.server import create_app


def test_codex_discovery_and_isolation(monkeypatch):
    async def plan(prompt, tools, invoke, model):
        names = {t["name"] for t in tools}
        assert "introspect_robot" in names and "vision_sort_marbles" in names
        assert "error" in await invoke("shell", {})
        assert (await invoke("introspect_robot", {}))["env_id"] == "marble_sort"
        return "Inspected arm."

    monkeypatch.setattr(codex_bridge, "plan", plan)
    with TestClient(create_app(default_env="marble_sort")) as client:
        body = {"provider": "codex", "prompt": "Describe the robot."}
        assert client.post("/api/agent/run", json=body, headers={"Origin": "https://example.com"}).status_code == 403
        result = client.post("/api/agent/run", json=body).json()
        assert result["provider"] == "codex" and not result["hardware_dispatched"]
        assert result["final_response"] == "Inspected arm."


def test_codex_missing_login_never_runs_local(monkeypatch):
    async def fail(*args):
        raise codex_bridge.CodexError("Sign in required")

    monkeypatch.setattr(codex_bridge, "plan", fail)
    with TestClient(create_app(default_env="marble_sort")) as client:
        res = client.post("/api/agent/run", json={"provider": "codex", "prompt": "Sort all marbles"})
        assert res.status_code == 503
        assert client.get("/api/game/state").json()["score"] == 0


def test_block_transfer_compartments():
    with TestClient(create_app(default_env="block_transfer")) as client:
        res = client.post("/api/agent/run", json={"prompt": "Transfer both blocks to the green bin."})
        assert res.json()["hardware_dispatched"]
        state = client.get("/api/state").json()
        pos = {o["id"]: o["position_xyz"] for o in state["workspace_objects"]}
        assert pos["red_cube"][0] < pos["green_bin"][0] < pos["cyan_block"][0]
        assert all(abs(pos[key][1] + 0.17) < 0.025 for key in ("red_cube", "cyan_block"))


def test_real_vision_sort_clears_occlusion_and_verifies():
    with TestClient(create_app(default_env="marble_sort")) as client:
        result = client.post("/api/vision/sort", json={"limit": 6}).json()
        assert result["status"] == "completed", result["message"]
        assert result["sorted"] == 6
        assert client.get("/api/game/state").json()["score"] == 800
        assert client.get("/api/vision/status").json()["trajectory"]


def test_real_slip_reacquires_displaced_marble():
    app = create_app(default_env="marble_sort")
    with TestClient(app) as client:
        runtime = app.state.runtime
        pads = [runtime.driver.model.geom(name) for name in ("fixed_pad", "moving_pad")]
        original = [pad.friction.copy() for pad in pads]
        for pad in pads:
            pad.friction[:] = 0

        def restore(event):
            if event.get("type") == "vision_update" and event["vision"]["phase"] == "recovering":
                for pad, values in zip(pads, original):
                    pad.friction[:] = values

        runtime.subscribe(restore)
        result = client.post("/api/vision/sort", json={"color": "green", "limit": 1}).json()
        assert result["status"] == "completed"
        failed, recovered = result["history"]
        assert failed["outcome"] == "failed" and recovered["outcome"] == "sorted"
        assert failed["marble_id"] == recovered["marble_id"]
        assert failed["xyz"] != recovered["xyz"]

