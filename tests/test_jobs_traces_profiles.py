"""Tests for RUA-inspired compiled jobs, revision fencing, traces, and MCP tool profiles."""

import asyncio

from fastapi.testclient import TestClient

from soma.jobs import JobRequest, JobStep
from soma.mcp_server import SomaMCPServer
from soma.runtime import SomaRuntime
from soma.web.server import create_app


def test_compiled_job_fencing_and_path_safety():
    async def _run():
        rt = SomaRuntime(default_robot_id="so101_arm")
        try:
            rev0 = rt.state_revision

            # Unsafe downward slam MUST be rejected by path-sampled compiler
            bad_job = rt.compile_job_request(
                JobRequest(
                    purpose="slam table",
                    expected_revision=rev0,
                    steps=[
                        JobStep(
                            kind="move_joints",
                            params={"angles": {"shoulder_pan": 0, "shoulder_lift": 55, "elbow_flex": 35, "wrist_flex": 35}},
                        )
                    ],
                )
            )
            assert not bad_job.valid
            assert bad_job.rejection_code == "safety_violation"

            # Valid job compiles cleanly with SHA-256 digest
            good = rt.compile_job_request(
                JobRequest(
                    purpose="reach inspect",
                    expected_revision=rev0,
                    steps=[JobStep(kind="named_pose", params={"pose_name": "inspect_table"})],
                )
            )
            assert good.valid and len(good.digest) == 16 and good.checked_samples >= 5

            # Bump revision via E-STOP -> running stale job MUST reject!
            await rt.emergency_stop()
            rec_stale = await rt.run_job(good.job_id)
            assert rec_stale.outcome == "rejected_stale_revision"

            # Re-compile at current revision -> runs and records a replayable trace!
            fresh = rt.compile_job_request(
                JobRequest(
                    purpose="inspect fresh",
                    expected_revision=rt.state_revision,
                    steps=[JobStep(kind="named_pose", params={"pose_name": "home_ready"})],
                )
            )
            assert fresh.valid
            rec_ok = await rt.run_job(fresh.job_id, expected_revision=fresh.compiled_at_revision)
            assert rec_ok.outcome == "completed"
            assert rec_ok.trace_id is not None
            tr = rt.traces.get_trace(rec_ok.trace_id)
            assert tr is not None and len(tr.frames) > 0
        finally:
            await rt.driver.disconnect()

    asyncio.run(_run())


def test_mcp_tool_profiles():
    app = create_app(default_robot_id="so101_arm")
    with TestClient(app) as client:
        # readonly -> ZERO direct actuation tools and NO run_compiled_job!
        client.post("/api/mcp/profile", json={"profile": "readonly"})
        t_ro = {t["name"] for t in client.get("/api/mcp/config").json()["tools"]}
        assert "introspect_robot" in t_ro
        assert "camera_snapshot" in t_ro
        assert "compile_job" in t_ro
        assert "move_joints" not in t_ro
        assert "run_compiled_job" not in t_ro
        assert "pick_and_place_object" not in t_ro

        # compiled_jobs -> has compile_job + run_compiled_job, NO direct move_joints!
        client.post("/api/mcp/profile", json={"profile": "compiled_jobs"})
        t_cj = {t["name"] for t in client.get("/api/mcp/config").json()["tools"]}
        assert "compile_job" in t_cj
        assert "run_compiled_job" in t_cj
        assert "move_joints" not in t_cj

        # direct -> full toolset
        client.post("/api/mcp/profile", json={"profile": "direct"})
        t_dir = {t["name"] for t in client.get("/api/mcp/config").json()["tools"]}
        assert "move_joints" in t_dir
        assert "pick_and_place_object" in t_dir


def test_trace_api_and_mujoco_pick_place_drop():
    app = create_app(default_robot_id="so101_arm")
    with TestClient(app) as client:
        res = client.post("/api/agent/run", json={"prompt": "Compile and run fenced pick job for red cube into green bin"}).json()
        assert res["hardware_dispatched"] is True
        assert res["trace_id"] is not None

        tr_list = client.get("/api/traces").json()["traces"]
        assert any(t["trace_id"] == res["trace_id"] for t in tr_list)
        tr_full = client.get(f"/api/traces/{res['trace_id']}").json()
        assert len(tr_full["frames"]) >= 8

        st = client.get("/api/state").json()
        assert st["physics_backend"] == "mujoco"
        red = next(o for o in st["workspace_objects"] if o["id"] == "red_cube")
        gbin = next(o for o in st["workspace_objects"] if o["id"] == "green_bin")
        assert abs(red["position_xyz"][0] - gbin["position_xyz"][0]) < 0.06
        assert abs(red["position_xyz"][1] - gbin["position_xyz"][1]) < 0.06
