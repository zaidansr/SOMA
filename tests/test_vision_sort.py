"""Camera-guided sorting and revision fencing."""

import asyncio
import json
import sys
from types import SimpleNamespace

from soma import vision_sort
from soma.jobs import JobExecutionRecord
from soma.mcp_server import SomaMCPServer
from soma.runtime import SomaRuntime


def _runtime():
    return SomaRuntime(default_env="marble_sort", prefer_mujoco=False)


def _object(runtime, marble_id="green_ball_1"):
    return runtime._find_workspace_obj(marble_id)


def _frame(xyz, zone="tray"):
    return {"camera": "sim_top", "detections": [
        {"color": "green", "xyz": xyz, "confidence": 0.95, "zone": zone},
    ]}


def _perception(monkeypatch, capture):
    monkeypatch.setitem(sys.modules, "soma.perception", SimpleNamespace(observe_marbles=capture))


def test_vision_pick_uses_fresh_xyz_after_slip_and_learns(monkeypatch):
    runtime = _runtime()
    marble = _object(runtime)
    original = list(marble.position_xyz)
    moved = [original[0] + 0.008, original[1], original[2]]
    observed = [[original[0], original[1] + 0.004, original[2]],
                [moved[0], moved[1] - 0.004, moved[2]]]
    destination = [0.185, 0.185, 0.021]
    frames = iter([_frame(observed[0]), _frame(observed[1]), _frame(destination, "green_box")])
    events = []
    runtime.subscribe(events.append)

    async def capture(_runtime):
        return next(frames)

    async def run(rt, job_id, *, expected_revision, record_trace, on_waypoint):
        job = rt.compiled_jobs[job_id]
        assert expected_revision == rt.state_revision
        waypoint = next(wp for wp in job.waypoints if wp.label.startswith("descend"))
        target = observed.pop(0)
        assert abs(waypoint.tcp_xyz[0] - target[0]) < 0.004
        assert abs(waypoint.tcp_xyz[1] - target[1]) < 0.004
        on_waypoint(waypoint)
        marble.position_xyz = moved if observed else destination
        rt._bump_revision("simulated job")
        return JobExecutionRecord(
            job_id=job_id, digest=job.digest, purpose=job.purpose,
            outcome="failed" if observed else "completed",
            error="Lost finger contact" if observed else None,
        )

    _perception(monkeypatch, capture)
    monkeypatch.setattr(vision_sort, "run_compiled_job", run)
    result = asyncio.run(runtime.vision_sort_marbles("green", 1))

    assert result["status"] == "completed"
    assert result["sorted"] == 1 and result["attempts"] == 2
    assert result["measured_reach_m"] > 0
    assert [entry["outcome"] for entry in result["history"]] == ["failed", "sorted"]
    assert "recovering" in [event["vision"]["phase"] for event in events if event["type"] == "vision_update"]
    assert len(result["trajectory"]) == 2
    assert json.loads(json.dumps(runtime.vision_status)) == runtime.vision_status


def test_retries_are_bounded_and_failure_history_changes_priority(monkeypatch):
    runtime = _runtime()
    first = _frame(list(_object(runtime).position_xyz))["detections"][0]
    second = _frame(list(_object(runtime, "green_ball_3").position_xyz))["detections"][0]

    async def capture(_runtime):
        return {"camera": "sim_top", "detections": [first]}

    async def slip(rt, job_id, **kwargs):
        job = rt.compiled_jobs[job_id]
        rt._bump_revision("simulated slip")
        return JobExecutionRecord(
            job_id=job_id, digest=job.digest, purpose=job.purpose,
            outcome="failed", error="Lost finger contact",
        )

    _perception(monkeypatch, capture)
    monkeypatch.setattr(vision_sort, "run_compiled_job", slip)
    result = asyncio.run(runtime.vision_sort_marbles("green", 1))
    assert result["status"] == "partial"
    assert result["attempts"] == vision_sort.ATTEMPTS_PER_MARBLE
    assert result["sorted"] == 0
    assert vision_sort._rank(runtime, second) < vision_sort._rank(runtime, first)


def test_profiles_faults_and_estop_during_observation(monkeypatch):
    runtime = _runtime()
    mcp = SomaMCPServer(runtime)

    def names():
        return {tool["name"] for tool in mcp.synthesize_tools()}

    runtime.set_tool_profile("readonly")
    assert "observe_marbles" in names()
    assert "vision_sort_marbles" not in names()
    assert asyncio.run(mcp.call_tool("vision_sort_marbles"))["status"] == "blocked"
    runtime.set_tool_profile("compiled_jobs")
    assert "vision_sort_marbles" in names()
    runtime.set_faults(disabled_sensors=["wrist_camera"])
    assert "observe_marbles" not in names()
    assert asyncio.run(mcp.call_tool("observe_marbles"))["error"]
    runtime.set_faults(disabled_sensors=[])

    async def capture(rt):
        await rt.emergency_stop()
        return _frame(list(_object(rt).position_xyz))

    _perception(monkeypatch, capture)
    result = asyncio.run(mcp.call_tool("vision_sort_marbles"))
    assert result["status"] == "blocked"
    assert result["attempts"] == 0
    assert runtime._estop_flag and not runtime.job_records


def test_real_compiled_runner_verifies_release(monkeypatch):
    runtime = _runtime()

    async def capture(rt):
        marble = next(m for m in rt.get_game_state().marble_statuses if m.id == "green_ball_1")
        return _frame(marble.position_xyz, marble.zone)

    _perception(monkeypatch, capture)
    result = asyncio.run(runtime.vision_sort_marbles("green", 1))
    assert result["status"] == "completed", [entry["error"] for entry in result["history"]]
    assert result["sorted"] == 1
    assert runtime.job_records[-1].outcome == "completed"
    assert runtime.get_game_state().green_sorted == 1




def test_fault_during_pick_fences_remaining_waypoints(monkeypatch):
    runtime = _runtime()

    async def capture(rt):
        return _frame(list(_object(rt).position_xyz))

    def fault_after_open(event):
        if event["type"] == "vision_update" and event["vision"]["message"] == "open_before_pick":
            runtime.set_faults(disabled_joints=["gripper"])

    runtime.subscribe(fault_after_open)
    _perception(monkeypatch, capture)
    result = asyncio.run(runtime.vision_sort_marbles("green", 1))

    assert result["status"] == "blocked"
    assert result["attempts"] == 1 and result["sorted"] == 0
    record = runtime.job_records[-1]
    assert record.outcome == "rejected_stale_revision"
    assert [step["label"] for step in record.step_outcomes] == ["open_before_pick"]
