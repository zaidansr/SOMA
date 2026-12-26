---
name: soma-robot
description: Use SOMA's dynamic MCP server to natively inspect robot capabilities, capture MuJoCo camera snapshots, compile revision-fenced jobs, and safely operate simulated SO-101, rover, or humanoid robots.
---

# SOMA Robot-Use Skill

Use this workflow whenever interacting with a robot through `soma mcp` (`stdio`) or `POST /mcp` (`HTTP`).

## 1. Connect

Run the stdio MCP server (all logs go strictly to `stderr`):

```powershell
.venv\Scripts\python.exe -m soma mcp --robot so101_arm
```

Or connect to a running Studio instance at `http://127.0.0.1:8000/mcp`.

## 2. Always Introspect Before Planning

1. Call `introspect_robot()` to read:
   - Active robot morphology, active/total DOF, `max_reach_m`, and `table_min_z_m`
   - Current `state_revision` (fencing token) and `tool_profile` (`direct` | `compiled_jobs` | `readonly`)
   - Live `affordances` (`available` | `degraded` | `unavailable`)
   - Hard `non_capabilities` (NEVER claim to perform these!)
2. Call `assess_task_feasibility(task_description)` to verify whether the goal is physically possible right now.
3. If perception is available, call `camera_snapshot(camera_name="sim_overview" | "sim_wrist")` and `inspect_workspace()` to observe actual object coordinates and reachability.

## 3. Prefer Compiled, Revision-Fenced Jobs

For multi-step manipulation, use the RUA-inspired job compiler:

1. Call `compile_job(purpose=..., expected_revision=<rev>, steps=[...])`.
   - SOMA expands IK waypoints and validates EVERY interpolated path sample against joint limits, disabled servos, tabletop collision floor, and CoM balance.
   - Save the returned `job_id` and SHA-256 `digest`.
2. Call `run_compiled_job(job_id=<id>, expected_revision=<rev>)`.
   - If a fault, manual edit, or E-STOP bumped `state_revision` in the meantime, SOMA rejects with `rejected_stale_revision`. Re-introspect before retrying!

## 4. Handle Refusals Honestly

- Out-of-reach targets (`distant_mug` > 410 mm on SO-101): report the exact shoulder-pivot distance vs max reach.
- Disabled sensors (`wrist_camera` offline): `inspect_workspace` disappears from `tools/list`. Do not fabricate object locations.
- Tool profile `readonly`: actuation tools are hidden; only inspect, capture cameras, simulate, and compile jobs.
- Emergency stop: call `emergency_stop()` immediately to halt motion and cut holding torque.
