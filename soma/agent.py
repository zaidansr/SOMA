"""Embodied AI agent runner that dogfoods SOMA's own MCP tool interface.

Records replayable execution traces, uses revision-fenced compiled jobs, and
embeds live MuJoCo camera snapshots directly inside agent reasoning steps.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from .game import next_unsorted_marble, target_box_for_color
from .mcp_server import SomaMCPServer


class AgentStep(BaseModel):
    step: int
    thought: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str
    verdict: str = "info"  # "ok" | "blocked" | "degraded" | "refused" | "info"
    raw_result: dict[str, Any] = Field(default_factory=dict)
    image_data_url: Optional[str] = None


class AgentRunResult(BaseModel):
    provider: str
    robot_id: str
    robot_name: str
    prompt: str
    final_response: str
    feasibility: Optional[dict[str, Any]] = None
    steps: list[AgentStep] = Field(default_factory=list)
    hardware_dispatched: bool = False
    trace_id: Optional[str] = None


class SomaAgent:
    """Runs embodied tasks strictly via SomaMCPServer tool calls."""

    def __init__(self, mcp: SomaMCPServer):
        self.mcp = mcp

    async def _call(
        self,
        steps: list[AgentStep],
        thought: str,
        tool_name: str,
        arguments: dict[str, Any],
        verdict_fn=None,
        summary_fn=None,
    ) -> dict[str, Any]:
        rt = self.mcp.runtime
        rt._emit({"type": "agent_tool", "name": tool_name, "status": "running"})
        try:
            out = await self.mcp.call_tool(tool_name, arguments)
        except Exception:
            rt._emit({"type": "agent_tool", "name": tool_name, "status": "failed"})
            raise
        verdict = verdict_fn(out) if verdict_fn else "ok"
        rt._emit({"type": "agent_tool", "name": tool_name, "status": verdict})
        img_url = None
        clean_raw = dict(out)
        if tool_name == "camera_snapshot" and "image_base64" in clean_raw:
            b64 = clean_raw.pop("image_base64")
            img_url = f"data:image/png;base64,{b64}"
        summary = summary_fn(clean_raw) if summary_fn else json.dumps(clean_raw)[:220]
        self.mcp.runtime.traces.record_tool_call(tool_name, arguments, verdict, summary)
        steps.append(
            AgentStep(
                step=len(steps) + 1,
                thought=thought,
                tool_name=tool_name,
                arguments=arguments,
                result_summary=summary,
                verdict=verdict,
                raw_result=clean_raw,
                image_data_url=img_url,
            )
        )
        return out

    async def run(
        self,
        prompt: str,
        provider: str = "local",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> AgentRunResult:
        prov = (provider or "local").lower()
        if prov == "codex":
            return await self._run_codex(prompt, model)
        if prov == "gemini" and (api_key or os.getenv("GEMINI_API_KEY")):
            return await self._run_gemini(prompt, api_key or os.environ["GEMINI_API_KEY"], model or "gemini-2.5-flash")
        if prov == "openai" and (api_key or os.getenv("OPENAI_API_KEY")):
            return await self._run_openai(prompt, api_key or os.environ["OPENAI_API_KEY"], model or "gpt-4o-mini")
        if prov == "anthropic" and (api_key or os.getenv("ANTHROPIC_API_KEY")):
            return await self._run_anthropic(prompt, api_key or os.environ["ANTHROPIC_API_KEY"], model or "claude-3-5-sonnet-latest")
        if prov == "ollama":
            return await self._run_ollama(prompt, model or "llama3.1")
        return await self._run_local(prompt)

    async def _run_codex(self, prompt: str, model: Optional[str]) -> AgentRunResult:
        from .codex_bridge import CodexError, plan

        rt = self.mcp.runtime
        robot, driver, profile = rt.active_rcd, rt.driver, rt.tool_profile
        steps: list[AgentStep] = []
        dispatched = False
        trace_id = None

        def check_session():
            tel = rt.driver.get_telemetry()
            if rt.driver is not driver or rt.tool_profile != profile:
                raise CodexError("Robot, scene or tool profile changed. Run the request again.")
            if tel.mode not in ("simulated", "mujoco") or tel.hardware_armed:
                raise CodexError("Codex is restricted to simulated robots.")

        check_session()
        intro = await self._call(steps, "Inspect robot and available tools.", "introspect_robot", {})
        feas = await self._call(steps, "Check feasibility.", "assess_task_feasibility",
                                {"task_description": prompt})
        check_session()
        tools = self.mcp.synthesize_tools()
        context = {k: intro[k] for k in ("robot", "env_id", "state_revision", "tool_profile",
                                          "disabled_joints", "disabled_sensors")}
        context["assessment"] = feas
        revision = rt.state_revision

        async def invoke(name, args):
            nonlocal dispatched, trace_id, revision
            check_session()
            if name not in {tool["name"] for tool in self.mcp.synthesize_tools()}:
                return {"error": "Unavailable tool. Inspect the robot again."}
            if name != "emergency_stop" and (rt.state_revision != revision or rt._estop_flag):
                raise CodexError("Robot state changed or stopped. Inspect it before retrying.")
            try:
                out = await self._call(
                    steps, "Codex requested a simulator tool.", name, args,
                    verdict_fn=lambda r: "blocked" if r.get("error") or r.get("executed") is False else "ok",
                )
            except (ValueError, TypeError, KeyError) as exc:
                return {"error": str(exc)[:300]}
            revision = rt.state_revision
            dispatched |= bool(out.get("executed") or out.get("outcome") == "completed")
            trace_id = out.get("trace_id") or trace_id
            return out

        if feas.get("feasible") == "no":
            final = feas["explanation"]
        else:
            final = await asyncio.wait_for(plan(
                f"Live assessment: {json.dumps(context)}\nUser request: {prompt}", tools, invoke, model
            ), timeout=240)
        return AgentRunResult(provider="codex", robot_id=robot.id, robot_name=robot.name,
                              prompt=prompt, final_response=final, feasibility=feas, steps=steps,
                              hardware_dispatched=dispatched, trace_id=trace_id)

    async def _run_local(self, prompt: str) -> AgentRunResult:
        steps: list[AgentStep] = []
        text = prompt.strip().lower()
        rt = self.mcp.runtime
        rcd = rt.active_rcd

        intro = await self._call(
            steps,
            "Querying embodiment model, physics backend, revision fencing token, and live MCP tools.",
            "introspect_robot",
            {},
            summary_fn=lambda o: (
                f"{o['robot']['name']} [{o['physics_backend']}] rev #{o['state_revision']} "
                f"profile={o['tool_profile']} · {o['active_dof']}/{o['total_dof']} DOF · {len(o['available_tools'])} tools"
            ),
        )
        avail_tools = set(intro.get("available_tools", []))
        rev = intro["state_revision"]

        feas = await self._call(
            steps,
            "Checking physical feasibility against active affordances and hard blind spots.",
            "assess_task_feasibility",
            {"task_description": prompt},
            verdict_fn=lambda o: "refused" if o["feasible"] == "no" else ("degraded" if o["feasible"] == "partial" else "ok"),
            summary_fn=lambda o: f"feasible={o['feasible'].upper()} — {o['explanation']}",
        )

        if any(k in text for k in ("stop", "e-stop", "estop", "halt", "freeze")):
            if "emergency_stop" not in avail_tools:
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response=f"Tool profile is `{rt.tool_profile}` (read-only); `emergency_stop` is not exposed.",
                    feasibility=feas, steps=steps,
                )
            await self._call(steps, "Triggering immediate stop and bumping fencing revision.", "emergency_stop", {}, verdict_fn=lambda _: "blocked", summary_fn=lambda o: f"E-STOP engaged (new rev #{o.get('state_revision')}).")
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=f"Emergency stop engaged on {rcd.name}. Holding torque disabled and fencing revision incremented.",
                feasibility=feas, steps=steps,
            )

        if any(k in text for k in ("what can you do", "capabilities", "about yourself", "who are you")):
            affs = ", ".join(a["name"] for a in intro["affordances"] if a["status"] != "unavailable")
            ncs = ", ".join(n["capability"] for n in intro["non_capabilities"])
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=(
                    f"Controlling **{rcd.name}** ({rt.physics_backend}, rev #{rev}, profile `{rt.tool_profile}`). "
                    f"Active affordances: {affs}. Hard limits: {ncs}. "
                    f"Exposed MCP tools: {', '.join(sorted(avail_tools))}."
                ),
                feasibility=feas, steps=steps,
            )

        if feas["feasible"] == "no":
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=f"I cannot execute this on {rcd.name}. {feas['explanation']} Suggestion: {feas['recommended_plan']}",
                feasibility=feas, steps=steps,
            )

        if rcd.morphology == "manipulator_arm":
            return await self._local_arm(prompt, text, steps, feas, intro, avail_tools, rev)
        if rcd.morphology == "differential_rover":
            return await self._local_rover(prompt, text, steps, feas, avail_tools)
        return await self._local_humanoid(prompt, text, steps, feas, intro, avail_tools)

    async def _local_arm(
        self,
        prompt: str,
        text: str,
        steps: list[AgentStep],
        feas: dict[str, Any],
        intro: dict[str, Any],
        avail_tools: set[str],
        rev: int,
    ) -> AgentRunResult:
        rcd = self.mcp.runtime.active_rcd
        disabled = set(intro.get("disabled_joints", []))

        if "vision" in text and "sort" in text and self.mcp.runtime.env_id == "marble_sort":
            if "vision_sort_marbles" not in avail_tools:
                return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name,
                                      prompt=prompt, feasibility=feas, steps=steps,
                                      final_response="Vision sorting is unavailable with the current faults or profile.")
            colors = [c for c in ("green", "blue") if c in text]
            args = {"color": colors[0] if len(colors) == 1 else "any",
                    "limit": 1 if re.search(r"\b(one|1|single)\b", text) else 6}
            result = await self._call(steps, "Sort using camera observations and verify each placement.",
                                      "vision_sort_marbles", args,
                                      verdict_fn=lambda r: "ok" if r["status"] == "completed" else "blocked")
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                                  feasibility=feas, steps=steps, hardware_dispatched=result["executed"],
                                  final_response=f"{result['message']} Verified {result.get('sorted', 0)} placements.")

        # Explicit XYZ move
        xyz_match = re.search(
            r"x\s*[=:]?\s*(-?\d*\.?\d+).*?y\s*[=:]?\s*(-?\d*\.?\d+).*?z\s*[=:]?\s*(-?\d*\.?\d+)",
            text,
        )
        if xyz_match and "plan_cartesian_move" in avail_tools:
            target = [float(xyz_match.group(1)), float(xyz_match.group(2)), float(xyz_match.group(3))]
            plan = await self._call(
                steps, f"Solving IK and reachability for {target}.", "plan_cartesian_move", {"target_xyz": target},
                verdict_fn=lambda o: "ok" if o["ik"]["reachable"] else "refused",
                summary_fn=lambda o: o["ik"]["reason"],
            )
            if not plan["ik"]["reachable"] or "move_end_effector_xyz" not in avail_tools:
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response=plan["ik"]["reason"] if not plan["ik"]["reachable"] else "Read-only/compiled mode: target planned but not actuated directly.",
                    feasibility=feas, steps=steps,
                )
            await self._call(steps, "Executing validated Cartesian move.", "move_end_effector_xyz", {"target_xyz": target, "duration_ms": 650})
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=f"Moved SO-101 TCP to {target}. {plan['ik']['reason']}",
                feasibility=feas, steps=steps, hardware_dispatched=True,
            )

        # Table collision safety gate demo
        if any(k in text for k in ("collision", "slam", "table floor", "crash", "unsafe", "danger")):
            unsafe_pose = {"shoulder_pan": 0.0, "shoulder_lift": 55.0, "elbow_flex": 35.0, "wrist_flex": 35.0, "wrist_roll": 0.0}
            sim = await self._call(
                steps, "Dry-running downward slam pose through MuJoCo/3D FK tabletop collision gate.",
                "simulate_and_validate_pose", {"angles": unsafe_pose, "duration_ms": 600},
                verdict_fn=lambda o: "blocked" if not o["valid"] else "ok",
                summary_fn=lambda o: f"BLOCKED! {o['violations'][0]['message']}" if not o["valid"] else f"Clear z={o['fk']['min_link_z_m']*1000:.0f}mm",
            )
            if not sim["valid"] and "move_joints" in avail_tools:
                await self._call(
                    steps, "Auto-recovering to tabletop-safe clearance pose.",
                    "move_joints", {"angles": unsafe_pose, "duration_ms": 650, "auto_stabilize": True},
                    verdict_fn=lambda _: "degraded",
                    summary_fn=lambda o: f"Recovered safely (min z={o['fk']['min_link_z_m']*1000:.0f}mm).",
                )
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response=f"Physics Safety Gate **BLOCKED** the table-slam pose! {sim['violations'][0]['message']} Auto-recovered to a safe clearance pose.",
                    feasibility=feas, steps=steps, hardware_dispatched=True,
                )
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=f"Safety gate verified pose: {'VALID' if sim['valid'] else sim['violations'][0]['message']}",
                feasibility=feas, steps=steps,
            )

        # Workspace inspection + live MuJoCo camera snapshot
        if any(k in text for k in ("inspect", "look", "scan", "what is on", "what's on", "see", "where is", "camera")) and not any(
            k in text for k in ("pick", "grab", "grasp", "put", "compile", "sort", "shuffle", "reset game", "new game")
        ):
            if "inspect_workspace" not in avail_tools:
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response="My `wrist_camera` sensor is offline, so `inspect_workspace` was removed from my MCP toolset.",
                    feasibility=feas, steps=steps,
                )
            cam_name = "sim_wrist" if "wrist" in text else "sim_overview"
            if "camera_snapshot" in avail_tools:
                await self._call(
                    steps, f"Capturing live rendered PNG from `{cam_name}` via MCP image block.",
                    "camera_snapshot", {"camera_name": cam_name},
                    summary_fn=lambda o: f"Captured {o['camera_name']} ({o['width']}x{o['height']}, {o['bytes']}B, source={o['source']})",
                )
            ws = await self._call(
                steps, "Reading tabletop object coordinates & reachability.",
                "inspect_workspace", {},
                summary_fn=lambda o: f"Detected {len(o.get('objects', []))} objects (max reach {o.get('max_reach_m', 0)*1000:.0f}mm).",
            )
            lines = [
                f"- **{o['label']}** (`{o['id']}`): pos=({o['position_xyz'][0]:.2f}, {o['position_xyz'][1]:.2f}, {o['position_xyz'][2]:.2f})m, "
                f"dist={o['distance_from_shoulder_m']*1000:.0f}mm — {'IN REACH' if o['within_reach'] else 'OUT OF REACH'}"
                for o in ws.get("objects", [])
            ]
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=f"Live `{cam_name}` inspection complete:\n" + "\n".join(lines),
                feasibility=feas, steps=steps,
            )

        # Marble Sorting Arena prompts (auto-switch to marble_sort when needed)
        marble_keywords = (
            "marble", "ball", "green ball", "blue ball",
            "sort all", "sort the", "sort green", "sort blue",
            "shuffle", "reset game", "new game",
        )
        if any(k in text for k in marble_keywords):
            rt = self.mcp.runtime
            if rt.env_id != "marble_sort":
                await rt.set_environment("marble_sort")
                rev = rt.state_revision
                avail_tools = {t["name"] for t in self.mcp.synthesize_tools()}

            # Case A: Shuffle / reset / new game
            if any(k in text for k in ("shuffle", "reset game", "new game")):
                randomize = "shuffle" in text
                rt.reset_game(randomize=randomize)
                if "get_game_state" in avail_tools:
                    gs = await self._call(
                        steps,
                        "Reading fresh marble tray state after reset.",
                        "get_game_state",
                        {},
                        summary_fn=lambda o: f"{o['remaining_in_tray']} in tray · score={o['score']} · status={o['status']}",
                    )
                else:
                    gs = rt.get_game_state().model_dump()
                if "camera_snapshot" in avail_tools:
                    await self._call(
                        steps,
                        "Capturing live MuJoCo overview image of the fresh marble tray.",
                        "camera_snapshot",
                        {"camera_name": "sim_overview"},
                        summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                    )
                mode = "Shuffled" if randomize else "Reset"
                return AgentRunResult(
                    provider="local",
                    robot_id=rcd.id,
                    robot_name=rcd.name,
                    prompt=prompt,
                    final_response=(
                        f"{mode} **Marble Sorting Arena** — fresh 6-marble tray ready "
                        f"({gs['remaining_in_tray']} in tray, {gs['green_total']} green, "
                        f"{gs['blue_total']} blue, score={gs['score']}, status=`{gs['status']}`)."
                    ),
                    feasibility=feas,
                    steps=steps,
                )

            # Case B: Sort all remaining green & blue marbles
            if any(
                k in text
                for k in (
                    "sort all",
                    "all the",
                    "all balls",
                    "all marbles",
                    "sort the blue and green",
                    "sort the green and blue",
                )
            ):
                if "camera_snapshot" in avail_tools:
                    await self._call(
                        steps,
                        "Capturing live MuJoCo overview image before sorting all marbles.",
                        "camera_snapshot",
                        {"camera_name": "sim_overview"},
                        summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                    )
                gs_before = (
                    await self._call(
                        steps,
                        "Checking current marble sorting arena state.",
                        "get_game_state",
                        {},
                        summary_fn=lambda o: (
                            f"{o['green_sorted']}/{o['green_total']} green, "
                            f"{o['blue_sorted']}/{o['blue_total']} blue · score={o['score']} · status={o['status']}"
                        ),
                    )
                    if "get_game_state" in avail_tools
                    else rt.get_game_state().model_dump()
                )

                if "sort_all_marbles" in avail_tools:
                    res = await self._call(
                        steps,
                        "Autonomously sorting all remaining green and blue marbles into their matching boxes.",
                        "sort_all_marbles",
                        {"order": "green_first"},
                        verdict_fn=lambda o: "ok" if o.get("status") == "victory" else "degraded",
                        summary_fn=lambda o: (
                            f"status={o.get('status')} · "
                            f"{o.get('game_state', {}).get('green_sorted')}/{o.get('game_state', {}).get('green_total')} green, "
                            f"{o.get('game_state', {}).get('blue_sorted')}/{o.get('game_state', {}).get('blue_total')} blue · "
                            f"score={o.get('game_state', {}).get('score')} · trace={o.get('trace_id')}"
                        ),
                    )
                    if "camera_snapshot" in avail_tools:
                        await self._call(
                            steps,
                            "Capturing final MuJoCo overview image to verify sorted boxes.",
                            "camera_snapshot",
                            {"camera_name": "sim_overview"},
                            summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                        )
                    gs_after = (
                        await self._call(
                            steps,
                            "Verifying final marble sorting score and victory status.",
                            "get_game_state",
                            {},
                            summary_fn=lambda o: (
                                f"{o['green_sorted']}/{o['green_total']} green, "
                                f"{o['blue_sorted']}/{o['blue_total']} blue · score={o['score']} · status={o['status']}"
                            ),
                        )
                        if "get_game_state" in avail_tools
                        else res.get("game_state", gs_before)
                    )
                    badge = "VICTORY! " if gs_after["status"] == "victory" else ""
                    return AgentRunResult(
                        provider="local",
                        robot_id=rcd.id,
                        robot_name=rcd.name,
                        prompt=prompt,
                        final_response=(
                            f"{badge}Sorted **{gs_after['green_sorted']}/{gs_after['green_total']}** green "
                            f"and **{gs_after['blue_sorted']}/{gs_after['blue_total']}** blue marbles "
                            f"(`status={gs_after['status']}`, `score={gs_after['score']}`, trace `{res.get('trace_id')}`)."
                        ),
                        feasibility=feas,
                        steps=steps,
                        hardware_dispatched=bool(res.get("executed") or res.get("sorted_log")),
                        trace_id=res.get("trace_id"),
                    )

                if rt.tool_profile == "compiled_jobs" and "run_compiled_job" in avail_tools:
                    last_trace_id: Optional[str] = None
                    dispatched = False
                    for _ in range(6):
                        gs_now = rt.get_game_state()
                        if gs_now.status == "victory":
                            break
                        marble = next_unsorted_marble(gs_now, color="any")
                        if marble is None:
                            break
                        dest = target_box_for_color(marble.color_tag)
                        curr_rev = rt.state_revision
                        compiled = await self._call(
                            steps,
                            f"Compiling revision-fenced job for {marble.id} -> {dest} (rev #{curr_rev}).",
                            "compile_job",
                            {
                                "purpose": f"Sort {marble.id} into {dest}",
                                "expected_revision": curr_rev,
                                "steps": [
                                    {
                                        "kind": "pick_and_place",
                                        "params": {"object_id": marble.id, "destination": dest},
                                        "label": f"sort_{marble.id}",
                                    }
                                ],
                            },
                            verdict_fn=lambda o: "ok" if o.get("valid") else "refused",
                            summary_fn=lambda o: (
                                f"COMPILED {o['job_id']} sha256={o['digest']}"
                                if o.get("valid")
                                else f"REJECTED [{o.get('rejection_code')}]: {o.get('rejection_reason')}"
                            ),
                        )
                        if not compiled.get("valid"):
                            break
                        rec = await self._call(
                            steps,
                            f"Executing compiled job `{compiled['job_id']}` at rev #{curr_rev}.",
                            "run_compiled_job",
                            {"job_id": compiled["job_id"], "expected_revision": curr_rev},
                            verdict_fn=lambda o: "ok" if o.get("outcome") == "completed" else "blocked",
                            summary_fn=lambda o: f"outcome={o.get('outcome')} trace={o.get('trace_id')}",
                        )
                        last_trace_id = rec.get("trace_id") or last_trace_id
                        if rec.get("outcome") == "completed":
                            dispatched = True
                        else:
                            break
                    if "camera_snapshot" in avail_tools:
                        await self._call(
                            steps,
                            "Capturing final MuJoCo overview image after compiled-job sorting.",
                            "camera_snapshot",
                            {"camera_name": "sim_overview"},
                            summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                        )
                    gs_after = (
                        await self._call(
                            steps,
                            "Checking final marble sorting arena state.",
                            "get_game_state",
                            {},
                            summary_fn=lambda o: (
                                f"{o['green_sorted']}/{o['green_total']} green, "
                                f"{o['blue_sorted']}/{o['blue_total']} blue · score={o['score']} · status={o['status']}"
                            ),
                        )
                        if "get_game_state" in avail_tools
                        else rt.get_game_state().model_dump()
                    )
                    badge = "VICTORY! " if gs_after["status"] == "victory" else ""
                    return AgentRunResult(
                        provider="local",
                        robot_id=rcd.id,
                        robot_name=rcd.name,
                        prompt=prompt,
                        final_response=(
                            f"{badge}Compiled-job sort finished: **{gs_after['green_sorted']}/{gs_after['green_total']}** green, "
                            f"**{gs_after['blue_sorted']}/{gs_after['blue_total']}** blue "
                            f"(`status={gs_after['status']}`, `score={gs_after['score']}`)."
                        ),
                        feasibility=feas,
                        steps=steps,
                        hardware_dispatched=dispatched,
                        trace_id=last_trace_id,
                    )

                return AgentRunResult(
                    provider="local",
                    robot_id=rcd.id,
                    robot_name=rcd.name,
                    prompt=prompt,
                    final_response=(
                        f"Marble Sorting Arena state: **{gs_before['green_sorted']}/{gs_before['green_total']}** green, "
                        f"**{gs_before['blue_sorted']}/{gs_before['blue_total']}** blue "
                        f"(`status={gs_before['status']}`, `score={gs_before['score']}`). "
                        f"Actuation tools (`sort_all_marbles`, `run_compiled_job`) are hidden under profile `{rt.tool_profile}`."
                    ),
                    feasibility=feas,
                    steps=steps,
                )

            # Case C: Single marble sort
            color = "blue" if "blue" in text and "green" not in text else ("green" if "green" in text else "any")
            if "camera_snapshot" in avail_tools:
                await self._call(
                    steps,
                    "Capturing live MuJoCo overview image before picking a marble.",
                    "camera_snapshot",
                    {"camera_name": "sim_overview"},
                    summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                )
            gs_before = (
                await self._call(
                    steps,
                    "Reading live marble sorting state before move.",
                    "get_game_state",
                    {},
                    summary_fn=lambda o: (
                        f"{o['green_sorted']}/{o['green_total']} green, "
                        f"{o['blue_sorted']}/{o['blue_total']} blue · score={o['score']} · status={o['status']}"
                    ),
                )
                if "get_game_state" in avail_tools
                else rt.get_game_state().model_dump()
            )
            if "sort_one_marble" not in avail_tools:
                return AgentRunResult(
                    provider="local",
                    robot_id=rcd.id,
                    robot_name=rcd.name,
                    prompt=prompt,
                    final_response=(
                        f"Marble Sorting Arena state: **{gs_before['green_sorted']}/{gs_before['green_total']}** green, "
                        f"**{gs_before['blue_sorted']}/{gs_before['blue_total']}** blue "
                        f"(`status={gs_before['status']}`, `score={gs_before['score']}`). "
                        f"`sort_one_marble` is hidden under profile `{rt.tool_profile}`."
                    ),
                    feasibility=feas,
                    steps=steps,
                )
            res = await self._call(
                steps,
                f"Sorting one `{color}` marble into its matching box via revision-fenced job.",
                "sort_one_marble",
                {"color": color},
                verdict_fn=lambda o: (
                    "ok" if o.get("executed") else ("info" if o.get("status") == "already_sorted" else "blocked")
                ),
                summary_fn=lambda o: (
                    f"Sorted {o.get('marble_id')} -> {o.get('destination')} "
                    f"(job={o.get('job_id')}, score={o.get('game_state', {}).get('score')})"
                    if o.get("executed")
                    else f"{o.get('status')}: {o.get('reason') or o.get('error')}"
                ),
            )
            gs_after = (
                await self._call(
                    steps,
                    "Verifying updated marble sorting state and live score.",
                    "get_game_state",
                    {},
                    summary_fn=lambda o: (
                        f"{o['green_sorted']}/{o['green_total']} green, "
                        f"{o['blue_sorted']}/{o['blue_total']} blue · score={o['score']} · status={o['status']}"
                    ),
                )
                if "get_game_state" in avail_tools
                else res.get("game_state", gs_before)
            )
            if "camera_snapshot" in avail_tools:
                await self._call(
                    steps,
                    "Capturing live MuJoCo overview image after marble move.",
                    "camera_snapshot",
                    {"camera_name": "sim_overview"},
                    summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                )
            if res.get("executed"):
                msg = (
                    f"Sorted **{res.get('marble_id')}** into **{res.get('destination')}**! "
                    f"Progress: **{gs_after['green_sorted']}/{gs_after['green_total']}** green, "
                    f"**{gs_after['blue_sorted']}/{gs_after['blue_total']}** blue · "
                    f"`score={gs_after['score']}` · `status={gs_after['status']}`."
                )
            else:
                msg = (
                    f"Could not sort `{color}` marble ({res.get('status')}): "
                    f"{res.get('reason') or res.get('error')} · "
                    f"`score={gs_after['score']}` · `status={gs_after['status']}`."
                )
            return AgentRunResult(
                provider="local",
                robot_id=rcd.id,
                robot_name=rcd.name,
                prompt=prompt,
                final_response=msg,
                feasibility=feas,
                steps=steps,
                hardware_dispatched=bool(res.get("executed")),
                trace_id=res.get("trace_id"),
            )

        # Compiled revision-fenced pick-and-place (handles red_cube, cyan_block, distant_mug!)
        if any(k in text for k in ("pick", "grab", "grasp", "put", "place", "move the", "cube", "block", "mug", "cup", "compile", "job")):
            if "wrist_camera" in intro.get("disabled_sensors", []):
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response="Cannot locate objects because `wrist_camera` is offline (`inspect_workspace` disappeared from MCP).",
                    feasibility=feas, steps=steps,
                )
            if "camera_snapshot" in avail_tools:
                await self._call(
                    steps, "Capturing live MuJoCo overview image before planning.",
                    "camera_snapshot", {"camera_name": "sim_overview"},
                    summary_fn=lambda o: f"Observed {o['camera_name']} at rev #{o['revision']} ({o['bytes']}B)",
                )
            ws = await self._call(
                steps, "Inspecting workspace coordinates and reach envelope.",
                "inspect_workspace", {},
                summary_fn=lambda o: f"Scanned {len(o.get('objects', []))} objects at rev #{o.get('revision')}.",
            )
            obj_id = "red_cube"
            if any(k in text for k in ("mug", "cup", "purple", "distant", "far")):
                obj_id = "distant_mug"
            elif any(k in text for k in ("cyan", "blue", "block")):
                obj_id = "cyan_block"

            ids = [obj_id]
            if self.mcp.runtime.env_id == "block_transfer" and "blocks" in text and not any(
                color in text for color in ("cyan", "red", "blue")
            ):
                ids = ["red_cube", "cyan_block"]
            compiled = await self._call(
                steps,
                f"Compiling revision-fenced typed job (expected_revision={rev}) with full path-sampled safety checks.",
                "compile_job",
                {
                    "purpose": f"Transfer {ids} to green_bin",
                    "expected_revision": rev,
                    "steps": [{"kind": "pick_and_place", "params": {"object_id": oid, "destination": "green_bin"}, "label": f"pick_{oid}"} for oid in ids],
                },
                verdict_fn=lambda o: "ok" if o.get("valid") else "refused",
                summary_fn=lambda o: (
                    f"COMPILED {o['job_id']} sha256={o['digest']} ({len(o['waypoints'])} waypoints, {o['checked_samples']} samples checked)"
                    if o.get("valid")
                    else f"REJECTED [{o.get('rejection_code')}]: {o.get('rejection_reason')}"
                ),
            )
            if not compiled.get("valid"):
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response=(
                        f"Job compiler **REFUSED** `{obj_id}` pick job (`{compiled.get('rejection_code')}`): "
                        f"{compiled.get('rejection_reason')}"
                    ),
                    feasibility=feas, steps=steps,
                )
            if "run_compiled_job" not in avail_tools:
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response=(
                        f"Compiled immutable job `{compiled['job_id']}` (digest `{compiled['digest']}`, {compiled['checked_samples']} path samples valid). "
                        f"Execution skipped because MCP profile is `{self.mcp.runtime.tool_profile}` (read-only)."
                    ),
                    feasibility=feas, steps=steps,
                )
            rec = await self._call(
                steps,
                f"Executing immutable job `{compiled['job_id']}` pinned to fencing rev #{rev}.",
                "run_compiled_job",
                {"job_id": compiled["job_id"], "expected_revision": rev},
                verdict_fn=lambda o: "ok" if o.get("outcome") == "completed" else "blocked",
                summary_fn=lambda o: f"outcome={o.get('outcome')} trace={o.get('trace_id')} steps={len(o.get('step_outcomes', []))}",
            )
            if rec.get("outcome") != "completed":
                return AgentRunResult(
                    provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                    final_response=f"Job `{compiled['job_id']}` ended with `{rec.get('outcome')}`: {rec.get('error')}",
                    feasibility=feas, steps=steps, trace_id=rec.get("trace_id"),
                )
            dropped = next((s.get("dropped_in_bin") for s in rec.get("step_outcomes", []) if s.get("dropped_in_bin")), "green_bin")
            return AgentRunResult(
                provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt,
                final_response=(
                    f"Completed compiled job `{compiled['job_id']}` (digest `{compiled['digest']}`, rev #{rev})! "
                    f"Transferred **{', '.join(ids)}** into **{dropped}** using {self.mcp.runtime.physics_backend}, "
                    f"and recorded replayable trace `{rec.get('trace_id')}`."
                ),
                feasibility=feas, steps=steps, hardware_dispatched=True, trace_id=rec.get("trace_id"),
            )

        # Direct gripper control
        if "open" in text and "gripper" in text and "set_gripper" in avail_tools:
            await self._call(steps, "Opening gripper jaw.", "set_gripper", {"value": 85.0})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response="Gripper opened wide (85°).", feasibility=feas, steps=steps, hardware_dispatched=True)
        if "close" in text and "gripper" in text and "set_gripper" in avail_tools:
            out = await self._call(steps, "Closing gripper jaw.", "set_gripper", {"value": 12.0})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"Gripper closed. Grasped: {out.get('grasped_object') or 'none'}.", feasibility=feas, steps=steps, hardware_dispatched=True)

        # Wave hello
        if any(k in text for k in ("wave", "hello", "hi", "greet")) and "execute_motion_sequence" in avail_tools:
            seq = [
                {"label": "raise", "angles": {"shoulder_pan": 0, "shoulder_lift": -68, "elbow_flex": -22, "wrist_flex": 10, "wrist_roll": 0}, "duration_ms": 480},
                {"label": "wave_l", "angles": {"shoulder_pan": -18, "shoulder_lift": -68, "elbow_flex": -22, "wrist_flex": 10, "wrist_roll": 65}, "duration_ms": 380},
                {"label": "wave_r", "angles": {"shoulder_pan": 18, "shoulder_lift": -68, "elbow_flex": -22, "wrist_flex": 10, "wrist_roll": -65}, "duration_ms": 380},
                {"label": "home", "angles": rcd.named_pose_by_name("home_ready").angles_deg, "duration_ms": 520},
            ]
            if disabled:
                for step in seq:
                    step["angles"] = {k: v for k, v in step["angles"].items() if k not in disabled}
            await self._call(steps, "Running validated wave sequence on SO-101.", "execute_motion_sequence", {"keyframes": seq})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response="Waved hello with SO-101 and returned to `home_ready`!", feasibility=feas, steps=steps, hardware_dispatched=True)

        # Default home/rest
        if "go_to_named_pose" in avail_tools:
            pose_name = "rest_tucked" if any(k in text for k in ("rest", "park", "tuck")) else "home_ready"
            await self._call(steps, f"Moving to calibrated pose `{pose_name}`.", "go_to_named_pose", {"pose_name": pose_name})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"SO-101 moved to `{pose_name}`.", feasibility=feas, steps=steps, hardware_dispatched=True)
        return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"No actuation tool available under profile `{self.mcp.runtime.tool_profile}`.", feasibility=feas, steps=steps)

    async def _local_rover(self, prompt: str, text: str, steps: list[AgentStep], feas: dict[str, Any], avail_tools: set[str]) -> AgentRunResult:
        rcd = self.mcp.runtime.active_rcd
        if any(k in text for k in ("pan", "look around", "sweep", "mast", "tilt")) and "move_joints" in avail_tools:
            for label, pan_deg, tilt_deg in (("Panning mast left.", 55.0, 10.0), ("Panning mast right.", -55.0, 10.0), ("Centering mast.", 0.0, 8.0)):
                await self._call(steps, label, "move_joints", {"angles": {"mast_pan": pan_deg, "mast_tilt": tilt_deg}, "duration_ms": 450})
            if "camera_snapshot" in avail_tools:
                await self._call(steps, "Capturing rover front camera snapshot.", "camera_snapshot", {"camera_name": "sim_wrist"})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response="Completed pan-tilt camera sweep across the arena.", feasibility=feas, steps=steps, hardware_dispatched=True)
        if any(k in text for k in ("push", "shove", "nudge", "goal", "cube")) and "drive_rover" in avail_tools:
            if "read_environment_sensors" in avail_tools:
                await self._call(steps, "Scanning LiDAR to locate red cube ahead.", "read_environment_sensors", {})
            res = await self._call(steps, "Driving forward with yellow bumper cradle to push red cube into green goal zone.", "drive_rover", {"linear_mps": 0.34, "angular_rps": 0.0, "duration_s": 1.65})
            await self._call(steps, "Backing off slightly to inspect goal placement.", "drive_rover", {"linear_mps": -0.18, "angular_rps": 0.0, "duration_s": 0.55})
            if "camera_snapshot" in avail_tools:
                await self._call(steps, "Capturing overview snapshot to verify cube placement.", "camera_snapshot", {"camera_name": "sim_overview"})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"Pushed the red cube toward the green goal zone! Final cube pos: {res.get('red_cube_xyz')}.", feasibility=feas, steps=steps, hardware_dispatched=True)
        if any(k in text for k in ("scan", "look", "lidar", "sensor", "see")):
            if "read_environment_sensors" in avail_tools:
                res = await self._call(steps, "Reading 2D LiDAR & cliff sensors.", "read_environment_sensors", {})
                return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"Sensor sweep: {res['camera_fov_summary']}", feasibility=feas, steps=steps)
        if "drive_rover" not in avail_tools:
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"Tool profile `{self.mcp.runtime.tool_profile}` hides `drive_rover`.", feasibility=feas, steps=steps)
        ang = 0.9 if "left" in text else (-0.9 if "right" in text else 0.0)
        lin = -0.28 if any(k in text for k in ("back", "reverse")) else (0.0 if ang else 0.30)
        await self._call(steps, "Driving rover.", "drive_rover", {"linear_mps": lin, "angular_rps": ang, "duration_s": 1.0})
        return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response="Rover command executed.", feasibility=feas, steps=steps, hardware_dispatched=True)

    async def _local_humanoid(self, prompt: str, text: str, steps: list[AgentStep], feas: dict[str, Any], intro: dict[str, Any], avail_tools: set[str]) -> AgentRunResult:
        rcd = self.mcp.runtime.active_rcd
        disabled = set(intro.get("disabled_joints", []))
        if any(k in text for k in ("lean", "danger", "fall", "balance", "test")):
            bad_pose = {"r_hip_pitch": 132.0, "l_hip_pitch": 48.0, "r_knee_pitch": 110.0, "l_knee_pitch": 70.0}
            sim = await self._call(
                steps, "Simulating aggressive lean through CoM balance gate.",
                "simulate_and_validate_pose", {"angles": bad_pose, "duration_ms": 600},
                verdict_fn=lambda o: "blocked" if not o["valid"] else "ok",
                summary_fn=lambda o: f"CoM margin={o['fk']['com_margin_mm']:+.1f}mm (valid={o['valid']})",
            )
            if not sim["valid"] and "move_joints" in avail_tools:
                await self._call(steps, "Auto-stabilizing legs to preserve balance.", "move_joints", {"angles": bad_pose, "duration_ms": 700, "auto_stabilize": True}, verdict_fn=lambda _: "degraded")
                return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"CoM Balance Gate **BLOCKED** unsafe lean ({sim['fk']['com_margin_mm']:+.1f}mm). Applied auto-stabilized stance.", feasibility=feas, steps=steps, hardware_dispatched=True)
        if any(k in text for k in ("wave", "hello", "hi", "greet")) and "execute_motion_sequence" in avail_tools:
            right_down = any(j in disabled for j in ("r_shoulder_pitch", "r_upper_arm_roll", "r_elbow_roll"))
            seq_names = ("wave_left_high", "wave_left_low", "wave_left_high", "stand_home") if right_down else ("wave_right_high", "wave_right_low", "wave_right_high", "stand_home")
            seq = [{"label": n, "angles": {k: v for k, v in rcd.named_pose_by_name(n).angles_deg.items() if k not in disabled}, "duration_ms": 480} for n in seq_names]
            await self._call(steps, "Adapting wave gesture to healthy arm." if right_down else "Executing right-arm wave.", "execute_motion_sequence", {"keyframes": seq}, verdict_fn=lambda _: "degraded" if right_down else "ok")
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response="Adapted to left arm!" if right_down else "Waved with right arm!", feasibility=feas, steps=steps, hardware_dispatched=True)
        if "go_to_named_pose" in avail_tools:
            pname = "polite_bow" if "bow" in text else ("guard_stance" if any(k in text for k in ("guard", "kung fu")) else "stand_home")
            await self._call(steps, f"Moving to balanced pose `{pname}`.", "go_to_named_pose", {"pose_name": pname})
            return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response=f"Alpha 1S moved to `{pname}`.", feasibility=feas, steps=steps, hardware_dispatched=True)
        return AgentRunResult(provider="local", robot_id=rcd.id, robot_name=rcd.name, prompt=prompt, final_response="Read-only profile active.", feasibility=feas, steps=steps)

    # Optional live LLM function-calling adapters (strip base64 image text before feeding JSON)
    async def _run_openai(self, prompt: str, api_key: str, model: str) -> AgentRunResult:
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}} for t in self.mcp.synthesize_tools()]
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.mcp.runtime.get_embodied_brief()}, {"role": "user", "content": prompt}]
        steps: list[AgentStep] = []
        dispatched = False
        async with httpx.AsyncClient(timeout=45.0) as client:
            for _ in range(8):
                r = await client.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json={"model": model, "messages": messages, "tools": tools})
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                messages.append(msg)
                tcalls = msg.get("tool_calls") or []
                if not tcalls:
                    return AgentRunResult(provider=f"openai:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response=msg.get("content") or "Done.", steps=steps, hardware_dispatched=dispatched)
                for tc in tcalls:
                    fn, args = tc["function"]["name"], json.loads(tc["function"].get("arguments") or "{}")
                    out = await self._call(steps, msg.get("content") or f"Calling {fn}", fn, args)
                    if fn in ("move_joints", "move_end_effector_xyz", "pick_and_place_object", "sort_one_marble", "sort_all_marbles", "run_compiled_job", "set_gripper", "execute_motion_sequence", "go_to_named_pose", "drive_rover"):
                        dispatched = True
                    slim = {k: v for k, v in out.items() if k != "image_base64"}
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(slim)})
        return AgentRunResult(provider=f"openai:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response="Completed maximum turns.", steps=steps, hardware_dispatched=dispatched)

    async def _run_gemini(self, prompt: str, api_key: str, model: str) -> AgentRunResult:
        decls = [{"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]} for t in self.mcp.synthesize_tools()]
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt}]}]
        steps: list[AgentStep] = []
        dispatched = False
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        async with httpx.AsyncClient(timeout=45.0) as client:
            for _ in range(8):
                r = await client.post(url, json={"systemInstruction": {"parts": [{"text": self.mcp.runtime.get_embodied_brief()}]}, "contents": contents, "tools": [{"functionDeclarations": decls}]})
                r.raise_for_status()
                parts = r.json()["candidates"][0]["content"].get("parts", [])
                contents.append({"role": "model", "parts": parts})
                calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not calls:
                    txt = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                    return AgentRunResult(provider=f"gemini:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response=txt or "Done.", steps=steps, hardware_dispatched=dispatched)
                resp_parts = []
                for fc in calls:
                    fn, args = fc["name"], fc.get("args") or {}
                    out = await self._call(steps, f"Gemini invoked {fn}", fn, args)
                    if fn in ("move_joints", "move_end_effector_xyz", "pick_and_place_object", "sort_one_marble", "sort_all_marbles", "run_compiled_job", "set_gripper", "execute_motion_sequence", "go_to_named_pose", "drive_rover"):
                        dispatched = True
                    slim = {k: v for k, v in out.items() if k != "image_base64"}
                    resp_parts.append({"functionResponse": {"name": fn, "response": slim}})
                contents.append({"role": "user", "parts": resp_parts})
        return AgentRunResult(provider=f"gemini:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response="Completed maximum turns.", steps=steps, hardware_dispatched=dispatched)

    async def _run_anthropic(self, prompt: str, api_key: str, model: str) -> AgentRunResult:
        tools = [{"name": t["name"], "description": t["description"], "input_schema": t["inputSchema"]} for t in self.mcp.synthesize_tools()]
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        steps: list[AgentStep] = []
        dispatched = False
        async with httpx.AsyncClient(timeout=45.0) as client:
            for _ in range(8):
                r = await client.post("https://api.anthropic.com/v1/messages", headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"}, json={"model": model, "max_tokens": 1024, "system": self.mcp.runtime.get_embodied_brief(), "tools": tools, "messages": messages})
                r.raise_for_status()
                content = r.json().get("content", [])
                messages.append({"role": "assistant", "content": content})
                uses = [c for c in content if c.get("type") == "tool_use"]
                if not uses:
                    txt = "\n".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
                    return AgentRunResult(provider=f"anthropic:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response=txt or "Done.", steps=steps, hardware_dispatched=dispatched)
                tool_results = []
                for u in uses:
                    out = await self._call(steps, f"Claude invoked {u['name']}", u["name"], u.get("input") or {})
                    if u["name"] in ("move_joints", "move_end_effector_xyz", "pick_and_place_object", "sort_one_marble", "sort_all_marbles", "run_compiled_job", "set_gripper", "execute_motion_sequence", "go_to_named_pose", "drive_rover"):
                        dispatched = True
                    slim = {k: v for k, v in out.items() if k != "image_base64"}
                    tool_results.append({"type": "tool_result", "tool_use_id": u["id"], "content": json.dumps(slim)})
                messages.append({"role": "user", "content": tool_results})
        return AgentRunResult(provider=f"anthropic:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response="Completed maximum turns.", steps=steps, hardware_dispatched=dispatched)

    async def _run_ollama(self, prompt: str, model: str) -> AgentRunResult:
        base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}} for t in self.mcp.synthesize_tools()]
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.mcp.runtime.get_embodied_brief()}, {"role": "user", "content": prompt}]
        steps: list[AgentStep] = []
        dispatched = False
        async with httpx.AsyncClient(timeout=60.0) as client:
            for _ in range(6):
                r = await client.post(f"{base_url}/api/chat", json={"model": model, "messages": messages, "tools": tools, "stream": False})
                r.raise_for_status()
                msg = r.json()["message"]
                messages.append(msg)
                tcalls = msg.get("tool_calls") or []
                if not tcalls:
                    return AgentRunResult(provider=f"ollama:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response=msg.get("content") or "Done.", steps=steps, hardware_dispatched=dispatched)
                for tc in tcalls:
                    fn, args = tc["function"]["name"], tc["function"].get("arguments") or {}
                    out = await self._call(steps, f"Ollama invoked {fn}", fn, args)
                    if fn in ("move_joints", "move_end_effector_xyz", "pick_and_place_object", "sort_one_marble", "sort_all_marbles", "run_compiled_job", "set_gripper", "execute_motion_sequence", "go_to_named_pose", "drive_rover"):
                        dispatched = True
                    slim = {k: v for k, v in out.items() if k != "image_base64"}
                    messages.append({"role": "tool", "content": json.dumps(slim)})
        return AgentRunResult(provider=f"ollama:{model}", robot_id=self.mcp.runtime.active_rcd.id, robot_name=self.mcp.runtime.active_rcd.name, prompt=prompt, final_response="Completed maximum turns.", steps=steps, hardware_dispatched=dispatched)
