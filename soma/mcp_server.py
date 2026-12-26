"""Dynamic capability-driven MCP JSON-RPC 2.0 server for SOMA.

Synthesizes tool definitions, parameter schemas, joint bounds, resources, and
system prompts dynamically from the active robot's live capability graph AND
active tool profile (`direct` | `compiled_jobs` | `readonly`).
Supports multimodal `image` PNG content blocks from MuJoCo `camera_snapshot`,
plus compiled revision-fenced jobs (`compile_job`, `run_compiled_job`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from typing import Any, Optional

from .jobs import JobRequest, JobStep
from .runtime import SomaRuntime


class SomaMCPServer:
    """Standards-compliant MCP 2024-11-05 server backed by SomaRuntime."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, runtime: SomaRuntime):
        self.runtime = runtime

    def synthesize_tools(self) -> list[dict[str, Any]]:
        """Build MCP tool schemas dynamically from robot, live faults, and tool_profile."""
        rcd = self.runtime.active_rcd
        caps = self.runtime.get_capabilities()
        aff_map = {a.name: a for a in caps.affordances}
        disabled = set(caps.disabled_joints)
        profile = self.runtime.tool_profile

        allow_direct = profile == "direct"
        allow_jobs_run = profile in ("direct", "compiled_jobs")

        # Always-available read / introspect / simulate / compile tools
        tools: list[dict[str, Any]] = [
            {
                "name": "introspect_robot",
                "description": (
                    f"Read {rcd.name}'s live body model, state_revision fencing token, active joints & bounds, "
                    "physics backend, tool_profile, affordances, and hard non-capabilities."
                ),
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "assess_task_feasibility",
                "description": "Check whether a task is physically possible on the active robot right now.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"task_description": {"type": "string"}},
                    "required": ["task_description"],
                },
            },
            {
                "name": "simulate_and_validate_pose",
                "description": (
                    "Dry-run a candidate joint pose through 3D FK, tabletop collision floor, "
                    "CoM balance margin, and safe-limit checks WITHOUT moving hardware."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "angles": {"type": "object", "additionalProperties": {"type": "number"}},
                        "duration_ms": {"type": "integer", "minimum": 100, "maximum": 5000, "default": 550},
                    },
                    "required": ["angles"],
                },
            },
            {
                "name": "compile_job",
                "description": (
                    "RUA-inspired typed job compiler: expands IK/pick-and-place waypoints, validates EVERY "
                    "interpolated path sample, checks expected_revision fencing, and returns an immutable "
                    "SHA-256-digested CompiledJob ready for run_compiled_job."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "purpose": {"type": "string"},
                        "expected_revision": {"type": "integer", "description": "Fencing token from introspect_robot()."},
                        "auto_stabilize": {"type": "boolean", "default": False},
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "kind": {
                                        "type": "string",
                                        "enum": ["move_joints", "move_xyz", "set_gripper", "named_pose", "pick_and_place", "wait"],
                                    },
                                    "params": {"type": "object"},
                                    "duration_ms": {"type": "integer", "default": 550},
                                    "label": {"type": "string"},
                                },
                                "required": ["kind"],
                            },
                        },
                    },
                    "required": ["purpose", "steps"],
                },
            },
            {
                "name": "inspect_job",
                "description": "Inspect a compiled job or recent execution outcome by job_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
            },
        ]

        if allow_jobs_run:
            tools.append(
                {
                    "name": "run_compiled_job",
                    "description": (
                        "Execute an immutable compiled job if and only if the robot's fencing revision "
                        "still matches compiled_at_revision / expected_revision. Records a replayable trace."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "string"},
                            "expected_revision": {"type": "integer"},
                        },
                        "required": ["job_id"],
                    },
                }
            )
            tools.append(
                {
                    "name": "emergency_stop",
                    "description": "Immediately halt motion, disable torque, and advance fencing revision.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                }
            )

        # Camera snapshot (multimodal image block!)
        cams = [c["name"] for c in self.runtime.list_cameras() if c["available"]]
        if cams:
            tools.append(
                {
                    "name": "camera_snapshot",
                    "description": (
                        f"Capture a live rendered PNG image from the robot simulator cameras ({', '.join(cams)}). "
                        "Returns an MCP image content block plus metadata."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "camera_name": {"type": "string", "enum": cams, "default": cams[0]},
                        },
                    },
                }
            )

        if self.runtime.vision_block_reason() is None:
            tools.append({
                "name": "observe_marbles",
                "description": "Detect marbles and estimate their positions from the simulated camera.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            })
        if self.runtime.vision_block_reason(motion=True) is None:
            tools.append({
                "name": "vision_sort_marbles",
                "description": "Sort camera-detected marbles with visual verification and bounded recovery.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "color": {"type": "string", "enum": ["any", "green", "blue"], "default": "any"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 6, "default": 6},
                    },
                    "additionalProperties": False,
                },
            })

        # Perception (always read-only!)
        if self.runtime.env_id == "marble_sort" and self.runtime.active_rcd.id == "so101_arm":
            tools.append(
                {
                    "name": "get_game_state",
                    "description": (
                        "Read the live Marble Sorting Arena game state including score, elapsed time, "
                        "per-marble tray/box zones, green_sorted/blue_sorted counts, misplaced marbles, and status."
                    ),
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                }
            )

        if aff_map.get("workspace_perception") and aff_map["workspace_perception"].status != "unavailable":
            tools.append(
                {
                    "name": "inspect_workspace",
                    "description": "List tabletop objects, colors, 3D coordinates, and reachability vs max_reach_m.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                }
            )

        if aff_map.get("environment_perception") and aff_map["environment_perception"].status != "unavailable":
            tools.append(
                {
                    "name": "read_environment_sensors",
                    "description": "Read 2D LiDAR distance sectors, cliff clearance, and mast camera FOV summary.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                }
            )

        # Cartesian planning (read-only!)
        if aff_map.get("cartesian_reach") and aff_map["cartesian_reach"].status != "unavailable":
            tools.append(
                {
                    "name": "plan_cartesian_move",
                    "description": "Solve 3D inverse kinematics for [x, y, z] meters, checking reach radius and table clearance.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
                        },
                        "required": ["target_xyz"],
                    },
                }
            )

        # Direct actuation tools (ONLY when tool_profile == "direct")
        if not allow_direct:
            return tools

        active_joints = [j for j in rcd.actuated_joints if j.name not in disabled]
        has_articulated = any(
            aff_map.get(name) and aff_map[name].status != "unavailable"
            for name in ("cartesian_reach", "upper_body_gesture", "full_body_pose")
        )
        if active_joints and has_articulated:
            joint_props = {
                j.name: {
                    "type": "number",
                    "minimum": j.safe_min_deg,
                    "maximum": j.safe_max_deg,
                    "description": f"{j.description} ({j.safe_min_deg}..{j.safe_max_deg} {j.unit}, home {j.home_deg}{j.unit})",
                }
                for j in active_joints
            }
            tools.append(
                {
                    "name": "move_joints",
                    "description": f"Move {rcd.name}'s active joints within safe physical bounds.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "angles": {"type": "object", "properties": joint_props, "additionalProperties": False},
                            "duration_ms": {"type": "integer", "minimum": 180, "maximum": 5000, "default": 600},
                            "auto_stabilize": {"type": "boolean", "default": False},
                        },
                        "required": ["angles"],
                    },
                }
            )
            tools.append(
                {
                    "name": "execute_motion_sequence",
                    "description": "Execute a multi-keyframe routine after upfront physics validation.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "keyframes": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "angles": {"type": "object", "additionalProperties": {"type": "number"}},
                                        "duration_ms": {"type": "integer", "default": 500},
                                        "label": {"type": "string"},
                                    },
                                    "required": ["angles"],
                                },
                            },
                            "auto_stabilize": {"type": "boolean", "default": False},
                        },
                        "required": ["keyframes"],
                    },
                }
            )
            if rcd.named_poses:
                tools.append(
                    {
                        "name": "go_to_named_pose",
                        "description": f"Move smoothly to a calibrated named pose on {rcd.name}.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "pose_name": {"type": "string", "enum": [p.name for p in rcd.named_poses]},
                                "duration_ms": {"type": "integer", "minimum": 180, "maximum": 5000},
                            },
                            "required": ["pose_name"],
                        },
                    }
                )

        if aff_map.get("cartesian_reach") and aff_map["cartesian_reach"].status != "unavailable":
            tools.append(
                {
                    "name": "move_end_effector_xyz",
                    "description": "Solve 3D IK and smoothly move TCP to [x, y, z] meters if reachable & safe.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                            "duration_ms": {"type": "integer", "default": 650},
                        },
                        "required": ["target_xyz"],
                    },
                }
            )

        if aff_map.get("object_grasping") and aff_map["object_grasping"].status != "unavailable":
            gj = rcd.joint_by_name("gripper") or rcd.joint_by_name("gripper_aperture")
            lo = gj.safe_min_deg if gj else 0.0
            hi = gj.safe_max_deg if gj else 95.0
            unit = gj.unit if gj else "deg"
            tools.append(
                {
                    "name": "set_gripper",
                    "description": f"Open or close the {rcd.name} gripper ({lo}..{hi} {unit}; <=26 grasps, >=45 releases).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"value": {"type": "number", "minimum": lo, "maximum": hi}},
                        "required": ["value"],
                    },
                }
            )

        if aff_map.get("pick_and_place") and aff_map["pick_and_place"].status != "unavailable":
            tools.append(
                {
                    "name": "pick_and_place_object",
                    "description": "Compile and execute a revision-fenced IK pick-and-place sequence.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "object_id": {"type": "string"},
                            "destination": {"default": "green_bin"},
                        },
                        "required": ["object_id"],
                    },
                }
            )
            if self.runtime.env_id == "marble_sort" and self.runtime.active_rcd.id == "so101_arm":
                tools.append(
                    {
                        "name": "sort_one_marble",
                        "description": (
                            "Compile and execute a revision-fenced job for one marble into its matching box "
                            "(green_box / blue_box)."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "color": {
                                    "type": "string",
                                    "enum": ["green", "blue", "any"],
                                    "default": "any",
                                }
                            },
                        },
                    }
                )
                tools.append(
                    {
                        "name": "sort_all_marbles",
                        "description": (
                            "Autonomously sort all remaining blue & green marbles into their matching boxes "
                            "under one replayable trace until victory."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "order": {
                                    "type": "string",
                                    "enum": ["green_first", "blue_first", "alternating"],
                                    "default": "green_first",
                                }
                            },
                        },
                    }
                )

        if (
            aff_map.get("onboard_action_playback")
            and aff_map["onboard_action_playback"].status != "unavailable"
            and rcd.hardware.onboard_actions
        ):
            tools.append(
                {
                    "name": "play_onboard_action",
                    "description": "Trigger a factory choreographed action on Alpha 1S.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"action_name": {"type": "string", "enum": rcd.hardware.onboard_actions}},
                        "required": ["action_name"],
                    },
                }
            )

        if aff_map.get("eye_led_signaling") and aff_map["eye_led_signaling"].status != "unavailable":
            tools.append(
                {
                    "name": "set_eye_leds",
                    "description": "Toggle indicator LEDs on or off.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"on": {"type": "boolean"}},
                        "required": ["on"],
                    },
                }
            )

        if aff_map.get("passive_pose_teaching") and aff_map["passive_pose_teaching"].status != "unavailable":
            tools.append(
                {
                    "name": "read_physical_pose",
                    "description": "Power servos limp briefly and read physical joint angles.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                }
            )

        if aff_map.get("planar_navigation") and aff_map["planar_navigation"].status != "unavailable":
            tools.append(
                {
                    "name": "drive_rover",
                    "description": "Drive the differential rover at linear (m/s) and angular (rad/s) velocity.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "linear_mps": {"type": "number", "minimum": -0.6, "maximum": 0.6},
                            "angular_rps": {"type": "number", "minimum": -1.8, "maximum": 1.8, "default": 0.0},
                            "duration_s": {"type": "number", "minimum": 0.2, "maximum": 5.0, "default": 1.0},
                        },
                        "required": ["linear_mps"],
                    },
                }
            )

        return tools

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {"uri": "soma://robot/embodiment-brief", "name": "Embodied World Model Brief", "mimeType": "text/markdown"},
            {"uri": "soma://robot/manifest", "name": "Robot Capability Descriptor", "mimeType": "application/json"},
            {"uri": "soma://robot/kinematics", "name": "Live 3D Kinematics & Safety", "mimeType": "application/json"},
            {"uri": "soma://robot/affordances", "name": "Live Affordances & Blind Spots", "mimeType": "application/json"},
            {"uri": "soma://robot/state", "name": "Live Joint, Revision & Telemetry State", "mimeType": "application/json"},
            {"uri": "soma://robot/workspace", "name": "Interactive Workspace Objects", "mimeType": "application/json"},
            {"uri": "soma://robot/game", "name": "Marble Sorting Arena Game State", "mimeType": "application/json"},
        ]

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "soma://robot/embodiment-brief":
            return {"uri": uri, "mimeType": "text/markdown", "text": self.runtime.get_embodied_brief()}
        if uri == "soma://robot/manifest":
            return {"uri": uri, "mimeType": "application/json", "text": self.runtime.active_rcd.model_dump_json(indent=2)}
        if uri == "soma://robot/kinematics":
            return {"uri": uri, "mimeType": "application/json", "text": self.runtime.get_fk().model_dump_json(indent=2)}
        if uri == "soma://robot/affordances":
            return {"uri": uri, "mimeType": "application/json", "text": self.runtime.get_capabilities().model_dump_json(indent=2)}
        if uri == "soma://robot/state":
            snap = self.runtime.get_snapshot()
            compact = {k: snap[k] for k in ("state_revision", "tool_profile", "physics_backend", "angles", "telemetry", "faults")}
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(compact, indent=2)}
        if uri == "soma://robot/workspace":
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(self.runtime.driver.get_workspace_objects(), indent=2)}
        if uri == "soma://robot/game":
            return {"uri": uri, "mimeType": "application/json", "text": self.runtime.get_game_state().model_dump_json(indent=2)}
        raise ValueError(f"Unknown MCP resource URI: {uri}")

    async def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "observe_marbles":
            return await self.runtime.observe_marbles()
        if name == "vision_sort_marbles":
            return await self.runtime.vision_sort_marbles(**args)
        if name == "introspect_robot":
            caps = self.runtime.get_capabilities()
            fk = self.runtime.get_fk()
            return {
                "robot": {
                    "id": self.runtime.active_rcd.id,
                    "name": self.runtime.active_rcd.name,
                    "morphology": self.runtime.active_rcd.morphology,
                    "max_reach_m": self.runtime.active_rcd.safety.max_reach_m,
                    "table_min_z_m": self.runtime.active_rcd.safety.table_min_z_m if self.runtime.active_rcd.safety.enforce_table_clearance else None,
                },
                "state_revision": self.runtime.state_revision,
                "tool_profile": self.runtime.tool_profile,
                "physics_backend": self.runtime.physics_backend,
                "env_id": self.runtime.env_id,
                "game_state": self.runtime.get_game_state().model_dump() if self.runtime.env_id == "marble_sort" else None,
                "active_dof": caps.active_dof,
                "total_dof": caps.total_dof,
                "battery_pct": caps.battery_pct,
                "tcp_xyz": fk.tcp_xyz,
                "com_margin_mm": fk.com_margin_mm,
                "is_balanced": fk.is_balanced,
                "disabled_joints": caps.disabled_joints,
                "disabled_sensors": caps.disabled_sensors,
                "affordances": [a.model_dump() for a in caps.affordances],
                "non_capabilities": [n.model_dump() for n in caps.non_capabilities],
                "available_tools": [t["name"] for t in self.synthesize_tools()],
            }
        if name == "assess_task_feasibility":
            return self.runtime.assess_task(str(args.get("task_description", ""))).model_dump()
        if name == "simulate_and_validate_pose":
            return self.runtime.simulate_pose(
                target_angles=args.get("angles", {}),
                duration_ms=int(args.get("duration_ms", 550)),
            ).model_dump()
        if name == "compile_job":
            steps = [JobStep.model_validate(s) for s in args.get("steps", [])]
            req = JobRequest(
                purpose=str(args.get("purpose", "compiled job")),
                expected_revision=int(args["expected_revision"]) if args.get("expected_revision") is not None else None,
                steps=steps,
                auto_stabilize=bool(args.get("auto_stabilize", False)),
            )
            return self.runtime.compile_job_request(req).model_dump()
        if name == "run_compiled_job":
            exp = int(args["expected_revision"]) if args.get("expected_revision") is not None else None
            return (await self.runtime.run_job(str(args.get("job_id", "")), expected_revision=exp)).model_dump()
        if name == "inspect_job":
            jid = str(args.get("job_id", ""))
            job = self.runtime.compiled_jobs.get(jid)
            recs = [r.model_dump() for r in self.runtime.job_records if r.job_id == jid]
            return {
                "compiled_job": job.model_dump() if job else None,
                "executions": recs,
            }
        if name == "camera_snapshot":
            cam = str(args.get("camera_name", "sim_overview"))
            png, meta = await self.runtime.capture_camera(cam, width=480, height=360)
            b64 = base64.b64encode(png).decode("ascii")
            return {**meta, "image_base64": b64, "mime_type": "image/png"}
        if name == "emergency_stop":
            return await self.runtime.emergency_stop()
        if name == "move_joints":
            return await self.runtime.move_joints(
                target_angles=args.get("angles", {}),
                duration_ms=int(args.get("duration_ms", 600)),
                auto_stabilize=bool(args.get("auto_stabilize", False)),
            )
        if name == "execute_motion_sequence":
            return await self.runtime.execute_sequence(
                keyframes=args.get("keyframes", []),
                auto_stabilize=bool(args.get("auto_stabilize", False)),
            )
        if name == "go_to_named_pose":
            return await self.runtime.play_named_pose(
                pose_name=str(args.get("pose_name", "")),
                duration_ms=int(args["duration_ms"]) if args.get("duration_ms") is not None else None,
            )
        if name == "plan_cartesian_move":
            return self.runtime.plan_cartesian_move(args.get("target_xyz", [0.22, 0.0, 0.14]))
        if name == "move_end_effector_xyz":
            return await self.runtime.move_to_xyz(
                target_xyz=args.get("target_xyz", [0.22, 0.0, 0.14]),
                duration_ms=int(args.get("duration_ms", 650)),
            )
        if name == "set_gripper":
            return await self.runtime.set_gripper(float(args.get("value", 55.0)))
        if name == "pick_and_place_object":
            return await self.runtime.pick_and_place(
                object_id=str(args.get("object_id", "")),
                destination=args.get("destination", "green_bin"),
            )
        if name == "get_game_state":
            return self.runtime.get_game_state().model_dump()
        if name == "sort_one_marble":
            color = str(args.get("color", "any")).lower()
            if color not in ("green", "blue", "any"):
                color = "any"
            return await self.runtime.sort_one_marble(color=color)
        if name == "sort_all_marbles":
            order = str(args.get("order", "green_first")).lower()
            if order not in ("green_first", "blue_first", "alternating"):
                order = "green_first"
            return await self.runtime.sort_all_marbles(order=order)
        if name == "inspect_workspace":
            return await self.runtime.inspect_workspace()
        if name == "play_onboard_action":
            return await self.runtime.play_onboard_action(str(args.get("action_name", "Default")))
        if name == "set_eye_leds":
            return await self.runtime.set_leds(bool(args.get("on", True)))
        if name == "read_physical_pose":
            return await self.runtime.kinesthetic_read_pose()
        if name == "drive_rover":
            return await self.runtime.drive_rover(
                linear_mps=float(args.get("linear_mps", 0.0)),
                angular_rps=float(args.get("angular_rps", 0.0)),
                duration_s=float(args.get("duration_s", 1.0)),
            )
        if name == "read_environment_sensors":
            return await self.runtime.read_sensors()
        raise ValueError(f"Tool '{name}' is not currently available (profile={self.runtime.tool_profile}).")

    async def handle_jsonrpc(self, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Process one JSON-RPC 2.0 MCP message (returns None for notifications)."""
        req_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}

        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": True},
                        "resources": {"subscribe": False},
                        "prompts": {},
                    },
                    "serverInfo": {"name": "soma-mcp", "version": "0.2.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.synthesize_tools()}
            elif method == "tools/call":
                tname = str(params.get("name", ""))
                targs = params.get("arguments") or {}
                out = await self.call_tool(tname, targs)
                if tname == "camera_snapshot" and "image_base64" in out:
                    b64 = out.pop("image_base64")
                    result = {
                        "content": [
                            {"type": "image", "data": b64, "mimeType": "image/png"},
                            {"type": "text", "text": json.dumps(out, indent=2)},
                        ],
                        "isError": False,
                    }
                else:
                    result = {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    }
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                res = self.read_resource(str(params.get("uri", "")))
                result = {"contents": [res]}
            elif method == "prompts/list":
                result = {
                    "prompts": [
                        {
                            "name": "embodied_agent_system",
                            "description": "Dynamic system prompt teaching any LLM this robot's exact physical self-model.",
                        }
                    ]
                }
            elif method == "prompts/get":
                result = {
                    "description": f"Embodied world model for {self.runtime.active_rcd.name}",
                    "messages": [{"role": "user", "content": {"type": "text", "text": self.runtime.get_embodied_brief()}}],
                }
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True},
                }
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    async def serve_stdio(self) -> None:
        loop = asyncio.get_running_loop()
        pending_notifications: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def _on_cap_change(event: dict[str, Any]) -> None:
            if event.get("type") in ("capability_changed", "robot_switched"):
                pending_notifications.put_nowait({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})

        self.runtime.subscribe(_on_cap_change)

        async def _flush_notifications() -> None:
            while True:
                msg = await pending_notifications.get()
                sys.stdout.write(json.dumps(msg) + "\n")
                sys.stdout.flush()

        notif_task = asyncio.create_task(_flush_notifications())
        try:
            while True:
                line = await loop.run_in_executor(None, sys.stdin.readline)
                if not line:
                    break
                raw = line.strip()
                if not raw:
                    continue
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as exc:
                    sys.stderr.write(f"[soma-mcp] invalid json: {exc}\n")
                    sys.stderr.flush()
                    continue
                resp = await self.handle_jsonrpc(payload)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
        finally:
            notif_task.cancel()
            self.runtime.unsubscribe(_on_cap_change)
