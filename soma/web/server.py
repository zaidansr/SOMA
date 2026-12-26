"""FastAPI web server, WebSocket hub, MuJoCo camera proxy, Jobs, Traces & HTTP MCP."""

from __future__ import annotations

import asyncio
import json
import struct
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from ..agent import SomaAgent
from .. import codex_bridge
from ..hardware.alpha1s_driver import scan_ble_devices, scan_usb_ports
from ..jobs import JobRequest
from ..mcp_server import SomaMCPServer
from ..runtime import SomaRuntime

STATIC_DIR = Path(__file__).resolve().parent / "static"
CAMERA_FRAME_HEADER = struct.Struct(">BII")
CAMERA_ACK_TIMEOUT_S = 0.25
CAMERA_SETTLE_S = 0.12


def _camera_dimensions(width: int, height: int) -> tuple[int, int]:
    return max(160, min(1600, width)), max(120, min(900, height))


class _CameraStreamConfig(BaseModel):
    active: bool
    epoch: int = Field(ge=0, le=0xFFFFFFFF)
    overview: tuple[int, int] = (480, 360)
    settled_overview: tuple[int, int] | None = None
    wrist: tuple[int, int] = (480, 360)
    wrist_divider: int = 1
    quality: int = 82


class RobotSelectBody(BaseModel):
    robot_id: str


class RobotImportBody(BaseModel):
    content: str
    filename: str = "imported.urdf"


class BackendBody(BaseModel):
    backend: Literal["mujoco", "kinematic"]


class ProfileBody(BaseModel):
    profile: Literal["direct", "compiled_jobs", "readonly"]


class EnvSelectBody(BaseModel):
    env_id: Literal["tabletop_blocks", "marble_sort", "block_transfer"]


class GameResetBody(BaseModel):
    randomize: bool = False


class SortOneBody(BaseModel):
    color: Literal["green", "blue", "any"] = "any"


class SortAllBody(BaseModel):
    order: Literal["green_first", "blue_first", "alternating"] = "green_first"


class PoseBody(BaseModel):
    angles: dict[str, float]
    duration_ms: int = 550
    dry_run: bool = False
    auto_stabilize: bool = False


class NamedPoseBody(BaseModel):
    name: str
    duration_ms: Optional[int] = None


class MoveXYZBody(BaseModel):
    target_xyz: list[float]
    duration_ms: int = 650
    dry_run: bool = False


class GripperBody(BaseModel):
    value: float
    duration_ms: int = 320


class PickPlaceBody(BaseModel):
    object_id: str
    destination: str | list[float] = "green_bin"


class RunJobBody(BaseModel):
    expected_revision: Optional[int] = None


class FaultsBody(BaseModel):
    disabled_joints: Optional[list[str]] = None
    disabled_sensors: Optional[list[str]] = None
    simulated_battery_pct: Optional[float] = None
    clear_battery_override: bool = False


class AgentRunBody(BaseModel):
    prompt: str
    provider: str = "local"
    api_key: Optional[str] = None
    model: Optional[str] = None


class VisionBody(BaseModel):
    color: Literal["any", "green", "blue"] = "any"
    limit: int = Field(default=6, ge=1, le=6)


class ActionBody(BaseModel):
    name: str


class LedBody(BaseModel):
    on: bool


def create_app(
    default_robot_id: str = "so101_arm",
    default_env: str = "tabletop_blocks",
) -> FastAPI:
    runtime = SomaRuntime(default_robot_id=default_robot_id, default_env=default_env)

    login_task = None
    codex_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if login_task and not login_task.done():
                login_task.cancel()
                await asyncio.gather(login_task, return_exceptions=True)
            await runtime.driver.disconnect()

    app = FastAPI(title="SOMA Studio", version="0.2.0", lifespan=lifespan)
    mcp = SomaMCPServer(runtime)
    agent = SomaAgent(mcp)

    app.state.runtime = runtime
    app.state.mcp = mcp
    app.state.agent = agent

    ws_clients: set[WebSocket] = set()

    async def _broadcast(event: dict[str, Any]) -> None:
        if not ws_clients:
            return
        if event.get("type") in ("capability_changed", "robot_switched") and "snapshot" in event:
            event = {**event, "mcp_tools": mcp.synthesize_tools()}
        raw = json.dumps(event)
        stale: list[WebSocket] = []
        for ws in list(ws_clients):
            try:
                await ws.send_text(raw)
            except Exception:
                stale.append(ws)
        for ws in stale:
            ws_clients.discard(ws)

    runtime.subscribe(_broadcast)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        idx = STATIC_DIR / "index.html"
        return FileResponse(str(idx)) if idx.exists() else JSONResponse({"status": "SOMA API ready"})

    @app.get("/api/state")
    async def get_state():
        snap = runtime.get_snapshot()
        snap["mcp_tools"] = mcp.synthesize_tools()
        snap["robots"] = runtime.list_robots()
        return snap

    @app.get("/api/robots")
    async def list_robots():
        return {"robots": runtime.list_robots(), "active_id": runtime.active_rcd.id}

    @app.post("/api/robots/select")
    async def select_robot(body: RobotSelectBody):
        try:
            snap = await runtime.switch_robot(body.robot_id)
            snap["mcp_tools"] = mcp.synthesize_tools()
            snap["robots"] = runtime.list_robots()
            return snap
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/robots/import")
    async def import_robot(body: RobotImportBody):
        try:
            snap = await runtime.register_imported_robot(body.content, body.filename)
            snap["mcp_tools"] = mcp.synthesize_tools()
            snap["robots"] = runtime.list_robots()
            return snap
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sim/backend")
    async def set_backend(body: BackendBody):
        snap = await runtime.set_physics_backend(body.backend)
        snap["mcp_tools"] = mcp.synthesize_tools()
        snap["robots"] = runtime.list_robots()
        return snap

    @app.post("/api/mcp/profile")
    async def set_profile(body: ProfileBody):
        snap = runtime.set_tool_profile(body.profile)
        snap["mcp_tools"] = mcp.synthesize_tools()
        return snap

    @app.get("/api/camera/list")
    async def camera_list():
        return {"cameras": runtime.list_cameras()}

    @app.get("/api/camera/{camera_name}.png")
    async def camera_png(camera_name: str, w: int = 480, h: int = 360):
        try:
            png, _meta = await runtime.capture_camera(camera_name, width=max(160, min(960, w)), height=max(120, min(720, h)))
            return Response(
                content=png,
                media_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/camera/{camera_name}.jpg")
    async def camera_jpeg(camera_name: str, w: int = 480, h: int = 360, q: int = 82):
        width, height = _camera_dimensions(w, h)
        try:
            jpeg, _meta = await runtime.capture_camera_jpeg(
                camera_name, width=width, height=height, quality=max(30, min(95, q))
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/compile")
    async def compile_job_api(body: JobRequest):
        return runtime.compile_job_request(body).model_dump()

    @app.post("/api/jobs/{job_id}/run")
    async def run_job_api(job_id: str, body: RunJobBody):
        return (await runtime.run_job(job_id, expected_revision=body.expected_revision)).model_dump()

    @app.get("/api/jobs")
    async def list_jobs():
        return {
            "compiled": [j.model_dump() for j in list(runtime.compiled_jobs.values())[-15:]],
            "executions": [r.model_dump() for r in runtime.job_records[-15:]],
        }

    @app.get("/api/traces")
    async def list_traces():
        return {"traces": runtime.traces.list_summaries()}

    @app.get("/api/traces/{trace_id}")
    async def get_trace(trace_id: str):
        tr = runtime.traces.get_trace(trace_id)
        if tr is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
        return tr.model_dump()

    @app.post("/api/workspace/reset")
    async def reset_workspace():
        snap = runtime.reset_workspace()
        snap["mcp_tools"] = mcp.synthesize_tools()
        return snap

    @app.post("/api/env/select")
    async def select_env(body: EnvSelectBody):
        snap = await runtime.set_environment(body.env_id)
        snap["mcp_tools"] = mcp.synthesize_tools()
        snap["robots"] = runtime.list_robots()
        return snap

    @app.get("/api/game/state")
    async def get_game_state_api():
        return runtime.get_game_state().model_dump()

    @app.post("/api/game/reset")
    async def reset_game_api(body: Optional[GameResetBody] = None):
        snap = runtime.reset_game(randomize=body.randomize if body else False)
        snap["mcp_tools"] = mcp.synthesize_tools()
        return snap

    @app.post("/api/game/sort-one")
    async def sort_one_api(body: Optional[SortOneBody] = None):
        return await runtime.sort_one_marble(body.color if body else "any")

    @app.post("/api/game/sort-all")
    async def sort_all_api(body: Optional[SortAllBody] = None):
        return await runtime.sort_all_marbles(body.order if body else "green_first")

    @app.get("/api/hardware/scan")
    async def hardware_scan(ble: bool = False):
        return {"usb_ports": scan_usb_ports(), "ble_devices": await scan_ble_devices() if ble else []}

    @app.post("/api/robot/pose")
    async def robot_pose(body: PoseBody):
        if body.dry_run:
            return runtime.simulate_pose(body.angles, body.duration_ms).model_dump()
        return await runtime.move_joints(body.angles, duration_ms=body.duration_ms, auto_stabilize=body.auto_stabilize)

    @app.post("/api/robot/named-pose")
    async def robot_named_pose(body: NamedPoseBody):
        return await runtime.play_named_pose(body.name, body.duration_ms)

    @app.post("/api/robot/move-xyz")
    async def robot_move_xyz(body: MoveXYZBody):
        if body.dry_run:
            return runtime.plan_cartesian_move(body.target_xyz)
        return await runtime.move_to_xyz(body.target_xyz, duration_ms=body.duration_ms)

    @app.post("/api/robot/gripper")
    async def robot_gripper(body: GripperBody):
        return await runtime.set_gripper(body.value, duration_ms=body.duration_ms)

    @app.post("/api/robot/pick-place")
    async def robot_pick_place(body: PickPlaceBody):
        return await runtime.pick_and_place(body.object_id, body.destination)

    @app.post("/api/robot/action")
    async def robot_action(body: ActionBody):
        return await runtime.play_onboard_action(body.name)

    @app.post("/api/robot/leds")
    async def robot_leds(body: LedBody):
        return await runtime.set_leds(body.on)

    @app.post("/api/robot/estop")
    async def robot_estop():
        return await runtime.emergency_stop()

    @app.post("/api/faults")
    async def update_faults(body: FaultsBody):
        snap = runtime.set_faults(
            disabled_joints=body.disabled_joints,
            disabled_sensors=body.disabled_sensors,
            simulated_battery_pct=body.simulated_battery_pct,
            clear_battery_override=body.clear_battery_override,
        )
        snap["mcp_tools"] = mcp.synthesize_tools()
        return snap

    def local_only(request: Request):
        from ipaddress import ip_address
        from urllib.parse import urlsplit
        client = request.client.host if request.client else ""
        host = request.url.hostname
        origin = request.headers.get("origin")
        try:
            local = ip_address(client).is_loopback
        except ValueError:
            local = client == "testclient" and host == "testserver"
        if not local or host not in ("localhost", "127.0.0.1", "::1", "testserver") or (
            origin and urlsplit(origin).netloc != request.headers.get("host")
        ):
            raise HTTPException(403, "Codex requires a local Studio connection.")

    @app.get("/api/codex/status")
    async def codex_status(request: Request):
        local_only(request)
        return await codex_bridge.status()

    @app.post("/api/codex/login")
    async def codex_login(request: Request):
        nonlocal login_task
        local_only(request)
        if login_task and not login_task.done():
            raise HTTPException(409, "A sign-in is already pending.")
        ready = asyncio.get_running_loop().create_future()
        login_task = asyncio.create_task(asyncio.wait_for(codex_bridge.login(ready), 300))
        try:
            return await asyncio.wait_for(ready, 25)
        except (codex_bridge.CodexError, asyncio.TimeoutError, OSError) as exc:
            login_task.cancel()
            raise HTTPException(503, str(exc) or "Codex login timed out.") from exc

    @app.get("/api/vision/status")
    async def vision_status():
        return runtime.vision_status

    @app.post("/api/vision/observe")
    async def vision_observe():
        return await runtime.observe_marbles()

    @app.post("/api/vision/sort")
    async def vision_sort(body: VisionBody):
        return await runtime.vision_sort_marbles(body.color, body.limit)

    @app.post("/api/agent/run")
    async def run_agent(body: AgentRunBody, request: Request):
        use_codex = body.provider.lower() == "codex"
        if use_codex:
            local_only(request)
            if codex_lock.locked():
                raise HTTPException(409, "Codex is already running.")
        try:
            if use_codex:
                async with codex_lock:
                    res = await agent.run(prompt=body.prompt, provider="codex", model=body.model)
            else:
                res = await agent.run(prompt=body.prompt, provider=body.provider, api_key=body.api_key, model=body.model)
            payload = res.model_dump()
            await _broadcast({"type": "agent_event", "result": payload})
            return payload
        except (codex_bridge.CodexError, asyncio.TimeoutError) as exc:
            raise HTTPException(503, str(exc) or "Planner timed out. Check the scene before retrying.") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/mcp/config")
    async def get_mcp_config():
        return {
            "tools": mcp.synthesize_tools(),
            "resources": mcp.list_resources(),
            "embodied_brief": runtime.get_embodied_brief(),
            "tool_profile": runtime.tool_profile,
            "state_revision": runtime.state_revision,
            "client_config": {
                "mcpServers": {
                    "soma": {
                        "command": sys.executable,
                        "args": ["-m", "soma", "mcp", "--robot", runtime.active_rcd.id],
                    }
                }
            },
            "http_endpoint": "/mcp",
        }

    @app.post("/mcp")
    async def mcp_http_endpoint(request: Request):
        payload = await request.json()
        resp = await mcp.handle_jsonrpc(payload)
        return JSONResponse(status_code=204, content={}) if resp is None else JSONResponse(resp)

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        ws_clients.add(ws)
        try:
            init = runtime.get_snapshot()
            init["mcp_tools"] = mcp.synthesize_tools()
            init["robots"] = runtime.list_robots()
            await ws.send_text(json.dumps({"type": "init", "snapshot": init}))
            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_text("pong")
        except (WebSocketDisconnect, Exception):
            ws_clients.discard(ws)

    @app.websocket("/ws/camera")
    async def camera_websocket(ws: WebSocket):
        await ws.accept()
        frame_event = runtime.register_frame_waiter()
        ack_event = asyncio.Event()
        config: _CameraStreamConfig | None = None
        last_ack_seq = 0
        last_sent_seq = 0

        async def receive_control() -> None:
            nonlocal config, last_ack_seq
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                raw = message.get("text")
                if raw is None:
                    continue
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue

                if data.get("type") == "config":
                    try:
                        next_config = _CameraStreamConfig.model_validate(data)
                    except ValidationError:
                        continue
                    if next_config == config:
                        continue
                    if config is None or next_config.epoch != config.epoch or not next_config.active:
                        last_ack_seq = last_sent_seq
                    config = next_config
                    frame_event.set()
                    ack_event.set()
                elif data.get("type") == "ack" and config is not None and config.active:
                    seq = data.get("seq")
                    if data.get("epoch") == config.epoch and type(seq) is int and last_ack_seq < seq <= last_sent_seq:
                        last_ack_seq = seq
                        ack_event.set()

        def wrist_available() -> bool:
            if runtime.active_rcd.id == "so101_arm":
                return "wrist_camera" not in runtime.disabled_sensors
            if runtime.active_rcd.id == "rover_2wd":
                return "rgb_camera" not in runtime.disabled_sensors
            return False

        async def send_camera(cam_id: int, settings: _CameraStreamConfig, *, settled: bool = False) -> None:
            nonlocal last_sent_seq
            if config is not settings or (cam_id == 1 and not wrist_available()):
                return
            name = "sim_wrist" if cam_id == 1 else "sim_overview"
            size = settings.wrist if cam_id == 1 else settings.overview
            if settled and settings.settled_overview:
                size = settings.settled_overview
            width, height = _camera_dimensions(*size)
            try:
                jpeg, _meta = await runtime.capture_camera_jpeg(
                    name, width=width, height=height, quality=94 if settled else max(30, min(95, settings.quality)), fast=not settled
                )
            except Exception:
                # A fault or backend switch can interrupt a capture mid-stream.
                return
            if config is not settings or (cam_id == 1 and not wrist_available()):
                return
            last_sent_seq += 1
            await ws.send_bytes(CAMERA_FRAME_HEADER.pack(cam_id, settings.epoch, last_sent_seq) + jpeg)

        async def wait_for_ack(settings: _CameraStreamConfig) -> None:
            while config is settings and last_ack_seq < last_sent_seq:
                ack_event.clear()
                await ack_event.wait()

        async def send_frames() -> None:
            loop = asyncio.get_running_loop()
            applied_config = None
            last_overview_seq = None
            last_wrist_seq = None
            motion_ticks = 0
            refine_pending = False
            settle_at = 0.0
            while True:
                frame_event.clear()
                settings = config
                if settings is None or not settings.active:
                    await frame_event.wait()
                    continue
                if last_ack_seq < last_sent_seq:
                    await wait_for_ack(settings)
                    continue

                sim_seq = runtime.get_sim_seq()
                now = loop.time()
                config_changed = applied_config is not settings
                if config_changed:
                    applied_config = settings
                    last_wrist_seq = None
                    motion_ticks = 0

                overview_due = config_changed or last_overview_seq != sim_seq
                if overview_due:
                    last_overview_seq = sim_seq
                    refine_pending = settings.settled_overview is not None
                    settle_at = now + CAMERA_SETTLE_S
                    if not config_changed:
                        motion_ticks += 1

                wrist_pending = wrist_available() and last_wrist_seq != sim_seq
                wrist_due = wrist_pending and (
                    config_changed
                    or (overview_due and motion_ticks % max(1, settings.wrist_divider) == 0)
                    or now >= settle_at
                )
                refine_due = refine_pending and now >= settle_at
                if overview_due or wrist_due or refine_due:
                    if refine_due:
                        refine_pending = False
                        await send_camera(0, settings, settled=True)
                    if overview_due:
                        await send_camera(0, settings)
                    if wrist_due:
                        last_wrist_seq = sim_seq
                        await send_camera(1, settings)
                    try:
                        await asyncio.wait_for(wait_for_ack(settings), timeout=CAMERA_ACK_TIMEOUT_S)
                    except asyncio.TimeoutError:
                        # The next iteration pauses until credit returns or the stream changes.
                        pass
                elif wrist_pending or refine_pending:
                    try:
                        await asyncio.wait_for(frame_event.wait(), timeout=settle_at - now)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await frame_event.wait()

        tasks = (asyncio.create_task(receive_control()), asyncio.create_task(send_frames()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, OSError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            runtime.unregister_frame_waiter(frame_event)

    return app
