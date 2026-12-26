"""Local Codex app-server transport. Credentials stay in the Codex client."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import asynccontextmanager
from urllib.parse import urlparse


class CodexError(RuntimeError):
    pass


class AppServer:
    def __init__(self, proc):
        self.proc = proc
        self.seq = 0

    async def send(self, msg):
        def write():
            self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
            self.proc.stdin.flush()
        await asyncio.to_thread(write)

    async def read(self):
        line = await asyncio.to_thread(self.proc.stdout.readline)
        if not line:
            raise CodexError("Codex app-server stopped. Check your Codex CLI version and sign-in.")
        return json.loads(line)

    async def request(self, method, params):
        self.seq += 1
        await self.send({"id": self.seq, "method": method, "params": params})
        while True:
            msg = await self.read()
            if "method" in msg:
                if "id" in msg:
                    await self.reject(msg)
                continue
            if msg.get("id") == self.seq:
                if "error" in msg:
                    raise CodexError(msg["error"]["message"][:400])
                return msg["result"]

    async def reject(self, msg):
        await self.send({"id": msg["id"], "error": {"code": -32601, "message": "Unsupported request"}})


@asynccontextmanager
async def connect():
    exe = shutil.which("codex")
    if not exe:
        raise CodexError("Install the Codex CLI and restart Studio.")
    env = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "CODEX_API_KEY"}}
    with tempfile.TemporaryDirectory(prefix="soma-agent-") as cwd:
        proc = subprocess.Popen(
            [exe, "app-server", "--stdio", "--forced-login-method", "chatgpt"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=cwd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            rpc = AppServer(proc)
            await asyncio.wait_for(rpc.request("initialize", {
                "clientInfo": {"name": "soma_studio", "version": "0.2.0"},
                "capabilities": {"experimentalApi": True},
            }), 15)
            await rpc.send({"method": "initialized", "params": {}})
            yield rpc
        finally:
            if proc.poll() is None:
                proc.kill()
            await asyncio.to_thread(proc.wait)
            proc.stdin.close()
            proc.stdout.close()


async def signed_in(rpc):
    result = await asyncio.wait_for(rpc.request("account/read", {"refreshToken": False}), 12)
    return (result.get("account") or {}).get("type") == "chatgpt"


async def status():
    try:
        async with connect() as rpc:
            ok = await signed_in(rpc)
            return {"available": True, "authenticated": ok,
                    "message": "Connected through ChatGPT" if ok else "Sign in with ChatGPT to use Codex."}
    except (CodexError, OSError, asyncio.TimeoutError) as exc:
        return {"available": False, "authenticated": False, "message": str(exc) or "Codex timed out."}


async def login(ready):
    try:
        async with connect() as rpc:
            if await signed_in(rpc):
                ready.set_result({"message": "Already signed in through ChatGPT."})
                return
            reply = await rpc.request("account/login/start", {"type": "chatgpt"})
            url = reply["authUrl"]
            if urlparse(url).scheme != "https":
                raise CodexError("Invalid sign-in URL.")
            ready.set_result({"message": "Complete sign-in in your browser, then refresh status.", "url": url})
            while True:
                msg = await rpc.read()
                if msg.get("method") == "account/login/completed":
                    return
                if "id" in msg:
                    await rpc.reject(msg)
    except Exception as exc:
        if not ready.done():
            ready.set_exception(exc)


async def plan(prompt, tools, invoke, model=None):
    async with connect() as rpc:
        if not await signed_in(rpc):
            raise CodexError("Sign in to Codex with ChatGPT first.")
        params = {
            "ephemeral": True, "isolatedDynamicTools": True, "environments": [], "selectedCapabilityRoots": [],
            "dynamicTools": [{"type": "function", **tool} for tool in tools],
            "developerInstructions": "Only control the currently selected simulated robot.",
            "baseInstructions": (
                "You operate SOMA's simulation via the supplied tools only. The user request follows "
                "a live robot assessment. Respect faults, tool restrictions and feasibility. Never invent "
                "results. For marble tasks use observe_marbles and vision_sort_marbles when available. "
                "Use limit 1 for a single marble. Verify the result. Do not repeat completed actions. "
                "For a failed grasp stop after the tool's own recovery. Give a short factual final answer."
            ),
        }
        if model:
            params["model"] = model
        thread = await rpc.request("thread/start", params)
        tid = thread["thread"]["id"]
        await rpc.request("turn/start", {"threadId": tid, "input": [{"type": "text", "text": prompt}]})
        final = ""
        calls = 0
        while True:
            msg = await rpc.read()
            method, data = msg.get("method"), msg.get("params", {})
            if method == "item/tool/call" and data.get("threadId") == tid:
                calls += 1
                if calls > 16:
                    raise CodexError("Planner reached its tool-call limit.")
                out = await invoke(data["tool"], data.get("arguments") or {})
                ok = not out.get("error") and out.get("executed") is not False
                items = [{"type": "inputText", "text": json.dumps(
                    {k: v for k, v in out.items() if k != "image_base64"}, default=str)[:8000]}]
                if out.get("image_base64"):
                    items.append({"type": "inputImage", "imageUrl": "data:image/png;base64," + out["image_base64"]})
                await rpc.send({"id": msg["id"], "result": {"success": ok, "contentItems": items}})
            elif "id" in msg:
                await rpc.reject(msg)
            elif method == "item/completed" and data["item"]["type"] == "agentMessage":
                final = data["item"]["text"]
            elif method == "turn/completed":
                turn = data["turn"]
                if turn["status"] != "completed":
                    raise CodexError((turn.get("error") or {}).get("message", "Codex turn interrupted.")[:400])
                return final or "Codex completed without a summary."
