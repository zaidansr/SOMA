"""Replayable execution trace recorder for SOMA (inspired by Hebbian RUA & HUD RUA)."""

from __future__ import annotations

import time
import uuid
from collections import deque
from typing import Any, Optional

from pydantic import BaseModel, Field


class TraceFrame(BaseModel):
    index: int
    t_ms: int
    angles: dict[str, float]
    tcp_xyz: Optional[list[float]] = None
    workspace_objects: list[dict[str, Any]] = Field(default_factory=list)
    contacts: int = 0
    note: str = ""
    segments: list[dict[str, Any]] = Field(default_factory=list)


class ExecutionTrace(BaseModel):
    trace_id: str
    robot_id: str
    robot_name: str
    backend: str
    purpose: str
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = None
    outcome: str = "running"
    frames: list[TraceFrame] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    packet_count: int = 0


class TraceRecorder:
    """In-memory ring buffer storing recent replayable robot execution traces."""

    def __init__(self, maxlen: int = 25):
        self._traces: deque[ExecutionTrace] = deque(maxlen=maxlen)
        self._by_id: dict[str, ExecutionTrace] = {}
        self.active_trace_id: Optional[str] = None

    def start_trace(
        self,
        robot_id: str,
        robot_name: str,
        backend: str,
        purpose: str,
    ) -> ExecutionTrace:
        tid = f"trace-{uuid.uuid4().hex[:8]}"
        trace = ExecutionTrace(
            trace_id=tid,
            robot_id=robot_id,
            robot_name=robot_name,
            backend=backend,
            purpose=purpose,
        )
        if len(self._traces) == self._traces.maxlen:
            old = self._traces.popleft()
            self._by_id.pop(old.trace_id, None)
        self._traces.append(trace)
        self._by_id[tid] = trace
        self.active_trace_id = tid
        return trace

    def record_frame(
        self,
        angles: dict[str, float],
        tcp_xyz: Optional[list[float]],
        workspace_objects: list[dict[str, Any]],
        segments: list[dict[str, Any]],
        contacts: int = 0,
        note: str = "",
        trace_id: Optional[str] = None,
    ) -> None:
        tid = trace_id or self.active_trace_id
        if not tid or tid not in self._by_id:
            return
        tr = self._by_id[tid]
        if len(tr.frames) >= 900:
            return
        t_ms = int((time.time() - tr.started_at) * 1000)
        tr.frames.append(
            TraceFrame(
                index=len(tr.frames),
                t_ms=t_ms,
                angles=dict(angles),
                tcp_xyz=list(tcp_xyz) if tcp_xyz else None,
                workspace_objects=[dict(o) for o in workspace_objects],
                contacts=contacts,
                note=note,
                segments=segments,
            )
        )

    def record_tool_call(self, tool_name: str, arguments: dict[str, Any], verdict: str, summary: str) -> None:
        if not self.active_trace_id or self.active_trace_id not in self._by_id:
            return
        self._by_id[self.active_trace_id].tool_calls.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "verdict": verdict,
                "summary": summary,
            }
        )

    def finish_trace(self, trace_id: Optional[str] = None, outcome: str = "completed", packet_count: int = 0) -> None:
        tid = trace_id or self.active_trace_id
        if not tid or tid not in self._by_id:
            return
        tr = self._by_id[tid]
        tr.finished_at = time.time()
        tr.outcome = outcome
        tr.packet_count = packet_count
        if self.active_trace_id == tid:
            self.active_trace_id = None

    def list_summaries(self) -> list[dict[str, Any]]:
        out = []
        for tr in reversed(self._traces):
            out.append(
                {
                    "trace_id": tr.trace_id,
                    "robot_id": tr.robot_id,
                    "robot_name": tr.robot_name,
                    "backend": tr.backend,
                    "purpose": tr.purpose,
                    "outcome": tr.outcome,
                    "frame_count": len(tr.frames),
                    "tool_call_count": len(tr.tool_calls),
                    "duration_ms": int(((tr.finished_at or time.time()) - tr.started_at) * 1000),
                    "started_at": tr.started_at,
                }
            )
        return out

    def get_trace(self, trace_id: str) -> Optional[ExecutionTrace]:
        return self._by_id.get(trace_id)
