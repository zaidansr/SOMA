"""Game state engine for the SO-101 Marble Sorting Arena."""

from __future__ import annotations

import time
from typing import Any, Literal, Optional

from pydantic import BaseModel

from .schema import WorkspaceObjectSpec

TRAY_CENTER = (0.245, 0.0)
TRAY_HALF = 0.068
GREEN_BOX_CENTER = (0.185, 0.185)
BLUE_BOX_CENTER = (0.185, -0.185)
# Inner wall at 48 mm minus 15 mm radius, allowing 1 mm contact compliance.
BOX_HALF = 0.034

_BOX_CENTERS: dict[str, tuple[float, float]] = {
    "green_box": GREEN_BOX_CENTER,
    "blue_box": BLUE_BOX_CENTER,
}
_DROP_OFFSETS: tuple[tuple[float, float], ...] = (
    (-0.020, -0.018),
    (0.020, -0.018),
    (0.0, 0.020),
)
_DROP_Z = 0.052
_TARGET_BOXES: dict[str, str] = {
    "green": "green_box",
    "blue": "blue_box",
}

MARBLE_SORT_OBJECTS: list[WorkspaceObjectSpec] = [
    WorkspaceObjectSpec(
        id="marble_tray",
        label="Marble Tray",
        shape="bin",
        position_xyz=[0.245, 0.0, 0.011],
        size_m=[0.128, 0.128, 0.022],
        color="#f59e0b",
        color_tag="tray",
        graspable=False,
    ),
    WorkspaceObjectSpec(
        id="green_box",
        label="Green Box",
        shape="bin",
        position_xyz=[0.185, 0.185, 0.014],
        size_m=[0.108, 0.108, 0.028],
        color="#22c55e",
        color_tag="green",
        graspable=False,
    ),
    WorkspaceObjectSpec(
        id="blue_box",
        label="Blue Box",
        shape="bin",
        position_xyz=[0.185, -0.185, 0.014],
        size_m=[0.108, 0.108, 0.028],
        color="#3b82f6",
        color_tag="blue",
        graspable=False,
    ),
    WorkspaceObjectSpec(
        id="green_ball_1",
        label="Green Ball 1",
        shape="sphere",
        position_xyz=[0.212, 0.030, 0.019],
        size_m=[0.030, 0.030, 0.030],
        color="#22c55e",
        color_tag="green",
        graspable=True,
    ),
    WorkspaceObjectSpec(
        id="green_ball_2",
        label="Green Ball 2",
        shape="sphere",
        position_xyz=[0.247, -0.030, 0.019],
        size_m=[0.030, 0.030, 0.030],
        color="#22c55e",
        color_tag="green",
        graspable=True,
    ),
    WorkspaceObjectSpec(
        id="green_ball_3",
        label="Green Ball 3",
        shape="sphere",
        position_xyz=[0.282, 0.022, 0.019],
        size_m=[0.030, 0.030, 0.030],
        color="#22c55e",
        color_tag="green",
        graspable=True,
    ),
    WorkspaceObjectSpec(
        id="blue_ball_1",
        label="Blue Ball 1",
        shape="sphere",
        position_xyz=[0.212, -0.030, 0.019],
        size_m=[0.030, 0.030, 0.030],
        color="#3b82f6",
        color_tag="blue",
        graspable=True,
    ),
    WorkspaceObjectSpec(
        id="blue_ball_2",
        label="Blue Ball 2",
        shape="sphere",
        position_xyz=[0.247, 0.030, 0.019],
        size_m=[0.030, 0.030, 0.030],
        color="#3b82f6",
        color_tag="blue",
        graspable=True,
    ),
    WorkspaceObjectSpec(
        id="blue_ball_3",
        label="Blue Ball 3",
        shape="sphere",
        position_xyz=[0.282, -0.022, 0.019],
        size_m=[0.030, 0.030, 0.030],
        color="#3b82f6",
        color_tag="blue",
        graspable=True,
    ),
]


class MarbleStatus(BaseModel):
    """Per-marble placement and sorting status."""

    id: str
    label: str
    color_tag: str
    position_xyz: list[float]
    zone: Literal["tray", "green_box", "blue_box", "outside"]
    sorted: bool
    misplaced: bool
    held: bool


class GameState(BaseModel):
    """Aggregate game state snapshot for the active environment."""

    active: bool
    env_id: str
    game_name: str
    status: Literal["ready", "playing", "victory"]
    score: int
    elapsed_s: float
    moves_attempted: int
    moves_succeeded: int
    green_sorted: int
    green_total: int
    blue_sorted: int
    blue_total: int
    misplaced: int
    remaining_in_tray: int
    progress_pct: float
    marble_statuses: list[MarbleStatus]
    target_boxes: dict[str, str]


def target_box_for_color(color: str) -> str:
    """Return the destination bin ID for a marble color tag."""
    key = color.strip().lower()
    if key in _TARGET_BOXES:
        return _TARGET_BOXES[key]
    raise ValueError(f"Unknown marble color: {color!r}")


def _classify_zone(x: float, y: float, z: float) -> Literal["tray", "green_box", "blue_box", "outside"]:
    if not 0.014 <= z <= 0.026:
        return "outside"
    if abs(x - GREEN_BOX_CENTER[0]) <= BOX_HALF and abs(y - GREEN_BOX_CENTER[1]) <= BOX_HALF:
        return "green_box"
    if abs(x - BLUE_BOX_CENTER[0]) <= BOX_HALF and abs(y - BLUE_BOX_CENTER[1]) <= BOX_HALF:
        return "blue_box"
    if abs(x - TRAY_CENTER[0]) <= TRAY_HALF and abs(y - TRAY_CENTER[1]) <= TRAY_HALF:
        return "tray"
    return "outside"


def _resolve_color_tag(obj: dict[str, Any]) -> str:
    raw = obj.get("color_tag")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    obj_id = str(obj.get("id", "")).lower()
    if obj_id.startswith("green"):
        return "green"
    if obj_id.startswith("blue"):
        return "blue"
    return "unknown"


def evaluate_game_state(
    env_id: str,
    workspace_objects: list[dict[str, Any]],
    started_at: Optional[float] = None,
    moves_attempted: int = 0,
    moves_succeeded: int = 0,
) -> GameState:
    """Evaluate the live game state from current workspace object poses."""
    if env_id != "marble_sort":
        return GameState(
            active=False,
            env_id=env_id,
            game_name="Classic Blocks",
            status="ready",
            score=0,
            elapsed_s=0.0,
            moves_attempted=0,
            moves_succeeded=0,
            green_sorted=0,
            green_total=0,
            blue_sorted=0,
            blue_total=0,
            misplaced=0,
            remaining_in_tray=0,
            progress_pct=0.0,
            marble_statuses=[],
            target_boxes={},
        )

    marble_statuses: list[MarbleStatus] = []
    green_total = 0
    green_sorted = 0
    blue_total = 0
    blue_sorted = 0
    misplaced_count = 0
    remaining_in_tray = 0

    for obj in workspace_objects:
        if obj.get("shape") != "sphere":
            continue
        pos_raw = obj.get("position_xyz") or [0.0, 0.0, 0.0]
        pos = [float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2])]
        color_tag = _resolve_color_tag(obj)
        held = bool(obj.get("held", False))
        zone = _classify_zone(*pos[:3])
        expected_box = _TARGET_BOXES.get(color_tag)

        is_sorted = (not held) and expected_box is not None and zone == expected_box
        is_misplaced = (
            (not held)
            and expected_box is not None
            and zone in _BOX_CENTERS
            and zone != expected_box
        )

        if color_tag == "green":
            green_total += 1
            if is_sorted:
                green_sorted += 1
        elif color_tag == "blue":
            blue_total += 1
            if is_sorted:
                blue_sorted += 1

        if is_misplaced:
            misplaced_count += 1
        if zone == "tray":
            remaining_in_tray += 1

        marble_statuses.append(
            MarbleStatus(
                id=str(obj.get("id", "")),
                label=str(obj.get("label", obj.get("id", ""))),
                color_tag=color_tag,
                position_xyz=pos,
                zone=zone,
                sorted=is_sorted,
                misplaced=is_misplaced,
                held=held,
            )
        )

    victory = (
        green_sorted == green_total
        and blue_sorted == blue_total
        and green_total > 0
        and misplaced_count == 0
    )
    score = (green_sorted + blue_sorted) * 100 - misplaced_count * 25 + (200 if victory else 0)
    if victory:
        status: Literal["ready", "playing", "victory"] = "victory"
    elif moves_attempted > 0 or green_sorted + blue_sorted + misplaced_count > 0:
        status = "playing"
    else:
        status = "ready"

    elapsed_s = max(0.0, round(time.time() - started_at, 2)) if started_at is not None else 0.0
    progress_pct = round((green_sorted + blue_sorted) / max(1, green_total + blue_total) * 100.0, 1)

    return GameState(
        active=True,
        env_id=env_id,
        game_name="Marble Sorting Arena",
        status=status,
        score=score,
        elapsed_s=elapsed_s,
        moves_attempted=moves_attempted,
        moves_succeeded=moves_succeeded,
        green_sorted=green_sorted,
        green_total=green_total,
        blue_sorted=blue_sorted,
        blue_total=blue_total,
        misplaced=misplaced_count,
        remaining_in_tray=remaining_in_tray,
        progress_pct=progress_pct,
        marble_statuses=marble_statuses,
        target_boxes=dict(_TARGET_BOXES),
    )


def next_unsorted_marble(
    game_state: GameState,
    color: Literal["green", "blue", "any"] = "any",
) -> Optional[MarbleStatus]:
    """Return the next unsorted marble matching color (tray > misplaced > outside)."""
    candidates = [
        m
        for m in game_state.marble_statuses
        if not m.sorted and (color == "any" or m.color_tag == color)
    ]
    if not candidates:
        return None

    def _priority(m: MarbleStatus) -> int:
        if m.zone == "tray":
            return 0
        if m.misplaced:
            return 1
        if m.zone == "outside":
            return 2
        return 3

    return min(candidates, key=_priority)


def drop_slot_xyz(
    box_id: str,
    slot_index: int,
    workspace_objects: Optional[list[dict[str, Any]]] = None,
) -> list[float]:
    """Return a non-overlapping interior drop coordinate inside green_box or blue_box."""
    if box_id not in _BOX_CENTERS:
        raise ValueError(f"Unknown target box: {box_id!r}")
    cx, cy = _BOX_CENTERS[box_id]
    idx = slot_index
    if workspace_objects is not None:
        occupied = 0
        for obj in workspace_objects:
            if obj.get("shape") != "sphere" or obj.get("held", False):
                continue
            pos = obj.get("position_xyz") or [0.0, 0.0, 0.0]
            if _classify_zone(*map(float, pos[:3])) == box_id:
                occupied += 1
        idx = occupied
    dx, dy = _DROP_OFFSETS[idx % len(_DROP_OFFSETS)]
    return [round(cx + dx, 4), round(cy + dy, 4), _DROP_Z]
