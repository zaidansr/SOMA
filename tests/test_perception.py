"""Tests for calibrated RGB camera-based marble perception (`soma.perception`)."""

from __future__ import annotations

import asyncio
import io
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from soma.game import MARBLE_SORT_OBJECTS, _classify_zone
from soma.hardware.mujoco_driver import MujocoSO101Driver, mujoco_available
from soma.perception import (
    BOX_MARBLE_Z_M,
    TABLE_MARBLE_Z_M,
    TRAY_MARBLE_Z_M,
    detect_marbles_rgb,
    observe_marbles,
    project_world_to_pixel,
    unproject_pixel_to_world,
)
from soma.schema import RobotCapabilityDescriptor


class _DriverRuntime:
    """Minimal runtime adapter exposing only the camera contract to perception."""

    def __init__(self, driver: MujocoSO101Driver):
        self.driver = driver
        self.active_rcd = driver.rcd
        self.env_id = "marble_sort"
        self.disabled_sensors: set[str] = set()

    def list_cameras(self) -> list[dict]:
        return [
            {"name": "sim_overview", "label": "Overview (3/4)", "available": True},
            {"name": "sim_wrist", "label": "Wrist RGB Camera", "available": True},
            {"name": "sim_top", "label": "Overhead Top-Down", "available": True},
        ]

    async def capture_camera(self, camera_name: str = "sim_top", width: int = 640, height: int = 480):
        png = await self.driver.render_camera_png(camera_name, width=width, height=height)
        meta = {
            "camera_name": camera_name,
            "width": width,
            "height": height,
            "bytes": len(png),
            "source": "mujoco_gl" if not self.driver._gl_failed else "pillow_fallback",
            "revision": 1,
            "robot_id": self.active_rcd.id,
        }
        return png, meta


def _make_driver() -> MujocoSO101Driver:
    assert mujoco_available(), "MuJoCo SO-101 assets must be present"
    rcd = RobotCapabilityDescriptor.load_yaml("robots/so101_arm.yaml")
    return MujocoSO101Driver(rcd, env_id="marble_sort", initial_objects=MARBLE_SORT_OBJECTS)


def _park_arm(driver: MujocoSO101Driver) -> None:
    asyncio.run(
        driver.set_joints(
            {"shoulder_pan": -85.0, "shoulder_lift": -40.0, "elbow_flex": 30.0, "wrist_flex": 30.0},
            duration_ms=400,
        )
    )


def _place_marble(driver: MujocoSO101Driver, ball_id: str, xyz: list[float]) -> None:
    import mujoco

    def _op() -> None:
        qadr = driver._freejoint_qpos[ball_id]
        driver.data.qpos[qadr : qadr + 3] = xyz
        driver.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        dadr = int(driver.model.jnt_dofadr[driver.model.joint(f"{ball_id}_free").id])
        driver.data.qvel[dadr : dadr + 6] = 0.0
        for _ in range(120):
            mujoco.mj_step(driver.model, driver.data)
        driver._sync_state_from_sim()
        driver.sim_seq += 1

    driver._executor.submit(_op).result(timeout=5.0)


def _render_with_shadows(driver: MujocoSO101Driver, width: int = 640, height: int = 480) -> np.ndarray:
    png = driver._executor.submit(
        driver._render_sync, "sim_top", width, height, "PNG", 0, False
    ).result(timeout=5.0)
    with Image.open(io.BytesIO(png)) as img:
        return np.asarray(img.convert("RGB"))


def _match_detections(detections: list[dict], workspace_objects: list[dict]) -> tuple[list[float], list[float], int]:
    """Match detections to GT spheres by color and XY proximity; assert no FPs."""
    gt = [o for o in workspace_objects if o["shape"] == "sphere"]
    used: set[int] = set()
    errs_xy_mm: list[float] = []
    errs_3d_mm: list[float] = []
    zone_ok = 0

    for d in detections:
        assert set(d.keys()) == {"color", "xyz", "confidence", "zone"}
        assert d["color"] in ("green", "blue")
        assert d["zone"] in ("tray", "green_box", "blue_box", "outside")
        assert len(d["xyz"]) == 3
        assert 0.0 < d["confidence"] <= 1.0

        best_i = None
        best_xy = float("inf")
        for i, obj in enumerate(gt):
            if i in used or obj["color_tag"] != d["color"]:
                continue
            ox, oy, _oz = obj["position_xyz"]
            dist = math.hypot(d["xyz"][0] - ox, d["xyz"][1] - oy)
            if dist < best_xy:
                best_xy = dist
                best_i = i
        assert best_i is not None and best_xy <= 0.015, f"False positive or mismatched detection: {d}"
        used.add(best_i)
        ox, oy, oz = gt[best_i]["position_xyz"]
        err_3d = math.sqrt((d["xyz"][0] - ox) ** 2 + (d["xyz"][1] - oy) ** 2 + (d["xyz"][2] - oz) ** 2)
        errs_xy_mm.append(best_xy * 1000.0)
        errs_3d_mm.append(err_3d * 1000.0)
        if d["zone"] == _classify_zone(ox, oy, oz):
            zone_ok += 1
    return errs_xy_mm, errs_3d_mm, zone_ok


def test_projection_round_trip():
    for w, h in ((480, 360), (640, 480), (960, 720)):
        for pt in (
            [0.245, 0.0, TRAY_MARBLE_Z_M],
            [0.185, 0.185, BOX_MARBLE_Z_M],
            [0.185, -0.185, BOX_MARBLE_Z_M],
            [0.34, 0.14, TABLE_MARBLE_Z_M],
        ):
            u, v = project_world_to_pixel(pt, w, h)
            back = unproject_pixel_to_world(u, v, pt[2], w, h)
            assert math.dist(pt, back) < 1e-6


def test_real_render_parked_and_resolutions_and_no_state_leakage():
    drv = _make_driver()
    try:
        _park_arm(drv)
        rt = _DriverRuntime(drv)

        # Verify pure pixel-only runtime with NO driver / workspace_objects / game state.
        png_640, meta_640 = asyncio.run(rt.capture_camera("sim_top", 640, 480))
        assert meta_640["source"] == "mujoco_gl"

        class _PixelOnlyRuntime:
            async def capture_camera(self, camera_name: str = "sim_top", width: int = 640, height: int = 480):
                return png_640, {"source": "mujoco_gl", "camera_name": camera_name, "width": width, "height": height}

        res_pure = asyncio.run(observe_marbles(_PixelOnlyRuntime()))
        assert res_pure["error"] is None
        assert res_pure["camera"] == "sim_top"
        assert len(res_pure["detections"]) == 6
        errs_xy, errs_3d, zone_ok = _match_detections(res_pure["detections"], drv.get_workspace_objects())
        assert zone_ok == 6
        assert max(errs_xy) < 2.0
        assert max(errs_3d) < 2.0
        assert all(d["confidence"] >= 0.8 for d in res_pure["detections"])

        # Resolution independence (480x360 and 960x720)
        for w, h in ((480, 360), (960, 720)):
            res = asyncio.run(observe_marbles(rt, width=w, height=h))
            assert res["error"] is None
            assert len(res["detections"]) == 6
            xy, d3, z_ok = _match_detections(res["detections"], drv.get_workspace_objects())
            assert z_ok == 6
            assert max(xy) < 2.0
            assert max(d3) < 2.0
    finally:
        drv.close()


def test_real_render_randomized_tray_and_home_occlusion():
    drv = _make_driver()
    try:
        rt = _DriverRuntime(drv)

        # Home pose: arm partially occludes tray; zero false positives and honest confidence.
        res_home = asyncio.run(observe_marbles(rt))
        assert res_home["error"] is None
        assert 1 <= len(res_home["detections"]) <= 6
        xy_h, _d3_h, z_h = _match_detections(res_home["detections"], drv.get_workspace_objects())
        assert z_h == len(res_home["detections"])
        assert max(xy_h) < 4.0

        # Randomized tray across 3 seeds with parked arm.
        for seed in (10, 21, 32):
            random.seed(seed)
            drv.reset_workspace(randomize=True)
            _park_arm(drv)
            res = asyncio.run(observe_marbles(rt))
            assert res["error"] is None
            assert len(res["detections"]) == 6
            xy, d3, z_ok = _match_detections(res["detections"], drv.get_workspace_objects())
            assert z_ok == 6
            assert max(xy) < 2.0
            assert max(d3) < 2.0
    finally:
        drv.close()


def test_real_render_sorted_boxes_misplaced_outside_and_shadows():
    drv = _make_driver()
    try:
        _park_arm(drv)
        rt = _DriverRuntime(drv)

        # 1. All 6 sorted inside same-color boxes (fast + full shadows).
        for bid, xyz in (
            ("green_ball_1", [0.165, 0.167, 0.025]),
            ("green_ball_2", [0.205, 0.167, 0.025]),
            ("green_ball_3", [0.185, 0.205, 0.025]),
            ("blue_ball_1", [0.165, -0.203, 0.025]),
            ("blue_ball_2", [0.205, -0.203, 0.025]),
            ("blue_ball_3", [0.185, -0.165, 0.025]),
        ):
            _place_marble(drv, bid, xyz)

        res_sorted = asyncio.run(observe_marbles(rt))
        assert res_sorted["error"] is None
        assert len(res_sorted["detections"]) == 6
        xy, d3, z_ok = _match_detections(res_sorted["detections"], drv.get_workspace_objects())
        assert z_ok == 6
        assert max(xy) < 2.5
        assert max(d3) < 2.5

        sh_dets = detect_marbles_rgb(_render_with_shadows(drv))
        assert len(sh_dets) == 6
        xy_s, d3_s, z_s = _match_detections(sh_dets, drv.get_workspace_objects())
        assert z_s == 6
        assert max(xy_s) < 3.0
        assert max(d3_s) < 3.0

        # 2. Misplaced (cross-colored boxes) + outside + tray.
        for bid, xyz in (
            ("green_ball_1", [0.185, -0.185, 0.025]),
            ("blue_ball_1", [0.185, 0.185, 0.025]),
            ("green_ball_2", [0.34, 0.14, 0.020]),
            ("blue_ball_2", [0.34, -0.14, 0.020]),
            ("green_ball_3", [0.245, 0.020, 0.025]),
            ("blue_ball_3", [0.245, -0.020, 0.025]),
        ):
            _place_marble(drv, bid, xyz)

        res_mix = asyncio.run(observe_marbles(rt))
        assert res_mix["error"] is None
        assert len(res_mix["detections"]) == 6
        xy_m, d3_m, z_m = _match_detections(res_mix["detections"], drv.get_workspace_objects())
        assert z_m == 6
        assert max(xy_m) < 2.5
        assert max(d3_m) < 2.5

        # 3. Empty boxes with arm hovering over green_box and shadows enabled -> zero box FPs.
        for bid, xyz in (
            ("green_ball_1", [0.38, 0.28, 0.020]),
            ("green_ball_2", [0.38, 0.22, 0.020]),
            ("green_ball_3", [0.38, 0.16, 0.020]),
            ("blue_ball_1", [0.38, -0.28, 0.020]),
            ("blue_ball_2", [0.38, -0.22, 0.020]),
            ("blue_ball_3", [0.38, -0.16, 0.020]),
        ):
            _place_marble(drv, bid, xyz)
        asyncio.run(
            drv.set_joints(
                {"shoulder_pan": 75.0, "shoulder_lift": -10.0, "elbow_flex": 30.0, "wrist_flex": 30.0},
                duration_ms=400,
            )
        )
        ov_dets = detect_marbles_rgb(_render_with_shadows(drv))
        assert len(ov_dets) == 6
        assert all(d["zone"] == "outside" for d in ov_dets)
        _match_detections(ov_dets, drv.get_workspace_objects())
    finally:
        drv.close()


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    "case",
    [
        "none_runtime",
        "wrong_camera",
        "wrong_env",
        "wrong_robot",
        "disabled_sensor",
        "unavailable_camera",
        "capture_raises",
        "pillow_fallback",
        "synthetic_pillow",
        "empty_bytes",
        "corrupt_bytes",
        "black_frame",
        "uniform_frame",
    ],
)
def test_observe_marbles_fault_handling(case: str):
    async def _fail_capture(*_a, **_kw):
        raise RuntimeError("camera disconnected")

    if case == "none_runtime":
        res = asyncio.run(observe_marbles(None))
    elif case == "wrong_camera":
        res = asyncio.run(observe_marbles(SimpleNamespace(capture_camera=_fail_capture), camera_name="sim_wrist"))
    elif case == "wrong_env":
        rt = SimpleNamespace(env_id="tabletop_blocks", capture_camera=_fail_capture)
        res = asyncio.run(observe_marbles(rt))
    elif case == "wrong_robot":
        rt = SimpleNamespace(active_rcd=SimpleNamespace(id="rover_2wd"), capture_camera=_fail_capture)
        res = asyncio.run(observe_marbles(rt))
    elif case == "disabled_sensor":
        rt = SimpleNamespace(disabled_sensors={"sim_top"}, capture_camera=_fail_capture)
        res = asyncio.run(observe_marbles(rt))
    elif case == "unavailable_camera":
        rt = SimpleNamespace(
            list_cameras=lambda: [{"name": "sim_top", "available": False}],
            capture_camera=_fail_capture,
        )
        res = asyncio.run(observe_marbles(rt))
    elif case == "capture_raises":
        rt = SimpleNamespace(capture_camera=_fail_capture)
        res = asyncio.run(observe_marbles(rt))
    elif case in ("pillow_fallback", "synthetic_pillow"):
        png = _encode_png(np.full((64, 64, 3), 120, dtype=np.uint8))

        async def _cap(*_a, **_kw):
            return png, {"source": case}

        res = asyncio.run(observe_marbles(SimpleNamespace(capture_camera=_cap)))
    elif case == "empty_bytes":
        async def _cap(*_a, **_kw):
            return b"", {"source": "mujoco_gl"}

        res = asyncio.run(observe_marbles(SimpleNamespace(capture_camera=_cap)))
    elif case == "corrupt_bytes":
        async def _cap(*_a, **_kw):
            return b"not a valid png", {"source": "mujoco_gl"}

        res = asyncio.run(observe_marbles(SimpleNamespace(capture_camera=_cap)))
    elif case == "black_frame":
        png = _encode_png(np.zeros((64, 64, 3), dtype=np.uint8))

        async def _cap(*_a, **_kw):
            return png, {"source": "mujoco_gl"}

        res = asyncio.run(observe_marbles(SimpleNamespace(capture_camera=_cap)))
    else:  # uniform_frame
        png = _encode_png(np.full((64, 64, 3), 42, dtype=np.uint8))

        async def _cap(*_a, **_kw):
            return png, {"source": "mujoco_gl"}

        res = asyncio.run(observe_marbles(SimpleNamespace(capture_camera=_cap)))

    assert res["detections"] == []
    assert res["error"] and isinstance(res["error"], str)
