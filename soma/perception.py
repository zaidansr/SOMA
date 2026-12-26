"""Camera-based marble perception for the SOMA SO-101 MuJoCo marble arena.

Detects green and blue marbles strictly from `sim_top` RGB pixels using a
calibrated pinhole camera model and numpy/Pillow image analysis—never reading
object poses or IDs from simulation state.
"""

from __future__ import annotations

import io
import math
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image

from .game import (
    BLUE_BOX_CENTER,
    GREEN_BOX_CENTER,
    TRAY_CENTER,
    _classify_zone,
)

SIM_TOP_CAMERA_NAME = "sim_top"

# Calibrated intrinsics/extrinsics matching robots/mujoco/so101/soma_so101_marble_game.xml
# <camera name="sim_top" pos="0.22 0.0 0.86" xyaxes="0 1 0 -1 0 0" fovy="52"/>
SIM_TOP_CAM_POS = np.array([0.22, 0.0, 0.86], dtype=np.float64)
SIM_TOP_X_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float64)
SIM_TOP_Y_AXIS = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
SIM_TOP_Z_AXIS = np.cross(SIM_TOP_X_AXIS, SIM_TOP_Y_AXIS)
SIM_TOP_FOVY_DEG = 52.0

MARBLE_RADIUS_M = 0.015
TRAY_MARBLE_Z_M = 0.019
BOX_MARBLE_Z_M = 0.021
TABLE_MARBLE_Z_M = 0.015

# Static arena box geometry (walls are static fixtures, not marble poses).
_BOX_FLOOR_Z_M = 0.006
_BOX_WALL_TOP_Z_M = 0.028
_BOX_INNER_HALF_M = 0.048
_BOX_OUTER_HALF_M = 0.052
_BOX_CENTER_SEARCH_HALF_M = 0.036

_NON_CALIBRATED_SOURCES = frozenset({"pillow_fallback", "synthetic_pillow"})

MarbleColor = Literal["green", "blue"]
MarbleZone = Literal["tray", "green_box", "blue_box", "outside"]


def _focal_length_px(height: int) -> float:
    return (float(height) / 2.0) / math.tan(math.radians(SIM_TOP_FOVY_DEG / 2.0))


def project_world_to_pixel(xyz: list[float] | tuple[float, float, float] | np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Project a 3D world point (meters) into `sim_top` pixel coordinates (u, v)."""
    p = np.asarray(xyz, dtype=np.float64)
    d = p - SIM_TOP_CAM_POS
    x_cam = float(np.dot(d, SIM_TOP_X_AXIS))
    y_cam = float(np.dot(d, SIM_TOP_Y_AXIS))
    z_cam = float(np.dot(d, SIM_TOP_Z_AXIS))
    depth = -z_cam
    if depth <= 1e-6:
        raise ValueError(f"Point {p.tolist()} is behind or on the sim_top camera plane.")
    f = _focal_length_px(height)
    u = (width - 1.0) / 2.0 + f * (x_cam / depth)
    v = (height - 1.0) / 2.0 - f * (y_cam / depth)
    return float(u), float(v)


def unproject_pixel_to_world(u: float, v: float, z_plane: float, width: int, height: int) -> list[float]:
    """Back-project `sim_top` pixel coordinates (u, v) onto world plane z = z_plane."""
    f = _focal_length_px(height)
    depth = float(SIM_TOP_CAM_POS[2]) - float(z_plane)
    x_cam = ((float(u) - (width - 1.0) / 2.0) / f) * depth
    y_cam = -((float(v) - (height - 1.0) / 2.0) / f) * depth
    p = (
        SIM_TOP_CAM_POS
        + x_cam * SIM_TOP_X_AXIS
        + y_cam * SIM_TOP_Y_AXIS
        - depth * SIM_TOP_Z_AXIS
    )
    return [float(p[0]), float(p[1]), float(z_plane)]


def _marble_radius_px(height: int, z_plane: float = TRAY_MARBLE_Z_M) -> float:
    f = _focal_length_px(height)
    depth = float(SIM_TOP_CAM_POS[2]) - float(z_plane)
    return f * (MARBLE_RADIUS_M / depth)


def _world_grid_on_plane(width: int, height: int, z_plane: float) -> tuple[np.ndarray, np.ndarray]:
    """Return per-pixel (X, Y) world coordinates on horizontal plane z = z_plane."""
    f = _focal_length_px(height)
    depth = float(SIM_TOP_CAM_POS[2]) - float(z_plane)
    us = (np.arange(width, dtype=np.float32) - (width - 1.0) / 2.0) * (depth / f)
    vs = -((np.arange(height, dtype=np.float32) - (height - 1.0) / 2.0) * (depth / f))
    xc, yc = np.meshgrid(us, vs)
    wx = (
        float(SIM_TOP_CAM_POS[0])
        + xc * float(SIM_TOP_X_AXIS[0])
        + yc * float(SIM_TOP_Y_AXIS[0])
        - depth * float(SIM_TOP_Z_AXIS[0])
    )
    wy = (
        float(SIM_TOP_CAM_POS[1])
        + xc * float(SIM_TOP_X_AXIS[1])
        + yc * float(SIM_TOP_Y_AXIS[1])
        - depth * float(SIM_TOP_Z_AXIS[1])
    )
    return wx, wy


def _box_footprint_mask(
    width: int,
    height: int,
    center_xy: tuple[float, float],
    half_m: float,
    z_levels: tuple[float, ...],
    margin_px: int = 0,
) -> np.ndarray:
    """Boolean mask covering the projected square box footprint across z_levels."""
    cx, cy = center_xy
    u_min, v_min = float("inf"), float("inf")
    u_max, v_max = float("-inf"), float("-inf")
    for z in z_levels:
        for sx in (-half_m, half_m):
            for sy in (-half_m, half_m):
                u, v = project_world_to_pixel((cx + sx, cy + sy, z), width, height)
                u_min = min(u_min, u)
                u_max = max(u_max, u)
                v_min = min(v_min, v)
                v_max = max(v_max, v)
    mask = np.zeros((height, width), dtype=bool)
    x0 = max(0, int(math.floor(u_min)) - margin_px)
    x1 = min(width, int(math.ceil(u_max)) + margin_px + 1)
    y0 = max(0, int(math.floor(v_min)) - margin_px)
    y1 = min(height, int(math.ceil(v_max)) + margin_px + 1)
    mask[y0:y1, x0:x1] = True
    return mask


def _box_wall_mask(width: int, height: int, center_xy: tuple[float, float], margin_px: int = 1) -> np.ndarray:
    """Boolean mask covering the 4 static walls of a target box (excluding interior)."""
    cx, cy = center_xy
    wall_mask = np.zeros((height, width), dtype=bool)
    outer = _BOX_OUTER_HALF_M
    inner = _BOX_INNER_HALF_M
    wall_strips = (
        (cx - outer, cx + outer, cy + inner, cy + outer),
        (cx - outer, cx + outer, cy - outer, cy - inner),
        (cx + inner, cx + outer, cy - outer, cy + outer),
        (cx - outer, cx - inner, cy - outer, cy + outer),
    )
    for x0w, x1w, y0w, y1w in wall_strips:
        u_min, v_min = float("inf"), float("inf")
        u_max, v_max = float("-inf"), float("-inf")
        for z in (_BOX_FLOOR_Z_M, _BOX_WALL_TOP_Z_M):
            for wx in (x0w, x1w):
                for wy in (y0w, y1w):
                    u, v = project_world_to_pixel((wx, wy, z), width, height)
                    u_min = min(u_min, u)
                    u_max = max(u_max, u)
                    v_min = min(v_min, v)
                    v_max = max(v_max, v)
        px0 = max(0, int(math.floor(u_min)) - margin_px)
        px1 = min(width, int(math.ceil(u_max)) + margin_px + 1)
        py0 = max(0, int(math.floor(v_min)) - margin_px)
        py1 = min(height, int(math.ceil(v_max)) + margin_px + 1)
        wall_mask[py0:py1, px0:px1] = True
    return wall_mask


def _disk_kernel(radius_px: float) -> np.ndarray:
    r = max(2, int(round(radius_px)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    kernel = (xx * xx + yy * yy <= radius_px * radius_px).astype(np.float32)
    area = float(kernel.sum())
    if area <= 0.0:
        kernel[r, r] = 1.0
        area = 1.0
    return kernel / area


def _correlate_disk(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Normalized 2D disk correlation using pure numpy real FFT."""
    h, w = mask.shape
    kh, kw = kernel.shape
    fh = 1 << (h + kh - 1).bit_length()
    fw = 1 << (w + kw - 1).bit_length()
    # Symmetric kernel so convolution == correlation.
    padded_k = np.zeros((fh, fw), dtype=np.float32)
    padded_k[:kh, :kw] = kernel
    padded_m = np.zeros((fh, fw), dtype=np.float32)
    padded_m[:h, :w] = mask
    res = np.fft.irfft2(np.fft.rfft2(padded_m) * np.fft.rfft2(padded_k), s=(fh, fw))
    oy = kh // 2
    ox = kw // 2
    return res[oy : oy + h, ox : ox + w]


def _refine_peak_subpixel(score: np.ndarray, mask: np.ndarray, py: int, px: int, radius_px: float, raw_score: float) -> tuple[float, float]:
    """Refine peak center to sub-pixel precision.

    For unoccluded marbles, use mask centroid inside the local disk (sub-pixel accurate).
    For partially occluded marbles, fit a local quadratic around the disk-correlation
    peak so the center stays anchored to the sphere rather than sliding toward the
    visible crescent.
    """
    h, w = mask.shape
    if raw_score >= 0.84:
        win = max(2, int(math.ceil(radius_px * 1.18)))
        y0, y1 = max(0, py - win), min(h, py + win + 1)
        x0, x1 = max(0, px - win), min(w, px + win + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        in_win = (xx - px) ** 2 + (yy - py) ** 2 <= (radius_px * 1.18) ** 2
        weights = mask[y0:y1, x0:x1] * in_win
        total = float(weights.sum())
        if total > 0.0:
            cu = float((xx * weights).sum() / total)
            cv = float((yy * weights).sum() / total)
            return cu, cv

    # Parabolic sub-pixel refinement on the score surface
    du, dv = 0.0, 0.0
    if 0 < px < w - 1:
        sl, sc, sr = float(score[py, px - 1]), float(score[py, px]), float(score[py, px + 1])
        denom = sl - 2.0 * sc + sr
        if abs(denom) > 1e-6:
            du = float(np.clip(0.5 * (sl - sr) / denom, -0.5, 0.5))
    if 0 < py < h - 1:
        su, sc, sd = float(score[py - 1, px]), float(score[py, px]), float(score[py + 1, px])
        denom = su - 2.0 * sc + sd
        if abs(denom) > 1e-6:
            dv = float(np.clip(0.5 * (su - sd) / denom, -0.5, 0.5))
    return float(px) + du, float(py) + dv


def _extract_peaks(
    score: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
    min_sep_px: float,
    max_peaks: int = 24,
) -> list[tuple[int, int, float]]:
    """Greedily extract non-overlapping peaks above threshold."""
    work = np.where(valid_mask, score, -1.0).astype(np.float32)
    h, w = work.shape
    r_sup = max(1, int(math.ceil(min_sep_px)))
    peaks: list[tuple[int, int, float]] = []
    for _ in range(max_peaks):
        flat_idx = int(np.argmax(work))
        val = float(work.flat[flat_idx])
        if val < threshold:
            break
        py, px = divmod(flat_idx, w)
        peaks.append((py, px, val))
        y0, y1 = max(0, py - r_sup), min(h, py + r_sup + 1)
        x0, x1 = max(0, px - r_sup), min(w, px + r_sup + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        suppress = (xx - px) ** 2 + (yy - py) ** 2 <= min_sep_px * min_sep_px
        work[y0:y1, x0:x1][suppress] = -1.0
    return peaks


def _too_close(u: float, v: float, accepted: list[tuple[float, float]], min_sep_px: float) -> bool:
    min_sq = min_sep_px * min_sep_px
    for au, av in accepted:
        if (u - au) ** 2 + (v - av) ** 2 < min_sq:
            return True
    return False


def _unproject_with_zone_refinement(u: float, v: float, width: int, height: int) -> tuple[list[float], MarbleZone]:
    """Back-project pixel center onto the appropriate arena plane and classify zone."""
    est = unproject_pixel_to_world(u, v, TRAY_MARBLE_Z_M, width, height)
    ex, ey = est[0], est[1]
    in_green = abs(ex - GREEN_BOX_CENTER[0]) <= _BOX_INNER_HALF_M and abs(ey - GREEN_BOX_CENTER[1]) <= _BOX_INNER_HALF_M
    in_blue = abs(ex - BLUE_BOX_CENTER[0]) <= _BOX_INNER_HALF_M and abs(ey - BLUE_BOX_CENTER[1]) <= _BOX_INNER_HALF_M
    in_tray = abs(ex - TRAY_CENTER[0]) <= 0.068 and abs(ey - TRAY_CENTER[1]) <= 0.068
    if in_green or in_blue:
        xyz = unproject_pixel_to_world(u, v, BOX_MARBLE_Z_M, width, height)
    elif in_tray:
        xyz = est
    else:
        xyz = unproject_pixel_to_world(u, v, TABLE_MARBLE_Z_M, width, height)
    xyz_r = [round(xyz[0], 4), round(xyz[1], 4), round(xyz[2], 4)]
    zone = _classify_zone(xyz_r[0], xyz_r[1], xyz_r[2])
    return xyz_r, zone


def detect_marbles_rgb(rgb: np.ndarray) -> list[dict[str, Any]]:
    """Detect green and blue marbles from a calibrated `sim_top` RGB uint8 array.

    Returns a list of dicts with keys: `color`, `xyz`, `confidence`, `zone`.
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
    arr = rgb[:, :, :3].astype(np.float32)
    height, width = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    r_px_tray = _marble_radius_px(height, TRAY_MARBLE_Z_M)
    r_px_box = _marble_radius_px(height, BOX_MARBLE_Z_M)
    min_sep_px = 1.65 * r_px_tray

    green_box_outer = _box_footprint_mask(
        width, height, GREEN_BOX_CENTER, _BOX_OUTER_HALF_M, (_BOX_FLOOR_Z_M, _BOX_WALL_TOP_Z_M), margin_px=2
    )
    blue_box_outer = _box_footprint_mask(
        width, height, BLUE_BOX_CENTER, _BOX_OUTER_HALF_M, (_BOX_FLOOR_Z_M, _BOX_WALL_TOP_Z_M), margin_px=2
    )
    green_box_walls = _box_wall_mask(width, height, GREEN_BOX_CENTER, margin_px=1)
    blue_box_walls = _box_wall_mask(width, height, BLUE_BOX_CENTER, margin_px=1)

    green_color = (g - r > 70.0) & (g - b > 45.0) & (g > 115.0)
    blue_color = (b - r > 80.0) & (b - g > 48.0) & (b > 145.0)
    # Exclude robot arm yellow pixels from same-color box contrast matching.
    yellow_arm = (r > 110.0) & (g > 95.0) & (r - b > 45.0)

    # Pass 1: marbles on contrasting backgrounds (tray, table, opposite-color box).
    kernel_tray = _disk_kernel(r_px_tray)
    pass1_candidates: list[tuple[float, MarbleColor, float, float, float]] = []
    for color, raw_mask, excl in (
        ("green", green_color, green_box_outer | blue_box_walls),
        ("blue", blue_color, blue_box_outer | green_box_walls),
    ):
        mask = (raw_mask & ~excl).astype(np.float32)
        score = _correlate_disk(mask, kernel_tray)
        peaks = _extract_peaks(score, valid_mask=np.ones((height, width), dtype=bool), threshold=0.38, min_sep_px=min_sep_px)
        for py, px, raw_sc in peaks:
            cu, cv = _refine_peak_subpixel(score, mask, py, px, r_px_tray, raw_sc)
            conf = float(np.clip(raw_sc, 0.0, 0.99))
            pass1_candidates.append((raw_sc, color, cu, cv, conf))

    # Accept strongest non-overlapping peaks across both colors first.
    pass1_candidates.sort(key=lambda item: item[0], reverse=True)
    accepted_px: list[tuple[float, float]] = []
    detections: list[dict[str, Any]] = []
    for _raw_sc, color, cu, cv, conf in pass1_candidates:
        if _too_close(cu, cv, accepted_px, min_sep_px):
            continue
        xyz, zone = _unproject_with_zone_refinement(cu, cv, width, height)
        accepted_px.append((cu, cv))
        detections.append(
            {
                "color": color,
                "xyz": xyz,
                "confidence": round(conf, 3),
                "zone": zone,
            }
        )

    # Pass 2: same-color marbles resting inside green_box / blue_box.
    kernel_box = _disk_kernel(r_px_box)
    wx_box, wy_box = _world_grid_on_plane(width, height, BOX_MARBLE_Z_M)
    yy_all, xx_all = np.mgrid[0:height, 0:width]

    for color, box_center, walls, same_hue, dom_ch in (
        ("green", GREEN_BOX_CENTER, green_box_walls, green_color, g),
        ("blue", BLUE_BOX_CENTER, blue_box_walls, blue_color, b),
    ):
        interior = _box_footprint_mask(width, height, box_center, _BOX_INNER_HALF_M - 0.001, (_BOX_FLOOR_Z_M,), margin_px=0) & ~walls
        # Exclude already-detected opposite-color marbles from background stats and search.
        excl_other = np.zeros((height, width), dtype=bool)
        for au, av in accepted_px:
            excl_other |= (xx_all - au) ** 2 + (yy_all - av) ** 2 <= (1.25 * r_px_box) ** 2

        bg_samples = interior & same_hue & ~yellow_arm & ~excl_other
        if int(bg_samples.sum()) < 150:
            continue

        med_r = float(np.median(r[bg_samples]))
        med_g = float(np.median(g[bg_samples]))
        med_b = float(np.median(b[bg_samples]))
        med_dom = float(np.median(dom_ch[bg_samples]))
        med_lum = float(np.median(lum[bg_samples]))

        # Same-color sphere stands out from flat floor via specular highlight + dark shaded rim.
        delta_l1 = np.abs(r - med_r) + np.abs(g - med_g) + np.abs(b - med_b)
        contrast_mask = ((delta_l1 > 22.0) & interior & same_hue & ~yellow_arm & ~excl_other).astype(np.float32)

        score = _correlate_disk(contrast_mask, kernel_box)
        valid_centers = (
            (np.abs(wx_box - box_center[0]) <= _BOX_CENTER_SEARCH_HALF_M)
            & (np.abs(wy_box - box_center[1]) <= _BOX_CENTER_SEARCH_HALF_M)
            & ~walls
        )
        peaks = _extract_peaks(score, valid_mask=valid_centers, threshold=0.38, min_sep_px=1.65 * r_px_box)
        for py, px, raw_sc in peaks:
            win = max(2, int(math.ceil(r_px_box)))
            y0, y1 = max(0, py - win), min(height, py + win + 1)
            x0, x1 = max(0, px - win), min(width, px + win + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            in_disk = ((xx - px) ** 2 + (yy - py) ** 2 <= r_px_box * r_px_box) & ~walls[y0:y1, x0:x1]
            if int(in_disk.sum()) < 20:
                continue
            dom_vals = dom_ch[y0:y1, x0:x1][in_disk]
            lum_vals = lum[y0:y1, x0:x1][in_disk]
            # Reject pure arm shadows (dark only) and flat floor patches (neither bright nor dark).
            hi_dom = float(np.percentile(dom_vals, 95)) - med_dom
            lo_dom = med_dom - float(np.percentile(dom_vals, 10))
            hi_lum = float(np.percentile(lum_vals, 95)) - med_lum
            lo_lum = med_lum - float(np.percentile(lum_vals, 10))
            if max(hi_dom, hi_lum) < 18.0 or max(lo_dom, lo_lum) < 8.0:
                continue

            # Refine center using bright specular/lit core + shaded contrast mask.
            cu, cv = _refine_peak_subpixel(score, contrast_mask, py, px, r_px_box, raw_sc)
            if _too_close(cu, cv, accepted_px, 1.65 * r_px_box):
                continue
            xyz, zone = _unproject_with_zone_refinement(cu, cv, width, height)
            contrast_conf = float(np.clip((max(hi_dom, hi_lum) - 10.0) / 45.0, 0.0, 1.0))
            conf = float(np.clip(0.55 * raw_sc + 0.45 * contrast_conf, 0.0, 0.99))
            accepted_px.append((cu, cv))
            detections.append(
                {
                    "color": color,
                    "xyz": xyz,
                    "confidence": round(conf, 3),
                    "zone": zone,
                }
            )

    detections.sort(key=lambda d: (d["color"], d["zone"], d["xyz"][0], d["xyz"][1]))
    return detections


async def observe_marbles(
    runtime: Any,
    *,
    camera_name: str = SIM_TOP_CAMERA_NAME,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    """Capture `sim_top` RGB image from runtime and detect visible green/blue marbles.

    Returns `{detections: [...], camera: camera_name, error: str | None}`.
    Each detection is `{color: 'green'|'blue', xyz: [x, y, z], confidence: float, zone: ...}`.
    """
    def _fail(msg: str) -> dict[str, Any]:
        return {"detections": [], "camera": camera_name, "error": msg}

    if camera_name != SIM_TOP_CAMERA_NAME:
        return _fail(f"Calibrated marble perception only supports '{SIM_TOP_CAMERA_NAME}', got '{camera_name}'.")

    if runtime is None or not hasattr(runtime, "capture_camera"):
        return _fail("Runtime does not support camera capture.")

    env_id = getattr(runtime, "env_id", None)
    if env_id is not None and env_id != "marble_sort":
        return _fail(f"Marble perception requires env_id='marble_sort', got '{env_id}'.")

    active_rcd = getattr(runtime, "active_rcd", None)
    if active_rcd is not None and getattr(active_rcd, "id", None) not in (None, "so101_arm"):
        return _fail(f"Marble perception requires SO-101 arm, got '{active_rcd.id}'.")

    disabled_sensors = getattr(runtime, "disabled_sensors", None)
    if disabled_sensors and (camera_name in disabled_sensors or "overhead_camera" in disabled_sensors):
        return _fail(f"Camera '{camera_name}' is disabled/faulted.")

    list_cameras = getattr(runtime, "list_cameras", None)
    if callable(list_cameras):
        try:
            cams = list_cameras()
        except Exception as exc:
            return _fail(f"Failed to query available cameras: {exc}")
        if isinstance(cams, list):
            cam_entry = next((c for c in cams if isinstance(c, dict) and c.get("name") == camera_name), None)
            if cam_entry is not None and cam_entry.get("available") is False:
                return _fail(f"Camera '{camera_name}' is unavailable.")

    try:
        png_bytes, meta = await runtime.capture_camera(camera_name, width=width, height=height)
    except Exception as exc:
        return _fail(f"Failed to capture '{camera_name}': {exc}")

    if isinstance(meta, dict):
        source = meta.get("source")
        if source in _NON_CALIBRATED_SOURCES:
            return _fail(f"Camera '{camera_name}' returned non-calibrated fallback frame ({source}).")

    if not png_bytes:
        return _fail(f"Camera '{camera_name}' returned empty image bytes.")

    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            rgb = np.asarray(img.convert("RGB"))
    except Exception as exc:
        return _fail(f"Failed to decode '{camera_name}' image: {exc}")

    if rgb.ndim != 3 or rgb.shape[0] < 16 or rgb.shape[1] < 16 or rgb.shape[2] < 3:
        return _fail(f"Camera '{camera_name}' returned invalid image dimensions {rgb.shape}.")

    if int(rgb.max()) == 0:
        return _fail(f"Camera '{camera_name}' returned a black frame.")

    if float(rgb.std()) < 1.0:
        return _fail(f"Camera '{camera_name}' returned a blank/uniform frame.")

    detections = detect_marbles_rgb(rgb)
    return {
        "detections": detections,
        "camera": camera_name,
        "error": None,
    }
