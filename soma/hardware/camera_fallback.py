"""Synthetic Pillow camera snapshot renderer for non-MuJoCo robots & fallback."""

from __future__ import annotations

import io
from typing import Any, Optional

from PIL import Image, ImageDraw

from ..kinematics import FKResult
from ..schema import RobotCapabilityDescriptor


def _hex_to_rgb(color: str, fallback: tuple[int, int, int] = (34, 211, 238)) -> tuple[int, int, int]:
    col = color.lstrip("#")
    if len(col) == 3:
        col = "".join(ch * 2 for ch in col)
    if len(col) != 6:
        return fallback
    try:
        return (int(col[0:2], 16), int(col[2:4], 16), int(col[4:6], 16))
    except ValueError:
        return fallback


def render_synthetic_camera_png(
    rcd: RobotCapabilityDescriptor,
    fk: FKResult,
    workspace_objects: list[dict[str, Any]],
    camera_name: str = "sim_overview",
    width: int = 480,
    height: int = 360,
) -> bytes:
    """Render a clean diagnostic camera PNG via Pillow when MuJoCo GL is unavailable."""
    img = Image.new("RGB", (width, height), (11, 17, 30))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle grid
    for x in range(0, width, 40):
        draw.line([(x, 0), (x, height)], fill=(26, 38, 58), width=1)
    for y in range(0, height, 40):
        draw.line([(0, y), (width, y)], fill=(26, 38, 58), width=1)

    def proj(p: list[float]) -> tuple[int, int]:
        if camera_name == "sim_top":
            px = int(width * 0.5 + (p[1] * -420))
            py = int(height * 0.72 - (p[0] * 420))
            return px, py
        # Simple 3/4 projection
        x, y, z = p[0], p[1], p[2]
        sx = int(width * 0.42 + (x * 460 - y * 360))
        sy = int(height * 0.74 - (z * 520 + (x * 130 + y * 130) * 0.35))
        return sx, sy

    # Draw objects (bins first so spheres/cubes sit visibly on top)
    ordered_objects = sorted(workspace_objects, key=lambda o: 0 if o.get("shape") == "bin" else 1)
    for o in ordered_objects:
        px, py = proj(o["position_xyz"])
        rgb = _hex_to_rgb(str(o.get("color", "#22d3ee")))
        shape = o.get("shape", "cube")
        size = o.get("size_m") or [0.03, 0.03, 0.03]

        if shape == "bin":
            r = max(18, int(float(size[0]) * 190))
            fill_rgba = (rgb[0], rgb[1], rgb[2], 64)
            outline_rgba = (rgb[0], rgb[1], rgb[2], 240)
            draw.rectangle([px - r, py - r, px + r, py + r], fill=fill_rgba, outline=outline_rgba, width=2)
        elif shape == "sphere":
            r = max(8, int(float(size[0]) * 360))
            # Soft ground contact shadow
            draw.ellipse(
                [px - r + 1, py + int(r * 0.45), px + r + 2, py + int(r * 1.15)],
                fill=(0, 0, 0, 110),
            )
            # Outer shaded edge
            dark_rgb = (int(rgb[0] * 0.48), int(rgb[1] * 0.48), int(rgb[2] * 0.48), 255)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=dark_rgb, outline=(15, 23, 42, 220), width=1)
            # Core glossy body shifted slightly toward light
            ir = max(4, int(r * 0.84))
            ox, oy = -max(1, int(r * 0.1)), -max(1, int(r * 0.12))
            draw.ellipse(
                [px - ir + ox, py - ir + oy, px + ir + ox, py + ir + oy],
                fill=(rgb[0], rgb[1], rgb[2], 255),
            )
            # Soft mid-tone sheen
            mr = max(2, int(r * 0.52))
            mx, my = px - int(r * 0.24), py - int(r * 0.26)
            mid_rgb = (
                min(255, int(rgb[0] * 0.65 + 255 * 0.35)),
                min(255, int(rgb[1] * 0.65 + 255 * 0.35)),
                min(255, int(rgb[2] * 0.65 + 255 * 0.35)),
                220,
            )
            draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=mid_rgb)
            # Bright white specular dot
            sr = max(2, int(r * 0.24))
            sx, sy = px - int(r * 0.34), py - int(r * 0.36)
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 255, 255, 245))
            if o.get("held"):
                hr = r + 4
                draw.ellipse([px - hr, py - hr, px + hr, py + hr], outline=(34, 211, 238, 255), width=2)
        else:
            r = 11
            draw.rectangle([px - r, py - r, px + r, py + r], fill=rgb, outline=(240, 248, 255), width=2)

        draw.text((px - 22, py - r - 14), o.get("id", ""), fill=(220, 230, 245))

    # Draw robot segments
    for s in fk.segments:
        a = proj(s.start_xyz)
        b = proj(s.end_xyz)
        draw.line([a, b], fill=(250, 204, 21), width=6)
        draw.ellipse([b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4], fill=(30, 41, 59))

    if fk.tcp_xyz:
        tx, ty = proj(fk.tcp_xyz)
        draw.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], outline=(34, 211, 238), width=2)

    draw.rectangle([0, 0, width, 26], fill=(15, 23, 42))
    draw.text((10, 7), f"SOMA CAM [{camera_name}] — {rcd.name}", fill=(34, 211, 238))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
