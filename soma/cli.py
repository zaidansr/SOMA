"""SOMA command-line interface: studio, mcp, compile, scan."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn

from .importers import import_manifest_text
from .mcp_server import SomaMCPServer
from .runtime import SomaRuntime


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="soma",
        description="SOMA — Self-Describing Embodied Capability Protocol & Studio",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_studio = sub.add_parser("studio", help="Launch SOMA Studio 3D web UI + HTTP MCP server")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8000)
    p_studio.add_argument("--robot", default="so101_arm")
    p_studio.add_argument("--env", choices=["tabletop_blocks", "marble_sort", "block_transfer"], default="marble_sort")

    p_mcp = sub.add_parser("mcp", help="Run pure stdio JSON-RPC 2.0 MCP server")
    p_mcp.add_argument("--robot", default="so101_arm")
    p_mcp.add_argument("--env", choices=["tabletop_blocks", "marble_sort", "block_transfer"], default="marble_sort")

    p_comp = sub.add_parser("compile", help="Compile a ROS URDF / UBTECH XML file into an RCD YAML")
    p_comp.add_argument("path", help="Path to .urdf, .xml, .yaml, or .json robot description")
    p_comp.add_argument("--out", help="Optional output YAML path")

    p_scan = sub.add_parser("scan", help="Scan serial COM ports (and optional BLE)")
    p_scan.add_argument("--ble", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "studio":
        from .web.server import create_app

        app = create_app(default_robot_id=args.robot, default_env=args.env)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif args.command == "mcp":
        runtime = SomaRuntime(default_robot_id=args.robot, default_env=args.env)
        server = SomaMCPServer(runtime)
        sys.stderr.write(
            f"[soma-mcp] ready on stdio for robot '{runtime.active_rcd.id}' "
            f"({len(server.synthesize_tools())} tools)\n"
        )
        sys.stderr.flush()
        asyncio.run(server.serve_stdio())
    elif args.command == "compile":
        src = Path(args.path)
        rcd = import_manifest_text(src.read_text(encoding="utf-8"), filename=src.name)
        yaml_out = rcd.to_yaml()
        if args.out:
            Path(args.out).write_text(yaml_out, encoding="utf-8")
            print(f"Wrote RCD manifest to {args.out}")
        else:
            print(yaml_out)
        rt = SomaRuntime()
        rt.registry[rcd.id] = rcd
        rt.active_rcd = rcd
        tools = [t["name"] for t in SomaMCPServer(rt).synthesize_tools()]
        sys.stderr.write(f"[soma-compile] {rcd.name} -> {len(tools)} MCP tools: {', '.join(tools)}\n")
    elif args.command == "scan":
        from .hardware.alpha1s_driver import scan_ble_devices, scan_usb_ports

        out = {"usb_ports": scan_usb_ports()}
        if args.ble:
            out["ble_devices"] = asyncio.run(scan_ble_devices())
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
