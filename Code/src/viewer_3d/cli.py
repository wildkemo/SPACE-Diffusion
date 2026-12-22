"""Standalone CLI for launching the interactive 3D floorplan viewer and wall/opening editor."""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from pathlib import Path
from typing import Optional, Sequence

from viewer_3d.furniture import is_furnished_plan_payload
from viewer_3d.model import ViewerConfig, extract_site_wall_thickness, load_raw_plan
from viewer_3d.server import create_server


def _default_input_path() -> Path:
    candidates = [
        Path("outputs/inference"),
        Path("Code/outputs/inference"),
        Path(__file__).resolve().parents[2] / "outputs" / "inference",
    ]
    for c in candidates:
        if c.exists():
            return c
    return Path("outputs/inference")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone 3D floorplan viewer & wall/door/window position editor "
            "(reads and edits ConDiffPlan VectorFloorplan JSON directly; 100% offline Three.js)."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to a generated floorplan .json file or a folder of them (default: outputs/inference).",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Alternative flag to specify input .json file or folder.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (default: 8765; falls back to an available port if busy).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the viewer in your default browser.",
    )
    parser.add_argument(
        "--respect-fixed",
        action="store_true",
        help="Lock elements marked is_fixed=true on startup (can still be toggled in UI).",
    )
    parser.add_argument("--wall-height", type=float, default=2.80, help="Wall height in meters (default: 2.80).")
    parser.add_argument("--slab-thickness", type=float, default=0.20, help="Floor slab thickness in meters (default: 0.20).")
    parser.add_argument("--ext-wall", type=float, default=None, help="Exterior wall thickness in meters (default: JSON site.ext_wall_m or 0.20).")
    parser.add_argument("--int-wall", type=float, default=None, help="Interior wall thickness in meters (default: JSON site.int_wall_m or 0.10).")
    parser.add_argument("--door-height", type=float, default=2.10, help="Door height in meters (default: 2.10).")
    parser.add_argument("--window-sill", type=float, default=0.90, help="Window sill height in meters (default: 0.90).")
    parser.add_argument("--window-height", type=float, default=1.20, help="Window height in meters (default: 1.20).")
    parser.add_argument("--railing-height", type=float, default=1.05, help="Balcony guardrail height in meters (default: 1.05).")
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.0,
        help="Pre-scale factor converting JSON coordinates to meters (default: 1.0).",
    )
    parser.add_argument(
        "--furnished",
        "-f",
        type=str,
        default=None,
        help=(
            "Optional path to a furnished_plan.json (or room_plans/<plan_id>/ folder). "
            "If omitted, auto-discovers room_plans/<plan_id>/furnished_plan.json when available."
        ),
    )
    parser.add_argument(
        "--furniture-tex-size",
        type=int,
        default=512,
        help="Max embedded GLB texture resolution in pixels (default: 512; set 0 to stream raw GLBs).",
    )
    parser.add_argument("--verbose", action="store_true", help="Log HTTP requests to stderr.")
    return parser


def run_viewer(
    input_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    open_browser: bool = True,
    verbose: bool = False,
    furnished_path: Optional[Path] = None,
    furniture_tex_size: int = 512,
) -> None:
    """Start the local 3D viewer server and block until Ctrl+C."""
    try:
        server = create_server(
            input_path=input_path,
            host=host,
            port=port,
            config=config,
            respect_fixed=respect_fixed,
            verbose=verbose,
            furnished_path=furnished_path,
            furniture_tex_size=furniture_tex_size,
        )
    except OSError:
        if port == 0:
            raise
        server = create_server(
            input_path=input_path,
            host=host,
            port=0,
            config=config,
            respect_fixed=respect_fixed,
            verbose=verbose,
            furnished_path=furnished_path,
            furniture_tex_size=furniture_tex_size,
        )

    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"ResPlan 3D Viewer running at {url}")
    print(f"  Active plan : {server.session.active_path}")
    print(f"  Workspace   : {server.session.workspace_dir}")
    state_preview = server.session.get_plan()
    if state_preview.get("furnished_plan_path"):
        print(
            f"  Furniture   : {len(state_preview.get('furniture') or ())} placement(s) from "
            f"{state_preview['furnished_plan_path']}"
        )
    print("  Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down 3D viewer...")
    finally:
        server.server_close()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_input = args.input or args.path
    in_path = Path(raw_input) if raw_input else _default_input_path()

    ext_wall_m = args.ext_wall
    int_wall_m = args.int_wall
    wall_height_m = args.wall_height
    door_height_m = args.door_height
    window_sill_m = args.window_sill
    window_height_m = args.window_height

    inspect_file = in_path if in_path.is_file() else (in_path / "furnished_plan.json" if (in_path / "furnished_plan.json").is_file() else None)
    if inspect_file is not None:
        try:
            raw_obj = json.loads(inspect_file.read_text(encoding="utf-8"))
            if is_furnished_plan_payload(raw_obj):
                gcfg = raw_obj.get("geometry_config") or {}
                if ext_wall_m is None and gcfg.get("ext_wall_m") is not None:
                    ext_wall_m = float(gcfg["ext_wall_m"])
                if int_wall_m is None and gcfg.get("int_wall_m") is not None:
                    int_wall_m = float(gcfg["int_wall_m"])
                if gcfg.get("ceiling_height_m") is not None and args.wall_height == 2.80:
                    wall_height_m = float(gcfg["ceiling_height_m"])
                if gcfg.get("door_height_m") is not None and args.door_height == 2.10:
                    door_height_m = float(gcfg["door_height_m"])
                if gcfg.get("window_sill_m") is not None and args.window_sill == 0.90:
                    window_sill_m = float(gcfg["window_sill_m"])
                if gcfg.get("window_height_m") is not None and args.window_height == 1.20:
                    window_height_m = float(gcfg["window_height_m"])
            if ext_wall_m is None or int_wall_m is None:
                site_ext, site_int = extract_site_wall_thickness(raw_obj)
                if ext_wall_m is None and site_ext is not None:
                    ext_wall_m = site_ext
                if int_wall_m is None and site_int is not None:
                    int_wall_m = site_int
        except Exception:
            pass

    cfg = ViewerConfig(
        wall_height_m=wall_height_m,
        slab_thickness_m=args.slab_thickness,
        ext_wall_m=float(ext_wall_m) if ext_wall_m is not None else 0.20,
        int_wall_m=float(int_wall_m) if int_wall_m is not None else 0.10,
        door_height_m=door_height_m,
        window_sill_m=window_sill_m,
        window_height_m=window_height_m,
        railing_height_m=args.railing_height,
        scale_factor=args.scale_factor,
    )
    run_viewer(
        input_path=in_path,
        host=args.host,
        port=args.port,
        config=cfg,
        respect_fixed=args.respect_fixed,
        open_browser=not args.no_browser,
        verbose=args.verbose,
        furnished_path=Path(args.furnished) if args.furnished else None,
        furniture_tex_size=args.furniture_tex_size,
    )


if __name__ == "__main__":
    main()
