"""Headless Blender 4.2 LTS Cycles + Intel OpenImageDenoise (OIDN) ArchViz renderer.

Invoked via:
    blender --background --factory-startup --python blender_render_script.py -- <config.json>

Reads a JSON render job specification containing:
  - `glb_path`: path to cached glTF 2.0 `.glb` scene
  - `output_path`: destination `.png` path
  - `tier`: `"medium"` | `"heavy"`
  - `width`, `height`, `samples`, `max_bounces`, `exposure_ev`
  - `camera`: `{ eye: [tx, ty, tz], target: [tx, ty, tz], fov_deg: float }` (Three.js Y-up coords)
  - `lighting_preset`: `"sunrise"` | `"daylight"` | `"golden"` | `"sunset"` | `"blue_hour"` | `"night"`
  - `ceiling_lights`: list of `{ pos: [x, y], z: float, lumens: float, color_temp_k: float }`
  - `practical_lights`: list of `{ pos: [x, y, z], lumens: float }`
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy  # type: ignore[import-not-found]
from mathutils import Vector  # type: ignore[import-not-found]


def _three_to_blender(pt) -> Vector:
    """Convert Three.js Y-up `(tx, ty, tz)` to Blender glTF-imported Z-up `(tx, -tz, ty)`."""
    return Vector((float(pt[0]), -float(pt[2]), float(pt[1])))


def _kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """Approximate blackbody color temperature (2400K–6500K) in linear RGB."""
    k = max(2000.0, min(8000.0, float(kelvin)))
    if k <= 2700.0:
        return (1.0, 0.72, 0.44)
    if k <= 3100.0:
        return (1.0, 0.80, 0.56)
    if k <= 3600.0:
        return (1.0, 0.87, 0.68)
    if k <= 4500.0:
        return (1.0, 0.93, 0.82)
    return (0.96, 0.97, 1.0)


# Preset -> (sun_elevation_deg, sun_rotation_deg, sky_strength, air_density, dust_density, interior_light_scale, is_night)
LIGHTING_PRESETS = {
    "sunrise": (11.0, 62.0, 0.55, 1.35, 1.8, 0.35, False),
    "daylight": (46.0, 128.0, 0.75, 1.0, 0.9, 0.12, False),
    "golden": (17.0, 145.0, 0.62, 1.25, 1.6, 0.45, False),
    "sunset": (7.5, 225.0, 0.42, 1.5, 2.2, 0.65, False),
    "blue_hour": (1.5, 250.0, 0.14, 1.4, 1.2, 1.05, True),
    "night": (-8.0, 260.0, 0.02, 1.0, 0.8, 1.35, True),
}


def _upgrade_glass_materials() -> None:
    """Make architectural window/railing glass physically transmissive while staying fast for interior GI."""
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        low_name = mat.name.lower()
        if "glass" not in low_name:
            continue
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        mix = nt.nodes.new("ShaderNodeMixShader")
        lp = nt.nodes.new("ShaderNodeLightPath")
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.inputs["Color"].default_value = (0.96, 0.99, 1.0, 1.0)

        glass = nt.nodes.new("ShaderNodeBsdfPrincipled")
        glass.inputs["Base Color"].default_value = (0.92, 0.97, 1.0, 1.0)
        glass.inputs["Roughness"].default_value = 0.04
        glass.inputs["IOR"].default_value = 1.48
        if "Transmission Weight" in glass.inputs:
            glass.inputs["Transmission Weight"].default_value = 0.92
        elif "Transmission" in glass.inputs:
            glass.inputs["Transmission"].default_value = 0.92

        # Architectural glass trick: transparent to shadow/diffuse rays so sunlight floods rooms cleanly with zero noise!
        math_max = nt.nodes.new("ShaderNodeMath")
        math_max.operation = "MAXIMUM"
        nt.links.new(lp.outputs["Is Shadow Ray"], math_max.inputs[0])
        nt.links.new(lp.outputs["Is Diffuse Ray"], math_max.inputs[1])

        nt.links.new(math_max.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(glass.outputs["BSDF"], mix.inputs[1])
        nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def _setup_world_sky(scene, cfg: dict) -> float:
    preset_name = str(cfg.get("lighting_preset") or "golden")
    elev_deg, rot_deg, strength, air, dust, int_scale, is_night = LIGHTING_PRESETS.get(
        preset_name, LIGHTING_PRESETS["golden"]
    )
    if cfg.get("sun_elevation_deg") is not None:
        elev_deg = float(cfg["sun_elevation_deg"])
        is_night = elev_deg < -1.0
        if elev_deg <= -6.0:
            strength, int_scale = 0.02, 1.35
        elif elev_deg <= 2.0:
            strength, int_scale = 0.16, 1.05
        elif elev_deg <= 12.0:
            strength, int_scale = 0.48, 0.55
        elif elev_deg <= 25.0:
            strength, int_scale = 0.65, 0.30
        else:
            strength, int_scale = 0.78, 0.12
    if cfg.get("sun_azimuth_deg") is not None:
        rot_deg = float(cfg["sun_azimuth_deg"])

    world = bpy.data.worlds.new("ArchVizWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength

    if elev_deg <= -6.0:
        bg.inputs["Color"].default_value = (0.012, 0.018, 0.036, 1.0)
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = True
        sky.sun_size = math.radians(0.65)
        sky.sun_intensity = 0.85 if not is_night else 0.15
        sky.sun_elevation = math.radians(max(-5.0, elev_deg))
        sky.sun_rotation = math.radians(rot_deg)
        sky.altitude = 120.0
        sky.air_density = air
        sky.dust_density = dust
        sky.ozone_density = 1.2
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])

    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return int_scale


def _setup_interior_lights(scene, cfg: dict, int_scale: float) -> None:
    cl_mode = str(cfg.get("ceiling_lights_mode") or "auto").lower()
    lamp_mode = str(cfg.get("lamps_mode") or "auto").lower()

    lights_col = bpy.data.collections.new("ArchVizLights")
    scene.collection.children.link(lights_col)

    # 1. Recessed architectural ceiling downlights (obeys manual On / Off / Auto override!)
    if cl_mode != "off":
        for idx, cl in enumerate(cfg.get("ceiling_lights") or ()):
            pos = cl.get("pos")
            if not pos or len(pos) < 2:
                continue
            x = float(pos[0])
            y = float(pos[1])
            z = float(cl.get("z", 2.75)) - 0.06
            lumens = float(cl.get("lumens", 750.0))
            kelvin = float(cl.get("color_temp_k", 3100.0))
            is_windowless = bool(cl.get("is_windowless", False))
            if cl_mode == "on":
                eff_scale = 1.25
            else:
                eff_scale = max(0.85, int_scale) if is_windowless else int_scale
            if eff_scale <= 0.01:
                continue
            power_w = (lumens / 750.0) * 32.0 * eff_scale

            ldata = bpy.data.lights.new(name=f"CeilingLight_{idx}", type="AREA")
            ldata.shape = "DISK"
            ldata.size = 0.24
            ldata.energy = power_w
            ldata.color = _kelvin_to_rgb(kelvin)
            if hasattr(ldata, "spread"):
                ldata.spread = math.radians(118.0)

            lobj = bpy.data.objects.new(name=f"CeilingLight_{idx}", object_data=ldata)
            lobj.location = Vector((x, y, z))
            lobj.rotation_euler = (0.0, 0.0, 0.0)
            lights_col.objects.link(lobj)

    # 2. Practical furniture lamps (obeys manual On / Off / Auto override!)
    if lamp_mode != "off":
        lamp_scale = 1.20 if lamp_mode == "on" else max(0.35, int_scale)
        if lamp_scale > 0.01:
            for idx, pl in enumerate(cfg.get("practical_lights") or ()):
                pos = pl.get("pos")
                if not pos or len(pos) < 3:
                    continue
                ldata = bpy.data.lights.new(name=f"LampLight_{idx}", type="POINT")
                ldata.shadow_soft_size = 0.14
                ldata.energy = float(pl.get("lumens", 450.0)) / 450.0 * 24.0 * lamp_scale
                ldata.color = _kelvin_to_rgb(2700.0)

                lobj = bpy.data.objects.new(name=f"LampLight_{idx}", object_data=ldata)
                lobj.location = Vector((float(pos[0]), float(pos[1]), float(pos[2])))
                lights_col.objects.link(lobj)


def _setup_camera(scene, cam_cfg: dict, width: int, height: int) -> None:
    eye_b = _three_to_blender(cam_cfg["eye"])
    target_b = _three_to_blender(cam_cfg["target"])
    fov_deg = float(cam_cfg.get("fov_deg", 68.0))

    cam_data = bpy.data.cameras.new("WalkPhotoCamera")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.lens = 24.0 / (2.0 * math.tan(math.radians(max(20.0, min(110.0, fov_deg)) * 0.5)))
    cam_data.clip_start = 0.05
    cam_data.clip_end = 500.0

    cam_obj = bpy.data.objects.new("WalkPhotoCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = eye_b

    direction = target_b - eye_b
    if direction.length < 1e-6:
        direction = Vector((0.0, 1.0, 0.0))
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    scene.camera = cam_obj


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit("Expected `-- <job_config.json>` argument.")
    cfg_path = Path(sys.argv[sys.argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Clean default startup scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    print("RENDER_STAGE:Importing 3D scene...", flush=True)
    bpy.ops.import_scene.gltf(filepath=str(cfg["glb_path"]))

    print("RENDER_STAGE:Setting up materials & lighting...", flush=True)
    _upgrade_glass_materials()
    int_scale = _setup_world_sky(scene, cfg)
    _setup_interior_lights(scene, cfg, int_scale)

    width = max(320, int(cfg.get("width", 1280)))
    height = max(240, int(cfg.get("height", 720)))
    samples = max(8, int(cfg.get("samples", 32)))
    max_bounces = max(2, int(cfg.get("max_bounces", 6)))
    exposure_ev = float(cfg.get("exposure_ev", 0.0))

    _setup_camera(scene, cfg["camera"], width, height)

    # Configure Cycles CPU + Intel OpenImageDenoise (OIDN) + AgX Filmic Color Management
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025 if samples <= 48 else 0.012
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = max_bounces
    scene.cycles.diffuse_bounces = min(max_bounces, 4)
    scene.cycles.glossy_bounces = min(max_bounces, 4)
    scene.cycles.transmission_bounces = min(max_bounces, 6)
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 4.0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.render.filepath = str(cfg["output_path"])

    # AgX filmic tone mapping (matches viewer_3d's AgXToneMapping!)
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = exposure_ev

    print("RENDER_STAGE:Path tracing with Cycles + OIDN...", flush=True)
    bpy.ops.render.render(write_still=True)
    print("RENDER_STAGE:Complete", flush=True)


if __name__ == "__main__":
    main()
