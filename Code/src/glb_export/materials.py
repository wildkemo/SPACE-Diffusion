"""glTF 2.0 PBR material library, ambientCG ORM packer, and Pillow/NumPy procedural finish baker."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from glb_export.gltf_writer import GltfBuilder

SHEEN_ROUGHNESS: Dict[str, float] = {
    "matte": 0.90,
    "eggshell": 0.72,
    "satin": 0.50,
    "semi_gloss": 0.30,
}

DEFAULT_PROCEDURAL_TILE_M: Dict[str, float] = {
    "paint": 1.2,
    "limewash": 1.8,
    "venetian_plaster": 1.8,
    "wood_slats": 0.72,
    "wainscoting": 1.4,
    "wallpaper_stripes": 0.8,
    "wallpaper_herringbone": 0.75,
    "wallpaper_geometric": 0.9,
    "wallpaper_botanical": 1.0,
    "wallpaper_grasscloth": 0.85,
    "wallpaper_damask": 0.95,
    "wallpaper_terrazzo": 0.9,
}

DEFAULT_ROOM_FLOOR_HEX: Dict[str, Tuple[str, float]] = {
    "living": ("#C7A984", 0.58),
    "bedroom": ("#CFB492", 0.62),
    "foyer": ("#D8D1C6", 0.45),
    "corridor": ("#CBB08D", 0.58),
    "kitchen": ("#D7D3CA", 0.42),
    "bathroom": ("#DCE0E3", 0.35),
    "storage": ("#CFC9BF", 0.65),
    "stair": ("#C5C0B8", 0.60),
    "balcony": ("#B5B9BF", 0.82),
}


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> list[float]:
    s = str(hex_str or "#EAE4DA").strip().lstrip("#")
    if len(s) != 6:
        s = "EAE4DA"
    r = _srgb_to_linear(int(s[0:2], 16) / 255.0)
    g = _srgb_to_linear(int(s[2:4], 16) / 255.0)
    b = _srgb_to_linear(int(s[4:6], 16) / 255.0)
    return [round(r, 5), round(g, 5), round(b, 5), round(float(alpha), 4)]


def _parse_rgb_u8(hex_str: Optional[str], fallback: Tuple[int, int, int] = (232, 228, 220)) -> Tuple[int, int, int]:
    if not isinstance(hex_str, str):
        return fallback
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def _mix_rgb(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _default_accent(base: Tuple[int, int, int]) -> Tuple[int, int, int]:
    lum = (base[0] * 0.299 + base[1] * 0.587 + base[2] * 0.114) / 255.0
    return _mix_rgb(base, (35, 38, 42), 0.34) if lum > 0.55 else _mix_rgb(base, (248, 245, 238), 0.36)


def _height_to_normal_png(height_arr: np.ndarray, strength: float = 1.4) -> bytes:
    """Convert a tileable `(H, W)` float32 height map in `[0, 1]` to a lossless tangent-space normal PNG."""
    h = np.asarray(height_arr, dtype=np.float32)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * float(strength)
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * float(strength)
    nx = -dx
    ny = dy
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.empty((h.shape[0], h.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = np.clip((nx * inv * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip((ny * inv * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip((nz * inv * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _bake_procedural_pbr_maps(spec: Dict[str, Any], size: int = 512) -> Tuple[bytes, bytes]:
    """Bake seamless 512x512 `(albedo_jpeg_bytes, normal_png_bytes)` for all 12 procedural finish types."""
    ftype = str(spec.get("finish_type") or "paint")
    base = _parse_rgb_u8(spec.get("color"), (235, 231, 224))
    acc = _parse_rgb_u8(spec.get("accent_color")) if spec.get("accent_color") else _default_accent(base)

    rng = np.random.default_rng(42)
    col_img = Image.new("RGB", (size, size), base)
    draw = ImageDraw.Draw(col_img, "RGBA")
    h_img = Image.new("L", (size, size), 128)
    hdraw = ImageDraw.Draw(h_img)
    normal_strength = 0.7

    if ftype == "paint":
        normal_strength = 0.35
        noise = (128 + rng.integers(-8, 9, size=(size, size))).clip(0, 255).astype(np.uint8)
        h_img = Image.fromarray(noise, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))

    elif ftype in ("limewash", "venetian_plaster"):
        normal_strength = 0.85 if ftype == "limewash" else 0.55
        strokes = 140 if ftype == "limewash" else 90
        lighter = _mix_rgb(base, (255, 255, 255), 0.16 if ftype == "limewash" else 0.12)
        darker = _mix_rgb(base, (40, 36, 32), 0.14 if ftype == "limewash" else 0.10)
        alpha = 36 if ftype == "limewash" else 28
        for i in range(strokes):
            cx = float(rng.uniform(0, size))
            cy = float(rng.uniform(0, size))
            rx = float(rng.uniform(35, 105))
            ry = float(rng.uniform(22, 70))
            c = lighter if (i % 2 == 0) else darker
            hv = 152 if (i % 2 == 0) else 104
            for ox in (-size, 0, size):
                for oy in (-size, 0, size):
                    if cx + ox + rx < 0 or cx + ox - rx > size or cy + oy + ry < 0 or cy + oy - ry > size:
                        continue
                    box = [cx + ox - rx, cy + oy - ry, cx + ox + rx, cy + oy + ry]
                    draw.ellipse(box, fill=(c[0], c[1], c[2], alpha))
                    hdraw.ellipse(box, fill=hv)
        col_img = col_img.filter(ImageFilter.GaussianBlur(radius=10))
        h_img = h_img.filter(ImageFilter.GaussianBlur(radius=8))

    elif ftype == "wood_slats":
        normal_strength = 2.6
        slats = 12
        pitch = size / slats
        groove_w = pitch * 0.28
        felt = acc if spec.get("accent_color") else (28, 28, 30)
        draw.rectangle([0, 0, size, size], fill=felt)
        hdraw.rectangle([0, 0, size, size], fill=38)
        for i in range(slats):
            x0 = i * pitch + 0.5 * groove_w
            x1 = x0 + (pitch - groove_w)
            tone = _mix_rgb(base, (50, 35, 22), float(rng.uniform(-0.07, 0.07)))
            draw.rectangle([x0, 0, x1, size], fill=tone)
            for _ in range(14):
                gx = float(rng.uniform(x0 + 1, x1 - 1))
                grain_c = _mix_rgb(tone, (40, 26, 14), 0.18)
                draw.line([(gx, 0), (gx, size)], fill=(grain_c[0], grain_c[1], grain_c[2], 90), width=1)
            hi = _mix_rgb(tone, (255, 250, 240), 0.18)
            draw.rectangle([x0, 0, x0 + 2, size], fill=(hi[0], hi[1], hi[2], 130))
            hdraw.rectangle([x0, 0, x1, size], fill=224)

    elif ftype == "wainscoting":
        normal_strength = 2.2
        trim = acc if spec.get("accent_color") else _mix_rgb(base, (255, 255, 255), 0.08)
        pad = 34
        dark_trim = _mix_rgb(trim, (30, 32, 36), 0.20)
        light_trim = _mix_rgb(trim, (255, 255, 255), 0.25)
        draw.rectangle([pad, pad, size - pad, size - pad], outline=dark_trim, width=10)
        draw.rectangle([pad + 8, pad + 8, size - pad - 8, size - pad - 8], outline=light_trim, width=4)
        hdraw.rectangle([pad, pad, size - pad, size - pad], outline=250, width=12)
        hdraw.rectangle([pad + 10, pad + 10, size - pad - 10, size - pad - 10], outline=80, width=4)

    elif ftype == "wallpaper_stripes":
        normal_strength = 0.55
        cols = 8
        sw = size / cols
        pin = _mix_rgb(acc, base, 0.5)
        for i in range(cols):
            x0 = i * sw
            if i % 2 == 1:
                draw.rectangle([x0, 0, x0 + sw, size], fill=acc)
                hdraw.rectangle([x0, 0, x0 + sw, size], fill=146)
            draw.rectangle([x0 - 1, 0, x0 + 2, size], fill=(pin[0], pin[1], pin[2], 165))

    elif ftype == "wallpaper_herringbone":
        normal_strength = 1.0
        cols, rows = 8, 16
        cw, rh = size / cols, size / rows
        for r in range(-2, rows + 3):
            for c in range(cols):
                x0, x1 = c * cw, (c + 1) * cw
                y0 = r * rh
                y1 = y0 + (rh if c % 2 == 0 else -rh)
                draw.line([(x0, y0), (x1, y1)], fill=acc, width=5)
                hdraw.line([(x0, y0), (x1, y1)], fill=180, width=5)

    elif ftype == "wallpaper_geometric":
        normal_strength = 0.85
        cols, rows = 4, 4
        cw, rh = size / cols, size / rows
        for r in range(0, rows + 2):
            for c in range(-1, cols + 2):
                cx = (c + (0.0 if r % 2 == 0 else 0.5)) * cw
                cy = r * rh
                for rm in (0.5, 0.34, 0.18):
                    rad = cw * rm
                    box = [cx - rad, cy - rad, cx + rad, cy + rad]
                    draw.arc(box, start=180, end=360, fill=acc, width=4)
                    hdraw.arc(box, start=180, end=360, fill=188, width=4)

    elif ftype == "wallpaper_botanical":
        normal_strength = 0.7
        leaf_light = _mix_rgb(base, acc, 0.52)
        stems = 4
        for s in range(stems):
            sx = ((s + 0.5) / stems) * size
            pts = [(sx + math.sin((y / size) * 2.0 * math.pi + s * 1.4) * 26.0, float(y)) for y in range(0, size + 16, 16)]
            draw.line(pts, fill=(acc[0], acc[1], acc[2], 185), width=3)
            for k in range(10):
                y = ((k + 0.5) / 10.0) * size
                x = sx + math.sin((y / size) * 2.0 * math.pi + s * 1.4) * 26.0
                side = 1 if (k % 2 == 0) else -1
                lc = leaf_light if (k % 3 == 0) else acc
                for oy in (-size, 0, size):
                    lx = x + side * 20
                    ly = y + oy
                    box = [lx - 22, ly - 10, lx + 22, ly + 10]
                    draw.ellipse(box, fill=(lc[0], lc[1], lc[2], 200))
                    hdraw.ellipse(box, fill=168)

    elif ftype == "wallpaper_grasscloth":
        normal_strength = 1.3
        strand_a = _mix_rgb(base, acc, 0.25)
        strand_b = _mix_rgb(base, (255, 252, 246), 0.14)
        for y in range(0, size, 2):
            v = float(rng.random())
            sc = strand_a if v > 0.5 else strand_b
            draw.rectangle([0, y, size, y + 2], fill=(sc[0], sc[1], sc[2], int((0.28 + v * 0.25) * 255)))
            hdraw.rectangle([0, y, size, y + 2], fill=int(108 + v * 42))
        for x in range(0, size, 12):
            draw.line([(x, 0), (x, size)], fill=(strand_a[0], strand_a[1], strand_a[2], 32), width=1)

    elif ftype == "wallpaper_damask":
        normal_strength = 0.95
        for cx, cy in ((size * 0.25, size * 0.25), (size * 0.75, size * 0.75)):
            for ox in (-size, 0, size):
                for oy in (-size, 0, size):
                    px, py = cx + ox, cy + oy
                    if px < -140 or px > size + 140 or py < -140 or py > size + 140:
                        continue
                    for a in range(8):
                        ang = (a / 8.0) * 2.0 * math.pi
                        ex = px + math.cos(ang) * 36.0
                        ey = py + math.sin(ang) * 36.0
                        box = [ex - 18, ey - 18, ex + 18, ey + 18]
                        draw.ellipse(box, fill=(acc[0], acc[1], acc[2], 184))
                        hdraw.ellipse(box, fill=192)
                    draw.ellipse([px - 20, py - 20, px + 20, py + 20], fill=(acc[0], acc[1], acc[2], 210))

    elif ftype == "wallpaper_terrazzo":
        normal_strength = 0.6
        palette = [
            acc,
            _mix_rgb(base, acc, 0.45),
            _mix_rgb(acc, (215, 175, 130), 0.45),
            _mix_rgb(base, (60, 62, 66), 0.32),
        ]
        for i in range(220):
            cx = float(rng.uniform(0, size))
            cy = float(rng.uniform(0, size))
            r = float(rng.uniform(5, 20))
            sides = int(rng.integers(4, 8))
            col = palette[i % len(palette)]
            angles = np.linspace(0, 2.0 * math.pi, sides, endpoint=False) + rng.uniform(0, 0.6, size=sides)
            radii = r * rng.uniform(0.65, 1.15, size=sides)
            for ox in (-size, 0, size):
                for oy in (-size, 0, size):
                    if cx + ox + r < 0 or cx + ox - r > size or cy + oy + r < 0 or cy + oy - r > size:
                        continue
                    pts = [(cx + ox + math.cos(a) * rr, cy + oy + math.sin(a) * rr) for a, rr in zip(angles, radii)]
                    draw.polygon(pts, fill=(col[0], col[1], col[2], 218))

    col_buf = io.BytesIO()
    col_img.save(col_buf, format="JPEG", quality=88, optimize=True)
    h_arr = np.asarray(h_img, dtype=np.float32) / 255.0
    norm_bytes = _height_to_normal_png(h_arr, strength=normal_strength)
    return col_buf.getvalue(), norm_bytes


def pack_orm_png(roughness_path: Optional[Path], metalness_path: Optional[Path]) -> Optional[bytes]:
    """Pack grayscale roughness (G) and optional metalness (B) into a glTF 2.0 `metallicRoughnessTexture` PNG."""
    if roughness_path is None and metalness_path is None:
        return None
    r_arr: Optional[np.ndarray] = None
    m_arr: Optional[np.ndarray] = None
    target_size: Optional[Tuple[int, int]] = None

    if roughness_path is not None and roughness_path.is_file():
        with Image.open(roughness_path) as im:
            g_im = im.convert("L")
            target_size = g_im.size
            r_arr = np.asarray(g_im, dtype=np.uint8)
    if metalness_path is not None and metalness_path.is_file():
        with Image.open(metalness_path) as im:
            b_im = im.convert("L")
            if target_size is not None and b_im.size != target_size:
                b_im = b_im.resize(target_size, getattr(getattr(Image, "Resampling", Image), "BILINEAR"))
            else:
                target_size = b_im.size
            m_arr = np.asarray(b_im, dtype=np.uint8)

    if target_size is None:
        return None
    w, h = target_size
    orm = np.zeros((h, w, 3), dtype=np.uint8)
    orm[..., 0] = 255  # R = occlusion (neutral 1.0)
    orm[..., 1] = r_arr if r_arr is not None else 200  # G = roughness
    orm[..., 2] = m_arr if m_arr is not None else 0  # B = metalness

    buf = io.BytesIO()
    Image.fromarray(orm, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class MaterialFactory:
    """Creates & caches glTF 2.0 PBR materials inside a `GltfBuilder`."""

    def __init__(self, builder: GltfBuilder, ambientcg_dir: Path) -> None:
        self.builder = builder
        self.ambientcg_dir = Path(ambientcg_dir)
        self._cache: Dict[str, int] = {}

    def get_solid_material(
        self,
        key: str,
        name: str,
        hex_color: str,
        *,
        roughness: float = 0.85,
        metallic: float = 0.02,
        alpha: float = 1.0,
        double_sided: bool = False,
    ) -> int:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        mat: Dict[str, Any] = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": hex_to_linear_rgba(hex_color, alpha=alpha),
                "roughnessFactor": float(roughness),
                "metallicFactor": float(metallic),
            },
        }
        if alpha < 0.999:
            mat["alphaMode"] = "BLEND"
        if double_sided:
            mat["doubleSided"] = True
        idx = self.builder.add_material(mat)
        self._cache[key] = idx
        return idx

    def get_default_room_floor(self, room_type: str) -> Tuple[int, float, float, float]:
        rt = str(room_type or "living").lower()
        hex_col, rough = DEFAULT_ROOM_FLOOR_HEX.get(rt, ("#D5CFC5", 0.65))
        idx = self.get_solid_material(f"default_floor:{rt}", f"Floor_Default_{rt}", hex_col, roughness=rough, metallic=0.02)
        return idx, 1.5, 1.5, 0.0

    def get_default_ceiling(self) -> Tuple[int, float, float, float]:
        idx = self.get_solid_material("default_ceiling", "Ceiling_Default_Plaster", "#F6F4EF", roughness=0.92, metallic=0.0)
        return idx, 2.0, 2.0, 0.0

    def get_finish_material(self, spec: Dict[str, Any], label_hint: str = "Finish") -> Tuple[int, float, float, float]:
        """Build or fetch a cached glTF PBR material for a procedural or ambientCG `finishSpec`.

        Returns `(material_idx, tile_w_m, tile_h_m, uv_rot_deg)`.
        """
        src = str(spec.get("source") or "procedural")

        if src == "procedural":
            ftype = str(spec.get("finish_type") or "paint")
            color = str(spec.get("color") or "#EAE4DA").upper()
            accent = str(spec.get("accent_color") or "").upper()
            sheen = str(spec.get("sheen") or "matte")
            rough = float(spec["roughness"]) if spec.get("roughness") is not None else SHEEN_ROUGHNESS.get(sheen, 0.88)
            tile_m = float(spec["tile_scale_m"]) if spec.get("tile_scale_m") else DEFAULT_PROCEDURAL_TILE_M.get(ftype, 1.0)

            cache_key = f"proc:{ftype}:{color}:{accent}:{rough:.3f}"
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached, tile_m, tile_m, 0.0

            col_bytes, norm_bytes = _bake_procedural_pbr_maps(spec, size=512)
            base_name = f"proc_{ftype}_{color.lstrip('#')}"
            col_img_idx = self.builder.add_image(col_bytes, "image/jpeg", name=f"{base_name}_color")
            norm_img_idx = self.builder.add_image(norm_bytes, "image/png", name=f"{base_name}_normal")
            col_tex_idx = self.builder.add_texture(col_img_idx)
            norm_tex_idx = self.builder.add_texture(norm_img_idx)

            mat_dict: Dict[str, Any] = {
                "name": f"Procedural_{ftype}_{color.lstrip('#')}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": col_tex_idx},
                    "roughnessFactor": float(max(0.05, min(1.0, rough))),
                    "metallicFactor": 0.02,
                },
                "normalTexture": {"index": norm_tex_idx, "scale": 0.85},
            }
            idx = self.builder.add_material(mat_dict)
            self._cache[cache_key] = idx
            return idx, tile_m, tile_m, 0.0

        if src == "ambientcg":
            rm = spec.get("resolved_material") if isinstance(spec.get("resolved_material"), dict) else {}
            mid = str(spec.get("material_id") or rm.get("material_id") or "ambientcg")
            asset_id = str(rm.get("source_asset_id") or mid.split(":", 1)[-1])
            tile_w = float(spec["tile_scale_m"]) if spec.get("tile_scale_m") else float(rm.get("tile_width_m") or 1.2)
            tile_h = float(spec["tile_scale_m"]) if spec.get("tile_scale_m") else float(rm.get("tile_height_m") or tile_w)
            uv_rot = float(spec.get("rotation_deg") or 0.0)
            tint = str(spec.get("tint") or "#FFFFFF").upper()
            rough_scale = float(spec.get("roughness_scale") if spec.get("roughness_scale") is not None else 1.0)

            cache_key = f"acg:{asset_id}:{tint}:{rough_scale:.3f}"
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached, tile_w, tile_h, uv_rot

            asset_dir = self.ambientcg_dir / asset_id
            maps = rm.get("maps") if isinstance(rm.get("maps"), dict) else {}

            def _resolve_map(slot: str, default_name: str) -> Optional[Path]:
                rel = maps.get(slot)
                if rel:
                    cand = asset_dir / Path(str(rel)).name
                    if cand.is_file():
                        return cand
                cand2 = asset_dir / default_name
                return cand2 if cand2.is_file() else None

            col_path = _resolve_map("color", "color.jpg")
            norm_path = _resolve_map("normal", "normal.jpg")
            rough_path = _resolve_map("roughness", "roughness.jpg")
            met_path = _resolve_map("metalness", "metalness.jpg")

            pbr: Dict[str, Any] = {
                "baseColorFactor": hex_to_linear_rgba(tint, alpha=1.0),
                "roughnessFactor": float(max(0.1, min(1.0, rough_scale if rough_path else 0.78 * rough_scale))),
                "metallicFactor": 0.9 if met_path else 0.04,
            }
            if col_path is not None:
                mime = "image/png" if col_path.suffix.lower() == ".png" else "image/jpeg"
                c_img = self.builder.add_image(col_path.read_bytes(), mime, name=f"{asset_id}_color")
                pbr["baseColorTexture"] = {"index": self.builder.add_texture(c_img)}
            elif rm.get("color_hex"):
                # Graceful fallback to dominant color if texture folder is missing
                pbr["baseColorFactor"] = hex_to_linear_rgba(str(rm["color_hex"]), alpha=1.0)

            orm_bytes = pack_orm_png(rough_path, met_path)
            if orm_bytes is not None:
                orm_img = self.builder.add_image(orm_bytes, "image/png", name=f"{asset_id}_orm")
                pbr["metallicRoughnessTexture"] = {"index": self.builder.add_texture(orm_img)}

            mat_dict = {
                "name": f"PBR_{asset_id}",
                "pbrMetallicRoughness": pbr,
            }
            if norm_path is not None:
                mime = "image/png" if norm_path.suffix.lower() == ".png" else "image/jpeg"
                n_img = self.builder.add_image(norm_path.read_bytes(), mime, name=f"{asset_id}_normal")
                mat_dict["normalTexture"] = {"index": self.builder.add_texture(n_img), "scale": 0.85}

            idx = self.builder.add_material(mat_dict)
            self._cache[cache_key] = idx
            return idx, tile_w, tile_h, uv_rot

        idx = self.get_solid_material(f"fallback:{label_hint}", label_hint, "#EAE4DA")
        return idx, 1.0, 1.0, 0.0
