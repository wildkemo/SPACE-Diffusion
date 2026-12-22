import * as THREE from 'three';

/**
 * Hybrid Surface Finish Renderer for Walls, Floors & Ceilings.
 *
 * Supports:
 * 1. Built-in 100% offline procedural PBR finishes (paint, limewash, venetian plaster,
 *    fluted wood slats, wainscoting, and 7 customizable 2-color wallpapers).
 * 2. Real ambientCG PBR texture packs (`color`, `normal`, `roughness`, optional `metalness`)
 *    served from `/api/surface-texture/<asset_id>/<filename>`.
 * 3. Per-room interior wall cladding meshes (with exact door & window cutouts) so opposite
 *    sides of shared partition walls and individual accent walls (`W0`, `W1`, ...) get
 *    independent finishes cleanly without Z-fighting.
 */

const SHEEN_ROUGHNESS = {
  matte: 0.90,
  eggshell: 0.72,
  satin: 0.50,
  semi_gloss: 0.30,
};

function parseHexRgb(hex, fallback = [232, 228, 220]) {
  if (typeof hex !== 'string') return fallback;
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return fallback;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbStr(rgb, a = 1) {
  return a < 1
    ? `rgba(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])},${a})`
    : `rgb(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])})`;
}

function mixRgb(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function defaultAccentRgb(base) {
  const lum = (base[0] * 0.299 + base[1] * 0.587 + base[2] * 0.114) / 255;
  return lum > 0.55 ? mixRgb(base, [35, 38, 42], 0.34) : mixRgb(base, [248, 245, 238], 0.36);
}

function hash2D(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function heightCanvasToNormalTexture(heightCanvas, strength = 1.6) {
  const w = heightCanvas.width;
  const h = heightCanvas.height;
  const src = heightCanvas.getContext('2d').getImageData(0, 0, w, h).data;
  const out = new Uint8Array(w * h * 4);
  const sample = (x, y) => src[(((y + h) % h) * w + ((x + w) % w)) * 4] / 255;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (sample(x + 1, y) - sample(x - 1, y)) * strength;
      const dy = (sample(x, y + 1) - sample(x, y - 1)) * strength;
      const nx = -dx;
      const ny = dy;
      const nz = 1.0;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      const idx = (y * w + x) * 4;
      out[idx] = Math.round((nx * inv * 0.5 + 0.5) * 255);
      out[idx + 1] = Math.round((ny * inv * 0.5 + 0.5) * 255);
      out[idx + 2] = Math.round((nz * inv * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(out, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

function wrapCanvasColorTexture(canvas) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

function generateProceduralTextureSet(spec) {
  const ftype = String(spec.finish_type || 'paint');
  const baseRgb = parseHexRgb(spec.color, [235, 231, 224]);
  const accRgb = spec.accent_color ? parseHexRgb(spec.accent_color) : defaultAccentRgb(baseRgb);
  const size = 512;

  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const ctx = colCanvas.getContext('2d');

  const hCanvas = document.createElement('canvas');
  hCanvas.width = size;
  hCanvas.height = size;
  const hctx = hCanvas.getContext('2d');
  hctx.fillStyle = '#808080';
  hctx.fillRect(0, 0, size, size);

  ctx.fillStyle = rgbStr(baseRgb);
  ctx.fillRect(0, 0, size, size);

  let normalStrength = 0.65;
  let defaultScaleM = 1.0;

  if (ftype === 'paint') {
    normalStrength = 0.35;
    defaultScaleM = 1.2;
    // Subtle paint roller micro-stipple
    for (let i = 0; i < 6500; i++) {
      const x = Math.floor(hash2D(i, 11) * size);
      const y = Math.floor(hash2D(i, 29) * size);
      const v = 120 + Math.floor(hash2D(i, 47) * 18);
      hctx.fillStyle = `rgb(${v},${v},${v})`;
      hctx.fillRect(x, y, 2, 2);
    }
  } else if (ftype === 'limewash' || ftype === 'venetian_plaster') {
    normalStrength = ftype === 'limewash' ? 0.9 : 0.55;
    defaultScaleM = 1.8;
    const strokes = ftype === 'limewash' ? 190 : 120;
    const lighter = mixRgb(baseRgb, [255, 255, 255], ftype === 'limewash' ? 0.16 : 0.12);
    const darker = mixRgb(baseRgb, [40, 36, 32], ftype === 'limewash' ? 0.14 : 0.10);
    for (let i = 0; i < strokes; i++) {
      const cx = hash2D(i, 3) * size;
      const cy = hash2D(i, 7) * size;
      const rx = 38 + hash2D(i, 13) * 95;
      const ry = 22 + hash2D(i, 19) * 65;
      const c = i % 2 === 0 ? lighter : darker;
      const alpha = ftype === 'limewash' ? 0.16 : 0.12;
      for (const ox of [-size, 0, size]) {
        for (const oy of [-size, 0, size]) {
          if (cx + ox + rx < 0 || cx + ox - rx > size || cy + oy + ry < 0 || cy + oy - ry > size) continue;
          const grad = ctx.createRadialGradient(cx + ox, cy + oy, 4, cx + ox, cy + oy, rx);
          grad.addColorStop(0, rgbStr(c, alpha));
          grad.addColorStop(1, rgbStr(c, 0));
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.ellipse(cx + ox, cy + oy, rx, ry, hash2D(i, 23) * Math.PI, 0, Math.PI * 2);
          ctx.fill();

          const hv = i % 2 === 0 ? 'rgba(155,155,155,0.16)' : 'rgba(105,105,105,0.16)';
          hctx.fillStyle = hv;
          hctx.beginPath();
          hctx.ellipse(cx + ox, cy + oy, rx * 0.7, ry * 0.7, hash2D(i, 23) * Math.PI, 0, Math.PI * 2);
          hctx.fill();
        }
      }
    }
  } else if (ftype === 'wood_slats') {
    normalStrength = 2.8;
    defaultScaleM = 0.72;
    const slats = 12;
    const pitch = size / slats;
    const grooveW = pitch * 0.28;
    const felt = spec.accent_color ? accRgb : [28, 28, 30];
    ctx.fillStyle = rgbStr(felt);
    ctx.fillRect(0, 0, size, size);
    hctx.fillStyle = '#262626';
    hctx.fillRect(0, 0, size, size);

    for (let i = 0; i < slats; i++) {
      const x0 = i * pitch + grooveW * 0.5;
      const sw = pitch - grooveW;
      const tone = mixRgb(baseRgb, [50, 35, 22], (hash2D(i, 5) - 0.5) * 0.14);
      ctx.fillStyle = rgbStr(tone);
      ctx.fillRect(x0, 0, sw, size);

      // Subtle vertical wood grain lines
      for (let g = 0; g < 18; g++) {
        const gx = x0 + hash2D(i * 31 + g, 17) * sw;
        ctx.fillStyle = rgbStr(mixRgb(tone, [40, 26, 14], 0.18), 0.35);
        ctx.fillRect(gx, 0, 1.4, size);
      }
      // Highlight bevel edge
      ctx.fillStyle = rgbStr(mixRgb(tone, [255, 250, 240], 0.18), 0.5);
      ctx.fillRect(x0, 0, 2, size);

      hctx.fillStyle = '#e0e0e0';
      hctx.fillRect(x0, 0, sw, size);
    }
  } else if (ftype === 'wainscoting') {
    normalStrength = 2.4;
    defaultScaleM = 1.4;
    const trim = spec.accent_color ? accRgb : mixRgb(baseRgb, [255, 255, 255], 0.08);
    // Lower molding panel frame (classic architectural rectangle frames)
    const pad = 34;
    ctx.strokeStyle = rgbStr(mixRgb(trim, [30, 32, 36], 0.18));
    ctx.lineWidth = 10;
    ctx.strokeRect(pad, pad, size - pad * 2, size - pad * 2);
    ctx.strokeStyle = rgbStr(mixRgb(trim, [255, 255, 255], 0.25));
    ctx.lineWidth = 4;
    ctx.strokeRect(pad + 6, pad + 6, size - (pad + 6) * 2, size - (pad + 6) * 2);

    hctx.strokeStyle = '#ffffff';
    hctx.lineWidth = 12;
    hctx.strokeRect(pad, pad, size - pad * 2, size - pad * 2);
    hctx.strokeStyle = '#505050';
    hctx.lineWidth = 4;
    hctx.strokeRect(pad + 10, pad + 10, size - (pad + 10) * 2, size - (pad + 10) * 2);
  } else if (ftype === 'wallpaper_stripes') {
    normalStrength = 0.55;
    defaultScaleM = 0.8;
    const cols = 8;
    const sw = size / cols;
    for (let i = 0; i < cols; i++) {
      if (i % 2 === 1) {
        ctx.fillStyle = rgbStr(accRgb);
        ctx.fillRect(i * sw, 0, sw, size);
        hctx.fillStyle = '#929292';
        hctx.fillRect(i * sw, 0, sw, size);
      }
      // Fine pinstripe border
      ctx.fillStyle = rgbStr(mixRgb(accRgb, baseRgb, 0.5), 0.65);
      ctx.fillRect(i * sw - 1.5, 0, 3, size);
    }
  } else if (ftype === 'wallpaper_herringbone') {
    normalStrength = 1.1;
    defaultScaleM = 0.75;
    const cols = 8;
    const rows = 16;
    const cw = size / cols;
    const rh = size / rows;
    ctx.strokeStyle = rgbStr(accRgb);
    ctx.lineWidth = 5;
    hctx.strokeStyle = '#b4b4b4';
    hctx.lineWidth = 5;
    for (let r = -2; r <= rows + 2; r++) {
      for (let c = 0; c < cols; c++) {
        const x0 = c * cw;
        const x1 = x0 + cw;
        const y0 = r * rh;
        const dir = c % 2 === 0 ? 1 : -1;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y0 + dir * rh);
        ctx.stroke();

        hctx.beginPath();
        hctx.moveTo(x0, y0);
        hctx.lineTo(x1, y0 + dir * rh);
        hctx.stroke();
      }
    }
  } else if (ftype === 'wallpaper_geometric') {
    normalStrength = 0.85;
    defaultScaleM = 0.9;
    // Art-deco scalloped arches
    const cols = 4;
    const rows = 4;
    const cw = size / cols;
    const rh = size / rows;
    ctx.strokeStyle = rgbStr(accRgb);
    ctx.lineWidth = 4;
    hctx.strokeStyle = '#bcbcbc';
    hctx.lineWidth = 4;
    for (let r = 0; r <= rows + 1; r++) {
      for (let c = -1; c <= cols + 1; c++) {
        const cx = (c + (r % 2 === 0 ? 0 : 0.5)) * cw;
        const cy = r * rh;
        for (const radMul of [0.5, 0.34, 0.18]) {
          ctx.beginPath();
          ctx.arc(cx, cy, cw * radMul, Math.PI, 0, false);
          ctx.stroke();
          hctx.beginPath();
          hctx.arc(cx, cy, cw * radMul, Math.PI, 0, false);
          hctx.stroke();
        }
      }
    }
  } else if (ftype === 'wallpaper_botanical') {
    normalStrength = 0.7;
    defaultScaleM = 1.0;
    const leafDark = accRgb;
    const leafLight = mixRgb(baseRgb, accRgb, 0.52);
    // Tileable botanical fronds
    const stems = 4;
    for (let s = 0; s < stems; s++) {
      const sx = ((s + 0.5) / stems) * size;
      ctx.strokeStyle = rgbStr(leafDark, 0.72);
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let y = 0; y <= size; y += 16) {
        const x = sx + Math.sin((y / size) * Math.PI * 2 + s * 1.4) * 26;
        if (y === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      for (let k = 0; k < 10; k++) {
        const y = ((k + 0.5) / 10) * size;
        const x = sx + Math.sin((y / size) * Math.PI * 2 + s * 1.4) * 26;
        const side = k % 2 === 0 ? 1 : -1;
        for (const oy of [-size, 0, size]) {
          ctx.save();
          ctx.translate(x, y + oy);
          ctx.rotate(side * 0.65);
          ctx.fillStyle = rgbStr(k % 3 === 0 ? leafLight : leafDark, 0.78);
          ctx.beginPath();
          ctx.ellipse(side * 22, 0, 26, 10, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();

          hctx.save();
          hctx.translate(x, y + oy);
          hctx.rotate(side * 0.65);
          hctx.fillStyle = 'rgba(170,170,170,0.6)';
          hctx.beginPath();
          hctx.ellipse(side * 22, 0, 26, 10, 0, 0, Math.PI * 2);
          hctx.fill();
          hctx.restore();
        }
      }
    }
  } else if (ftype === 'wallpaper_grasscloth') {
    normalStrength = 1.35;
    defaultScaleM = 0.85;
    const strandA = mixRgb(baseRgb, accRgb, 0.25);
    const strandB = mixRgb(baseRgb, [255, 252, 246], 0.14);
    for (let y = 0; y < size; y += 2) {
      const v = hash2D(y, 91);
      ctx.fillStyle = rgbStr(v > 0.5 ? strandA : strandB, 0.28 + v * 0.25);
      ctx.fillRect(0, y, size, 1.5);
      const hv = Math.round(108 + v * 42);
      hctx.fillStyle = `rgb(${hv},${hv},${hv})`;
      hctx.fillRect(0, y, size, 2);
    }
    // Subtle vertical weave binder threads
    for (let x = 0; x < size; x += 12) {
      ctx.fillStyle = rgbStr(strandA, 0.12);
      ctx.fillRect(x, 0, 1, size);
    }
  } else if (ftype === 'wallpaper_damask') {
    normalStrength = 1.0;
    defaultScaleM = 0.95;
    const motif = accRgb;
    const pts = [
      [size * 0.25, size * 0.25],
      [size * 0.75, size * 0.75],
    ];
    for (const [cx, cy] of pts) {
      for (const ox of [-size, 0, size]) {
        for (const oy of [-size, 0, size]) {
          const px = cx + ox;
          const py = cy + oy;
          if (px < -140 || px > size + 140 || py < -140 || py > size + 140) continue;
          ctx.fillStyle = rgbStr(motif, 0.72);
          hctx.fillStyle = '#c4c4c4';
          for (let a = 0; a < 8; a++) {
            const ang = (a / 8) * Math.PI * 2;
            ctx.save();
            ctx.translate(px, py);
            ctx.rotate(ang);
            ctx.beginPath();
            ctx.ellipse(38, 0, 32, 14, 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            hctx.save();
            hctx.translate(px, py);
            hctx.rotate(ang);
            hctx.beginPath();
            hctx.ellipse(38, 0, 32, 14, 0, 0, Math.PI * 2);
            hctx.fill();
            hctx.restore();
          }
          ctx.beginPath();
          ctx.arc(px, py, 20, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  } else if (ftype === 'wallpaper_terrazzo') {
    normalStrength = 0.6;
    defaultScaleM = 0.9;
    const palette = [
      accRgb,
      mixRgb(baseRgb, accRgb, 0.45),
      mixRgb(accRgb, [215, 175, 130], 0.45),
      mixRgb(baseRgb, [60, 62, 66], 0.32),
    ];
    for (let i = 0; i < 240; i++) {
      const cx = hash2D(i, 5) * size;
      const cy = hash2D(i, 13) * size;
      const r = 5 + hash2D(i, 21) * 18;
      const sides = 4 + Math.floor(hash2D(i, 37) * 4);
      const col = palette[i % palette.length];
      for (const ox of [-size, 0, size]) {
        for (const oy of [-size, 0, size]) {
          if (cx + ox + r < 0 || cx + ox - r > size || cy + oy + r < 0 || cy + oy - r > size) continue;
          ctx.fillStyle = rgbStr(col, 0.85);
          ctx.beginPath();
          for (let s = 0; s < sides; s++) {
            const ang = (s / sides) * Math.PI * 2 + hash2D(i * 11 + s, 7) * 0.7;
            const rr = r * (0.65 + hash2D(i * 13 + s, 19) * 0.5);
            const vx = cx + ox + Math.cos(ang) * rr;
            const vy = cy + oy + Math.sin(ang) * rr;
            if (s === 0) ctx.moveTo(vx, vy);
            else ctx.lineTo(vx, vy);
          }
          ctx.closePath();
          ctx.fill();
        }
      }
    }
  }

  return {
    map: wrapCanvasColorTexture(colCanvas),
    normalMap: heightCanvasToNormalTexture(hCanvas, normalStrength),
    defaultScaleM,
  };
}

/**
 * Build a planar metric wall-finish cladding mesh for one room's wall segment (`W0`, `W1`, ...)
 * with exact door & window cutouts and real-world metric UVs (1 UV unit = 1 meter).
 */
function buildWallCladdingGeometry(wallGeom, mirrorAlongWall = false) {
  const [x0, y0] = wallGeom.start_world;
  const [x1, y1] = wallGeom.end_world;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const L = Math.hypot(dx, dy);
  const H = Number(wallGeom.height_m || 2.8);
  if (L < 0.04 || H < 0.1) return null;

  const mapSpan = (op) => {
    const s = Number(op.offset_start_m || 0);
    const e = Number(op.offset_end_m || 0);
    return mirrorAlongWall
      ? { ...op, _a: Math.max(0, L - e), _b: Math.min(L, L - s) }
      : { ...op, _a: Math.max(0, s), _b: Math.min(L, e) };
  };
  const ops = (wallGeom.openings || []).map(mapSpan).sort((a, b) => a._a - b._a);
  const floorOps = ops.filter((o) => Number(o.sill_z_m || 0) <= 0.015);
  const holeOps = ops.filter((o) => Number(o.sill_z_m || 0) > 0.015);

  const shape = new THREE.Shape();
  shape.moveTo(0, 0);
  let cursor = 0;
  for (const op of floorOps) {
    if (op._b <= cursor + 0.01 || op._a >= L - 0.01) continue;
    const a = Math.max(cursor + 0.004, Math.min(op._a, L - 0.02));
    const b = Math.min(op._b, L - 0.004);
    if (b - a < 0.02) continue;
    const topY = Math.min(Number(op.height_m || 2.1), H - 0.03);
    if (topY <= 0.05) continue;
    shape.lineTo(a, 0);
    shape.lineTo(a, topY);
    shape.lineTo(b, topY);
    shape.lineTo(b, 0);
    cursor = b;
  }
  shape.lineTo(L, 0);
  shape.lineTo(L, H);
  shape.lineTo(0, H);
  shape.closePath();

  for (const op of holeOps) {
    const a = Math.max(0.01, Math.min(op._a, L - 0.02));
    const b = Math.max(a + 0.02, Math.min(op._b, L - 0.01));
    const yLo = Math.max(0.05, Number(op.sill_z_m || 0.9));
    const yHi = Math.min(H - 0.05, yLo + Number(op.height_m || 1.2));
    if (b - a < 0.02 || yHi - yLo < 0.05) continue;
    const hole = new THREE.Path();
    hole.moveTo(a, yLo);
    hole.lineTo(b, yLo);
    hole.lineTo(b, yHi);
    hole.lineTo(a, yHi);
    hole.closePath();
    shape.holes.push(hole);
  }

  const geo = new THREE.ShapeGeometry(shape);
  // ShapeGeometry sits in XY plane with normal +Z; compute real-world metric UVs (u=x_m, v=y_m)
  const pos = geo.attributes.position;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    uv[i * 2] = pos.getX(i);
    uv[i * 2 + 1] = pos.getY(i);
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  return geo;
}

/**
 * Fallback wall geometry synthesis directly from `ViewerScene` when a plan has no extracted
 * `room_plans/<plan_id>/<room_id>.json` yet (so interactive painting works on EVERY floorplan!).
 */
function synthesizeFallbackWallGeomsFromScene(sceneData, roomId) {
  const room = (sceneData?.rooms || []).find((r) => r.id === roomId);
  if (!room || !Array.isArray(room.coords) || room.coords.length < 3) return [];

  const coords = room.coords;
  const wallH = Number(sceneData.config?.wall_height_m || 2.8);
  const extT = Number(sceneData.config?.ext_wall_m || 0.2);
  const intT = Number(sceneData.config?.int_wall_m || 0.1);

  // Compute signed area to determine CCW orientation so inward normal points inside the room
  let area2 = 0;
  for (let i = 0; i < coords.length; i++) {
    const [ax, ay] = coords[i];
    const [bx, by] = coords[(i + 1) % coords.length];
    area2 += ax * by - bx * ay;
  }
  const ccwSign = area2 >= 0 ? 1 : -1;

  const out = [];
  for (let i = 0; i < coords.length; i++) {
    const [ax, ay] = coords[i];
    const [bx, by] = coords[(i + 1) % coords.length];
    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.hypot(dx, dy);
    if (len < 0.08) continue;
    const ux = dx / len;
    const uy = dy / len;
    const nx = -uy * ccwSign;
    const ny = ux * ccwSign;
    const midX = 0.5 * (ax + bx);
    const midY = 0.5 * (ay + by);

    // Match structural wall in sceneData.walls to get thickness & door/window cutouts
    let matchedWall = null;
    let bestDist = Infinity;
    for (const w of sceneData.walls || []) {
      if (!w.adjacent_rooms?.includes(roomId)) continue;
      // Must be parallel to this room edge
      const parallel = Math.abs(ux * w.tangent[0] + uy * w.tangent[1]);
      if (parallel < 0.9) continue;
      const dist = Math.abs((midX - w.p0[0]) * w.normal[0] + (midY - w.p0[1]) * w.normal[1]);
      if (dist > 0.14) continue;
      // Midpoint must project onto the structural wall segment (prevents matching collinear walls in L-rooms)
      const proj = (midX - w.p0[0]) * w.tangent[0] + (midY - w.p0[1]) * w.tangent[1];
      if (proj < -0.15 || proj > w.length + 0.15) continue;
      if (dist < bestDist) {
        bestDist = dist;
        matchedWall = w;
      }
    }
    if (!matchedWall) continue; // open-plan seam or balcony railing

    const inset = 0.5 * (matchedWall.thickness || (matchedWall.is_external ? extT : intT));
    const sx = ax + nx * inset;
    const sy = ay + ny * inset;
    const ex = bx + nx * inset;
    const ey = by + ny * inset;

    const ops = [];
    for (const op of matchedWall.openings || []) {
      const [ocx, ocy] = op.world_center;
      const tMid = (ocx - ax) * ux + (ocy - ay) * uy;
      const oStart = tMid - 0.5 * op.width;
      const oEnd = tMid + 0.5 * op.width;
      if (oEnd <= 0.02 || oStart >= len - 0.02) continue;
      ops.push({
        id: op.id,
        type: op.type,
        offset_start_m: Math.max(0, oStart),
        offset_end_m: Math.min(len, oEnd),
        sill_z_m: Number(op.sill_z || 0),
        height_m: Number(op.height || 2.1),
      });
    }

    out.push({
      wall_id: `W${out.length}`,
      kind: matchedWall.is_external ? 'exterior_wall' : 'interior_wall',
      side: '',
      length_m: len,
      start_world: [sx, sy],
      end_world: [ex, ey],
      inward_normal: [nx, ny],
      height_m: wallH,
      openings: ops,
    });
  }
  return out;
}

/**
 * Return the active interior wall geometry list (`W0`, `W1`, ...) for a room, falling back
 * to scene-synthesized geometries when `<room_id>.json` metadata is absent or structural walls were edited.
 */
export function getRoomWallGeometries(sceneData, roomWallGeometries, roomId) {
  const pre = roomWallGeometries?.[roomId];
  if (Array.isArray(pre) && pre.length > 0) return pre;
  return synthesizeFallbackWallGeomsFromScene(sceneData, roomId);
}

/**
 * Match a clicked structural `ViewerScene` wall (`wall_k`) to the closest interior `wall_id` (`W0`, `W1`, ...)
 * belonging to `roomId`, or `null` if none matches.
 */
export function matchRoomWallIdForStructuralWall(sceneData, roomWallGeometries, roomId, structuralWall) {
  if (!structuralWall || !roomId) return null;
  const wallGeoms = getRoomWallGeometries(sceneData, roomWallGeometries, roomId);
  if (!wallGeoms.length) return null;
  const [wtX, wtY] = structuralWall.tangent || [1, 0];
  const [wnX, wnY] = structuralWall.normal || [0, 1];
  const [wp0X, wp0Y] = structuralWall.p0 || [0, 0];
  const wLen = Number(structuralWall.length || 0);

  let bestId = null;
  let bestScore = Infinity;
  for (const wg of wallGeoms) {
    const [x0, y0] = wg.start_world;
    const [x1, y1] = wg.end_world;
    const dx = x1 - x0;
    const dy = y1 - y0;
    const L = Math.hypot(dx, dy);
    if (L < 0.05) continue;
    const parallel = Math.abs((dx / L) * wtX + (dy / L) * wtY);
    if (parallel < 0.85) continue;
    const mx = 0.5 * (x0 + x1);
    const my = 0.5 * (y0 + y1);
    const perpDist = Math.abs((mx - wp0X) * wnX + (my - wp0Y) * wnY);
    if (perpDist > 0.25) continue;
    const proj = (mx - wp0X) * wtX + (my - wp0Y) * wtY;
    if (proj < -0.2 || proj > wLen + 0.2) continue;
    if (perpDist < bestScore) {
      bestScore = perpDist;
      bestId = wg.wall_id;
    }
  }
  return bestId;
}

export class SurfaceFinishManager {
  constructor(scene, { onVisualDirty } = {}) {
    this.scene = scene;
    this.onVisualDirty = onVisualDirty || (() => {});

    this.root = new THREE.Group();
    this.root.name = 'SurfaceFinishesRoot';
    this.scene.add(this.root);

    this.imageLoader = new THREE.ImageLoader();
    this._procCache = new Map(); // key -> { map, normalMap, defaultScaleM }
    this._acgImageCache = new Map(); // url -> { image: HTMLImageElement|null, loaded: boolean, waiters: Set<Function> }
    this._claddingMeshes = [];
    this._ownedMaterials = [];
    this._ownedClonedTextures = [];
    this._activeWaiters = []; // Array<{ entry, fn }> cancelled on _clearCladding()
    this._visible = true;
  }

  setVisible(flag) {
    this._visible = Boolean(flag);
    this.root.visible = this._visible;
    this.onVisualDirty(false);
  }

  _clearCladding() {
    for (const w of this._activeWaiters) {
      w.entry.waiters.delete(w.fn);
    }
    this._activeWaiters = [];
    while (this.root.children.length > 0) {
      const ch = this.root.children.pop();
      if (ch.geometry) ch.geometry.dispose();
    }
    for (const t of this._ownedClonedTextures) {
      t.dispose();
    }
    this._ownedClonedTextures = [];
    for (const m of this._ownedMaterials) {
      m.dispose();
    }
    this._ownedMaterials = [];
    this._claddingMeshes = [];
  }

  _loadImageCached(url, onReady) {
    let entry = this._acgImageCache.get(url);
    if (!entry) {
      entry = { image: null, loaded: false, failed: false, waiters: new Set() };
      this._acgImageCache.set(url, entry);
      this.imageLoader.load(
        url,
        (img) => {
          entry.image = img;
          entry.loaded = true;
          const callbacks = Array.from(entry.waiters);
          entry.waiters.clear();
          for (const fn of callbacks) fn(img);
        },
        undefined,
        () => {
          entry.failed = true;
          entry.waiters.clear();
        }
      );
    }
    if (entry.loaded && entry.image) {
      onReady(entry.image);
      return;
    }
    if (!entry.failed) {
      entry.waiters.add(onReady);
      this._activeWaiters.push({ entry, fn: onReady });
    }
  }

  _makeTextureFromLoadedImage(img, { isColor = true, repX = 1, repY = 1, rotRad = 0 } = {}) {
    const tex = new THREE.Texture(img);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repX, repY);
    tex.rotation = rotRad;
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    this._ownedClonedTextures.push(tex);
    return tex;
  }

  _cloneTexWithRepeat(baseTex, repX, repY, rotRad = 0) {
    if (!baseTex || !baseTex.image) return null;
    const t = baseTex.clone();
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repX, repY);
    t.rotation = rotRad;
    t.needsUpdate = true;
    this._ownedClonedTextures.push(t);
    return t;
  }

  _buildMaterialForFinish(spec, { polygonOffset = false, doubleSide = false } = {}) {
    if (!spec || typeof spec !== 'object') return null;

    if (spec.source === 'procedural') {
      const ftype = String(spec.finish_type || 'paint');
      const color = String(spec.color || '#EAE4DA').toUpperCase();
      const accent = spec.accent_color ? String(spec.accent_color).toUpperCase() : '';
      const cacheKey = `${ftype}|${color}|${accent}`;
      let texSet = this._procCache.get(cacheKey);
      if (!texSet) {
        texSet = generateProceduralTextureSet(spec);
        this._procCache.set(cacheKey, texSet);
      }

      const scaleM = Number(spec.tile_scale_m) > 0 ? Number(spec.tile_scale_m) : texSet.defaultScaleM;
      const rep = 1.0 / Math.max(0.15, scaleM);
      const map = this._cloneTexWithRepeat(texSet.map, rep, rep);
      const normalMap = this._cloneTexWithRepeat(texSet.normalMap, rep, rep);
      const rough =
        typeof spec.roughness === 'number'
          ? spec.roughness
          : SHEEN_ROUGHNESS[spec.sheen || 'matte'] ?? 0.88;

      const mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map,
        normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughness: rough,
        metalness: 0.02,
        envMapIntensity: 0.55,
        side: doubleSide ? THREE.DoubleSide : THREE.FrontSide,
        polygonOffset,
        polygonOffsetFactor: polygonOffset ? -1 : 0,
        polygonOffsetUnits: polygonOffset ? -1 : 0,
      });
      this._ownedMaterials.push(mat);
      return mat;
    }

    if (spec.source === 'ambientcg') {
      const rm = spec.resolved_material;
      const assetId = rm?.source_asset_id || String(spec.material_id || '').split(':').pop();
      const maps = rm?.maps || {};
      const tileW = Number(spec.tile_scale_m) > 0 ? Number(spec.tile_scale_m) : Number(rm?.tile_width_m || 1.2);
      const tileH = Number(spec.tile_scale_m) > 0 ? Number(spec.tile_scale_m) : Number(rm?.tile_height_m || tileW);
      const repX = 1.0 / Math.max(0.15, tileW);
      const repY = 1.0 / Math.max(0.15, tileH);
      const rotRad = THREE.MathUtils.degToRad(Number(spec.rotation_deg || 0));

      const texUrl = (slot) => {
        const rel = maps[slot];
        if (!rel || !assetId) return null;
        const fname = String(rel).split('/').pop();
        return `/api/surface-texture/${encodeURIComponent(assetId)}/${encodeURIComponent(fname)}`;
      };

      const colUrl = texUrl('color');
      const normUrl = texUrl('normal');
      const roughUrl = texUrl('roughness');
      const metUrl = texUrl('metalness');

      const tintColor = spec.tint ? new THREE.Color(spec.tint) : new THREE.Color(0xffffff);
      const fallbackColor = rm?.color_hex
        ? new THREE.Color(rm.color_hex).multiply(tintColor)
        : tintColor.clone();
      const roughScale = typeof spec.roughness_scale === 'number' ? spec.roughness_scale : 1.0;

      const mat = new THREE.MeshStandardMaterial({
        color: fallbackColor,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughness: Math.min(1.0, Math.max(0.1, 0.78 * roughScale)),
        metalness: 0.04,
        envMapIntensity: 0.72,
        side: doubleSide ? THREE.DoubleSide : THREE.FrontSide,
        polygonOffset,
        polygonOffsetFactor: polygonOffset ? -1 : 0,
        polygonOffsetUnits: polygonOffset ? -1 : 0,
      });
      this._ownedMaterials.push(mat);

      const attachSlot = (url, slot, isColor) => {
        if (!url) return;
        this._loadImageCached(url, (img) => {
          if (!this._ownedMaterials.includes(mat)) return;
          const tex = this._makeTextureFromLoadedImage(img, { isColor, repX, repY, rotRad });
          mat[slot] = tex;
          if (slot === 'map') {
            mat.color.copy(tintColor);
          } else if (slot === 'roughnessMap') {
            mat.roughness = Math.min(1.0, Math.max(0.1, roughScale));
          } else if (slot === 'metalnessMap') {
            mat.metalness = 0.9;
          }
          mat.needsUpdate = true;
          this.onVisualDirty(false);
        });
      };

      attachSlot(colUrl, 'map', true);
      attachSlot(normUrl, 'normalMap', false);
      attachSlot(roughUrl, 'roughnessMap', false);
      attachSlot(metUrl, 'metalnessMap', false);

      return mat;
    }

    return null;
  }

  /**
   * Apply all room wall, floor, and ceiling finishes onto the active 3D scene.
   */
  applyFinishes({ sceneData, builtRefs, surfaceFinishes, roomWallGeometries, materialMode = 'realistic' }) {
    this._clearCladding();
    if (!sceneData || !builtRefs || !surfaceFinishes || typeof surfaceFinishes !== 'object') {
      this.onVisualDirty(false);
      return;
    }

    const isPlanMode = materialMode === 'plan';

    for (const [roomId, finBlock] of Object.entries(surfaceFinishes)) {
      if (!finBlock || typeof finBlock !== 'object') continue;

      // 1. Custom Floor Finish (applied in Realistic PBR mode, preserving GI lightmap if active)
      if (!isPlanMode && finBlock.floor && builtRefs.roomMeshes?.has(roomId)) {
        const floorMesh = builtRefs.roomMeshes.get(roomId);
        const floorMat = this._buildMaterialForFinish(finBlock.floor, { polygonOffset: false, doubleSide: false });
        if (floorMesh && floorMat) {
          if (floorMesh.material?.lightMap) {
            floorMat.lightMap = floorMesh.material.lightMap;
            floorMat.lightMapIntensity = floorMesh.material.lightMapIntensity;
          }
          floorMesh.material = floorMat;
        }
      }

      // 2. Custom Ceiling Finish
      if (finBlock.ceiling && builtRefs.roofGroup) {
        const ceilMat = this._buildMaterialForFinish(finBlock.ceiling, { polygonOffset: false, doubleSide: false });
        if (ceilMat) {
          builtRefs.roofGroup.traverse((node) => {
            if (node.isMesh && node.userData?.kind === 'ceiling' && node.userData?.roomId === roomId) {
              if (node.material?.lightMap) {
                ceilMat.lightMap = node.material.lightMap;
                ceilMat.lightMapIntensity = node.material.lightMapIntensity;
              }
              node.material = ceilMat;
            }
          });
        }
      }

      // 3. Per-Room Interior Wall Finishes (default + per-wall_id accent overrides)
      const wallsObj = finBlock.walls;
      if (!wallsObj || (!wallsObj.default && !wallsObj.overrides)) continue;

      const wallGeoms = getRoomWallGeometries(sceneData, roomWallGeometries, roomId);

      for (const wg of wallGeoms) {
        const spec = wallsObj.overrides?.[wg.wall_id] || wallsObj.default;
        if (!spec) continue;

        const [x0, y0] = wg.start_world;
        const [x1, y1] = wg.end_world;
        const [nx, ny] = wg.inward_normal;
        const dx = x1 - x0;
        const dy = y1 - y0;
        const angle = Math.atan2(dy, dx);
        // Check if ShapeGeometry's +Z normal faces inward (nx, -ny) or needs reversal along wall
        const localZ_x = Math.sin(angle);
        const localZ_z = Math.cos(angle);
        const needsMirror = localZ_x * nx + localZ_z * -ny < 0;

        const geo = buildWallCladdingGeometry(wg, needsMirror);
        if (!geo) continue;

        const mat = this._buildMaterialForFinish(spec, { polygonOffset: true, doubleSide: false });
        if (!mat) {
          geo.dispose();
          continue;
        }

        const mesh = new THREE.Mesh(geo, mat);
        // Offset 4 mm inward into the room so cladding sits cleanly in front of the structural wall face
        const eps = 0.004;
        if (needsMirror) {
          mesh.position.set(x1 + nx * eps, 0.0, -(y1 + ny * eps));
          mesh.rotation.y = angle + Math.PI;
        } else {
          mesh.position.set(x0 + nx * eps, 0.0, -(y0 + ny * eps));
          mesh.rotation.y = angle;
        }
        mesh.receiveShadow = true;
        mesh.castShadow = false;
        mesh.userData = { kind: 'wall-finish', roomId, wallId: wg.wall_id };
        this.root.add(mesh);
        this._claddingMeshes.push(mesh);
      }
    }

    this.root.visible = this._visible && !isPlanMode;
    this.onVisualDirty(false);
  }
}
