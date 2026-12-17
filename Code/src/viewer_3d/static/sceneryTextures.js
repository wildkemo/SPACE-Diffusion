import * as THREE from 'three';

/**
 * 100% offline procedural PBR texture suite for the refined 5th-floor Urban Parkside scenery:
 *  - Botanical 512x512 oak/linden leaf-cluster alpha + normal cards (zero sphere trees!)
 *  - Feathery 256x512 Mediterranean cypress frond alpha + normal cards (zero cone trees!)
 *  - 256x256 furrowed tree bark albedo + normal maps
 *  - 512x512 normal-mapped architectural masonry/stone/glass facades (albedo + normal + roughness + emissive)
 *  - 512x512 multi-octave fBM water ripple normal map
 *  - 512x512 organic meadow detail, 256x256 textured asphalt, 128x128 soft ground AO shadow & lamp glow
 */

export function makeSeededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

function makePow2Grid(pX, pY, seed) {
  const rand = makeSeededRand(seed);
  const grid = new Float32Array(pX * pY);
  for (let i = 0; i < grid.length; i++) grid[i] = rand();
  return { grid, pX, pY, maskX: pX - 1, maskY: pY - 1 };
}

function samplePow2(g, u, v) {
  const gx = u * g.pX;
  const gy = v * g.pY;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const x0 = ix & g.maskX;
  const y0 = iy & g.maskY;
  const x1 = (x0 + 1) & g.maskX;
  const y1 = (y0 + 1) & g.maskY;
  const fx = gx - ix;
  const fy = gy - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const r0 = y0 * g.pX;
  const r1 = y1 * g.pX;
  const n00 = g.grid[r0 + x0];
  const n10 = g.grid[r0 + x1];
  const n01 = g.grid[r1 + x0];
  const n11 = g.grid[r1 + x1];
  return n00 + (n10 - n00) * sx + (n01 + (n11 - n01) * sx - (n00 + (n10 - n00) * sx)) * sy;
}

function makePow2FBM(basePX, basePY, octaves, seed) {
  const layers = [];
  let amp = 0.5;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    layers.push({ g: makePow2Grid(basePX << o, basePY << o, seed + o * 7919), amp });
    norm += amp;
    amp *= 0.5;
  }
  const invNorm = 1 / norm;
  return (u, v) => {
    let sum = 0;
    for (let i = 0; i < layers.length; i++) {
      sum += samplePow2(layers[i].g, u, v) * layers[i].amp;
    }
    return sum * invNorm;
  };
}

function heightFieldToNormalTexture(
  height,
  width,
  heightPx,
  strength = 1.0,
  { repeatX = 1, repeatY = 1, wrap = true, flipY = false } = {}
) {
  const data = new Uint8ClampedArray(width * heightPx * 4);
  const maskX = width - 1;
  const maskY = heightPx - 1;
  const pow2X = (width & maskX) === 0;
  const pow2Y = (heightPx & maskY) === 0;

  for (let y = 0; y < heightPx; y++) {
    const yD = wrap ? (pow2Y ? (y - 1) & maskY : (y - 1 + heightPx) % heightPx) : Math.max(0, y - 1);
    const yU = wrap ? (pow2Y ? (y + 1) & maskY : (y + 1) % heightPx) : Math.min(heightPx - 1, y + 1);
    const row = y * width;
    const rowD = yD * width;
    const rowU = yU * width;
    for (let x = 0; x < width; x++) {
      const xL = wrap ? (pow2X ? (x - 1) & maskX : (x - 1 + width) % width) : Math.max(0, x - 1);
      const xR = wrap ? (pow2X ? (x + 1) & maskX : (x + 1) % width) : Math.min(width - 1, x + 1);
      const nx = (height[row + xL] - height[row + xR]) * strength;
      // When flipY=true (paired with CanvasTexture where row 0 is top/+V), +Y tangent points toward smaller y (rowD)
      const ny = (flipY ? height[rowU + x] - height[rowD + x] : height[rowD + x] - height[rowU + x]) * strength;
      const inv = 1.0 / Math.sqrt(nx * nx + ny * ny + 1.0);
      const idx = (row + x) * 4;
      data[idx] = clampByte((nx * inv * 0.5 + 0.5) * 255);
      data[idx + 1] = clampByte((ny * inv * 0.5 + 0.5) * 255);
      data[idx + 2] = clampByte((inv * 0.5 + 0.5) * 255);
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, width, heightPx, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.colorSpace = THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 4;
  tex.flipY = flipY;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Botanical 512x512 oak/linden leaf-cluster alpha-cutout card + normal map.
 * Neutral warm-white tinted leaf luminance so per-instance `instanceColor` modulates species
 * naturally from sunlit olive & park oak to warm autumn-gold!
 */
export function createOakLeafCardSet() {
  const size = 512;
  const rand = makeSeededRand(104729);
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, size, size);

  // 1. Subtle woody twig skeleton radiating from center-bottom
  ctx.strokeStyle = 'rgba(72, 54, 38, 0.92)';
  ctx.lineCap = 'round';
  const twigs = [
    [256, 462, 256, 130, 8],
    [256, 360, 132, 226, 5],
    [256, 345, 382, 212, 5],
    [256, 260, 152, 138, 4],
    [256, 255, 368, 132, 4],
    [256, 395, 165, 340, 4],
    [256, 390, 355, 336, 4],
  ];
  for (const [x0, y0, x1, y1, lw] of twigs) {
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo((x0 + x1) * 0.5 + (rand() - 0.5) * 26, (y0 + y1) * 0.5, x1, y1);
    ctx.stroke();
  }

  // 2. Paint ~195 overlapping botanical leaves in an airy organic silhouette (dark inner core -> bright outer tips)
  const leafCount = 195;
  const leaves = [];
  for (let i = 0; i < leafCount; i++) {
    const ang = rand() * Math.PI * 2;
    const rad = Math.pow(rand(), 0.62) * 194;
    const cx = 256 + Math.cos(ang) * rad * (0.94 + rand() * 0.16);
    const cy = 250 + Math.sin(ang) * rad * (0.92 + rand() * 0.16);
    if (cx < 28 || cx > size - 28 || cy < 24 || cy > size - 30) continue;
    const distNorm = Math.min(1, Math.hypot(cx - 256, cy - 250) / 198);
    const rot = Math.atan2(cy - 275, cx - 256) + (rand() - 0.5) * 1.15;
    const len = 24 + rand() * 24 * (1.05 - distNorm * 0.25);
    const wid = len * (0.44 + rand() * 0.18);
    leaves.push({ cx, cy, rot, len, wid, distNorm, shade: rand() });
  }
  // Painter's order: inner shadowed leaves first, bright outer crown leaves on top
  leaves.sort((a, b) => a.distNorm - b.distNorm);

  for (const lf of leaves) {
    ctx.save();
    ctx.translate(lf.cx, lf.cy);
    ctx.rotate(lf.rot);

    // Subtle luminance gradient (brighter toward outer sunlit crown tips; neutral green-white for instanceColor tinting)
    const lum = 148 + lf.distNorm * 72 + (lf.shade - 0.5) * 34;
    const r = clampByte(lum * 0.90);
    const g = clampByte(lum * 1.04);
    const b = clampByte(lum * 0.80);
    const rTip = clampByte(r * 1.16);
    const gTip = clampByte(g * 1.14);
    const bTip = clampByte(b * 1.02);

    const grad = ctx.createLinearGradient(-lf.len * 0.5, 0, lf.len * 0.5, 0);
    grad.addColorStop(0, `rgb(${clampByte(r * 0.72)},${clampByte(g * 0.76)},${clampByte(b * 0.72)})`);
    grad.addColorStop(0.55, `rgb(${r},${g},${b})`);
    grad.addColorStop(1, `rgb(${rTip},${gTip},${bTip})`);

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(-lf.len * 0.5, 0);
    ctx.bezierCurveTo(-lf.len * 0.18, -lf.wid * 0.95, lf.len * 0.22, -lf.wid * 0.85, lf.len * 0.54, 0);
    ctx.bezierCurveTo(lf.len * 0.22, lf.wid * 0.85, -lf.len * 0.18, lf.wid * 0.95, -lf.len * 0.5, 0);
    ctx.closePath();
    ctx.fill();

    // Delicate leaf midrib vein
    ctx.strokeStyle = `rgba(${clampByte(r * 1.18)},${clampByte(g * 1.2)},${clampByte(b * 1.05)},0.38)`;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(-lf.len * 0.42, 0);
    ctx.lineTo(lf.len * 0.44, 0);
    ctx.stroke();

    ctx.restore();
  }

  // Derive subtle organic leaf-relief normal map from luminance + alpha
  const img = ctx.getImageData(0, 0, size, size).data;
  const height = new Float32Array(size * size);
  for (let i = 0, p = 0; i < img.length; i += 4, p++) {
    const alpha = img[i + 3] / 255;
    const lum = (img[i] * 0.3 + img[i + 1] * 0.59 + img[i + 2] * 0.11) / 255;
    height[p] = alpha * (0.35 + lum * 0.65);
  }

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  map.needsUpdate = true;

  const normalMap = heightFieldToNormalTexture(height, size, size, 1.35, { wrap: false, flipY: true });
  return { map, normalMap };
}

/**
 * Feathery 256x512 Mediterranean Italian cypress frond card (alpha-cutout + normal map).
 */
export function createCypressFrondSet() {
  const w = 256;
  const h = 512;
  const rand = makeSeededRand(224737);
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  // Central woody stem visible only at the base
  ctx.strokeStyle = '#3f2f23';
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(w * 0.5, h - 4);
  ctx.lineTo(w * 0.5, h * 0.78);
  ctx.stroke();

  // Layered feathery cypress needle tufts tapering organically to a soft spire tip
  for (let i = 0; i < 240; i++) {
    const t = rand(); // 0 = top spire, 1 = lower foliage skirt
    const y = 26 + t * (h - 76);
    // Flame-shaped Italian cypress profile (widest around 72% down, narrow graceful tip)
    const maxHalfW = Math.sin(Math.pow(t, 0.72) * Math.PI) * 74 + (1 - t) * 6;
    const x = w * 0.5 + (rand() - 0.5) * 2 * maxHalfW * 0.92;
    const side = x >= w * 0.5 ? 1 : -1;
    const sprigLen = 18 + rand() * 26 * (0.45 + 0.55 * Math.sin(t * Math.PI));
    const sprigW = 7 + rand() * 8;
    const ang = -Math.PI * 0.5 + side * (0.22 + rand() * 0.42);

    const outerFactor = Math.min(1, Math.abs(x - w * 0.5) / Math.max(maxHalfW, 8));
    const shade = 0.72 + outerFactor * 0.34 + (1 - t) * 0.18 + (rand() - 0.5) * 0.14;
    const r = clampByte(56 * shade);
    const g = clampByte(96 * shade);
    const b = clampByte(58 * shade);

    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(ang);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.beginPath();
    ctx.ellipse(0, 0, sprigLen * 0.55, sprigW * 0.55, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  const img = ctx.getImageData(0, 0, w, h).data;
  const height = new Float32Array(w * h);
  for (let i = 0, p = 0; i < img.length; i += 4, p++) {
    height[p] = (img[i + 3] / 255) * (0.35 + (img[i + 1] / 255) * 0.65);
  }

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  map.needsUpdate = true;

  const normalMap = heightFieldToNormalTexture(height, w, h, 1.2, { wrap: false, flipY: true });
  return { map, normalMap };
}

/**
 * Tileable 256x256 vertical furrowed tree bark albedo + normal maps.
 */
export function createBarkTextureSet() {
  const size = 256;
  const furrowFBM = makePow2FBM(16, 4, 4, 3319);
  const fineFBM = makePow2FBM(32, 16, 3, 4421);

  const albedo = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);
  const inv = 1 / size;

  for (let y = 0; y < size; y++) {
    const v = y * inv;
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * inv;
      const f = furrowFBM(u, v);
      const fine = fineFBM(u, v) - 0.5;
      // Sharp dark fissures between warm gray-brown bark ridges
      const ridge = Math.pow(Math.max(0, f), 0.72);
      height[row + x] = ridge * 0.85 + fine * 0.15;
      const idx = (row + x) * 4;
      albedo[idx] = clampByte(56 + ridge * 58 + fine * 14);
      albedo[idx + 1] = clampByte(44 + ridge * 46 + fine * 12);
      albedo[idx + 2] = clampByte(35 + ridge * 36 + fine * 10);
      albedo[idx + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(albedo, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(1.5, 2.5);
  map.colorSpace = THREE.SRGBColorSpace;
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;

  const normalMap = heightFieldToNormalTexture(height, size, size, 2.0, { repeatX: 1.5, repeatY: 2.5 });
  return { map, normalMap };
}

/**
 * Smooth 3x3 box blur on a Float32 heightfield so architectural bevels produce clean,
 * anti-aliased normal maps with zero harsh 1-pixel stair-step artifacts.
 */
function smoothHeightField(src, width, heightPx) {
  const dst = new Float32Array(src.length);
  const maskX = width - 1;
  const maskY = heightPx - 1;
  for (let y = 0; y < heightPx; y++) {
    const y0 = (y - 1) & maskY;
    const y2 = (y + 1) & maskY;
    const r0 = y0 * width;
    const r1 = y * width;
    const r2 = y2 * width;
    for (let x = 0; x < width; x++) {
      const x0 = (x - 1) & maskX;
      const x2 = (x + 1) & maskX;
      dst[r1 + x] =
        (src[r0 + x0] + src[r0 + x] * 2 + src[r0 + x2] +
          src[r1 + x0] * 2 + src[r1 + x] * 4 + src[r1 + x2] * 2 +
          src[r2 + x0] + src[r2 + x] * 2 + src[r2 + x2]) *
        (1 / 16);
    }
  }
  return dst;
}

/**
 * Generates crisp 1024x1024 (8 bays x 4 stories = 25.6m x 13.6m world metric) architectural PBR facade maps:
 *   albedo + smooth beveled normalMap + roughnessMap (matte masonry vs glossy glass)
 *   + realistic night-only emissiveMap (varied warm interior lighting, dark mullions, zero daytime muddiness).
 */
export function createArchitecturalFacadeSet(style, seed) {
  const size = 1024;
  const cols = 8; // 8 architectural bays (3.2m per bay -> 25.6m non-repeating width!)
  const rows = 4; // 4 stories (3.4m per story -> 13.6m height!)
  const cellW = size / cols; // 128px per bay
  const cellH = size / rows; // 256px per story
  const rand = makeSeededRand(seed);

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext('2d');

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');

  const emitCanvas = document.createElement('canvas');
  emitCanvas.width = size;
  emitCanvas.height = size;
  const eCtx = emitCanvas.getContext('2d');

  const height = new Float32Array(size * size);
  height.fill(0.65);

  const fillHeightRect = (x0, y0, w, h, val) => {
    const ix0 = Math.max(0, Math.floor(x0));
    const iy0 = Math.max(0, Math.floor(y0));
    const ix1 = Math.min(size, Math.ceil(x0 + w));
    const iy1 = Math.min(size, Math.ceil(y0 + h));
    for (let y = iy0; y < iy1; y++) {
      const rOff = y * size;
      for (let x = ix0; x < ix1; x++) height[rOff + x] = val;
    }
  };

  // Base architectural wall tone & matte stone/brick roughness
  aCtx.fillStyle = style.wall;
  aCtx.fillRect(0, 0, size, size);
  rCtx.fillStyle = '#e4e4e4'; // ~0.89 matte masonry
  rCtx.fillRect(0, 0, size, size);
  eCtx.fillStyle = '#000000';
  eCtx.fillRect(0, 0, size, size);

  // Subtle architectural cladding coursing (brick or limestone ashlar panels)
  if (style.pattern === 'brick') {
    const bh = 10;
    const bw = 28;
    for (let y = 0; y < size; y += bh) {
      const off = ((y / bh) % 2) * (bw * 0.5);
      for (let x = -bw; x < size; x += bw) {
        const shade = (rand() - 0.5) * 16;
        aCtx.fillStyle = shade > 0 ? `rgba(255,244,230,${shade / 240})` : `rgba(20,14,10,${-shade / 220})`;
        aCtx.fillRect(x + off + 1, y + 1, bw - 2, bh - 2);
      }
      aCtx.fillStyle = 'rgba(220,212,200,0.16)';
      aCtx.fillRect(0, y, size, 1.5);
      fillHeightRect(0, y, size, 1.5, 0.58);
    }
  } else {
    const panelH = 32;
    const panelW = 64;
    for (let y = 0; y < size; y += panelH) {
      for (let x = 0; x < size; x += panelW) {
        const delta = (rand() - 0.5) * 12;
        aCtx.fillStyle = delta > 0 ? `rgba(255,252,246,${delta / 230})` : `rgba(20,22,26,${-delta / 230})`;
        aCtx.fillRect(x + 1, y + 1, panelW - 2, panelH - 2);
        fillHeightRect(x, y, 2, panelH, 0.60);
      }
      aCtx.fillStyle = 'rgba(0,0,0,0.08)';
      aCtx.fillRect(0, y, size, 1.5);
      fillHeightRect(0, y, size, 1.5, 0.59);
    }
  }

  for (let r = 0; r < rows; r++) {
    const y0 = r * cellH;
    // Clean horizontal floor-slab stringcourse molding + soft underside AO shadow
    aCtx.fillStyle = style.ledge;
    aCtx.fillRect(0, y0, size, 14);
    aCtx.fillStyle = 'rgba(255,255,255,0.14)';
    aCtx.fillRect(0, y0, size, 3);
    aCtx.fillStyle = 'rgba(18,20,26,0.24)';
    aCtx.fillRect(0, y0 + 14, size, 5);
    fillHeightRect(0, y0, size, 14, 0.84);

    // Subtle vertical pilaster seam every 2 bays for architectural rhythm
    for (let c = 0; c < cols; c++) {
      const x0 = c * cellW;
      if (c % 2 === 0) {
        aCtx.fillStyle = 'rgba(0,0,0,0.05)';
        aCtx.fillRect(x0, y0 + 14, 3, cellH - 14);
        fillHeightRect(x0, y0 + 14, 3, cellH - 14, 0.72);
      }

      const padX = style.wideWindows ? 13 : 20;
      const padTop = 34;
      const padBot = 46;
      const wx = x0 + padX;
      const wy = y0 + padTop;
      const ww = cellW - padX * 2;
      const wh = cellH - padTop - padBot;

      // Crisp recessed masonry window reveal (top lintel cast shadow deeper than sides)
      aCtx.fillStyle = 'rgba(18,21,28,0.58)';
      aCtx.fillRect(wx - 5, wy - 7, ww + 10, wh + 10);
      fillHeightRect(wx - 5, wy - 6, ww + 10, wh + 10, 0.44);

      // Slim dark architectural aluminum/bronze window frame
      aCtx.fillStyle = '#1b212a';
      aCtx.fillRect(wx - 3, wy - 3, ww + 6, wh + 6);
      fillHeightRect(wx - 3, wy - 3, ww + 6, wh + 6, 0.48);

      // Recessed glass plane
      fillHeightRect(wx, wy, ww, wh, 0.28);

      // Crisp projecting stone window sill + subtle underside shadow
      aCtx.fillStyle = style.ledge;
      aCtx.fillRect(wx - 8, wy + wh + 3, ww + 16, 9);
      aCtx.fillStyle = 'rgba(15,18,24,0.22)';
      aCtx.fillRect(wx - 7, wy + wh + 12, ww + 14, 4);
      fillHeightRect(wx - 8, wy + wh + 3, ww + 16, 9, 0.90);

      // Glossy architectural glass roughness (~0.07) so sky & sun reflect crisply by day
      rCtx.fillStyle = '#121212';
      rCtx.fillRect(wx, wy, ww, wh);

      // Deep realistic tinted architectural glazing (dark blue-charcoal interior depth)
      const gGrad = aCtx.createLinearGradient(wx, wy, wx, wy + wh);
      gGrad.addColorStop(0.0, '#2a3c50');
      gGrad.addColorStop(0.35, '#192634');
      gGrad.addColorStop(1.0, '#0e1620');
      aCtx.fillStyle = gGrad;
      aCtx.fillRect(wx, wy, ww, wh);

      // Subtle architectural blind / curtain variation behind glass
      if (rand() > 0.52) {
        const blindH = wh * (0.18 + rand() * 0.28);
        aCtx.fillStyle = 'rgba(218, 214, 204, 0.22)';
        aCtx.fillRect(wx + 2, wy + 2, ww - 4, blindH);
      }
      if (rand() > 0.58) {
        const curtW = ww * (0.18 + rand() * 0.10);
        const onLeft = rand() > 0.5;
        aCtx.fillStyle = 'rgba(212, 206, 196, 0.20)';
        aCtx.fillRect(onLeft ? wx + 2 : wx + ww - curtW - 2, wy + 2, curtW, wh - 4);
      }

      // Crisp anodized mullions (vertical center + upper transom)
      aCtx.fillStyle = '#191f28';
      aCtx.fillRect(wx + ww * 0.5 - 2, wy, 4, wh);
      aCtx.fillRect(wx, wy + wh * 0.26, ww, 3.5);
      rCtx.fillStyle = '#707070';
      rCtx.fillRect(wx + ww * 0.5 - 2, wy, 4, wh);
      rCtx.fillRect(wx, wy + wh * 0.26, ww, 3.5);
      fillHeightRect(wx + ww * 0.5 - 2, wy, 4, wh, 0.42);
      fillHeightRect(wx, wy + wh * 0.26, ww, 3.5, 0.42);

      // Realistic selective night room illumination (~42% lit, varied warm temperatures & brightness)
      // Group pairs of adjacent bays occasionally so apartments feel cohesive (2 lit living room windows together)
      const litChance = rand();
      if (litChance > 0.56) {
        const bright = 0.55 + rand() * 0.45;
        const temp = rand();
        // Warm 2700K amber / 3000K cream / occasional crisp 3600K soft white
        const cTop =
          temp < 0.52
            ? `rgba(255, 202, 126, ${bright.toFixed(2)})`
            : temp < 0.86
              ? `rgba(255, 224, 168, ${(bright * 0.92).toFixed(2)})`
              : `rgba(232, 236, 244, ${(bright * 0.72).toFixed(2)})`;
        const cMid =
          temp < 0.52
            ? `rgba(218, 146, 74, ${(bright * 0.74).toFixed(2)})`
            : temp < 0.86
              ? `rgba(206, 164, 108, ${(bright * 0.68).toFixed(2)})`
              : `rgba(176, 186, 202, ${(bright * 0.54).toFixed(2)})`;
        const cBot = `rgba(74, 48, 28, ${(bright * 0.34).toFixed(2)})`;

        const eGrad = eCtx.createLinearGradient(wx, wy, wx, wy + wh);
        eGrad.addColorStop(0.0, cTop);
        eGrad.addColorStop(0.58, cMid);
        eGrad.addColorStop(1.0, cBot);
        eCtx.fillStyle = eGrad;
        eCtx.fillRect(wx + 2, wy + 2, ww - 4, wh - 4);

        // Soft interior curtain / room-depth silhouette
        if (rand() > 0.45) {
          const onLeft = rand() > 0.5;
          const sw = ww * (0.20 + rand() * 0.14);
          eCtx.fillStyle = 'rgba(26, 16, 10, 0.48)';
          eCtx.fillRect(onLeft ? wx + 2 : wx + ww - sw - 2, wy + 2, sw, wh - 4);
        }
        // Dark window mullions strictly occlude interior glow
        eCtx.fillStyle = '#000000';
        eCtx.fillRect(wx + ww * 0.5 - 2, wy, 4, wh);
        eCtx.fillRect(wx, wy + wh * 0.26, ww, 3.5);
      }
    }
  }

  const smoothH = smoothHeightField(height, size, size);

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  const emissiveMap = new THREE.CanvasTexture(emitCanvas);
  emissiveMap.wrapS = THREE.RepeatWrapping;
  emissiveMap.wrapT = THREE.RepeatWrapping;
  emissiveMap.colorSpace = THREE.SRGBColorSpace;

  const normalMap = heightFieldToNormalTexture(smoothH, size, size, 1.35, { repeatX: 1, repeatY: 1, flipY: true });
  return { map, normalMap, roughnessMap, emissiveMap };
}

/**
 * Dedicated 512x256 ground-floor retail & residential lobby storefront facade (12.8m x 3.8m world tile):
 * tall architectural stone piers, recessed boutique display glazing, dark bronze transoms & warm evening glow.
 */
export function createGroundStorefrontSet(seed = 7721) {
  const w = 512;
  const h = 256;
  const bays = 4;
  const bayW = w / bays;
  const rand = makeSeededRand(seed);

  const aCan = document.createElement('canvas');
  aCan.width = w;
  aCan.height = h;
  const aCtx = aCan.getContext('2d');

  const rCan = document.createElement('canvas');
  rCan.width = w;
  rCan.height = h;
  const rCtx = rCan.getContext('2d');

  const eCan = document.createElement('canvas');
  eCan.width = w;
  eCan.height = h;
  const eCtx = eCan.getContext('2d');

  const height = new Float32Array(w * h);
  height.fill(0.74);

  const fillH = (x0, y0, bw, bh, val) => {
    const ix0 = Math.max(0, Math.floor(x0));
    const iy0 = Math.max(0, Math.floor(y0));
    const ix1 = Math.min(w, Math.ceil(x0 + bw));
    const iy1 = Math.min(h, Math.ceil(y0 + bh));
    for (let y = iy0; y < iy1; y++) {
      const ro = y * w;
      for (let x = ix0; x < ix1; x++) height[ro + x] = val;
    }
  };

  // Dressed charcoal-limestone ground plinth
  aCtx.fillStyle = '#3d4149';
  aCtx.fillRect(0, 0, w, h);
  rCtx.fillStyle = '#d4d4d4';
  rCtx.fillRect(0, 0, w, h);
  eCtx.fillStyle = '#000000';
  eCtx.fillRect(0, 0, w, h);

  // Top stone fascia cornice + granite street base plinth
  aCtx.fillStyle = '#52565f';
  aCtx.fillRect(0, 0, w, 28);
  fillH(0, 0, w, 28, 0.88);
  aCtx.fillStyle = '#2c3037';
  aCtx.fillRect(0, h - 18, w, 18);
  fillH(0, h - 18, w, 18, 0.84);

  for (let b = 0; b < bays; b++) {
    const x0 = b * bayW;
    const gx = x0 + 16;
    const gy = 38;
    const gw = bayW - 32;
    const gh = h - 58;

    // Deep recessed storefront bay
    aCtx.fillStyle = '#141920';
    aCtx.fillRect(gx - 3, gy - 3, gw + 6, gh + 6);
    fillH(gx, gy, gw, gh, 0.25);

    const gGrad = aCtx.createLinearGradient(gx, gy, gx, gy + gh);
    gGrad.addColorStop(0, '#2a3949');
    gGrad.addColorStop(0.5, '#19222d');
    gGrad.addColorStop(1, '#10151c');
    aCtx.fillStyle = gGrad;
    aCtx.fillRect(gx, gy, gw, gh);
    rCtx.fillStyle = '#141414';
    rCtx.fillRect(gx, gy, gw, gh);

    // Warm upscale cafe / residential lobby glow at dusk & night
    if (rand() > 0.28) {
      const eGrad = eCtx.createLinearGradient(gx, gy, gx, gy + gh);
      eGrad.addColorStop(0, 'rgba(255, 208, 138, 0.92)');
      eGrad.addColorStop(0.65, 'rgba(235, 168, 92, 0.68)');
      eGrad.addColorStop(1, 'rgba(132, 84, 42, 0.42)');
      eCtx.fillStyle = eGrad;
      eCtx.fillRect(gx + 2, gy + 2, gw - 4, gh - 4);
    }

    // Storefront vertical bronze mullions + upper transom bar
    aCtx.fillStyle = '#1b1f26';
    aCtx.fillRect(gx + gw * 0.5 - 2, gy, 4, gh);
    aCtx.fillRect(gx, gy + 32, gw, 4);
    eCtx.fillStyle = '#000000';
    eCtx.fillRect(gx + gw * 0.5 - 2, gy, 4, gh);
    eCtx.fillRect(gx, gy + 32, gw, 4);
  }

  const smoothH = smoothHeightField(height, w, h);
  const map = new THREE.CanvasTexture(aCan);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  const roughnessMap = new THREE.CanvasTexture(rCan);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  const emissiveMap = new THREE.CanvasTexture(eCan);
  emissiveMap.wrapS = THREE.RepeatWrapping;
  emissiveMap.wrapT = THREE.RepeatWrapping;
  emissiveMap.colorSpace = THREE.SRGBColorSpace;

  const normalMap = heightFieldToNormalTexture(smoothH, w, h, 1.25, { repeatX: 1, repeatY: 1, flipY: true });
  return { map, normalMap, roughnessMap, emissiveMap };
}

/**
 * Modern architectural glass curtain-wall facade for distant downtown skyline towers (512x512).
 */
export function createGlassSkylineSet(seed = 5503) {
  const size = 512;
  const cols = 16;
  const rows = 12;
  const cw = size / cols;
  const rh = size / rows;
  const rand = makeSeededRand(seed);

  const aCan = document.createElement('canvas');
  aCan.width = size;
  aCan.height = size;
  const aCtx = aCan.getContext('2d');

  const rCan = document.createElement('canvas');
  rCan.width = size;
  rCan.height = size;
  const rCtx = rCan.getContext('2d');

  const eCan = document.createElement('canvas');
  eCan.width = size;
  eCan.height = size;
  const eCtx = eCan.getContext('2d');

  aCtx.fillStyle = '#253344';
  aCtx.fillRect(0, 0, size, size);
  rCtx.fillStyle = '#1c1c1c'; // Reflective glass tower
  rCtx.fillRect(0, 0, size, size);
  eCtx.fillStyle = '#000000';
  eCtx.fillRect(0, 0, size, size);

  for (let r = 0; r < rows; r++) {
    const y0 = r * rh;
    // Aluminum floor spandrel band
    aCtx.fillStyle = '#475567';
    aCtx.fillRect(0, y0, size, rh * 0.28);
    rCtx.fillStyle = '#686868';
    rCtx.fillRect(0, y0, size, rh * 0.28);

    const floorLit = rand() > 0.42;
    for (let c = 0; c < cols; c++) {
      const x0 = c * cw;
      const shade = (rand() - 0.5) * 14;
      aCtx.fillStyle = `rgb(${clampByte(38 + shade)},${clampByte(54 + shade)},${clampByte(74 + shade)})`;
      aCtx.fillRect(x0 + 2, y0 + rh * 0.28, cw - 3, rh * 0.70);

      // Subtle clustered office floor lighting strips at dusk/night
      if (floorLit && rand() > 0.35) {
        const cool = rand() > 0.6;
        eCtx.fillStyle = cool ? 'rgba(215, 228, 245, 0.72)' : 'rgba(255, 214, 152, 0.85)';
        eCtx.fillRect(x0 + 3, y0 + rh * 0.34, cw - 5, rh * 0.56);
      }
    }
  }

  const map = new THREE.CanvasTexture(aCan);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  const roughnessMap = new THREE.CanvasTexture(rCan);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  const emissiveMap = new THREE.CanvasTexture(eCan);
  emissiveMap.wrapS = THREE.RepeatWrapping;
  emissiveMap.wrapT = THREE.RepeatWrapping;
  emissiveMap.colorSpace = THREE.SRGBColorSpace;

  return { map, roughnessMap, emissiveMap };
}

/**
 * Tileable 256x256 architectural limestone/granite city sidewalk paving flags.
 */
export function createSidewalkTexture() {
  const size = 256;
  const cells = 4;
  const cellPx = size / cells;
  const rand = makeSeededRand(6197);
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#bab3a7';
  ctx.fillRect(0, 0, size, size);
  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      const d = (rand() - 0.5) * 14;
      ctx.fillStyle = `rgb(${clampByte(188 + d)},${clampByte(181 + d)},${clampByte(170 + d)})`;
      ctx.fillRect(x * cellPx + 1.5, y * cellPx + 1.5, cellPx - 3, cellPx - 3);
    }
  }
  ctx.strokeStyle = 'rgba(72, 68, 62, 0.32)';
  ctx.lineWidth = 1.5;
  for (let i = 0; i <= cells; i++) {
    ctx.beginPath();
    ctx.moveTo(i * cellPx, 0);
    ctx.lineTo(i * cellPx, size);
    ctx.moveTo(0, i * cellPx);
    ctx.lineTo(size, i * cellPx);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Tileable 512x512 multi-octave fBM water ripple normal map (natural lake breeze, zero sine grid).
 */
export function createWaterNormalTexture() {
  const size = 512;
  const waveBroad = makePow2FBM(8, 16, 4, 6521);
  const waveFine = makePow2FBM(32, 32, 3, 7639);
  const height = new Float32Array(size * size);
  const inv = 1 / size;

  for (let y = 0; y < size; y++) {
    const v = y * inv;
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * inv;
      height[row + x] = waveBroad(u, v) * 0.68 + waveFine(u, v) * 0.32;
    }
  }
  return heightFieldToNormalTexture(height, size, size, 1.35, { repeatX: 4, repeatY: 4 });
}

/**
 * Tileable 512x512 organic meadow & turf detail map (multiplies cleanly with terrain vertex biome colors).
 */
export function createGroundDetailTexture() {
  const size = 512;
  const fbmBroad = makePow2FBM(8, 8, 4, 8123);
  const fbmTuft = makePow2FBM(32, 32, 3, 9241);
  const data = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);
  const inv = 1 / size;

  for (let y = 0; y < size; y++) {
    const v = y * inv;
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * inv;
      const b = fbmBroad(u, v) - 0.5;
      const t = fbmTuft(u, v) - 0.5;
      const shade = 224 + b * 42 + t * 28;
      height[row + x] = 0.5 + b * 0.35 + t * 0.35;
      const idx = (row + x) * 4;
      data[idx] = clampByte(shade * 0.98);
      data[idx + 1] = clampByte(shade * 1.02);
      data[idx + 2] = clampByte(shade * 0.94);
      data[idx + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(36, 36);
  map.colorSpace = THREE.SRGBColorSpace;
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.anisotropy = 4;
  map.needsUpdate = true;

  const normalMap = heightFieldToNormalTexture(height, size, size, 0.85, { repeatX: 36, repeatY: 36 });
  return { map, normalMap };
}

/**
 * Realistic 256x256 asphalt boulevard texture with mineral aggregate, subtle tire tracks & dashed divider.
 */
export function createAsphaltTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = makeSeededRand(4411);

  ctx.fillStyle = '#2d3138';
  ctx.fillRect(0, 0, size, size);
  for (let i = 0; i < 4800; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const v = 34 + Math.floor(rand() * 34);
    ctx.fillStyle = `rgb(${v},${v + 2},${v + 5})`;
    ctx.fillRect(x, y, 2, 2);
  }
  ctx.fillStyle = 'rgba(18,20,24,0.22)';
  ctx.fillRect(size * 0.20, 0, size * 0.16, size);
  ctx.fillRect(size * 0.64, 0, size * 0.16, size);

  ctx.fillStyle = 'rgba(235, 224, 196, 0.72)';
  ctx.fillRect(size * 0.5 - 3, 28, 6, 86);
  ctx.fillRect(size * 0.5 - 3, 156, 6, 86);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Soft 128x128 radial ground ambient-occlusion shadow disc (grounds trees, cars, buildings at 0 shadow-map cost).
 */
export function createContactShadowTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 6, 64, 64, 62);
  g.addColorStop(0.0, 'rgba(10, 14, 18, 0.56)');
  g.addColorStop(0.45, 'rgba(12, 16, 20, 0.32)');
  g.addColorStop(0.78, 'rgba(14, 18, 22, 0.09)');
  g.addColorStop(1.0, 'rgba(14, 18, 22, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Soft 128x128 warm radial street-lamp light pool for Sunset / Blue Hour / Night.
 */
export function createLampPoolTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 64);
  g.addColorStop(0, 'rgba(255, 198, 118, 0.85)');
  g.addColorStop(0.35, 'rgba(255, 178, 92, 0.42)');
  g.addColorStop(0.75, 'rgba(255, 152, 68, 0.10)');
  g.addColorStop(1, 'rgba(255, 140, 60, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
