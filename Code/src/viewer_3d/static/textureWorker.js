/**
 * Off-thread pure-JS procedural PBR texture synthesizer for `viewer_3d`.
 *
 * Uses flat power-of-2 bitmask value noise (zero per-octave closures, zero `%` modulo ops)
 * to generate crisp 1024x1024 European oak planks, 1024x1024 60x60cm porcelain slabs,
 * 512x512 balcony stone pavers, 256x256 interior plaster micro-grain, and 256x256 door veneer
 * RGBA pixel buffers off the main thread with zero-copy ArrayBuffer transfer.
 *
 * Also directly importable on the main thread (or in Node) as a fast synchronous fallback.
 */

function makeSeededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

/**
 * Build a power-of-2 periodic value-noise grid (maskX = pX - 1, maskY = pY - 1).
 */
function makePow2Grid(pX, pY, seed) {
  const rand = makeSeededRand(seed);
  const grid = new Float32Array(pX * pY);
  for (let i = 0; i < grid.length; i++) grid[i] = rand();
  return { grid, pX, pY, maskX: pX - 1, maskY: pY - 1 };
}

/**
 * Sample a single power-of-2 periodic grid at normalized `(u, v)` with C1 smoothstep.
 */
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
  const row0 = y0 * g.pX;
  const row1 = y1 * g.pX;
  const grid = g.grid;
  const n00 = grid[row0 + x0];
  const n10 = grid[row0 + x1];
  const n01 = grid[row1 + x0];
  const n11 = grid[row1 + x1];
  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

/**
 * Build a multi-octave power-of-2 fBM octave table (no per-octave closures).
 */
function makePow2FBM(basePX, basePY, octaves, seed) {
  const layers = new Array(octaves);
  let amp = 0.5;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    layers[o] = { g: makePow2Grid(basePX << o, basePY << o, seed + o * 7919), amp };
    norm += amp;
    amp *= 0.5;
  }
  return { layers, invNorm: 1 / norm };
}

function sampleFBM(fbm, u, v) {
  let sum = 0;
  const layers = fbm.layers;
  for (let i = 0; i < layers.length; i++) {
    const l = layers[i];
    sum += samplePow2(l.g, u, v) * l.amp;
  }
  return sum * fbm.invNorm;
}

/**
 * Convert a tileable Float32 height field into an RGBA tangent-space normal buffer.
 */
function heightToNormalRGBA(height, size, strength = 0.5) {
  const out = new Uint8ClampedArray(size * size * 4);
  const mask = size - 1;
  const isPow2 = (size & mask) === 0;

  for (let y = 0; y < size; y++) {
    const yD = isPow2 ? (y - 1) & mask : (y - 1 + size) % size;
    const yU = isPow2 ? (y + 1) & mask : (y + 1) % size;
    const row = y * size;
    const rowD = yD * size;
    const rowU = yU * size;

    for (let x = 0; x < size; x++) {
      const xL = isPow2 ? (x - 1) & mask : (x - 1 + size) % size;
      const xR = isPow2 ? (x + 1) & mask : (x + 1) % size;
      const nx = (height[row + xL] - height[row + xR]) * strength;
      const ny = (height[rowD + x] - height[rowU + x]) * strength;
      const inv = 1.0 / Math.sqrt(nx * nx + ny * ny + 1.0);
      const idx = (row + x) * 4;
      out[idx] = clampByte((nx * inv * 0.5 + 0.5) * 255);
      out[idx + 1] = clampByte((ny * inv * 0.5 + 0.5) * 255);
      out[idx + 2] = clampByte((inv * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }
  return out;
}

/**
 * High-resolution 1024x1024 realistic European Oak engineered hardwood planks.
 */
function buildOakHardwoodBuffers(variant = 'warm') {
  const size = 1024;
  const invSize = 1 / size;
  const rows = 12;
  const rowH = size / rows;
  const rand = makeSeededRand(variant === 'warm' ? 4217 : 8821);

  // Power-of-2 anisotropic frequencies matching natural straight-grain oak fibers
  const fiberFBM = makePow2FBM(8, 64, 4, variant === 'warm' ? 1013 : 2027);
  const broadFBM = makePow2FBM(4, 16, 3, variant === 'warm' ? 3037 : 4049);
  const poreGrid = makePow2Grid(32, 256, variant === 'warm' ? 5051 : 6067);

  const albedo = new Uint8ClampedArray(size * size * 4);
  const rough = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);

  const planks = [];
  for (let r = 0; r < rows; r++) {
    const j1 = Math.floor((((r * 0.37 + 0.13) % 0.48) + 0.04) * size);
    const j2 = Math.floor((j1 + size * (0.44 + rand() * 0.12)) % size);
    const joints = [Math.min(j1, j2), Math.max(j1, j2)];
    planks.push({
      joints,
      tones: [(rand() - 0.5) * 18, (rand() - 0.5) * 18, (rand() - 0.5) * 18],
      uOff: [rand(), rand(), rand()],
      vOff: [rand(), rand(), rand()],
      rough: [0.38 + rand() * 0.08, 0.38 + rand() * 0.08, 0.38 + rand() * 0.08],
    });
  }

  const baseR = variant === 'warm' ? 186 : 198;
  const baseG = variant === 'warm' ? 148 : 168;
  const baseB = variant === 'warm' ? 108 : 132;

  for (let y = 0; y < size; y++) {
    const row = Math.min(rows - 1, Math.floor(y / rowH));
    const localY = y - row * rowH;
    const p = planks[row];
    const distY = Math.min(localY, rowH - 1 - localY);
    const seamY = distY < 2.2 ? distY / 2.2 : 1.0;
    const vBase = y * invSize;
    const rowOffset = y * size;
    const j0 = p.joints[0];
    const j1 = p.joints[1];

    for (let x = 0; x < size; x++) {
      const seg = x < j0 ? 0 : x < j1 ? 1 : 2;
      const dx0 = x >= j0 ? x - j0 : j0 - x;
      const dx1 = x >= j1 ? x - j1 : j1 - x;
      const distX = dx0 < dx1 ? dx0 : dx1;

      const u = x * invSize + p.uOff[seg];
      const v = vBase + p.vOff[seg];

      const fiber = sampleFBM(fiberFBM, u, v) - 0.5;
      const broad = sampleFBM(broadFBM, u * 0.7, v * 0.7) - 0.5;
      const pore = samplePow2(poreGrid, u * 1.4, v * 1.4);
      const poreDip = pore > 0.86 ? -(pore - 0.86) * 45 : 0;

      const seamX = distX < 1.8 ? distX / 1.8 : 1.0;
      const seam = seamY < seamX ? seamY : seamX;

      const delta = (p.tones[seg] + fiber * 30 + broad * 16 + poreDip) * seam - (1 - seam) * 54;
      const pIdx = rowOffset + x;
      const idx = pIdx * 4;
      albedo[idx] = clampByte(baseR + delta);
      albedo[idx + 1] = clampByte(baseG + delta * 0.86);
      albedo[idx + 2] = clampByte(baseB + delta * 0.68);
      albedo[idx + 3] = 255;

      let roughVal = p.rough[seg] - fiber * 0.08 + (1 - seam) * 0.34;
      if (roughVal < 0.28) roughVal = 0.28;
      else if (roughVal > 0.88) roughVal = 0.88;
      const rb = clampByte(roughVal * 255);
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;

      height[pIdx] = seam * (0.75 + fiber * 0.14);
    }
  }

  return {
    size,
    repeatX: 1 / 2.4,
    repeatY: 1 / 2.4,
    albedo,
    rough,
    normal: heightToNormalRGBA(height, size, 0.55),
  };
}

/**
 * Sleek 1024x1024 large-format architectural porcelain & limestone floor slabs (60x60cm tiles).
 */
function buildPorcelainTileBuffers(palette = 'stone') {
  const size = 1024;
  const invSize = 1 / size;
  const cells = 3;
  const cellPx = size / cells;
  const groutHalf = 1.8;
  const rand = makeSeededRand(palette === 'bath' ? 3091 : 6143);

  const cloudFBM = makePow2FBM(8, 8, 4, palette === 'bath' ? 7109 : 8219);
  const fineFBM = makePow2FBM(16, 16, 3, palette === 'bath' ? 9311 : 9413);

  const albedo = new Uint8ClampedArray(size * size * 4);
  const rough = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);

  const cellProps = [];
  for (let i = 0; i < cells * cells; i++) {
    cellProps.push({
      tone: (rand() - 0.5) * 7.5,
      uOff: rand(),
      vOff: rand(),
    });
  }

  const base0 = palette === 'bath' ? 212 : 196;
  const base1 = palette === 'bath' ? 206 : 194;
  const base2 = palette === 'bath' ? 196 : 189;
  const grout0 = palette === 'bath' ? 174 : 158;
  const grout1 = palette === 'bath' ? 168 : 156;
  const grout2 = palette === 'bath' ? 159 : 151;
  const baseRough = palette === 'bath' ? 0.30 : 0.34;
  const groutRB = clampByte(0.90 * 255);

  for (let y = 0; y < size; y++) {
    const cy = Math.min(cells - 1, Math.floor(y / cellPx));
    const ly = y - cy * cellPx;
    const dy = Math.min(ly, cellPx - 1 - ly);
    const vBase = y * invSize;
    const rowOffset = y * size;
    const cyCells = cy * cells;

    for (let x = 0; x < size; x++) {
      const cx = Math.min(cells - 1, Math.floor(x / cellPx));
      const lx = x - cx * cellPx;
      const dx = Math.min(lx, cellPx - 1 - lx);

      const dEdge = dx < dy ? dx : dy;
      const isGrout = dEdge < groutHalf;
      const bevel = isGrout ? 0.0 : dEdge < groutHalf + 2.5 ? (dEdge - groutHalf) / 2.5 : 1.0;

      const cp = cellProps[cyCells + cx];
      const u = x * invSize + cp.uOff;
      const v = vBase + cp.vOff;
      const cloud = sampleFBM(cloudFBM, u, v) - 0.5;
      const fine = sampleFBM(fineFBM, u, v) - 0.5;
      const mineral = cloud * 13.0 + fine * 5.0;

      const pIdx = rowOffset + x;
      const idx = pIdx * 4;
      if (isGrout) {
        const fg = fine * 6;
        albedo[idx] = clampByte(grout0 + fg);
        albedo[idx + 1] = clampByte(grout1 + fg);
        albedo[idx + 2] = clampByte(grout2 + fg);
        albedo[idx + 3] = 255;

        rough[idx] = groutRB;
        rough[idx + 1] = groutRB;
        rough[idx + 2] = groutRB;
        rough[idx + 3] = 255;
        height[pIdx] = 0.20;
      } else {
        const t = cp.tone + mineral;
        albedo[idx] = clampByte(base0 + t);
        albedo[idx + 1] = clampByte(base1 + t * 0.98);
        albedo[idx + 2] = clampByte(base2 + t * 0.94);
        albedo[idx + 3] = 255;

        let roughVal = baseRough + cloud * 0.07 + (1 - bevel) * 0.22;
        if (roughVal < 0.20) roughVal = 0.20;
        else if (roughVal > 0.90) roughVal = 0.90;
        const rb = clampByte(roughVal * 255);
        rough[idx] = rb;
        rough[idx + 1] = rb;
        rough[idx + 2] = rb;
        rough[idx + 3] = 255;
        height[pIdx] = 0.65 + bevel * 0.30 + fine * 0.04;
      }
    }
  }

  return {
    size,
    repeatX: 1 / 1.8,
    repeatY: 1 / 1.8,
    albedo,
    rough,
    normal: heightToNormalRGBA(height, size, 0.55),
  };
}

/**
 * Smooth architectural warm stone balcony pavers (50x50cm grid over 1.0m tile).
 */
function buildBalconyStoneBuffers() {
  const size = 512;
  const invSize = 1 / size;
  const cellPx = 256;
  const fbm = makePow2FBM(8, 8, 4, 9907);

  const albedo = new Uint8ClampedArray(size * size * 4);
  const rough = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const ly = y & 255;
    const dy = Math.min(ly, cellPx - 1 - ly);
    const v = y * invSize;
    const rowOffset = y * size;
    for (let x = 0; x < size; x++) {
      const lx = x & 255;
      const dx = Math.min(lx, cellPx - 1 - lx);
      const isJoint = (dx < dy ? dx : dy) < 2.2;
      const n = sampleFBM(fbm, x * invSize, v) - 0.5;
      const pIdx = rowOffset + x;
      const idx = pIdx * 4;
      albedo[idx] = clampByte(isJoint ? 132 : 190 + n * 16);
      albedo[idx + 1] = clampByte(isJoint ? 126 : 182 + n * 15);
      albedo[idx + 2] = clampByte(isJoint ? 118 : 170 + n * 14);
      albedo[idx + 3] = 255;

      const rb = clampByte((isJoint ? 0.94 : 0.76 + n * 0.08) * 255);
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;
      height[pIdx] = isJoint ? 0.25 : 0.78 + n * 0.08;
    }
  }

  return {
    size,
    repeatX: 1.0,
    repeatY: 1.0,
    albedo,
    rough,
    normal: heightToNormalRGBA(height, size, 0.55),
  };
}

/**
 * Refined matte interior plaster micro-grain (subtle painted drywall texture).
 */
function buildPlasterMicroBuffers() {
  const size = 256;
  const invSize = 1 / size;
  const fbm = makePow2FBM(16, 16, 3, 7741);

  const rough = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOffset = y * size;
    for (let x = 0; x < size; x++) {
      const n = sampleFBM(fbm, x * invSize, v) - 0.5;
      const pIdx = rowOffset + x;
      height[pIdx] = 0.5 + n * 0.22;
      const rb = clampByte((0.86 + n * 0.10) * 255);
      const idx = pIdx * 4;
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;
    }
  }

  return {
    size,
    repeatX: 0.6,
    repeatY: 0.6,
    albedo: null,
    rough,
    normal: heightToNormalRGBA(height, size, 0.25),
  };
}

/**
 * Fine vertical oak/walnut veneer grain for doors and frames.
 */
function buildDoorWoodBuffers() {
  const size = 256;
  const invSize = 1 / size;
  const fbm = makePow2FBM(32, 4, 4, 5519);

  const albedo = new Uint8ClampedArray(size * size * 4);
  const rough = new Uint8ClampedArray(size * size * 4);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOffset = y * size;
    for (let x = 0; x < size; x++) {
      const n = sampleFBM(fbm, x * invSize, v) - 0.5;
      const pIdx = rowOffset + x;
      height[pIdx] = 0.5 + n * 0.3;
      const shade = clampByte(226 + n * 38);
      const rb = clampByte((0.44 - n * 0.10) * 255);
      const idx = pIdx * 4;
      albedo[idx] = shade;
      albedo[idx + 1] = clampByte(shade * 0.98);
      albedo[idx + 2] = clampByte(shade * 0.95);
      albedo[idx + 3] = 255;
      rough[idx] = rb;
      rough[idx + 1] = rb;
      rough[idx + 2] = rb;
      rough[idx + 3] = 255;
    }
  }

  return {
    size,
    repeatX: 1.0,
    repeatY: 1.0,
    albedo,
    rough,
    normal: heightToNormalRGBA(height, size, 0.35),
  };
}

/**
 * Generate all architectural PBR pixel buffers in one pass.
 */
export function generateAllPBRTextureBuffers() {
  return {
    oakWarm: buildOakHardwoodBuffers('warm'),
    oakSoft: buildOakHardwoodBuffers('soft'),
    tileKitchen: buildPorcelainTileBuffers('stone'),
    tileBath: buildPorcelainTileBuffers('bath'),
    balconyStone: buildBalconyStoneBuffers(),
    plaster: buildPlasterMicroBuffers(),
    doorWood: buildDoorWoodBuffers(),
  };
}

// Web Worker message loop (guarded so this module can also be imported on main thread / Node)
if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  self.onmessage = (ev) => {
    const msg = ev.data;
    if (!msg || msg.type !== 'generate') return;
    try {
      const sets = generateAllPBRTextureBuffers();
      const transfers = [];
      for (const key of Object.keys(sets)) {
        const s = sets[key];
        if (s.albedo) transfers.push(s.albedo.buffer);
        if (s.rough) transfers.push(s.rough.buffer);
        if (s.normal) transfers.push(s.normal.buffer);
      }
      self.postMessage({ type: 'ready', sets }, transfers);
    } catch (err) {
      self.postMessage({ type: 'error', error: err?.message || String(err) });
    }
  };
}
