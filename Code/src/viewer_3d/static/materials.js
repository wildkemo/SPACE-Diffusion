import * as THREE from 'three';

/**
 * 100% offline realistic procedural PBR material library for architectural visualization.
 *
 * Uses smooth multi-octave tileable 2D value noise (fBM) — zero synthetic sine-wave stripes —
 * at high resolution (1024x1024 for floors) so oak hardwood planks, large-format porcelain
 * tiles, architectural plaster walls, timber doors, and dark aluminum frames look clean,
 * natural, and tactile up close in First-Person Walk mode as well as in 3D Orbit.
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
 * Tileable 2D smooth value noise grid (periodic in [0, periodX) x [0, periodY)).
 */
function makeTileableNoise2D(periodX, periodY, seed) {
  const rand = makeSeededRand(seed);
  const grid = new Float32Array(periodX * periodY);
  for (let i = 0; i < grid.length; i++) grid[i] = rand();

  return (u, v) => {
    const x = (((u % 1) + 1) % 1) * periodX;
    const y = (((v % 1) + 1) % 1) * periodY;
    const x0 = Math.floor(x) % periodX;
    const y0 = Math.floor(y) % periodY;
    const x1 = (x0 + 1) % periodX;
    const y1 = (y0 + 1) % periodY;
    const fx = x - Math.floor(x);
    const fy = y - Math.floor(y);
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const n00 = grid[y0 * periodX + x0];
    const n10 = grid[y0 * periodX + x1];
    const n01 = grid[y1 * periodX + x0];
    const n11 = grid[y1 * periodX + x1];
    const nx0 = n00 + (n10 - n00) * sx;
    const nx1 = n01 + (n11 - n01) * sx;
    return nx0 + (nx1 - nx0) * sy;
  };
}

/**
 * Tileable multi-octave fBM with optional anisotropic stretching (great for natural wood fibers!).
 */
function makeTileableFBM(basePX, basePY, octaves, seed) {
  const layers = [];
  let amp = 0.5;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    const px = basePX << o;
    const py = basePY << o;
    layers.push({ fn: makeTileableNoise2D(px, py, seed + o * 7919), amp });
    norm += amp;
    amp *= 0.5;
  }
  const invNorm = 1 / norm;
  return (u, v) => {
    let sum = 0;
    for (let i = 0; i < layers.length; i++) {
      sum += layers[i].fn(u, v) * layers[i].amp;
    }
    return sum * invNorm;
  };
}

function heightToNormalTexture(height, size, strength = 0.5, repeatScale = 1.0) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  const d = img.data;

  const sample = (x, y) => {
    const ix = ((x % size) + size) % size;
    const iy = ((y % size) + size) % size;
    return height[iy * size + ix];
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const hL = sample(x - 1, y);
      const hR = sample(x + 1, y);
      const hD = sample(x, y - 1);
      const hU = sample(x, y + 1);
      let nx = (hL - hR) * strength;
      let ny = (hD - hU) * strength;
      let nz = 1.0;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      nx *= inv;
      ny *= inv;
      nz *= inv;
      const idx = (y * size + x) * 4;
      d[idx] = clampByte((nx * 0.5 + 0.5) * 255);
      d[idx + 1] = clampByte((ny * 0.5 + 0.5) * 255);
      d[idx + 2] = clampByte((nz * 0.5 + 0.5) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatScale, repeatScale);
  tex.colorSpace = THREE.NoColorSpace;
  tex.anisotropy = 16;
  tex.userData = { sharedLib: true };
  return tex;
}

function finalizeTexture(canvas, { isColor = true, repeatX = 1, repeatY = 1 } = {}) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = 16;
  tex.userData = { sharedLib: true };
  return tex;
}

/**
 * High-resolution 1024x1024 realistic European Oak engineered hardwood planks.
 * Covers 2.4m x 2.4m in world space (12 realistic ~20cm-wide staggered planks with crisp
 * hairline bevels and organic stretched fBM wood fibers — zero repetitive sine waves!).
 */
function buildOakHardwoodMaps(variant = 'warm') {
  const size = 1024;
  const rows = 12;
  const rowH = size / rows;
  const rand = makeSeededRand(variant === 'warm' ? 4217 : 8821);

  // Stretched along X (low X freq, high Y freq) for natural straight-grain oak fibers
  const fiberFBM = makeTileableFBM(6, 48, 4, variant === 'warm' ? 1013 : 2027);
  const broadFBM = makeTileableFBM(4, 12, 3, variant === 'warm' ? 3037 : 4049);
  const poreNoise = makeTileableNoise2D(32, 192, variant === 'warm' ? 5051 : 6067);

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext('2d');
  const aImg = aCtx.createImageData(size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');
  const rImg = rCtx.createImageData(size, size);

  const height = new Float32Array(size * size);

  // Each row has 2 staggered plank end-joints (realistic 1.2m average plank length)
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

  // Clean natural architectural oak tones (warm honey-oak for living, Scandinavian light oak for bedrooms)
  const baseR = variant === 'warm' ? 186 : 198;
  const baseG = variant === 'warm' ? 148 : 168;
  const baseB = variant === 'warm' ? 108 : 132;

  for (let y = 0; y < size; y++) {
    const row = Math.min(rows - 1, Math.floor(y / rowH));
    const localY = y - row * rowH;
    const p = planks[row];
    const distY = Math.min(localY, rowH - 1 - localY);

    for (let x = 0; x < size; x++) {
      const seg = x < p.joints[0] ? 0 : x < p.joints[1] ? 1 : 2;
      const distX = Math.min(Math.abs(x - p.joints[0]), Math.abs(x - p.joints[1]));

      const u = x / size + p.uOff[seg];
      const v = y / size + p.vOff[seg];

      // Subtle organic wood fiber + broad medullary tone + fine oak open-pore streaks
      const fiber = fiberFBM(u, v) - 0.5;
      const broad = broadFBM(u * 0.7, v * 0.7) - 0.5;
      const pore = poreNoise(u * 1.4, v * 1.4);
      const poreDip = pore > 0.86 ? -(pore - 0.86) * 45 : 0;

      // Crisp architectural micro-bevel seam (~2.2px wide) legible even at grazing walk angles
      const seamY = distY < 2.2 ? distY / 2.2 : 1.0;
      const seamX = distX < 1.8 ? distX / 1.8 : 1.0;
      const seam = Math.min(seamY, seamX);

      const delta = (p.tones[seg] + fiber * 30 + broad * 16 + poreDip) * seam - (1 - seam) * 54;
      const idx = (y * size + x) * 4;
      aImg.data[idx] = clampByte(baseR + delta);
      aImg.data[idx + 1] = clampByte(baseG + delta * 0.86);
      aImg.data[idx + 2] = clampByte(baseB + delta * 0.68);
      aImg.data[idx + 3] = 255;

      const roughVal = Math.min(0.88, Math.max(0.28, p.rough[seg] - fiber * 0.08 + (1 - seam) * 0.34));
      const rb = clampByte(roughVal * 255);
      rImg.data[idx] = rb;
      rImg.data[idx + 1] = rb;
      rImg.data[idx + 2] = rb;
      rImg.data[idx + 3] = 255;

      height[y * size + x] = seam * (0.75 + fiber * 0.14);
    }
  }

  aCtx.putImageData(aImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  // Tile covers 2.4m x 2.4m -> repeat = 1 / 2.4
  const rep = 1 / 2.4;
  return {
    map: finalizeTexture(albedoCanvas, { isColor: true, repeatX: rep, repeatY: rep }),
    roughnessMap: finalizeTexture(roughCanvas, { isColor: false, repeatX: rep, repeatY: rep }),
    normalMap: heightToNormalTexture(height, size, 0.55, rep),
  };
}

/**
 * Sleek 1024x1024 large-format architectural porcelain & limestone floor slabs (60x60cm tiles)
 * with subtle organic mineral clouding and razor-thin clean grout joints.
 */
function buildPorcelainTileMaps(palette = 'stone') {
  const size = 1024;
  const cells = 3; // 3x3 grid over 1.8m -> 60cm x 60cm modern architectural tiles
  const cellPx = size / cells;
  const groutHalf = 1.8;
  const rand = makeSeededRand(palette === 'bath' ? 3091 : 6143);

  const cloudFBM = makeTileableFBM(6, 6, 4, palette === 'bath' ? 7109 : 8219);
  const fineFBM = makeTileableFBM(18, 18, 3, palette === 'bath' ? 9311 : 9413);

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext('2d');
  const aImg = aCtx.createImageData(size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');
  const rImg = rCtx.createImageData(size, size);

  const height = new Float32Array(size * size);

  const cellProps = [];
  for (let i = 0; i < cells * cells; i++) {
    cellProps.push({
      tone: (rand() - 0.5) * 7.5,
      uOff: rand(),
      vOff: rand(),
    });
  }

  // Clean architectural warm travertine-limestone (bath) & honed stone-gray porcelain (kitchen)
  const base = palette === 'bath' ? [212, 206, 196] : [196, 194, 189];
  const grout = palette === 'bath' ? [174, 168, 159] : [158, 156, 151];

  for (let y = 0; y < size; y++) {
    const cy = Math.min(cells - 1, Math.floor(y / cellPx));
    const ly = y - cy * cellPx;
    const dy = Math.min(ly, cellPx - 1 - ly);
    for (let x = 0; x < size; x++) {
      const cx = Math.min(cells - 1, Math.floor(x / cellPx));
      const lx = x - cx * cellPx;
      const dx = Math.min(lx, cellPx - 1 - lx);

      const dEdge = Math.min(dx, dy);
      const isGrout = dEdge < groutHalf;
      const bevel = isGrout ? 0.0 : dEdge < groutHalf + 2.5 ? (dEdge - groutHalf) / 2.5 : 1.0;

      const cp = cellProps[cy * cells + cx];
      const u = x / size + cp.uOff;
      const v = y / size + cp.vOff;
      const cloud = cloudFBM(u, v) - 0.5;
      const fine = fineFBM(u, v) - 0.5;
      // Subtle limestone mineral veining via warped FBM
      const mineral = cloud * 13.0 + fine * 5.0;

      const idx = (y * size + x) * 4;
      if (isGrout) {
        aImg.data[idx] = clampByte(grout[0] + fine * 6);
        aImg.data[idx + 1] = clampByte(grout[1] + fine * 6);
        aImg.data[idx + 2] = clampByte(grout[2] + fine * 6);
        aImg.data[idx + 3] = 255;

        const rb = clampByte(0.90 * 255);
        rImg.data[idx] = rb;
        rImg.data[idx + 1] = rb;
        rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
        height[y * size + x] = 0.20;
      } else {
        const t = cp.tone + mineral;
        aImg.data[idx] = clampByte(base[0] + t);
        aImg.data[idx + 1] = clampByte(base[1] + t * 0.98);
        aImg.data[idx + 2] = clampByte(base[2] + t * 0.94);
        aImg.data[idx + 3] = 255;

        const roughVal = (palette === 'bath' ? 0.30 : 0.34) + cloud * 0.07 + (1 - bevel) * 0.22;
        const rb = clampByte(Math.min(0.90, Math.max(0.20, roughVal)) * 255);
        rImg.data[idx] = rb;
        rImg.data[idx + 1] = rb;
        rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
        height[y * size + x] = 0.65 + bevel * 0.30 + fine * 0.04;
      }
    }
  }

  aCtx.putImageData(aImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const rep = 1 / 1.8;
  return {
    map: finalizeTexture(albedoCanvas, { isColor: true, repeatX: rep, repeatY: rep }),
    roughnessMap: finalizeTexture(roughCanvas, { isColor: false, repeatX: rep, repeatY: rep }),
    normalMap: heightToNormalTexture(height, size, 0.55, rep),
  };
}

/**
 * Smooth architectural warm stone balcony pavers (50x50cm grid over 1.0m tile).
 */
function buildBalconyStoneMaps() {
  const size = 512;
  const cells = 2;
  const cellPx = size / cells;
  const fbm = makeTileableFBM(8, 8, 4, 9907);

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext('2d');
  const aImg = aCtx.createImageData(size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');
  const rImg = rCtx.createImageData(size, size);

  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const ly = y % cellPx;
    const dy = Math.min(ly, cellPx - 1 - ly);
    for (let x = 0; x < size; x++) {
      const lx = x % cellPx;
      const dx = Math.min(lx, cellPx - 1 - lx);
      const isJoint = Math.min(dx, dy) < 2.2;
      const n = fbm(x / size, y / size) - 0.5;
      const idx = (y * size + x) * 4;
      const vR = isJoint ? 132 : 190 + n * 16;
      const vG = isJoint ? 126 : 182 + n * 15;
      const vB = isJoint ? 118 : 170 + n * 14;
      aImg.data[idx] = clampByte(vR);
      aImg.data[idx + 1] = clampByte(vG);
      aImg.data[idx + 2] = clampByte(vB);
      aImg.data[idx + 3] = 255;

      const rb = clampByte((isJoint ? 0.94 : 0.76 + n * 0.08) * 255);
      rImg.data[idx] = rb;
      rImg.data[idx + 1] = rb;
      rImg.data[idx + 2] = rb;
      rImg.data[idx + 3] = 255;
      height[y * size + x] = isJoint ? 0.25 : 0.78 + n * 0.08;
    }
  }
  aCtx.putImageData(aImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  return {
    map: finalizeTexture(albedoCanvas, { isColor: true, repeatX: 1.0, repeatY: 1.0 }),
    roughnessMap: finalizeTexture(roughCanvas, { isColor: false, repeatX: 1.0, repeatY: 1.0 }),
    normalMap: heightToNormalTexture(height, size, 0.55, 1.0),
  };
}

/**
 * Refined matte interior plaster micro-grain (subtle painted drywall texture).
 */
function buildPlasterMicroMaps() {
  const size = 256;
  const fbm = makeTileableFBM(12, 12, 3, 7741);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');
  const rImg = rCtx.createImageData(size, size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n = fbm(x / size, y / size) - 0.5;
      height[y * size + x] = 0.5 + n * 0.22;
      const rb = clampByte((0.86 + n * 0.10) * 255);
      const idx = (y * size + x) * 4;
      rImg.data[idx] = rb;
      rImg.data[idx + 1] = rb;
      rImg.data[idx + 2] = rb;
      rImg.data[idx + 3] = 255;
    }
  }
  rCtx.putImageData(rImg, 0, 0);

  const rep = 0.6;
  return {
    roughnessMap: finalizeTexture(roughCanvas, { isColor: false, repeatX: rep, repeatY: rep }),
    normalMap: heightToNormalTexture(height, size, 0.25, rep),
  };
}

/**
 * Fine vertical oak/walnut veneer grain for doors and frames (smooth fBM, zero stripes).
 */
function buildDoorWoodMaps() {
  const size = 256;
  const fbm = makeTileableFBM(24, 4, 4, 5519);

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext('2d');
  const aImg = aCtx.createImageData(size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');
  const rImg = rCtx.createImageData(size, size);
  const height = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n = fbm(x / size, y / size) - 0.5;
      height[y * size + x] = 0.5 + n * 0.3;
      const shade = clampByte(226 + n * 38);
      const rb = clampByte((0.44 - n * 0.10) * 255);
      const idx = (y * size + x) * 4;
      aImg.data[idx] = shade;
      aImg.data[idx + 1] = clampByte(shade * 0.98);
      aImg.data[idx + 2] = clampByte(shade * 0.95);
      aImg.data[idx + 3] = 255;
      rImg.data[idx] = rb;
      rImg.data[idx + 1] = rb;
      rImg.data[idx + 2] = rb;
      rImg.data[idx + 3] = 255;
    }
  }
  aCtx.putImageData(aImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);
  return {
    map: finalizeTexture(albedoCanvas, { isColor: true, repeatX: 1, repeatY: 1 }),
    roughnessMap: finalizeTexture(roughCanvas, { isColor: false, repeatX: 1, repeatY: 1 }),
    normalMap: heightToNormalTexture(height, size, 0.35, 1),
  };
}

/**
 * Room surface albedo RGB (linearized) used by the GI baker for authentic indirect color bleed.
 */
export function getRoomBounceAlbedo(roomType) {
  switch (roomType) {
    case 'living':
    case 'foyer':
    case 'corridor':
    case 'stair':
      return [0.54, 0.39, 0.24]; // Warm European oak bounce
    case 'bedroom':
      return [0.60, 0.46, 0.32]; // Light natural oak bounce
    case 'bathroom':
      return [0.68, 0.65, 0.59]; // Warm travertine limestone
    case 'kitchen':
      return [0.59, 0.58, 0.55]; // Honed architectural stone
    case 'balcony':
      return [0.56, 0.52, 0.46]; // Exterior stone pavers
    default:
      return [0.58, 0.54, 0.48];
  }
}

export class MaterialLibrary {
  constructor() {
    this.oakWarm = buildOakHardwoodMaps('warm');
    this.oakSoft = buildOakHardwoodMaps('soft');
    this.tileKitchen = buildPorcelainTileMaps('stone');
    this.tileBath = buildPorcelainTileMaps('bath');
    this.balconyStone = buildBalconyStoneMaps();
    this.plaster = buildPlasterMicroMaps();
    this.doorWood = buildDoorWoodMaps();
  }

  _floorSetForRoom(roomType) {
    if (roomType === 'balcony') return this.balconyStone;
    if (roomType === 'bathroom') return this.tileBath;
    if (roomType === 'kitchen') return this.tileKitchen;
    if (roomType === 'bedroom') return this.oakSoft;
    return this.oakWarm;
  }

  createFloorMaterial(room, materialMode = 'realistic') {
    const isPlan = materialMode === 'plan';
    const set = this._floorSetForRoom(room.type);
    const isTile = room.type === 'bathroom' || room.type === 'kitchen';
    const mat = new THREE.MeshStandardMaterial({
      color: isPlan ? new THREE.Color(room.color || '#dcdcdc') : new THREE.Color(0xffffff),
      map: isPlan ? null : set.map,
      normalMap: set.normalMap,
      normalScale: new THREE.Vector2(isPlan ? 0.12 : isTile ? 0.28 : 0.36, isPlan ? 0.12 : isTile ? 0.28 : 0.36),
      roughnessMap: set.roughnessMap,
      roughness: isPlan ? 0.82 : 1.0,
      metalness: 0.02,
      envMapIntensity: isPlan ? 0.30 : isTile ? 0.88 : 0.72,
    });
    mat.userData = { roomType: room.type, planColor: room.color || '#dcdcdc', isFloorMat: true };
    return mat;
  }

  applyMaterialModeToFloor(mat, room, materialMode) {
    if (!mat) return;
    const isPlan = materialMode === 'plan';
    const set = this._floorSetForRoom(room.type);
    const isTile = room.type === 'bathroom' || room.type === 'kitchen';
    mat.color.set(isPlan ? room.color || '#dcdcdc' : '#ffffff');
    mat.map = isPlan ? null : set.map;
    const ns = isPlan ? 0.12 : isTile ? 0.28 : 0.36;
    mat.normalScale.set(ns, ns);
    mat.roughness = isPlan ? 0.82 : 1.0;
    mat.envMapIntensity = isPlan ? 0.30 : isTile ? 0.88 : 0.72;
    mat.needsUpdate = true;
  }

  createWallMaterial(wall) {
    return new THREE.MeshStandardMaterial({
      color: wall.is_external ? 0xd0cac0 : 0xe9e4db,
      normalMap: this.plaster.normalMap,
      normalScale: new THREE.Vector2(0.18, 0.18),
      roughnessMap: this.plaster.roughnessMap,
      roughness: 1.0,
      metalness: 0.01,
      envMapIntensity: 0.32,
    });
  }

  createCeilingMaterial() {
    return new THREE.MeshStandardMaterial({
      color: 0xf4f2ed,
      normalMap: this.plaster.normalMap,
      normalScale: new THREE.Vector2(0.12, 0.12),
      roughnessMap: this.plaster.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      envMapIntensity: 0.22,
    });
  }

  createRoofTopMaterial() {
    return new THREE.MeshStandardMaterial({
      color: 0x4f555f,
      roughness: 0.88,
      metalness: 0.04,
      envMapIntensity: 0.3,
    });
  }

  createBaseboardMaterial() {
    return new THREE.MeshStandardMaterial({
      color: 0xf6f4ef,
      roughness: 0.38,
      metalness: 0.02,
      envMapIntensity: 0.45,
    });
  }

  createOpeningFrameMaterial(opType) {
    const isWindow = opType === 'window';
    const isFront = opType === 'front_door';
    if (isWindow) {
      return new THREE.MeshStandardMaterial({
        color: 0x262d36,
        roughness: 0.30,
        metalness: 0.62,
        envMapIntensity: 0.95,
      });
    }
    return new THREE.MeshStandardMaterial({
      color: isFront ? 0x522e19 : 0x7c5738,
      normalMap: this.doorWood.normalMap,
      normalScale: new THREE.Vector2(0.24, 0.24),
      roughnessMap: this.doorWood.roughnessMap,
      roughness: 0.92,
      metalness: 0.04,
      envMapIntensity: 0.55,
    });
  }

  createDoorLeafMaterial(isFront) {
    return new THREE.MeshStandardMaterial({
      color: isFront ? 0x734429 : 0xbd8e60,
      map: this.doorWood.map,
      normalMap: this.doorWood.normalMap,
      normalScale: new THREE.Vector2(0.28, 0.28),
      roughnessMap: this.doorWood.roughnessMap,
      roughness: 0.88,
      metalness: 0.04,
      envMapIntensity: 0.58,
    });
  }

  createBrushedMetalMaterial(colorHex = 0xd2c8b4) {
    return new THREE.MeshStandardMaterial({
      color: colorHex,
      roughness: 0.24,
      metalness: 0.86,
      envMapIntensity: 1.15,
    });
  }

  createGlassMaterial(opacity = 0.22) {
    return new THREE.MeshPhysicalMaterial({
      color: 0xcbe4f5,
      roughness: 0.05,
      metalness: 0.04,
      reflectivity: 0.94,
      ior: 1.5,
      transparent: true,
      opacity,
      envMapIntensity: 1.35,
      depthWrite: false,
    });
  }
}

export function isSharedLibraryTexture(tex) {
  return Boolean(tex && tex.userData && tex.userData.sharedLib);
}
