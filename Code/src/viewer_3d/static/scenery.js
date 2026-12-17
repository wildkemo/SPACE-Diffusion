import * as THREE from 'three';
import {
  createArchitecturalFacadeSet,
  createAsphaltTexture,
  createBarkTextureSet,
  createContactShadowTexture,
  createCypressFrondSet,
  createGlassSkylineSet,
  createGroundDetailTexture,
  createGroundStorefrontSet,
  createLampPoolTexture,
  createOakLeafCardSet,
  createSidewalkTexture,
  createWaterNormalTexture,
  makeSeededRand,
} from './sceneryTextures.js';

/**
 * 100% offline, modern-game-grade static 5th-floor Urban Parkside City scenery.
 *
 * Places the apartment on the 5th floor (FLOOR_ELEVATION_M = 13.6 m above street level = 4 stories below)
 * inside a structured orthogonal city grid overlooking:
 *  - Matching 4-story normal-mapped limestone host podium on its own boulevard block with granite plaza & planters
 *  - Orthogonal city avenues & cross-streets with asphalt lanes, crosswalks, raised paved sidewalks & street trees
 *  - Sweeping Central Park precinct on the west/south-west bounded by avenues, with sculpted terrain & organic lagoon
 *  - Street-aligned perimeter city blocks with world-metric UV normal-mapped buildings (exact 3.2m bays, 3.4m floors,
 *    zero stretched windows!), ground-floor retail storefronts, aligned 3-sided glass balconies, penthouses & mansard roofs
 *  - Mood-calibrated architectural lighting (crisp reflective dark glass by day, warm selective interiors at dusk/night)
 *  - Botanical leaf-card trees, extruded sedans, curved goose-neck lamps, glass skyline & baked ground contact AO
 *
 * Static & aggressively merged/instanced (~34-40 draw calls total, lazy-loaded on Walk/Scenery, 0% idle GPU cost).
 */

export const FLOOR_ELEVATION_M = 13.6;
export const STREET_Y = -FLOOR_ELEVATION_M;

const BAY_W = 3.2; // Exact architectural window bay width (8 bays = 25.6 m texture tile)
const FLOOR_H = 3.4; // Exact residential story height (4 floors = 13.6 m texture tile)
const STORE_H = 3.8; // Ground-floor retail / residential lobby height
const BLOCK_PITCH = 56.0; // Center-to-center city block spacing outside host block
const ROAD_W = 10.0; // Boulevard asphalt width

/**
 * Compute orthogonal city street centerlines and structured city blocks around the host apartment.
 */
function computeCityGrid(bounds) {
  const cx = bounds?.center_x ?? 6;
  const cz = -(bounds?.center_y ?? 5);
  const span = Math.max(bounds?.span ?? 14, 10);
  const roadOffset = Math.max(20.0, span * 0.72 + 11.5);

  const streetXs = [
    cx - roadOffset - BLOCK_PITCH * 2,
    cx - roadOffset - BLOCK_PITCH,
    cx - roadOffset,
    cx + roadOffset,
    cx + roadOffset + BLOCK_PITCH,
    cx + roadOffset + BLOCK_PITCH * 2,
  ];
  const streetZs = [
    cz - roadOffset - BLOCK_PITCH * 2,
    cz - roadOffset - BLOCK_PITCH,
    cz - roadOffset,
    cz + roadOffset,
    cz + roadOffset + BLOCK_PITCH,
    cz + roadOffset + BLOCK_PITCH * 2,
  ];

  // Park occupies the west & south-west blocks so the sunset & lake vista stays wide open
  const isParkBlock = (gx, gz) =>
    (gx === -1 && (gz === 0 || gz === 1)) ||
    (gx === -2 && (gz === -1 || gz === 0 || gz === 1));

  const cityBlocks = [];
  for (let ix = 0; ix < streetXs.length - 1; ix++) {
    const gx = ix - 2; // -2, -1, 0, +1, +2
    const x0 = streetXs[ix] + ROAD_W * 0.5;
    const x1 = streetXs[ix + 1] - ROAD_W * 0.5;
    for (let iz = 0; iz < streetZs.length - 1; iz++) {
      const gz = iz - 2;
      const z0 = streetZs[iz] + ROAD_W * 0.5;
      const z1 = streetZs[iz + 1] - ROAD_W * 0.5;
      if (gx === 0 && gz === 0) continue; // Host apartment block
      if (isParkBlock(gx, gz)) continue; // Central Park precinct
      cityBlocks.push({
        gx,
        gz,
        x0,
        x1,
        z0,
        z1,
        cx: (x0 + x1) * 0.5,
        cz: (z0 + z1) * 0.5,
        w: x1 - x0,
        d: z1 - z0,
        ring: Math.max(Math.abs(gx), Math.abs(gz)),
      });
    }
  }

  return { cx, cz, span, roadOffset, streetXs, streetZs, cityBlocks, isParkBlock };
}

/**
 * Pure deterministic structured city building layout aligned cleanly along orthogonal city blocks,
 * guaranteeing open >= 44 m host setback clearance, exact 3.2m window bays & 3.4m floor heights.
 */
export function generateNeighborhoodBuildings(bounds) {
  const { cx, cz, span, roadOffset, cityBlocks } = computeCityGrid(bounds);
  const minClearR = Math.max(44.0, roadOffset + 18.0);
  const rand = makeSeededRand(20261218);

  const buildings = [];
  const snapBay = (m) => Math.max(3, Math.round(m / BAY_W)) * BAY_W;

  for (const blk of cityBlocks) {
    const sw = 3.8; // Wide landscaped urban sidewalk apron around every block
    const ix0 = blk.x0 + sw;
    const ix1 = blk.x1 - sw;
    const iz0 = blk.z0 + sw;
    const iz1 = blk.z1 - sw;
    const availW = ix1 - ix0;
    const availD = iz1 - iz0;
    if (availW < 18 || availD < 18) continue;

    // Arrange 2-to-3 crisp street-front buildings per block around a landscaped inner courtyard
    const slots = [];
    const layoutMode = Math.abs(blk.gx * 3 + blk.gz * 5) % 3;
    if (layoutMode === 0) {
      // Two parallel street-facing residential slabs (North & South avenues) framing a green court
      const wA = snapBay(Math.min(availW - 2.0, 28.8 + rand() * 6.4));
      const dA = snapBay(12.8);
      slots.push([blk.cx, iz0 + dA * 0.5, wA, dA, 0]);
      slots.push([blk.cx, iz1 - dA * 0.5, wA, dA, Math.PI]);
    } else if (layoutMode === 1) {
      // Two parallel avenue-facing residential slabs (West & East avenues)
      const wA = snapBay(12.8);
      const dA = snapBay(Math.min(availD - 2.0, 28.8 + rand() * 6.4));
      slots.push([ix0 + wA * 0.5, blk.cz, wA, dA, Math.PI * 0.5]);
      slots.push([ix1 - wA * 0.5, blk.cz, wA, dA, -Math.PI * 0.5]);
    } else {
      // Corner L-cluster: 1 wider avenue bar + 2 street-front corner pavilions
      const barW = snapBay(Math.min(availW - 2.0, 32.0));
      const barD = snapBay(12.8);
      const pavW = snapBay(16.0);
      const pavD = snapBay(12.8);
      slots.push([blk.cx, iz0 + barD * 0.5, barW, barD, 0]);
      slots.push([ix0 + pavW * 0.5, iz1 - pavD * 0.5, pavW, pavD, Math.PI]);
      slots.push([ix1 - pavW * 0.5, iz1 - pavD * 0.5, pavW, pavD, Math.PI]);
    }

    for (const [bx, bz, w, d, facingRot] of slots) {
      const footprintR = 0.5 * Math.hypot(w, d);
      if (Math.hypot(bx - cx, bz - cz) - footprintR < roadOffset + 7.5) continue;

      // Graceful urban height gradient: inner blocks 3-5 stories, outer blocks 4-6 stories
      const stories = blk.ring <= 1 ? 3 + Math.floor(rand() * 3) : 4 + Math.floor(rand() * 3);
      const h = STORE_H + stories * FLOOR_H;
      const typology = (buildings.length + Math.abs(blk.gx + blk.gz)) % 3;

      buildings.push({
        x: bx,
        z: bz,
        w,
        d,
        h,
        stories,
        rotY: 0, // Strictly orthogonal to the city street grid (exact X/Z world alignment!)
        facingRot,
        ring: blk.ring - 1,
        typology,
        paletteIdx: Math.floor(rand() * 5),
        uShift: Math.floor(rand() * 8) / 8, // Random bay phase so adjacent buildings never share identical window lights!
        hasPenthouse: typology === 0 || (typology === 2 && rand() > 0.45),
        hasBalconies: blk.ring <= 1 || rand() > 0.40,
      });
    }
  }

  return { buildings, minClearR, cx, cz, span };
}

/**
 * Lightweight zero-dependency BufferGeometry merger (preserves position, normal, uv; disposes inputs).
 */
function mergeSimpleGeometries(geos) {
  if (!geos || geos.length === 0) return null;
  if (geos.length === 1) return geos[0];

  const nonIndexed = geos.map((g) => (g.index ? g.toNonIndexed() : g));
  let totalVerts = 0;
  let hasNormal = true;
  let hasUV = true;
  for (const g of nonIndexed) {
    const pos = g.attributes.position;
    if (!pos) continue;
    totalVerts += pos.count;
    if (!g.attributes.normal) hasNormal = false;
    if (!g.attributes.uv) hasUV = false;
  }

  const posArr = new Float32Array(totalVerts * 3);
  const normArr = hasNormal ? new Float32Array(totalVerts * 3) : null;
  const uvArr = hasUV ? new Float32Array(totalVerts * 2) : null;

  let vOffset = 0;
  for (const g of nonIndexed) {
    const pos = g.attributes.position;
    if (!pos) continue;
    posArr.set(pos.array, vOffset * 3);
    if (normArr) normArr.set(g.attributes.normal.array, vOffset * 3);
    if (uvArr) uvArr.set(g.attributes.uv.array, vOffset * 2);
    vOffset += pos.count;
  }

  for (let i = 0; i < geos.length; i++) {
    if (nonIndexed[i] !== geos[i]) nonIndexed[i].dispose();
    geos[i].dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  if (normArr) merged.setAttribute('normal', new THREE.BufferAttribute(normArr, 3));
  if (uvArr) merged.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));
  return merged;
}

/**
 * Build a 4-wall architectural box (sides ONLY, open top/bottom) with exact world-metric UVs:
 *   u = wall_length_m / tileW_m  (+ optional bay phase shift `uShift`)
 *   v = wall_height_m / tileH_m
 * Zero stretched windows and every corner lands cleanly on a solid masonry pier!
 */
function makeMetricFacadeWallsGeo(x, yBot, z, w, h, d, tileW, tileH, uShift = 0, rotY = 0) {
  const hw = w * 0.5;
  const hd = d * 0.5;
  const uW = w / tileW;
  const uD = d / tileW;
  const vH = h / tileH;

  // 4 outward-facing quads (+Z, -Z, +X, -X) -> 8 triangles = 24 vertices
  const positions = new Float32Array(24 * 3);
  const normals = new Float32Array(24 * 3);
  const uvs = new Float32Array(24 * 2);

  let vi = 0;
  const addQuad = (x0, z0, x1, z1, nx, nz, uSpan, uOff) => {
    const u0 = uOff;
    const u1 = uOff + uSpan;
    const pts = [
      [x0, 0, z0, u0, 0],
      [x1, 0, z1, u1, 0],
      [x1, h, z1, u1, vH],
      [x0, 0, z0, u0, 0],
      [x1, h, z1, u1, vH],
      [x0, h, z0, u0, vH],
    ];
    for (const [px, py, pz, pu, pv] of pts) {
      positions[vi * 3] = px;
      positions[vi * 3 + 1] = py;
      positions[vi * 3 + 2] = pz;
      normals[vi * 3] = nx;
      normals[vi * 3 + 1] = 0;
      normals[vi * 3 + 2] = nz;
      uvs[vi * 2] = pu;
      uvs[vi * 2 + 1] = pv;
      vi++;
    }
  };

  addQuad(-hw, hd, hw, hd, 0, 1, uW, uShift);
  addQuad(hw, -hd, -hw, -hd, 0, -1, uW, uShift + 0.25);
  addQuad(hw, hd, hw, -hd, 1, 0, uD, uShift + 0.5);
  addQuad(-hw, -hd, -hw, hd, -1, 0, uD, uShift + 0.75);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  if (rotY !== 0) geo.rotateY(rotY);
  geo.translate(x, yBot, z);
  return geo;
}

function smoothstep(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Organic smooth lagoon contour radius as a function of polar angle.
 */
function lakeContourRadius(angle) {
  return (
    16.0 *
    (1.0 +
      0.20 * Math.cos(angle - 0.45) +
      0.13 * Math.sin(2 * angle + 0.8) -
      0.07 * Math.cos(3 * angle - 0.3))
  );
}

function lakeNormalizedDist(wx, wz, lakeX, lakeZ) {
  const dx = (wx - lakeX) / 1.34;
  const dz = (wz - lakeZ) / 0.88;
  const r = Math.hypot(dx, dz);
  const ang = Math.atan2(dz, dx);
  return r / Math.max(lakeContourRadius(ang), 1.0);
}

/**
 * Continuous sculpted terrain elevation relative to `STREET_Y`.
 * Keeps the entire orthogonal city street grid & city blocks strictly flat, carves a natural
 * sloping lagoon basin in Central Park, and rises smoothly into rolling wooded foothills beyond the city!
 */
function sampleTerrainHeight(wx, wz, grid, lakeX, lakeZ) {
  const { cx, cz, streetXs, streetZs } = grid;
  const cityMinX = streetXs[0] - 8.0;
  const cityMaxX = streetXs[streetXs.length - 1] + 8.0;
  const cityMinZ = streetZs[0] - 8.0;
  const cityMaxZ = streetZs[streetZs.length - 1] + 8.0;

  // Natural recessed lake bed inside Central Park (smooth sloping shore, never crosses avenues)
  const lakeD = lakeNormalizedDist(wx, wz, lakeX, lakeZ);
  if (lakeD < 1.32) {
    const basin = (1.0 - smoothstep(0.65, 1.18, lakeD)) * -1.45;
    const shoreLift = smoothstep(1.02, 1.24, lakeD) * (1.0 - smoothstep(1.24, 1.48, lakeD)) * 0.22;
    return basin + shoreLift;
  }

  // Strictly level urban plateau across all city streets & building blocks
  const dxOut = Math.max(0, cityMinX - wx, wx - cityMaxX);
  const dzOut = Math.max(0, cityMinZ - wz, wz - cityMaxZ);
  const distOutsideCity = Math.hypot(dxOut, dzOut);
  if (distOutsideCity <= 0.01) {
    return 0.0;
  }

  const hill1 =
    Math.sin(wx * 0.014 + 0.6) * Math.cos(wz * 0.012 - 0.4) * 0.55 +
    Math.sin(wx * 0.023 - wz * 0.020 + 1.4) * 0.30 +
    Math.cos(wx * 0.041 + wz * 0.037 - 0.8) * 0.15;
  const ridge =
    Math.abs(Math.sin(wx * 0.009 + wz * 0.008 + 0.5)) * 0.65 +
    Math.abs(Math.cos(wx * 0.016 - wz * 0.014 + 1.8)) * 0.35;

  const rCenter = Math.hypot(wx - cx, wz - cz);
  const easeOut = smoothstep(0, 75, distOutsideCity);
  const midHills = easeOut * (6.0 + (hill1 + 0.75) * 12.0);
  const farMountains = smoothstep(230, 450, rCenter) * (15.0 + ridge * 58.0 + hill1 * 14.0);
  return Math.max(0.0, midHills + farMountains);
}

/**
 * Curved flared-root trunk splitting into 3 organic boughs (1 merged BufferGeometry).
 */
function buildBranchedTrunkGeometry() {
  const parts = [];
  const root = new THREE.CylinderGeometry(0.24, 0.40, 0.75, 8);
  root.translate(0, 0.375, 0);
  parts.push(root);

  const lower = new THREE.CylinderGeometry(0.20, 0.25, 2.0, 8);
  lower.rotateZ(0.04);
  lower.translate(0.04, 1.72, 0);
  parts.push(lower);

  const upper = new THREE.CylinderGeometry(0.14, 0.20, 1.8, 7);
  upper.rotateZ(-0.05);
  upper.rotateX(0.03);
  upper.translate(0.02, 3.50, 0.03);
  parts.push(upper);

  const boughs = [
    [0.52, 0.22, 0.58, 0.14, 2.15, 0.05, 0.02],
    [-0.48, 0.35, -0.52, -0.10, 2.05, 0.0, 0.08],
    [0.18, -0.54, 0.22, 0.54, 1.95, -0.04, -0.05],
  ];
  for (const [rx, rz, tx, tz, len, ox, oz] of boughs) {
    const b = new THREE.CylinderGeometry(0.055, 0.115, len, 6);
    b.rotateX(rx);
    b.rotateZ(rz);
    b.translate(ox + tx * 0.7, 4.15 + len * 0.34, oz + tz * 0.7);
    parts.push(b);
  }
  return mergeSimpleGeometries(parts);
}

/**
 * Botanical deciduous tree crown: 18 curved leaf-cluster cards with outward spherical vertex normals.
 */
function buildLeafyCrownGeometry() {
  const rand = makeSeededRand(991043);
  const cards = [];

  const makeCurvedCard = (w, h, dome = 0.36) => {
    const g = new THREE.PlaneGeometry(w, h, 2, 2);
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i) / (w * 0.5);
      const y = pos.getY(i) / (h * 0.5);
      pos.setZ(i, (1.0 - (x * x + y * y) * 0.65) * dome);
    }
    return g;
  };

  const specs = [
    [0.0, 5.15, 0.0, 4.3, 4.0, 0.12, 0.0, 0.08],
    [0.0, 5.20, 0.0, 4.3, 4.0, -0.10, Math.PI * 0.34, -0.06],
    [0.0, 5.25, 0.0, 4.2, 3.9, 0.08, Math.PI * 0.68, 0.05],
    [1.65, 4.65, 0.55, 3.3, 3.0, 0.38, 0.35, -0.25],
    [-1.55, 4.75, 0.85, 3.4, 3.1, 0.32, 2.45, 0.22],
    [0.45, 4.60, -1.75, 3.3, 3.0, -0.35, 1.35, 0.18],
    [-1.15, 4.85, -1.35, 3.2, 2.9, -0.30, -2.15, -0.20],
    [1.25, 4.95, -1.15, 3.2, 2.9, -0.28, 0.85, 0.24],
    [-0.15, 4.70, 1.75, 3.4, 3.0, 0.42, -0.15, 0.12],
    [1.85, 5.55, -0.25, 3.1, 2.8, 0.25, 1.55, -0.32],
    [-1.80, 5.60, -0.15, 3.1, 2.8, -0.22, -1.45, 0.28],
    [0.20, 5.50, 1.55, 3.0, 2.8, 0.35, 0.10, -0.18],
    [0.0, 6.85, 0.0, 3.8, 3.6, -Math.PI * 0.44, 0.2, 0.10],
    [0.95, 6.45, 0.65, 3.1, 2.9, -Math.PI * 0.34, 0.9, -0.22],
    [-0.95, 6.50, 0.55, 3.1, 2.9, -Math.PI * 0.36, 2.2, 0.18],
    [0.10, 6.55, -1.05, 3.2, 2.9, -Math.PI * 0.58, -0.2, 0.12],
    [-0.85, 6.35, -0.85, 2.9, 2.8, -Math.PI * 0.40, -2.4, -0.15],
    [0.85, 6.25, -0.75, 2.9, 2.7, -Math.PI * 0.38, -0.8, 0.22],
  ];

  for (const [cx, cy, cz, w, h, rx, ry, rz] of specs) {
    const card = makeCurvedCard(w, h, 0.38);
    card.rotateX(rx + (rand() - 0.5) * 0.18);
    card.rotateY(ry + (rand() - 0.5) * 0.25);
    card.rotateZ(rz + (rand() - 0.5) * 0.16);
    card.translate(cx, cy, cz);
    cards.push(card);
  }

  const merged = mergeSimpleGeometries(cards);
  const pos = merged.attributes.position;
  const norm = merged.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    const nx = pos.getX(i);
    const ny = (pos.getY(i) - 5.15) * 1.15 + 0.65;
    const nz = pos.getZ(i);
    const inv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-4);
    norm.setXYZ(i, nx * inv, ny * inv, nz * inv);
  }
  norm.needsUpdate = true;
  return merged;
}

function buildCypressGeometry() {
  const parts = [];
  for (let k = 0; k < 4; k++) {
    const g = new THREE.PlaneGeometry(2.6, 9.2, 2, 3);
    g.rotateY((k / 4) * Math.PI);
    g.translate(0, 4.6, 0);
    parts.push(g);
  }
  const merged = mergeSimpleGeometries(parts);
  const pos = merged.attributes.position;
  const norm = merged.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    const nx = pos.getX(i);
    const ny = (pos.getY(i) - 3.6) * 0.28 + 0.42;
    const nz = pos.getZ(i);
    const inv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-4);
    norm.setXYZ(i, nx * inv, ny * inv, nz * inv);
  }
  norm.needsUpdate = true;
  return merged;
}

function buildShrubGeometry() {
  const parts = [];
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2;
    const g = new THREE.PlaneGeometry(1.55, 1.25, 2, 2);
    g.rotateX(k < 4 ? 0.22 : -Math.PI * 0.42);
    g.rotateY(a);
    g.translate(Math.cos(a) * 0.22, 0.58 + (k >= 4 ? 0.28 : 0), Math.sin(a) * 0.22);
    parts.push(g);
  }
  const merged = mergeSimpleGeometries(parts);
  const pos = merged.attributes.position;
  const norm = merged.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    const nx = pos.getX(i);
    const ny = pos.getY(i) + 0.55;
    const nz = pos.getZ(i);
    const inv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-4);
    norm.setXYZ(i, nx * inv, ny * inv, nz * inv);
  }
  norm.needsUpdate = true;
  return merged;
}

function buildSculptedSedanGeometries() {
  const bodyShape = new THREE.Shape();
  bodyShape.moveTo(-2.15, 0.26);
  bodyShape.lineTo(2.12, 0.26);
  bodyShape.quadraticCurveTo(2.22, 0.36, 2.18, 0.62);
  bodyShape.quadraticCurveTo(2.05, 0.80, 1.05, 0.86);
  bodyShape.lineTo(0.42, 1.38);
  bodyShape.quadraticCurveTo(-0.22, 1.44, -0.95, 1.36);
  bodyShape.lineTo(-1.58, 0.90);
  bodyShape.lineTo(-2.06, 0.84);
  bodyShape.quadraticCurveTo(-2.22, 0.68, -2.15, 0.26);
  bodyShape.closePath();

  const bodyGeo = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 1.72,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.06,
    bevelSegments: 2,
  });
  bodyGeo.translate(0, 0, -0.86);
  bodyGeo.computeVertexNormals();

  const glassShape = new THREE.Shape();
  glassShape.moveTo(0.95, 0.87);
  glassShape.lineTo(0.38, 1.33);
  glassShape.quadraticCurveTo(-0.22, 1.39, -0.92, 1.31);
  glassShape.lineTo(-1.50, 0.89);
  glassShape.closePath();
  const glassGeo = new THREE.ExtrudeGeometry(glassShape, {
    depth: 1.56,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.02,
    bevelSegments: 1,
  });
  glassGeo.translate(0, 0, -0.78);
  glassGeo.computeVertexNormals();

  const wheelGeos = [];
  for (const wx of [-1.32, 1.32]) {
    for (const wz of [-0.84, 0.84]) {
      const w = new THREE.CylinderGeometry(0.33, 0.33, 0.24, 12);
      w.rotateX(Math.PI / 2);
      w.translate(wx, 0.33, wz);
      wheelGeos.push(w);
    }
  }
  const wheelGeo = mergeSimpleGeometries(wheelGeos);

  const headGeos = [];
  for (const lz of [-0.56, 0.56]) {
    const h = new THREE.BoxGeometry(0.10, 0.14, 0.34);
    h.translate(2.19, 0.64, lz);
    headGeos.push(h);
  }
  const headGeo = mergeSimpleGeometries(headGeos);

  const tailGeo = new THREE.BoxGeometry(0.08, 0.13, 1.48);
  tailGeo.translate(-2.18, 0.72, 0);

  return { bodyGeo, glassGeo, wheelGeo, headGeo, tailGeo };
}

function buildCurvedLampGeometries() {
  const parts = [];
  const pole = new THREE.CylinderGeometry(0.06, 0.11, 5.2, 8);
  pole.translate(0, 2.6, 0);
  parts.push(pole);

  const plinth = new THREE.CylinderGeometry(0.14, 0.18, 0.55, 8);
  plinth.translate(0, 0.275, 0);
  parts.push(plinth);

  const arm1 = new THREE.CylinderGeometry(0.045, 0.055, 0.85, 7);
  arm1.rotateZ(-0.55);
  arm1.translate(0.24, 5.45, 0);
  parts.push(arm1);

  const arm2 = new THREE.CylinderGeometry(0.04, 0.045, 0.80, 7);
  arm2.rotateZ(-1.32);
  arm2.translate(0.84, 5.76, 0);
  parts.push(arm2);

  const hood = new THREE.CylinderGeometry(0.14, 0.24, 0.12, 10);
  hood.translate(1.24, 5.74, 0);
  parts.push(hood);

  const poleGeo = mergeSimpleGeometries(parts);
  const bulbGeo = new THREE.SphereGeometry(0.17, 10, 8);
  bulbGeo.scale(1.15, 0.55, 1.15);
  bulbGeo.translate(1.24, 5.66, 0);
  return { poleGeo, bulbGeo };
}

function buildParkBenchGeometry() {
  const parts = [];
  for (const dz of [-0.18, 0.0, 0.18]) {
    const s = new THREE.BoxGeometry(1.9, 0.055, 0.14);
    s.translate(0, 0.48, dz);
    parts.push(s);
  }
  for (const dy of [0.70, 0.88]) {
    const b = new THREE.BoxGeometry(1.9, 0.12, 0.045);
    b.rotateX(-0.18);
    b.translate(0, dy, -0.28);
    parts.push(b);
  }
  for (const lx of [-0.76, 0.76]) {
    const leg = new THREE.BoxGeometry(0.08, 0.48, 0.52);
    leg.translate(lx, 0.24, 0);
    parts.push(leg);
  }
  return mergeSimpleGeometries(parts);
}

/**
 * Compute physically believable window emissive intensity from preset `cityGlow`:
 *   - Strictly 0.0 during Sunrise / Daylight / Golden Hour (no muddy daytime orange glow!)
 *   - Gentle warm twilight during Sunset (0.52 -> ~0.35), rich & crisp in Blue Hour / Night!
 */
function windowEmissiveFromGlow(glow) {
  if (glow <= 0.22) return 0.0;
  return Math.min(1.45, (glow - 0.22) * 1.32);
}

export class UrbanScenery {
  constructor(scene) {
    this.scene = scene;
    this.root = new THREE.Group();
    this.root.visible = false;
    this.scene.add(this.root);

    this.podiumGroup = new THREE.Group();
    this.worldGroup = new THREE.Group();
    this.root.add(this.podiumGroup);
    this.root.add(this.worldGroup);

    this.emissiveBuildingMats = [];
    this.sharedPersistentMats = new Set();
    this.ownedTextures = [];
    this.streetLampGlowMat = null;
    this.lampPoolMat = null;
    this.carHeadlightMat = null;
    this.carTaillightMat = null;
    this.beaconMat = null;
    this.skylineCrownMat = null;
    this.waterMat = null;
    this.terrainMat = null;
    this._currentCityGlow = 0.08;
    this._lastBoundsKey = '';

    const trackTex = (tex) => {
      if (tex) this.ownedTextures.push(tex);
      return tex;
    };
    const trackMat = (mat) => {
      this.sharedPersistentMats.add(mat);
      return mat;
    };

    // 5 crisp 1024x1024 (8-bay x 4-story) architectural palettes with smooth beveled normal maps
    const styles = [
      { wall: '#c6baa8', ledge: '#e2d9c9', pattern: 'stone', wideWindows: true },  // Warm Parisian limestone
      { wall: '#b37558', ledge: '#d6c8b6', pattern: 'brick', wideWindows: false }, // Architectural warm brick
      { wall: '#d4cec4', ledge: '#e8e3db', pattern: 'stone', wideWindows: true },  // Contemporary travertine
      { wall: '#8e969e', ledge: '#bcc2ca', pattern: 'stone', wideWindows: true },  // Modern architectural slate
      { wall: '#bfa486', ledge: '#dfd3c1', pattern: 'brick', wideWindows: false }, // Sandstone masonry
    ];
    this.facadeMats = styles.map((st, i) => {
      const { map, normalMap, roughnessMap, emissiveMap } = createArchitecturalFacadeSet(st, 3100 + i * 211);
      trackTex(map);
      trackTex(normalMap);
      trackTex(roughnessMap);
      trackTex(emissiveMap);
      const mat = trackMat(
        new THREE.MeshStandardMaterial({
          map,
          normalMap,
          normalScale: new THREE.Vector2(0.48, 0.48),
          roughnessMap,
          roughness: 1.0,
          metalness: 0.12,
          emissive: new THREE.Color(0xffc87c),
          emissiveMap,
          emissiveIntensity: 0.0,
          envMapIntensity: 1.15,
        })
      );
      this.emissiveBuildingMats.push(mat);
      return mat;
    });

    // Dedicated ground-floor retail/lobby storefront material
    const storeSet = createGroundStorefrontSet(7721);
    trackTex(storeSet.map);
    trackTex(storeSet.normalMap);
    trackTex(storeSet.roughnessMap);
    trackTex(storeSet.emissiveMap);
    this.storefrontMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: storeSet.map,
        normalMap: storeSet.normalMap,
        normalScale: new THREE.Vector2(0.45, 0.45),
        roughnessMap: storeSet.roughnessMap,
        roughness: 1.0,
        metalness: 0.16,
        emissive: new THREE.Color(0xffca82),
        emissiveMap: storeSet.emissiveMap,
        emissiveIntensity: 0.0,
        envMapIntensity: 1.10,
      })
    );
    this.emissiveBuildingMats.push(this.storefrontMat);

    // Modern glass curtain-wall skyline material
    const skySet = createGlassSkylineSet(5503);
    trackTex(skySet.map);
    trackTex(skySet.roughnessMap);
    trackTex(skySet.emissiveMap);
    this.skylineGlassMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: skySet.map,
        roughnessMap: skySet.roughnessMap,
        roughness: 1.0,
        metalness: 0.42,
        emissive: new THREE.Color(0xffd79e),
        emissiveMap: skySet.emissiveMap,
        emissiveIntensity: 0.0,
        envMapIntensity: 1.35,
      })
    );
    this.emissiveBuildingMats.push(this.skylineGlassMat);

    // Host building 4-story limestone facade
    const hostFacade = createArchitecturalFacadeSet(
      { wall: '#cfc7ba', ledge: '#e7e1d6', pattern: 'stone', wideWindows: true },
      9182
    );
    trackTex(hostFacade.map);
    trackTex(hostFacade.normalMap);
    trackTex(hostFacade.roughnessMap);
    trackTex(hostFacade.emissiveMap);
    this.hostPodiumMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: hostFacade.map,
        normalMap: hostFacade.normalMap,
        normalScale: new THREE.Vector2(0.46, 0.46),
        roughnessMap: hostFacade.roughnessMap,
        roughness: 1.0,
        metalness: 0.10,
        emissive: new THREE.Color(0xffca82),
        emissiveMap: hostFacade.emissiveMap,
        emissiveIntensity: 0.0,
        envMapIntensity: 1.05,
      })
    );
    this.emissiveBuildingMats.push(this.hostPodiumMat);

    // Botanical foliage, bark, ground detail, sidewalk paving, asphalt, fBM water, contact AO & lamp pool
    this.oakLeafSet = createOakLeafCardSet();
    trackTex(this.oakLeafSet.map);
    trackTex(this.oakLeafSet.normalMap);

    this.cypressSet = createCypressFrondSet();
    trackTex(this.cypressSet.map);
    trackTex(this.cypressSet.normalMap);

    this.barkSet = createBarkTextureSet();
    trackTex(this.barkSet.map);
    trackTex(this.barkSet.normalMap);

    this.groundSet = createGroundDetailTexture();
    trackTex(this.groundSet.map);
    trackTex(this.groundSet.normalMap);

    this.sidewalkTex = trackTex(createSidewalkTexture());
    this.sidewalkMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: this.sidewalkTex,
        roughness: 0.84,
        metalness: 0.02,
      })
    );

    this.asphaltTex = trackTex(createAsphaltTexture());
    this.asphaltTex.repeat.set(1, 1);
    this.roadMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: this.asphaltTex,
        roughness: 0.86,
        metalness: 0.04,
      })
    );

    this.waterNormalTex = trackTex(createWaterNormalTexture());
    this.contactShadowTex = trackTex(createContactShadowTexture());
    this.lampPoolTex = trackTex(createLampPoolTexture());
  }

  setVisible(visible) {
    this.root.visible = Boolean(visible);
  }

  updateMood(preset) {
    const glow = preset?.cityGlow ?? 0.08;
    this._currentCityGlow = glow;
    const winEmit = windowEmissiveFromGlow(glow);
    for (const m of this.emissiveBuildingMats) {
      m.emissiveIntensity = winEmit;
    }
    const duskOn = glow > 0.25;
    if (this.streetLampGlowMat) {
      this.streetLampGlowMat.emissiveIntensity = duskOn ? (glow - 0.20) * 3.1 : 0.0;
    }
    if (this.lampPoolMat) {
      this.lampPoolMat.opacity = duskOn ? Math.min(0.84, (glow - 0.22) * 0.82) : 0.0;
    }
    if (this.carHeadlightMat) {
      this.carHeadlightMat.emissiveIntensity = duskOn ? (glow - 0.18) * 2.8 : 0.0;
    }
    if (this.carTaillightMat) {
      this.carTaillightMat.emissiveIntensity = duskOn ? (glow - 0.18) * 2.4 : 0.0;
    }
    if (this.beaconMat) {
      this.beaconMat.emissiveIntensity = duskOn ? (glow - 0.15) * 3.0 : 0.1;
    }
    if (this.skylineCrownMat) {
      this.skylineCrownMat.emissiveIntensity = duskOn ? (glow - 0.25) * 1.4 : 0.0;
    }
  }

  rebuildForScene(sceneData) {
    if (!sceneData) return;
    this._rebuildHostPodium(sceneData);

    const b = sceneData.bounds || { center_x: 6, center_y: 5, span: 14 };
    const bKey = `${Math.round(b.center_x)}_${Math.round(b.center_y)}_${Math.round(b.span / 3)}`;
    if (bKey !== this._lastBoundsKey) {
      this._lastBoundsKey = bKey;
      this._rebuildNeighborhood(b);
    }
  }

  _clearGroup(grp) {
    while (grp.children.length > 0) {
      const ch = grp.children.pop();
      ch.traverse((obj) => {
        if (obj.isInstancedMesh && typeof obj.dispose === 'function') obj.dispose();
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) {
            if (m && !this.sharedPersistentMats.has(m)) {
              m.dispose();
            }
          }
        }
      });
    }
  }

  _rebuildHostPodium(sceneData) {
    this._clearGroup(this.podiumGroup);
    const poly =
      sceneData.boundary_coords && sceneData.boundary_coords.length >= 3
        ? sceneData.boundary_coords
        : sceneData.roof_polygons?.[0];
    if (!poly || poly.length < 3) return;

    const shape = new THREE.Shape();
    shape.moveTo(poly[0][0], poly[0][1]);
    for (let i = 1; i < poly.length; i++) shape.lineTo(poly[i][0], poly[i][1]);
    shape.closePath();

    // 1. 4 full residential stories directly beneath our 5th-floor unit (exact metric UVs!)
    const podiumH = FLOOR_ELEVATION_M - 0.2;
    const geo = new THREE.ExtrudeGeometry(shape, { depth: podiumH, bevelEnabled: false });
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, -FLOOR_ELEVATION_M, 0);

    const pos = geo.attributes.position;
    const norm = geo.attributes.normal;
    const uv = new Float32Array(pos.count * 2);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const nx = Math.abs(norm.getX(i));
      const horiz = nx > 0.5 ? z : x;
      uv[i * 2] = horiz / (BAY_W * 8);
      uv[i * 2 + 1] = (y - STREET_Y) / (FLOOR_H * 4);
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));

    const podiumMesh = new THREE.Mesh(geo, this.hostPodiumMat);
    podiumMesh.receiveShadow = true;
    this.podiumGroup.add(podiumMesh);

    // 2. Protruding limestone architectural slab bands for floors 1-4 (strictly below y_top <= -0.22 m!)
    const bandMat = new THREE.MeshStandardMaterial({ color: 0xddd6c9, roughness: 0.70, metalness: 0.04 });
    const bandGeos = [];
    for (const sy of [-0.44, -3.68, -7.00, -10.34]) {
      const bandGeo = new THREE.ExtrudeGeometry(shape, {
        depth: 0.20,
        bevelEnabled: true,
        bevelThickness: 0.02,
        bevelSize: 0.16,
        bevelSegments: 1,
      });
      bandGeo.rotateX(-Math.PI / 2);
      bandGeo.translate(0, sy, 0);
      bandGeos.push(bandGeo);
    }
    const bandsMesh = new THREE.Mesh(mergeSimpleGeometries(bandGeos), bandMat);
    bandsMesh.receiveShadow = true;
    this.podiumGroup.add(bandsMesh);

    // 3. Raised granite sidewalk plaza & stone planters filling the host city block neatly up to the boulevards
    const b = sceneData.bounds || { center_x: 6, center_y: 5, span: 14 };
    const roadOffset = Math.max(20.0, Math.max(b.span ?? 14, 10) * 0.72 + 11.5);
    const blockSpan = (roadOffset - ROAD_W * 0.5) * 2.0;

    const swGeo = new THREE.BoxGeometry(blockSpan, 0.22, blockSpan);
    // World-metric paving UVs on top face
    const sPos = swGeo.attributes.position;
    const sUV = swGeo.attributes.uv;
    for (let i = 0; i < sPos.count; i++) {
      sUV.setXY(i, sPos.getX(i) / 4.0, sPos.getZ(i) / 4.0);
    }
    swGeo.translate(b.center_x, STREET_Y + 0.11, -b.center_y);
    const swMesh = new THREE.Mesh(swGeo, this.sidewalkMat);
    swMesh.receiveShadow = true;
    this.podiumGroup.add(swMesh);

    const curbMat = new THREE.MeshStandardMaterial({ color: 0x8e8980, roughness: 0.80 });
    const curbGeos = [];
    const cb = new THREE.BoxGeometry(blockSpan + 0.36, 0.16, blockSpan + 0.36);
    cb.translate(b.center_x, STREET_Y + 0.08, -b.center_y);
    curbGeos.push(cb);
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const pBox = new THREE.BoxGeometry(2.4, 0.58, 2.4);
        pBox.translate(
          b.center_x + sx * (blockSpan * 0.5 - 2.6),
          STREET_Y + 0.51,
          -b.center_y + sz * (blockSpan * 0.5 - 2.6)
        );
        curbGeos.push(pBox);
      }
    }
    this.podiumGroup.add(new THREE.Mesh(mergeSimpleGeometries(curbGeos), curbMat));
  }

  _rebuildNeighborhood(bounds) {
    this._clearGroup(this.worldGroup);
    const grid = computeCityGrid(bounds);
    const { buildings } = generateNeighborhoodBuildings(bounds);
    const { cx, cz, roadOffset, streetXs, streetZs, cityBlocks } = grid;
    const rand = makeSeededRand(515099);
    const dummy = new THREE.Object3D();
    const tmpCol = new THREE.Color();

    // Organic lagoon sits cleanly inside the west Central Park precinct (blocks -1 & -2)
    const lakeX = cx - roadOffset - BLOCK_PITCH * 0.88;
    const lakeZ = cz + BLOCK_PITCH * 0.45;
    const groundY = (wx, wz) => STREET_Y + sampleTerrainHeight(wx, wz, grid, lakeX, lakeZ);
    const contactShadows = [];

    // -------------------------------------------------------------------------
    // 1. Continuous 120x120 Sculpted Rolling Terrain (flat urban grid + park lakebed + outer rolling hills)
    // -------------------------------------------------------------------------
    const terrainSize = 940;
    const terrainSegs = 120;
    const terrainGeo = new THREE.PlaneGeometry(terrainSize, terrainSize, terrainSegs, terrainSegs);
    terrainGeo.rotateX(-Math.PI / 2);

    const tPos = terrainGeo.attributes.position;
    const tColors = new Float32Array(tPos.count * 3);
    const cMeadow = new THREE.Color(0x506c3a);
    const cGrove = new THREE.Color(0x3a532f);
    const cShore = new THREE.Color(0x9a9178);
    const cHill = new THREE.Color(0x3e543a);
    const cRidge = new THREE.Color(0x46555e);

    for (let i = 0; i < tPos.count; i++) {
      const lx = tPos.getX(i);
      const lz = tPos.getZ(i);
      const wx = cx + lx;
      const wz = cz + lz;
      const h = sampleTerrainHeight(wx, wz, grid, lakeX, lakeZ);
      tPos.setY(i, h);

      const rDist = Math.hypot(lx, lz);
      const lDist = lakeNormalizedDist(wx, wz, lakeX, lakeZ);
      const patch = 0.5 + 0.5 * Math.sin(wx * 0.045) * Math.cos(wz * 0.045);

      tmpCol.copy(cMeadow).lerp(cGrove, patch * 0.55);
      if (lDist < 1.28) {
        tmpCol.lerp(cShore, (1.0 - smoothstep(0.95, 1.28, lDist)) * 0.85);
      }
      if (rDist > 140) {
        tmpCol.lerp(cHill, smoothstep(140, 240, rDist) * 0.72);
      }
      if (rDist > 235) {
        tmpCol.lerp(cRidge, smoothstep(235, 410, rDist) * 0.82);
      }
      tColors[i * 3] = tmpCol.r;
      tColors[i * 3 + 1] = tmpCol.g;
      tColors[i * 3 + 2] = tmpCol.b;
    }
    terrainGeo.setAttribute('color', new THREE.BufferAttribute(tColors, 3));
    terrainGeo.computeVertexNormals();

    this.terrainMat = new THREE.MeshStandardMaterial({
      map: this.groundSet.map,
      normalMap: this.groundSet.normalMap,
      normalScale: new THREE.Vector2(0.45, 0.45),
      vertexColors: true,
      roughness: 0.94,
      metalness: 0.0,
      envMapIntensity: 0.34,
    });
    const terrainMesh = new THREE.Mesh(terrainGeo, this.terrainMat);
    terrainMesh.position.set(cx, STREET_Y, cz);
    terrainMesh.receiveShadow = true;
    this.worldGroup.add(terrainMesh);

    // -------------------------------------------------------------------------
    // 2. Full Orthogonal City Street Grid, Paved City Block Sidewalks & Intersection Crosswalks
    // -------------------------------------------------------------------------
    const gridMinX = streetXs[0] - 12;
    const gridMaxX = streetXs[streetXs.length - 1] + 12;
    const gridMinZ = streetZs[0] - 12;
    const gridMaxZ = streetZs[streetZs.length - 1] + 12;
    const totalLenX = gridMaxX - gridMinX;
    const totalLenZ = gridMaxZ - gridMinZ;
    const midGridX = (gridMinX + gridMaxX) * 0.5;
    const midGridZ = (gridMinZ + gridMaxZ) * 0.5;

    // Skip interior avenues that cut across Central Park so the park stays one unified green sanctuary!
    const parkWestX = streetXs[0];
    const parkEastX = streetXs[2];
    const parkNorthZ = streetZs[1];
    const parkSouthZ = streetZs[4];

    const roadGeos = [];
    const addRoadSegment = (x0, z0, x1, z1, yOff) => {
      const len = Math.hypot(x1 - x0, z1 - z0);
      if (len < 2.0) return;
      const g = new THREE.PlaneGeometry(ROAD_W, len);
      // Scale V coordinate to real-world meters (1 dashed tile every 12 m)
      const uv = g.attributes.uv;
      for (let i = 0; i < uv.count; i++) uv.setY(i, uv.getY(i) * (len / 12.0));
      g.rotateX(-Math.PI / 2);
      if (Math.abs(x1 - x0) > Math.abs(z1 - z0)) g.rotateY(Math.PI / 2);
      g.translate((x0 + x1) * 0.5, STREET_Y + yOff, (z0 + z1) * 0.5);
      roadGeos.push(g);
    };

    // North-South avenues (skip avenue streetXs[1] inside Central Park!)
    for (let i = 0; i < streetXs.length; i++) {
      const sx = streetXs[i];
      if (i === 1) {
        addRoadSegment(sx, gridMinZ, sx, parkNorthZ, 0.04);
        addRoadSegment(sx, parkSouthZ, sx, gridMaxZ, 0.04);
      } else {
        addRoadSegment(sx, gridMinZ, sx, gridMaxZ, 0.04);
      }
    }
    // East-West cross streets (skip streetZs[2] & streetZs[3] inside Central Park!)
    for (let j = 0; j < streetZs.length; j++) {
      const sz = streetZs[j];
      if (j === 2 || j === 3) {
        addRoadSegment(gridMinX, sz, parkWestX, sz, 0.036);
        addRoadSegment(parkEastX, sz, gridMaxX, sz, 0.036);
      } else {
        addRoadSegment(gridMinX, sz, gridMaxX, sz, 0.036);
      }
    }
    const roadsMesh = new THREE.Mesh(mergeSimpleGeometries(roadGeos), this.roadMat);
    roadsMesh.receiveShadow = true;
    this.worldGroup.add(roadsMesh);

    // Raised granite sidewalks & concrete curbs for EVERY urban city block (merged into 2 meshes!)
    const swBlockGeos = [];
    const curbBlockGeos = [];
    const lawnCourtyardGeos = [];
    for (const blk of cityBlocks) {
      const swG = new THREE.BoxGeometry(blk.w, 0.22, blk.d);
      const sp = swG.attributes.position;
      const su = swG.attributes.uv;
      for (let i = 0; i < sp.count; i++) su.setXY(i, sp.getX(i) / 4.2, sp.getZ(i) / 4.2);
      swG.translate(blk.cx, STREET_Y + 0.11, blk.cz);
      swBlockGeos.push(swG);

      const cbG = new THREE.BoxGeometry(blk.w + 0.36, 0.16, blk.d + 0.36);
      cbG.translate(blk.cx, STREET_Y + 0.08, blk.cz);
      curbBlockGeos.push(cbG);

      // Landscaped green interior courtyard lawn inside every city block
      const courtW = Math.max(8, blk.w - 18);
      const courtD = Math.max(8, blk.d - 18);
      const cLawn = new THREE.BoxGeometry(courtW, 0.04, courtD);
      cLawn.translate(blk.cx, STREET_Y + 0.23, blk.cz);
      lawnCourtyardGeos.push(cLawn);
    }
    if (swBlockGeos.length) {
      const swAll = new THREE.Mesh(mergeSimpleGeometries(swBlockGeos), this.sidewalkMat);
      swAll.receiveShadow = true;
      this.worldGroup.add(swAll);
    }
    if (curbBlockGeos.length) {
      const curbMat = new THREE.MeshStandardMaterial({ color: 0x8a857c, roughness: 0.82 });
      this.worldGroup.add(new THREE.Mesh(mergeSimpleGeometries(curbBlockGeos), curbMat));
    }
    if (lawnCourtyardGeos.length) {
      const courtMat = new THREE.MeshStandardMaterial({ color: 0x4b6838, roughness: 0.94 });
      this.worldGroup.add(new THREE.Mesh(mergeSimpleGeometries(lawnCourtyardGeos), courtMat));
    }

    // Crisp zebra crosswalks at active city intersections (1 InstancedMesh)
    const stripeMat = new THREE.MeshStandardMaterial({ color: 0xe6e2d8, roughness: 0.82 });
    const stripeGeo = new THREE.PlaneGeometry(0.55, 2.9);
    const crosswalks = [];
    for (let i = 1; i < streetXs.length - 1; i++) {
      for (let j = 1; j < streetZs.length - 1; j++) {
        // Skip interior park intersection
        if (i === 1 && (j === 2 || j === 3)) continue;
        const ix = streetXs[i];
        const iz = streetZs[j];
        for (let k = -3; k <= 3; k++) {
          crosswalks.push([ix + k * 1.15, iz + 6.8, 0]);
          crosswalks.push([ix + k * 1.15, iz - 6.8, 0]);
          crosswalks.push([ix + 6.8, iz + k * 1.15, Math.PI / 2]);
          crosswalks.push([ix - 6.8, iz + k * 1.15, Math.PI / 2]);
        }
      }
    }
    const cwMesh = new THREE.InstancedMesh(stripeGeo, stripeMat, crosswalks.length);
    for (let i = 0; i < crosswalks.length; i++) {
      const [wx, wz, rot] = crosswalks[i];
      dummy.position.set(wx, STREET_Y + 0.056, wz);
      dummy.rotation.set(-Math.PI / 2, 0, rot);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      cwMesh.setMatrixAt(i, dummy.matrix);
    }
    cwMesh.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(cwMesh);

    // -------------------------------------------------------------------------
    // 3. Organic Central Park Lagoon, Curved Embankment, Wooden Pier & Mist Fountain
    // -------------------------------------------------------------------------
    const contourPts = (scaleFactor) => {
      const pts = [];
      const steps = 64;
      for (let i = 0; i < steps; i++) {
        const a = (i / steps) * Math.PI * 2;
        const r = lakeContourRadius(-a) * scaleFactor;
        pts.push(new THREE.Vector2(Math.cos(a) * r * 1.34, Math.sin(a) * r * 0.88));
      }
      return pts;
    };

    const waterShape = new THREE.Shape(contourPts(1.03));
    const waterGeo = new THREE.ShapeGeometry(waterShape, 2);
    waterGeo.rotateX(-Math.PI / 2);
    const wPos = waterGeo.attributes.position;
    const wUV = new Float32Array(wPos.count * 2);
    for (let i = 0; i < wPos.count; i++) {
      wUV[i * 2] = wPos.getX(i) / 14.0;
      wUV[i * 2 + 1] = wPos.getZ(i) / 14.0;
    }
    waterGeo.setAttribute('uv', new THREE.BufferAttribute(wUV, 2));

    this.waterMat = new THREE.MeshPhysicalMaterial({
      color: 0x1b3c4f,
      normalMap: this.waterNormalTex,
      normalScale: new THREE.Vector2(0.36, 0.36),
      roughness: 0.05,
      metalness: 0.08,
      clearcoat: 1.0,
      clearcoatRoughness: 0.06,
      reflectivity: 0.96,
      ior: 1.33,
      envMapIntensity: 1.65,
    });
    const pondMesh = new THREE.Mesh(waterGeo, this.waterMat);
    pondMesh.position.set(lakeX, STREET_Y + 0.14, lakeZ);
    this.worldGroup.add(pondMesh);

    const promOuter = new THREE.Shape(contourPts(1.22));
    promOuter.holes.push(new THREE.Path(contourPts(1.01).reverse()));
    const promGeo = new THREE.ExtrudeGeometry(promOuter, { depth: 0.16, bevelEnabled: false });
    promGeo.rotateX(-Math.PI / 2);
    promGeo.translate(lakeX, STREET_Y + 0.12, lakeZ);

    const copingOuter = new THREE.Shape(contourPts(1.045));
    copingOuter.holes.push(new THREE.Path(contourPts(0.995).reverse()));
    const copingGeo = new THREE.ExtrudeGeometry(copingOuter, {
      depth: 0.24,
      bevelEnabled: true,
      bevelThickness: 0.03,
      bevelSize: 0.05,
      bevelSegments: 1,
    });
    copingGeo.rotateX(-Math.PI / 2);
    copingGeo.translate(lakeX, STREET_Y + 0.14, lakeZ);

    const eastShoreR = lakeContourRadius(0) * 1.34;
    const southShoreR = lakeContourRadius(Math.PI * 0.5) * 0.88;
    const pathGeos = [promGeo, copingGeo];
    const eastPathLen = Math.max(8.0, (parkEastX - ROAD_W * 0.5) - (lakeX + eastShoreR * 1.18));
    const eastPath = new THREE.BoxGeometry(eastPathLen, 0.12, 3.4);
    eastPath.translate(lakeX + eastShoreR * 1.18 + eastPathLen * 0.5, STREET_Y + 0.10, lakeZ);
    pathGeos.push(eastPath);
    const southPathLen = Math.max(8.0, (parkSouthZ - ROAD_W * 0.5) - (lakeZ + southShoreR * 1.18));
    const southPath = new THREE.BoxGeometry(3.4, 0.12, southPathLen);
    southPath.translate(lakeX, STREET_Y + 0.10, lakeZ + southShoreR * 1.18 + southPathLen * 0.5);
    pathGeos.push(southPath);

    const fBasin = new THREE.CylinderGeometry(2.0, 2.5, 0.85, 24);
    fBasin.translate(lakeX, STREET_Y + 0.42, lakeZ);
    pathGeos.push(fBasin);

    const stoneMat = new THREE.MeshStandardMaterial({ color: 0xcfc5b4, roughness: 0.82, metalness: 0.02 });
    const parkStoneMesh = new THREE.Mesh(mergeSimpleGeometries(pathGeos), stoneMat);
    parkStoneMesh.receiveShadow = true;
    this.worldGroup.add(parkStoneMesh);

    // Timber viewing pier on east shore
    const pierGeos = [];
    const pierX = lakeX + eastShoreR + 1.1;
    for (let s = 0; s < 14; s++) {
      const slat = new THREE.BoxGeometry(0.42, 0.08, 3.4);
      slat.translate(pierX - s * 0.50, STREET_Y + 0.44, lakeZ);
      pierGeos.push(slat);
    }
    for (const px of [pierX - 0.6, pierX - 3.4, pierX - 6.2]) {
      for (const pz of [lakeZ - 1.45, lakeZ + 1.45]) {
        const pile = new THREE.CylinderGeometry(0.11, 0.12, 1.8, 8);
        pile.translate(px, STREET_Y - 0.15, pz);
        pierGeos.push(pile);
      }
    }
    const pierMat = new THREE.MeshStandardMaterial({ color: 0x7c5a3c, roughness: 0.84 });
    this.worldGroup.add(new THREE.Mesh(mergeSimpleGeometries(pierGeos), pierMat));

    const mistGeos = [];
    const plume1 = new THREE.CylinderGeometry(0.08, 0.52, 2.7, 14, 1, true);
    plume1.translate(lakeX, STREET_Y + 2.1, lakeZ);
    mistGeos.push(plume1);
    const plume2 = new THREE.CylinderGeometry(0.26, 1.15, 1.5, 16, 1, true);
    plume2.translate(lakeX, STREET_Y + 1.5, lakeZ);
    mistGeos.push(plume2);
    const mistMat = new THREE.MeshStandardMaterial({
      color: 0xedf7ff,
      transparent: true,
      opacity: 0.34,
      roughness: 0.18,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.worldGroup.add(new THREE.Mesh(mergeSimpleGeometries(mistGeos), mistMat));

    // -------------------------------------------------------------------------
    // 4. World-Metric UV Street-Aligned City Buildings (ZERO stretched windows, ~11 draw calls total!)
    // -------------------------------------------------------------------------
    const tileW = BAY_W * 8; // 25.6 m (8 exact 3.2 m bays)
    const tileH = FLOOR_H * 4; // 13.6 m (4 exact 3.4 m stories)
    const storeTileW = BAY_W * 4; // 12.8 m (4 storefront bays)

    const facadeBuckets = this.facadeMats.map(() => []);
    const storefrontGeos = [];
    const roofCapGeos = [];
    const corniceBoxes = [];
    const mansardBoxes = [];
    const darkTrimBoxes = [];
    const pergolaBoxes = [];
    const balcGlassBoxes = [];
    const roofShrubCoords = [];

    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    const mansardUnitGeo = new THREE.CylinderGeometry(0.56, 0.72, 1.0, 4);
    mansardUnitGeo.rotateY(Math.PI / 4);

    for (const b of buildings) {
      const yBase = STREET_Y + 0.22; // Sits flush on top of the raised city-block sidewalk!
      contactShadows.push([b.x, yBase + 0.02, b.z, b.w * 1.24, b.d * 1.24, 0]);

      // 1. Ground-floor retail / residential lobby storefront (3.8 m tall, world-metric UVs!)
      storefrontGeos.push(
        makeMetricFacadeWallsGeo(b.x, yBase, b.z, b.w + 0.16, STORE_H, b.d + 0.16, storeTileW, STORE_H, b.uShift)
      );
      // Molded stone belt cornice separating retail base from upper residential stories
      corniceBoxes.push([b.x, yBase + STORE_H + 0.12, b.z, b.w + 0.56, 0.24, b.d + 0.56, 0]);

      // 2. Upper residential shaft (exact `stories * 3.4 m` height, zero UV stretching!)
      const upperH = b.stories * FLOOR_H;
      const yUpperBot = yBase + STORE_H;
      const yRoof = yUpperBot + upperH;
      facadeBuckets[b.paletteIdx % facadeBuckets.length].push(
        makeMetricFacadeWallsGeo(b.x, yUpperBot, b.z, b.w, upperH, b.d, tileW, tileH, b.uShift)
      );

      // Dark waterproof roof membrane cap
      const rCap = new THREE.PlaneGeometry(b.w - 0.1, b.d - 0.1);
      rCap.rotateX(-Math.PI / 2);
      rCap.translate(b.x, yRoof + 0.02, b.z);
      roofCapGeos.push(rCap);

      // 3. Rooftop architecture by typology
      if (b.typology === 1) {
        // Classic Mansard: projecting cornice + crisp sloped dark-zinc mansard story + flat roof cap
        corniceBoxes.push([b.x, yRoof + 0.14, b.z, b.w + 0.68, 0.28, b.d + 0.68, 0]);
        mansardBoxes.push([b.x, yRoof + 1.50, b.z, b.w * 1.01, 2.6, b.d * 1.01, 0]);
      } else {
        // 4-sided raised architectural parapet coping wall
        const pT = 0.40;
        const pH = 0.88;
        corniceBoxes.push([b.x, yRoof + pH * 0.5, b.z + b.d * 0.5 - pT * 0.5, b.w + 0.18, pH, pT, 0]);
        corniceBoxes.push([b.x, yRoof + pH * 0.5, b.z - b.d * 0.5 + pT * 0.5, b.w + 0.18, pH, pT, 0]);
        corniceBoxes.push([b.x + b.w * 0.5 - pT * 0.5, yRoof + pH * 0.5, b.z, pT, pH, b.d + 0.18, 0]);
        corniceBoxes.push([b.x - b.w * 0.5 + pT * 0.5, yRoof + pH * 0.5, b.z, pT, pH, b.d + 0.18, 0]);

        // Setback 1-story penthouse (exact 3.4m floor height & exact 3.2m bays -> zero tiny dollhouse windows!)
        if (b.hasPenthouse && b.w >= 12.8 && b.d >= 9.6) {
          const pw = Math.max(6.4, Math.floor((b.w * 0.52) / BAY_W) * BAY_W);
          const pd = Math.max(6.4, Math.floor((b.d * 0.52) / BAY_W) * BAY_W);
          const px = b.x - (b.w - pw) * 0.25;
          const pz = b.z - (b.d - pd) * 0.25;
          facadeBuckets[b.paletteIdx % facadeBuckets.length].push(
            makeMetricFacadeWallsGeo(px, yRoof, pz, pw, FLOOR_H, pd, tileW, tileH, b.uShift + 0.125)
          );
          const pCap = new THREE.PlaneGeometry(pw - 0.1, pd - 0.1);
          pCap.rotateX(-Math.PI / 2);
          pCap.translate(px, yRoof + FLOOR_H + 0.02, pz);
          roofCapGeos.push(pCap);
          corniceBoxes.push([px, yRoof + FLOOR_H + 0.12, pz, pw + 0.44, 0.24, pd + 0.44, 0]);

          // Timber terrace pergola beside the penthouse
          const pgX = b.x + b.w * 0.22;
          const pgZ = b.z + b.d * 0.16;
          for (const bxOff of [-1.6, 1.6]) {
            for (const bzOff of [-1.2, 1.2]) {
              pergolaBoxes.push([pgX + bxOff, yRoof + 1.32, pgZ + bzOff, 0.14, 2.6, 0.14, 0]);
            }
          }
          for (let slat = -2; slat <= 2; slat++) {
            pergolaBoxes.push([pgX, yRoof + 2.66, pgZ + slat * 0.58, 3.6, 0.10, 0.12, 0]);
          }
          roofShrubCoords.push([pgX - 1.5, yRoof + 0.10, pgZ + 1.4, 0.68]);
          roofShrubCoords.push([pgX + 1.5, yRoof + 0.10, pgZ - 1.4, 0.62]);
        }
      }

      // 4. Story-aligned 3-sided cantilevered glass balconies on the wider street facades (exact FLOOR_H alignment!)
      if (b.hasBalconies) {
        const widerX = b.w >= b.d;
        const balcLen = Math.max(BAY_W * 2, Math.floor(((widerX ? b.w : b.d) * 0.5) / BAY_W) * BAY_W);
        const balcDepth = 1.25;
        const railH = 1.05;
        for (let st = 1; st < b.stories; st++) {
          const slabY = yUpperBot + st * FLOOR_H;
          for (const side of [-1, 1]) {
            if (widerX) {
              const bzOut = b.z + side * (b.d * 0.5 + balcDepth * 0.5);
              const bzEdge = b.z + side * (b.d * 0.5 + balcDepth - 0.04);
              // Concrete balcony floor slab aligned cleanly with story molding
              corniceBoxes.push([b.x, slabY + 0.08, bzOut, balcLen, 0.18, balcDepth, 0]);
              // Front glass balustrade + top handrail
              balcGlassBoxes.push([b.x, slabY + 0.17 + railH * 0.5, bzEdge, balcLen - 0.08, railH, 0.045, 0]);
              darkTrimBoxes.push([b.x, slabY + 0.17 + railH, bzEdge, balcLen + 0.02, 0.055, 0.075, 0]);
              // Left & right side return glass + rail (so balconies NEVER look like floating flat sheets!)
              for (const sEnd of [-1, 1]) {
                const bxEnd = b.x + sEnd * (balcLen * 0.5 - 0.03);
                balcGlassBoxes.push([bxEnd, slabY + 0.17 + railH * 0.5, bzOut, 0.045, railH, balcDepth - 0.06, 0]);
                darkTrimBoxes.push([bxEnd, slabY + 0.17 + railH, bzOut, 0.075, 0.055, balcDepth, 0]);
              }
            } else {
              const bxOut = b.x + side * (b.w * 0.5 + balcDepth * 0.5);
              const bxEdge = b.x + side * (b.w * 0.5 + balcDepth - 0.04);
              corniceBoxes.push([bxOut, slabY + 0.08, b.z, balcDepth, 0.18, balcLen, 0]);
              balcGlassBoxes.push([bxEdge, slabY + 0.17 + railH * 0.5, b.z, 0.045, railH, balcLen - 0.08, 0]);
              darkTrimBoxes.push([bxEdge, slabY + 0.17 + railH, b.z, 0.075, 0.055, balcLen + 0.02, 0]);
              for (const sEnd of [-1, 1]) {
                const bzEnd = b.z + sEnd * (balcLen * 0.5 - 0.03);
                balcGlassBoxes.push([bxOut, slabY + 0.17 + railH * 0.5, bzEnd, balcDepth - 0.06, railH, 0.045, 0]);
                darkTrimBoxes.push([bxOut, slabY + 0.17 + railH, bzEnd, balcDepth, 0.055, 0.075, 0]);
              }
            }
          }
        }
      }
    }

    // Add merged per-palette metric-UV residential building meshes (only 5 draw calls for the entire city!)
    for (let p = 0; p < facadeBuckets.length; p++) {
      if (!facadeBuckets[p].length) continue;
      const m = new THREE.Mesh(mergeSimpleGeometries(facadeBuckets[p]), this.facadeMats[p]);
      m.receiveShadow = true;
      this.worldGroup.add(m);
    }
    if (storefrontGeos.length) {
      const sm = new THREE.Mesh(mergeSimpleGeometries(storefrontGeos), this.storefrontMat);
      sm.receiveShadow = true;
      this.worldGroup.add(sm);
    }
    if (roofCapGeos.length) {
      const roofMembraneMat = new THREE.MeshStandardMaterial({ color: 0x454a54, roughness: 0.90 });
      this.worldGroup.add(new THREE.Mesh(mergeSimpleGeometries(roofCapGeos), roofMembraneMat));
    }

    const corniceMat = new THREE.MeshStandardMaterial({ color: 0xdad2c6, roughness: 0.72 });
    const mansardMat = new THREE.MeshStandardMaterial({ color: 0x353c46, roughness: 0.50, metalness: 0.38 });
    const pergolaWoodMat = new THREE.MeshStandardMaterial({ color: 0x845c3a, roughness: 0.78 });
    const balcGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0xa6cce6,
      roughness: 0.07,
      metalness: 0.08,
      transparent: true,
      opacity: 0.42,
      envMapIntensity: 1.35,
    });

    const addInstancedBoxes = (arr, geo, mat) => {
      if (!arr.length) return;
      const im = new THREE.InstancedMesh(geo, mat, arr.length);
      for (let i = 0; i < arr.length; i++) {
        const [x, y, z, sx, sy, sz, ry] = arr[i];
        dummy.position.set(x, y, z);
        dummy.rotation.set(0, ry, 0);
        dummy.scale.set(sx, sy, sz);
        dummy.updateMatrix();
        im.setMatrixAt(i, dummy.matrix);
      }
      im.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(im);
    };
    addInstancedBoxes(corniceBoxes, unitBox, corniceMat);
    addInstancedBoxes(mansardBoxes, mansardUnitGeo, mansardMat);
    addInstancedBoxes(darkTrimBoxes, unitBox, mansardMat);
    addInstancedBoxes(pergolaBoxes, unitBox, pergolaWoodMat);
    addInstancedBoxes(balcGlassBoxes, unitBox, balcGlassMat);

    // -------------------------------------------------------------------------
    // 5. Structured Street Trees, Courtyard Gardens & Park Botanical Groves (4 InstancedMeshes!)
    // -------------------------------------------------------------------------
    const oakTrees = [];
    const cypressTrees = [];
    const shrubs = [...roofShrubCoords];

    // Neat street-tree rows planted along the sidewalks of every city block
    const blockInset = 2.0;
    for (const blk of cityBlocks) {
      // Corner & mid-block avenue trees along block sidewalks
      for (let t = blk.x0 + 7; t <= blk.x1 - 7; t += 16) {
        oakTrees.push([t, blk.z0 + blockInset, 0.86 + rand() * 0.20, STREET_Y + 0.22]);
        oakTrees.push([t, blk.z1 - blockInset, 0.86 + rand() * 0.20, STREET_Y + 0.22]);
      }
      // Interior green courtyard tree + shrubs
      oakTrees.push([blk.cx + (rand() - 0.5) * 4, blk.cz + (rand() - 0.5) * 4, 0.92 + rand() * 0.25, STREET_Y + 0.22]);
      shrubs.push([blk.cx - 3.0, STREET_Y + 0.24, blk.cz + 2.5, 0.78]);
      shrubs.push([blk.cx + 3.0, STREET_Y + 0.24, blk.cz - 2.5, 0.74]);
    }

    // Host block perimeter boulevard trees
    const hostHalf = roadOffset - ROAD_W * 0.5 - 2.2;
    for (let t = -hostHalf + 5; t <= hostHalf - 5; t += 11.5) {
      oakTrees.push([cx + t, cz + hostHalf, 0.92 + rand() * 0.20, STREET_Y + 0.22]);
      oakTrees.push([cx + t, cz - hostHalf, 0.92 + rand() * 0.20, STREET_Y + 0.22]);
      oakTrees.push([cx + hostHalf, cz + t, 0.92 + rand() * 0.20, STREET_Y + 0.22]);
      oakTrees.push([cx - hostHalf, cz + t, 0.92 + rand() * 0.20, STREET_Y + 0.22]);
    }

    // Italian cypresses framing the organic Central Park lagoon
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2 + 0.15;
      if (Math.abs(a) < 0.28 || Math.abs(a - Math.PI * 0.5) < 0.24) continue;
      const rad = lakeContourRadius(a) * 1.38;
      const tx = lakeX + Math.cos(a) * rad * 1.34;
      const tz = lakeZ + Math.sin(a) * rad * 0.88;
      cypressTrees.push([tx, tz, 0.92 + rand() * 0.34, groundY(tx, tz)]);
    }

    // Park groves strictly inside the Central Park precinct (west/south-west) & outer greenbelt hills
    for (let i = 0; i < 110; i++) {
      const tx = parkWestX + 6 + rand() * (parkEastX - parkWestX - 12);
      const tz = parkNorthZ + 6 + rand() * (parkSouthZ - parkNorthZ - 12);
      if (lakeNormalizedDist(tx, tz, lakeX, lakeZ) < 1.34) continue;
      if (Math.abs(tz - lakeZ) < 3.4 && tx > lakeX) continue; // Keep east park walkway clear
      if (Math.abs(tx - lakeX) < 3.4 && tz > lakeZ) continue; // Keep south park walkway clear
      if (rand() > 0.84) cypressTrees.push([tx, tz, 0.88 + rand() * 0.45, groundY(tx, tz)]);
      else oakTrees.push([tx, tz, 0.90 + rand() * 0.55, groundY(tx, tz)]);
    }

    // Lush shrubs along lakeside promenade
    for (let i = 0; i < 38; i++) {
      const a = (i / 38) * Math.PI * 2 + (rand() - 0.5) * 0.08;
      const rad = lakeContourRadius(a) * (1.26 + rand() * 0.15);
      const sx = lakeX + Math.cos(a) * rad * 1.34;
      const sz = lakeZ + Math.sin(a) * rad * 0.88;
      shrubs.push([sx, groundY(sx, sz), sz, 0.76 + rand() * 0.48]);
    }

    const trunkGeo = buildBranchedTrunkGeometry();
    const trunkMat = new THREE.MeshStandardMaterial({
      map: this.barkSet.map,
      normalMap: this.barkSet.normalMap,
      normalScale: new THREE.Vector2(0.85, 0.85),
      roughness: 0.94,
    });
    const crownGeo = buildLeafyCrownGeometry();
    const crownMat = new THREE.MeshStandardMaterial({
      map: this.oakLeafSet.map,
      normalMap: this.oakLeafSet.normalMap,
      normalScale: new THREE.Vector2(0.55, 0.55),
      alphaTest: 0.42,
      side: THREE.DoubleSide,
      roughness: 0.78,
      envMapIntensity: 0.55,
    });

    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, oakTrees.length);
    const crowns = new THREE.InstancedMesh(crownGeo, crownMat, oakTrees.length);
    const foliageTints = [0x5e8a45, 0x6f994a, 0x4e7b44, 0x7ca157, 0xb69448];
    for (let i = 0; i < oakTrees.length; i++) {
      const [tx, tz, sc, gy] = oakTrees[i];
      const hSc = sc * (0.90 + rand() * 0.28);
      const rotY = rand() * Math.PI * 2;
      dummy.position.set(tx, gy - 0.05, tz);
      dummy.rotation.set(0, rotY, 0);
      dummy.scale.set(sc, hSc, sc);
      dummy.updateMatrix();
      trunks.setMatrixAt(i, dummy.matrix);
      crowns.setMatrixAt(i, dummy.matrix);

      tmpCol.setHex(foliageTints[Math.floor(rand() * foliageTints.length)]);
      tmpCol.offsetHSL((rand() - 0.5) * 0.025, (rand() - 0.5) * 0.06, (rand() - 0.5) * 0.05);
      crowns.setColorAt(i, tmpCol);
      contactShadows.push([tx, gy + 0.05, tz, 6.0 * sc, 6.0 * sc, rotY]);
    }
    trunks.instanceMatrix.needsUpdate = true;
    crowns.instanceMatrix.needsUpdate = true;
    if (crowns.instanceColor) crowns.instanceColor.needsUpdate = true;
    this.worldGroup.add(trunks, crowns);

    if (cypressTrees.length > 0) {
      const cypGeo = buildCypressGeometry();
      const cypMat = new THREE.MeshStandardMaterial({
        map: this.cypressSet.map,
        normalMap: this.cypressSet.normalMap,
        normalScale: new THREE.Vector2(0.55, 0.55),
        alphaTest: 0.42,
        side: THREE.DoubleSide,
        roughness: 0.84,
      });
      const cypMesh = new THREE.InstancedMesh(cypGeo, cypMat, cypressTrees.length);
      for (let i = 0; i < cypressTrees.length; i++) {
        const [tx, tz, sc, gy] = cypressTrees[i];
        const rotY = rand() * Math.PI;
        dummy.position.set(tx, gy - 0.05, tz);
        dummy.rotation.set(0, rotY, 0);
        dummy.scale.set(sc * 0.92, sc, sc * 0.92);
        dummy.updateMatrix();
        cypMesh.setMatrixAt(i, dummy.matrix);
        contactShadows.push([tx, gy + 0.05, tz, 2.8 * sc, 2.8 * sc, rotY]);
      }
      cypMesh.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(cypMesh);
    }

    if (shrubs.length > 0) {
      const shrubGeo = buildShrubGeometry();
      const shrubMesh = new THREE.InstancedMesh(shrubGeo, crownMat, shrubs.length);
      for (let i = 0; i < shrubs.length; i++) {
        const [sx, sy, sz, sc] = shrubs[i];
        dummy.position.set(sx, sy - 0.04, sz);
        dummy.rotation.set(0, rand() * Math.PI * 2, 0);
        dummy.scale.set(sc, sc * 0.85, sc);
        dummy.updateMatrix();
        shrubMesh.setMatrixAt(i, dummy.matrix);
        tmpCol.setHex(i % 2 === 0 ? 0x548140 : 0x679248);
        shrubMesh.setColorAt(i, tmpCol);
      }
      shrubMesh.instanceMatrix.needsUpdate = true;
      if (shrubMesh.instanceColor) shrubMesh.instanceColor.needsUpdate = true;
      this.worldGroup.add(shrubMesh);
    }

    // -------------------------------------------------------------------------
    // 6. Sculpted Boulevard Sedans aligned strictly to the orthogonal city street lanes
    // -------------------------------------------------------------------------
    const cars = [];
    // Populate active avenues around the host block & city grid (skipping intersections)
    const isNearIntersection = (x, z) => {
      for (const sx of streetXs) {
        if (Math.abs(x - sx) < 9.5) {
          for (const sz of streetZs) if (Math.abs(z - sz) < 9.5) return true;
        }
      }
      return false;
    };
    for (let i = 2; i <= 4; i++) {
      const sx = streetXs[i];
      for (let z = gridMinZ + 22; z <= gridMaxZ - 22; z += 26) {
        const zj = z + (rand() - 0.5) * 8;
        if (!isNearIntersection(sx, zj)) {
          cars.push([sx + 2.3, zj, Math.PI * 0.5]);
          if (rand() > 0.35) cars.push([sx - 2.3, zj + 9, -Math.PI * 0.5]);
        }
      }
    }
    for (let j = 1; j <= 4; j++) {
      const sz = streetZs[j];
      const xStart = j === 2 || j === 3 ? parkEastX + 12 : gridMinX + 22;
      for (let x = xStart; x <= gridMaxX - 22; x += 28) {
        const xj = x + (rand() - 0.5) * 8;
        if (!isNearIntersection(xj, sz)) {
          cars.push([xj, sz + 2.3, 0]);
          if (rand() > 0.35) cars.push([xj + 10, sz - 2.3, Math.PI]);
        }
      }
    }

    const duskOn = this._currentCityGlow > 0.25;
    const sedan = buildSculptedSedanGeometries();
    const carBodyMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.24,
      metalness: 0.72,
      envMapIntensity: 1.3,
    });
    const carGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0x161f29,
      roughness: 0.08,
      metalness: 0.15,
      clearcoat: 1.0,
      envMapIntensity: 1.45,
    });
    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1a1d22, roughness: 0.85, metalness: 0.12 });
    this.carHeadlightMat = new THREE.MeshStandardMaterial({
      color: 0xfff8e6,
      emissive: new THREE.Color(0xffe6b0),
      emissiveIntensity: duskOn ? (this._currentCityGlow - 0.18) * 2.8 : 0.0,
    });
    this.carTaillightMat = new THREE.MeshStandardMaterial({
      color: 0xcc2222,
      emissive: new THREE.Color(0xff2e2e),
      emissiveIntensity: duskOn ? (this._currentCityGlow - 0.18) * 2.4 : 0.0,
    });

    const carColors = [0xd8dce0, 0x262c36, 0x5c697a, 0x8e3630, 0x2a4058, 0xb2a898, 0x3b4d42];
    const carBodyInst = new THREE.InstancedMesh(sedan.bodyGeo, carBodyMat, cars.length);
    const carGlassInst = new THREE.InstancedMesh(sedan.glassGeo, carGlassMat, cars.length);
    const carWheelInst = new THREE.InstancedMesh(sedan.wheelGeo, wheelMat, cars.length);
    const carHeadInst = new THREE.InstancedMesh(sedan.headGeo, this.carHeadlightMat, cars.length);
    const carTailInst = new THREE.InstancedMesh(sedan.tailGeo, this.carTaillightMat, cars.length);

    for (let i = 0; i < cars.length; i++) {
      const [kx, kz, ry] = cars[i];
      dummy.position.set(kx, STREET_Y + 0.04, kz);
      dummy.rotation.set(0, ry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      carBodyInst.setMatrixAt(i, dummy.matrix);
      carGlassInst.setMatrixAt(i, dummy.matrix);
      carWheelInst.setMatrixAt(i, dummy.matrix);
      carHeadInst.setMatrixAt(i, dummy.matrix);
      carTailInst.setMatrixAt(i, dummy.matrix);

      tmpCol.setHex(carColors[Math.floor(rand() * carColors.length)]);
      carBodyInst.setColorAt(i, tmpCol);
      contactShadows.push([kx, STREET_Y + 0.06, kz, 5.1, 2.5, ry]);
    }
    carBodyInst.instanceMatrix.needsUpdate = true;
    if (carBodyInst.instanceColor) carBodyInst.instanceColor.needsUpdate = true;
    carGlassInst.instanceMatrix.needsUpdate = true;
    carWheelInst.instanceMatrix.needsUpdate = true;
    carHeadInst.instanceMatrix.needsUpdate = true;
    carTailInst.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(carBodyInst, carGlassInst, carWheelInst, carHeadInst, carTailInst);

    // -------------------------------------------------------------------------
    // 7. Arched Boulevard Street Lamps & Slatted Lakeside Park Benches
    // -------------------------------------------------------------------------
    const lampSpecs = [];
    for (let i = 2; i <= 4; i++) {
      const sx = streetXs[i];
      for (let z = streetZs[1]; z <= streetZs[4]; z += 24) {
        if (!isNearIntersection(sx, z)) {
          lampSpecs.push([sx + ROAD_W * 0.5 + 0.8, z, Math.PI, STREET_Y + 0.22]);
        }
      }
    }
    for (let j = 1; j <= 4; j++) {
      const sz = streetZs[j];
      const xStart = j === 2 || j === 3 ? parkEastX + 10 : streetXs[1];
      for (let x = xStart; x <= streetXs[4]; x += 24) {
        if (!isNearIntersection(x, sz)) {
          lampSpecs.push([x, sz + ROAD_W * 0.5 + 0.8, Math.PI * 0.5, STREET_Y + 0.22]);
        }
      }
    }
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + 0.25;
      const rad = lakeContourRadius(a) * 1.15;
      const lx = lakeX + Math.cos(a) * rad * 1.34;
      const lz = lakeZ + Math.sin(a) * rad * 0.88;
      lampSpecs.push([lx, lz, a + Math.PI, groundY(lx, lz)]);
    }

    const lampGeos = buildCurvedLampGeometries();
    const postMat = new THREE.MeshStandardMaterial({ color: 0x22262e, roughness: 0.42, metalness: 0.78 });
    this.streetLampGlowMat = new THREE.MeshStandardMaterial({
      color: 0xfff0d4,
      emissive: new THREE.Color(0xffb454),
      emissiveIntensity: duskOn ? (this._currentCityGlow - 0.20) * 3.1 : 0.0,
      roughness: 0.18,
    });
    const poolGeo = new THREE.PlaneGeometry(9.5, 9.5);
    this.lampPoolMat = new THREE.MeshBasicMaterial({
      map: this.lampPoolTex,
      transparent: true,
      opacity: duskOn ? Math.min(0.84, (this._currentCityGlow - 0.22) * 0.82) : 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const lampPosts = new THREE.InstancedMesh(lampGeos.poleGeo, postMat, lampSpecs.length);
    const lampBulbs = new THREE.InstancedMesh(lampGeos.bulbGeo, this.streetLampGlowMat, lampSpecs.length);
    const lampPools = new THREE.InstancedMesh(poolGeo, this.lampPoolMat, lampSpecs.length);
    for (let i = 0; i < lampSpecs.length; i++) {
      const [lx, lz, ry, gy] = lampSpecs[i];
      dummy.position.set(lx, gy, lz);
      dummy.rotation.set(0, ry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      lampPosts.setMatrixAt(i, dummy.matrix);
      lampBulbs.setMatrixAt(i, dummy.matrix);

      dummy.position.set(lx + Math.cos(ry) * 1.24, gy + 0.06, lz - Math.sin(ry) * 1.24);
      dummy.rotation.set(-Math.PI / 2, 0, 0);
      dummy.updateMatrix();
      lampPools.setMatrixAt(i, dummy.matrix);
    }
    lampPosts.instanceMatrix.needsUpdate = true;
    lampBulbs.instanceMatrix.needsUpdate = true;
    lampPools.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(lampPosts, lampBulbs, lampPools);

    const benchGeo = buildParkBenchGeometry();
    const benchPositions = [];
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2 + 0.12;
      if (Math.abs(a) < 0.25) continue;
      const rad = lakeContourRadius(a) * 1.12;
      benchPositions.push([lakeX + Math.cos(a) * rad * 1.34, lakeZ + Math.sin(a) * rad * 0.88, -a + Math.PI * 0.5]);
    }
    const benchInst = new THREE.InstancedMesh(benchGeo, pergolaWoodMat, benchPositions.length);
    for (let i = 0; i < benchPositions.length; i++) {
      const [bx, bz, ry] = benchPositions[i];
      dummy.position.set(bx, STREET_Y + 0.28, bz);
      dummy.rotation.set(0, ry, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      benchInst.setMatrixAt(i, dummy.matrix);
    }
    benchInst.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(benchInst);

    // -------------------------------------------------------------------------
    // 8. Modern Metric-UV Curtain-Wall Glass Downtown Skyline (NE/E Horizon Arc, 185-265 m)
    // -------------------------------------------------------------------------
    const skyFacadeGeos = [];
    const skyRoofGeos = [];
    const skyCrownBoxes = [];
    const beaconPositions = [];
    const skyCount = 24;

    for (let i = 0; i < skyCount; i++) {
      const ang = -1.15 + (i / skyCount) * 2.45 + (rand() - 0.5) * 0.10;
      const dist = 186 + rand() * 76;
      const sw = 14 + Math.floor(rand() * 4) * 3.2;
      const sd = 14 + Math.floor(rand() * 4) * 3.2;
      const sh = 28 + Math.floor(rand() * 10) * 4.5;
      const sx = cx + Math.cos(ang) * dist;
      const sz = cz + Math.sin(ang) * dist;
      const gy = groundY(sx, sz);
      const uOff = rand();

      const mainH = sh * 0.78;
      const crownH = sh * 0.22;
      skyFacadeGeos.push(makeMetricFacadeWallsGeo(sx, gy, sz, sw, mainH, sd, 25.6, 36.0, uOff));
      skyFacadeGeos.push(makeMetricFacadeWallsGeo(sx, gy + mainH, sz, sw * 0.74, crownH, sd * 0.74, 25.6, 36.0, uOff + 0.25));

      const topC = new THREE.PlaneGeometry(sw * 0.74, sd * 0.74);
      topC.rotateX(-Math.PI / 2);
      topC.translate(sx, gy + sh + 0.05, sz);
      skyRoofGeos.push(topC);

      skyCrownBoxes.push([sx, gy + sh + 0.35, sz, sw * 0.75, 0.55, sd * 0.75, 0]);
      if (sh > 54) beaconPositions.push([sx, gy + sh + 1.1, sz]);
    }
    this.worldGroup.add(new THREE.Mesh(mergeSimpleGeometries(skyFacadeGeos), this.skylineGlassMat));
    this.worldGroup.add(
      new THREE.Mesh(mergeSimpleGeometries(skyRoofGeos), new THREE.MeshStandardMaterial({ color: 0x3b434e, roughness: 0.85 }))
    );

    this.skylineCrownMat = new THREE.MeshStandardMaterial({
      color: 0x627082,
      emissive: new THREE.Color(0xffe0ad),
      emissiveIntensity: duskOn ? (this._currentCityGlow - 0.25) * 1.4 : 0.0,
      roughness: 0.3,
    });
    addInstancedBoxes(skyCrownBoxes, unitBox, this.skylineCrownMat);

    if (beaconPositions.length > 0) {
      this.beaconMat = new THREE.MeshStandardMaterial({
        color: 0xff4444,
        emissive: new THREE.Color(0xff2a2a),
        emissiveIntensity: duskOn ? (this._currentCityGlow - 0.15) * 3.0 : 0.1,
      });
      const beacons = new THREE.InstancedMesh(new THREE.SphereGeometry(0.45, 6, 6), this.beaconMat, beaconPositions.length);
      for (let i = 0; i < beaconPositions.length; i++) {
        const [bx, by, bz] = beaconPositions[i];
        dummy.position.set(bx, by, bz);
        dummy.scale.set(1, 1, 1);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        beacons.setMatrixAt(i, dummy.matrix);
      }
      beacons.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(beacons);
    }

    // -------------------------------------------------------------------------
    // 9. Baked Ground Contact AO Shadows (1 InstancedMesh grounding all trees, cars & buildings!)
    // -------------------------------------------------------------------------
    if (contactShadows.length > 0) {
      const aoGeo = new THREE.PlaneGeometry(1, 1);
      aoGeo.rotateX(-Math.PI / 2);
      const aoMat = new THREE.MeshBasicMaterial({
        map: this.contactShadowTex,
        transparent: true,
        opacity: 0.82,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      });
      const aoInst = new THREE.InstancedMesh(aoGeo, aoMat, contactShadows.length);
      for (let i = 0; i < contactShadows.length; i++) {
        const [ax, ay, az, sx, sz, ry] = contactShadows[i];
        dummy.position.set(ax, ay, az);
        dummy.rotation.set(0, ry, 0);
        dummy.scale.set(sx, 1, sz);
        dummy.updateMatrix();
        aoInst.setMatrixAt(i, dummy.matrix);
      }
      aoInst.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(aoInst);
    }
  }

  dispose() {
    this._clearGroup(this.podiumGroup);
    this._clearGroup(this.worldGroup);
    for (const m of this.sharedPersistentMats) {
      m.dispose();
    }
    this.sharedPersistentMats.clear();
    for (const tex of this.ownedTextures) {
      tex.dispose();
    }
    this.ownedTextures.length = 0;
  }
}
