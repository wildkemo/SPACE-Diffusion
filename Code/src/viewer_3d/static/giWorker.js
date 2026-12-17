/**
 * Background Web Worker for progressive 2-bounce Baked Global Illumination + Corner AO.
 *
 * Traces stratified cosine-weighted hemisphere rays and direct sun/downlight visibility rays
 * against the apartment's exact rectilinear walls (with door/window cutouts), floors, and
 * watertight roof polygons, then packs multi-bounce irradiance into a single RGBA lightmap atlas.
 *
 * Runs 100% offline off the main thread; works identically for WebGPU and WebGL 2.0 renderers.
 */

const TWO_PI = Math.PI * 2;
const INV_PI = 1 / Math.PI;

// Precomputed linear -> sRGB byte LUT (avoids ~786K Math.pow calls per pass)
const SRGB_LUT_SIZE = 2048;
const SRGB_LUT = new Uint8Array(SRGB_LUT_SIZE + 1);
for (let i = 0; i <= SRGB_LUT_SIZE; i++) {
  const lin = i / SRGB_LUT_SIZE;
  const comp = lin / (1 + 0.18 * lin);
  SRGB_LUT[i] = Math.min(255, Math.max(0, Math.round(Math.pow(comp, 1 / 2.2) * 255)));
}

function encodeLinearToSRGBByte(v) {
  if (v <= 0) return 0;
  // Above 1.0, fall back to exact soft-shoulder formula so bright values stay smooth
  if (v >= 1.0) {
    const comp = v / (1 + 0.18 * v);
    return Math.min(255, Math.max(0, Math.round(Math.pow(comp, 1 / 2.2) * 255)));
  }
  return SRGB_LUT[(v * SRGB_LUT_SIZE + 0.5) | 0];
}

// Reusable zero-allocation outputs for inner ray-tracing hot loops
const _hitOut = { t: 0, chartIdx: -1, u: 0, v: 0 };
const _skyOut = new Float32Array(3);

function pointInPolygon2D(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    if ((yi > py) !== (yj > py)) {
      const xInter = ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
      if (px < xInter) inside = !inside;
    }
  }
  return inside;
}

function kelvinToRGB(k) {
  // Warm architectural interior LED spectrum (cozy 2850K golden-amber vs 3350K warm-neutral)
  if (k <= 3100) return [1.0, 0.78, 0.52];
  if (k <= 3600) return [1.0, 0.86, 0.68];
  return [0.96, 0.96, 1.0];
}

function makeHashRand(seed) {
  let s = (seed ^ 0x9e3779b9) >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return (s >>> 0) / 4294967296;
  };
}

/**
 * Sample analytical sky radiance into reusable `_skyOut` (zero allocations per ray).
 */
function sampleSky(dx, dy, dz, sky) {
  const [zr, zg, zb] = sky.skyZenith;
  const [hr, hg, hb] = sky.skyHorizon;
  const [sr, sg, sb] = sky.sunColor;
  const [sdx, sdy, sdz] = sky.sunDir;
  if (dy >= 0) {
    const t = Math.pow(Math.max(0, 1 - dy), 2.1);
    let r = zr + (hr - zr) * t;
    let g = zg + (hg - zg) * t;
    let b = zb + (hb - zb) * t;
    const cosSun = Math.max(0, dx * sdx + dy * sdy + dz * sdz);
    const halo = Math.pow(cosSun, 10) * 0.35 * sky.sunIntensity;
    r += sr * halo;
    g += sg * halo;
    b += sb * halo;
    _skyOut[0] = r * 1.15;
    _skyOut[1] = g * 1.15;
    _skyOut[2] = b * 1.15;
    return _skyOut;
  }
  _skyOut[0] = hr * 0.28;
  _skyOut[1] = hg * 0.28;
  _skyOut[2] = hb * 0.26;
  return _skyOut;
}

/**
 * Build a compact fast ray-tracing accelerator for the apartment scene.
 */
function buildTraceScene(payload) {
  const walls = payload.walls.map((w) => {
    const [x0, y0] = w.p0;
    const [x1, y1] = w.p1;
    const [ux, uy] = w.tangent;
    const halfT = 0.5 * Math.max(w.thickness, 0.06);
    const z0 = -y0;
    const z1 = -y1;
    let minX, maxX, minZ, maxZ;
    if (w.axis === 'H') {
      minX = Math.min(x0, x1);
      maxX = Math.max(x0, x1);
      const zc = -w.coord;
      minZ = zc - halfT;
      maxZ = zc + halfT;
    } else {
      const xc = w.coord;
      minX = xc - halfT;
      maxX = xc + halfT;
      minZ = Math.min(z0, z1);
      maxZ = Math.max(z0, z1);
    }
    const openings = (w.openings || []).map((op) => ({
      s0: op.local_offset,
      s1: op.local_offset + op.width,
      y0: op.sill_z,
      y1: op.sill_z + op.height,
      isGlass: op.type === 'window',
    }));
    return {
      id: w.id,
      axis: w.axis,
      x0,
      z0,
      ux,
      uy,
      length: w.length,
      height: w.height,
      halfT,
      minX,
      maxX,
      minZ,
      maxZ,
      openings,
      chartPos: w.chartPos, // index into charts[] for +normal face
      chartNeg: w.chartNeg, // index into charts[] for -normal face
    };
  });

  const roofs = (payload.roofPolygons || []).map((coords) => {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const pt of coords) {
      if (pt[0] < minX) minX = pt[0];
      if (pt[0] > maxX) maxX = pt[0];
      if (pt[1] < minY) minY = pt[1];
      if (pt[1] > maxY) maxY = pt[1];
    }
    return { coords, minX, maxX, minY, maxY };
  });

  const floors = (payload.floorSurfaces || []).map((f) => ({
    ...f,
  }));

  const ceilings = (payload.ceilingSurfaces || []).map((c) => ({
    ...c,
  }));

  const lights = (payload.ceilingLights || []).map((l) => {
    const rgb = kelvinToRGB(l.color_temp_k || 3200);
    // Physical lumen -> compact radiometric scale tuned for architectural indoor balance
    const power = ((l.lumens || 750) / 750) * (l.is_windowless ? 1.35 : 0.92);
    return {
      x: l.pos[0],
      y: l.z - 0.04,
      z: -l.pos[1],
      r: rgb[0] * power,
      g: rgb[1] * power,
      b: rgb[2] * power,
      isWindowless: Boolean(l.is_windowless),
    };
  });

  // Flat contiguous Float32Arrays for cache-friendly wall AABB ray-slab scans
  const nWalls = walls.length;
  const wallMinX = new Float32Array(nWalls);
  const wallMaxX = new Float32Array(nWalls);
  const wallHeight = new Float32Array(nWalls);
  const wallMinZ = new Float32Array(nWalls);
  const wallMaxZ = new Float32Array(nWalls);
  for (let i = 0; i < nWalls; i++) {
    const w = walls[i];
    wallMinX[i] = w.minX;
    wallMaxX[i] = w.maxX;
    wallHeight[i] = w.height;
    wallMinZ[i] = w.minZ;
    wallMaxZ[i] = w.maxZ;
  }

  return {
    walls,
    nWalls,
    wallMinX,
    wallMaxX,
    wallHeight,
    wallMinZ,
    wallMaxZ,
    roofs,
    floors,
    ceilings,
    lights,
    wallH: payload.wallH || 2.8,
    includeRoof: payload.includeRoof !== false,
  };
}

/**
 * Ray-vs-AABB slab intersection returning [tEnter, hitFaceAxis] or -1.
 */
function intersectBox(ox, oy, oz, invDx, invDy, invDz, minX, maxX, minY, maxY, minZ, maxZ, maxT) {
  let t1 = (minX - ox) * invDx;
  let t2 = (maxX - ox) * invDx;
  let tmin = t1 < t2 ? t1 : t2;
  let tmax = t1 > t2 ? t1 : t2;

  t1 = (minY - oy) * invDy;
  t2 = (maxY - oy) * invDy;
  const tymin = t1 < t2 ? t1 : t2;
  const tymax = t1 > t2 ? t1 : t2;
  if (tmin > tymax || tymin > tmax) return -1;
  if (tymin > tmin) tmin = tymin;
  if (tymax < tmax) tmax = tymax;

  t1 = (minZ - oz) * invDz;
  t2 = (maxZ - oz) * invDz;
  const tzmin = t1 < t2 ? t1 : t2;
  const tzmax = t1 > t2 ? t1 : t2;
  if (tmin > tzmax || tzmin > tmax) return -1;
  if (tzmin > tmin) tmin = tzmin;
  if (tzmax < tmax) tmax = tzmax;

  if (tmax < 0.002 || tmin > maxT) return -1;
  return tmin > 0.002 ? tmin : tmax > 0.002 && tmax < maxT ? tmax : -1;
}

/**
 * Test if a point on a wall lies inside any window or open doorway cutout.
 */
function hitInsideWallOpening(w, hx, hy, hz) {
  if (w.openings.length === 0) return false;
  // Project hit point onto wall tangent (ux, 0, -uy) from (x0, 0, z0)
  const lx = (hx - w.x0) * w.ux + (hz - w.z0) * -w.uy;
  for (let i = 0; i < w.openings.length; i++) {
    const op = w.openings[i];
    if (lx >= op.s0 + 0.01 && lx <= op.s1 - 0.01 && hy >= op.y0 + 0.01 && hy <= op.y1 - 0.01) {
      return true;
    }
  }
  return false;
}

/**
 * Fast binary occlusion test for shadow rays (sun & ceiling downlights).
 */
function isOccluded(sc, ox, oy, oz, dx, dy, dz, maxDist) {
  const invDx = Math.abs(dx) > 1e-8 ? 1 / dx : 1e8;
  const invDy = Math.abs(dy) > 1e-8 ? 1 / dy : 1e8;
  const invDz = Math.abs(dz) > 1e-8 ? 1 / dz : 1e8;

  // 1. Roof plane check (when ray travels upward)
  if (sc.includeRoof && dy > 1e-4 && oy < sc.wallH - 0.005) {
    const tRoof = (sc.wallH - oy) / dy;
    if (tRoof > 0.004 && tRoof < maxDist) {
      const hx = ox + dx * tRoof;
      const hyFp = -(oz + dz * tRoof);
      for (let i = 0; i < sc.roofs.length; i++) {
        const rp = sc.roofs[i];
        if (hx >= rp.minX && hx <= rp.maxX && hyFp >= rp.minY && hyFp <= rp.maxY) {
          if (pointInPolygon2D(hx, hyFp, rp.coords)) return true;
        }
      }
    }
  }

  // Precompute shared Y-slab [tyMin, tyMax] ONCE for all walls (all walls span [0, wallH])
  let ty1 = -oy * invDy;
  let ty2 = (sc.wallH - oy) * invDy;
  const tyMin = ty1 < ty2 ? ty1 : ty2;
  const tyMax = ty1 > ty2 ? ty1 : ty2;
  if (tyMax < 0.004 || tyMin > maxDist) return false;

  // 2. Walls (inlined flat Float32Array AABB scan with shared Y-slab)
  const nWalls = sc.nWalls;
  const wMinX = sc.wallMinX;
  const wMaxX = sc.wallMaxX;
  const wMinZ = sc.wallMinZ;
  const wMaxZ = sc.wallMaxZ;
  const walls = sc.walls;
  for (let i = 0; i < nWalls; i++) {
    let t1 = (wMinX[i] - ox) * invDx;
    let t2 = (wMaxX[i] - ox) * invDx;
    let tmin = t1 < t2 ? t1 : t2;
    let tmax = t1 > t2 ? t1 : t2;
    if (tmin > tyMax || tyMin > tmax) continue;
    if (tyMin > tmin) tmin = tyMin;
    if (tyMax < tmax) tmax = tyMax;

    t1 = (wMinZ[i] - oz) * invDz;
    t2 = (wMaxZ[i] - oz) * invDz;
    const tzMin = t1 < t2 ? t1 : t2;
    const tzMax = t1 > t2 ? t1 : t2;
    if (tmin > tzMax || tzMin > tmax) continue;
    if (tzMin > tmin) tmin = tzMin;
    if (tzMax < tmax) tmax = tzMax;
    if (tmax < 0.004 || tmin > maxDist) continue;

    const t = tmin > 0.004 ? tmin : tmax < maxDist ? tmax : -1;
    if (t > 0.004 && t < maxDist) {
      const w = walls[i];
      if (w.openings.length === 0) return true;
      const hx = ox + dx * t;
      const hy = oy + dy * t;
      const hz = oz + dz * t;
      if (!hitInsideWallOpening(w, hx, hy, hz)) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Zero-allocation closest-hit ray query populating `_hitOut` and returning true if hit, false if sky.
 */
function traceClosestHit(sc, ox, oy, oz, dx, dy, dz) {
  let bestT = 1e6;
  let bestChart = -1;
  let bestU = 0;
  let bestV = 0;

  const invDx = Math.abs(dx) > 1e-8 ? 1 / dx : 1e8;
  const invDy = Math.abs(dy) > 1e-8 ? 1 / dy : 1e8;
  const invDz = Math.abs(dz) > 1e-8 ? 1 / dz : 1e8;

  // 1. Floor hit (ray going downward)
  if (dy < -1e-4 && oy > 0.005) {
    const tFloor = -oy / dy;
    if (tFloor > 0.005 && tFloor < bestT) {
      const hx = ox + dx * tFloor;
      const hyFp = -(oz + dz * tFloor);
      const floors = sc.floors;
      for (let i = 0; i < floors.length; i++) {
        const f = floors[i];
        if (hx >= f.minX && hx <= f.maxX && hyFp >= f.minY && hyFp <= f.maxY) {
          if (pointInPolygon2D(hx, hyFp, f.coords)) {
            bestT = tFloor;
            bestChart = f.chartIdx;
            bestU = (hx - f.minX) / f.spanX;
            bestV = (hyFp - f.minY) / f.spanY;
            break;
          }
        }
      }
    }
  }

  // 2. Ceiling / Roof hit (ray going upward)
  if (sc.includeRoof && dy > 1e-4 && oy < sc.wallH - 0.005) {
    const tCeil = (sc.wallH - oy) / dy;
    if (tCeil > 0.005 && tCeil < bestT) {
      const hx = ox + dx * tCeil;
      const hyFp = -(oz + dz * tCeil);
      let matchedCeiling = false;
      const ceilings = sc.ceilings;
      for (let i = 0; i < ceilings.length; i++) {
        const c = ceilings[i];
        if (hx >= c.minX && hx <= c.maxX && hyFp >= c.minY && hyFp <= c.maxY) {
          if (pointInPolygon2D(hx, hyFp, c.coords)) {
            bestT = tCeil;
            bestChart = c.chartIdx;
            bestU = (hx - c.minX) / c.spanX;
            bestV = (hyFp - c.minY) / c.spanY;
            matchedCeiling = true;
            break;
          }
        }
      }
      if (!matchedCeiling) {
        const roofs = sc.roofs;
        for (let i = 0; i < roofs.length; i++) {
          const rp = roofs[i];
          if (hx >= rp.minX && hx <= rp.maxX && hyFp >= rp.minY && hyFp <= rp.maxY) {
            if (pointInPolygon2D(hx, hyFp, rp.coords)) {
              bestT = tCeil;
              bestChart = -2; // solid roof soffit
              break;
            }
          }
        }
      }
    }
  }

  // 3. Walls (inlined flat Float32Array AABB scan with shared Y-slab & opening cutouts)
  const ty1 = -oy * invDy;
  const ty2 = (sc.wallH - oy) * invDy;
  const tyMin = ty1 < ty2 ? ty1 : ty2;
  const tyMax = ty1 > ty2 ? ty1 : ty2;
  if (tyMax >= 0.005 && tyMin <= bestT) {
    const nWalls = sc.nWalls;
    const wMinX = sc.wallMinX;
    const wMaxX = sc.wallMaxX;
    const wMinZ = sc.wallMinZ;
    const wMaxZ = sc.wallMaxZ;
    const walls = sc.walls;
    for (let i = 0; i < nWalls; i++) {
      let t1 = (wMinX[i] - ox) * invDx;
      let t2 = (wMaxX[i] - ox) * invDx;
      let tmin = t1 < t2 ? t1 : t2;
      let tmax = t1 > t2 ? t1 : t2;
      if (tmin > tyMax || tyMin > tmax) continue;
      if (tyMin > tmin) tmin = tyMin;
      if (tyMax < tmax) tmax = tyMax;
      if (tmin > bestT) continue;

      t1 = (wMinZ[i] - oz) * invDz;
      t2 = (wMaxZ[i] - oz) * invDz;
      const tzMin = t1 < t2 ? t1 : t2;
      const tzMax = t1 > t2 ? t1 : t2;
      if (tmin > tzMax || tzMin > tmax) continue;
      if (tzMin > tmin) tmin = tzMin;
      if (tzMax < tmax) tmax = tzMax;
      if (tmax < 0.005 || tmin > bestT) continue;

      const t = tmin > 0.005 ? tmin : tmax < bestT ? tmax : -1;
      if (t > 0.005 && t < bestT) {
        const w = walls[i];
        const hx = ox + dx * t;
        const hy = oy + dy * t;
        const hz = oz + dz * t;
        if (w.openings.length === 0 || !hitInsideWallOpening(w, hx, hy, hz)) {
          bestT = t;
          const lx = (hx - w.x0) * w.ux + (hz - w.z0) * -w.uy;
          const dotPos = dx * w.uy + dz * w.ux;
          bestChart = dotPos < 0 ? w.chartPos : w.chartNeg;
          bestU = Math.max(0, Math.min(1, lx / Math.max(w.length, 1e-4)));
          bestV = Math.max(0, Math.min(1, hy / Math.max(w.height, 1e-4)));
        }
      }
    }
  }

  if (bestT >= 1e5) return false;
  _hitOut.t = bestT;
  _hitOut.chartIdx = bestChart;
  _hitOut.u = bestU;
  _hitOut.v = bestV;
  return true;
}

/**
 * Construct an orthonormal tangent frame (tx, ty, tz), (bx, by, bz) around normal (nx, ny, nz).
 */
function buildTangentFrame(nx, ny, nz) {
  let ax = 0, ay = 1, az = 0;
  if (Math.abs(ny) > 0.9) {
    ax = 1;
    ay = 0;
    az = 0;
  }
  let tx = ay * nz - az * ny;
  let ty = az * nx - ax * nz;
  let tz = ax * ny - ay * nx;
  const invT = 1 / Math.hypot(tx, ty, tz);
  tx *= invT;
  ty *= invT;
  tz *= invT;
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;
  return [tx, ty, tz, bx, by, bz];
}

/**
 * Build per-chart constant normal, tangent frame, and conservative polygon validity mask
 * (so concave/L-shaped floor & ceiling bounding-box empty texels skip ray tracing safely).
 */
function buildChartPrecomp(charts, sc) {
  const polyByChart = new Map();
  for (let i = 0; i < sc.floors.length; i++) {
    polyByChart.set(sc.floors[i].chartIdx, sc.floors[i].coords);
  }
  for (let i = 0; i < sc.ceilings.length; i++) {
    polyByChart.set(sc.ceilings[i].chartIdx, sc.ceilings[i].coords);
  }

  return charts.map((ch, cIdx) => {
    let nx, ny, nz;
    if (ch.kind === 'floor') {
      nx = 0;
      ny = 1;
      nz = 0;
    } else if (ch.kind === 'ceiling') {
      nx = 0;
      ny = -1;
      nz = 0;
    } else {
      nx = ch.side * ch.uy;
      ny = 0;
      nz = ch.side * ch.ux;
    }
    const frame = buildTangentFrame(nx, ny, nz);

    // Conservative polygon mask for floor & ceiling charts (checks center + 4 corners so edges never clip)
    let mask = null;
    const coords = polyByChart.get(cIdx);
    if (coords && coords.length >= 5) {
      // Only needed for non-rectangular / L-shaped rooms (> 4 vertices); rectangles fill 100% of bbox!
      const w = ch.w;
      const h = ch.h;
      const m = new Uint8Array(w * h);
      const halfDu = 0.5 / w;
      const halfDv = 0.5 / h;
      let anySkipped = false;
      for (let ly = 0; ly < h; ly++) {
        const vc = (ly + 0.5) / h;
        const yC = ch.minY + vc * ch.spanY;
        const y0 = ch.minY + Math.max(0, vc - halfDv) * ch.spanY;
        const y1 = ch.minY + Math.min(1, vc + halfDv) * ch.spanY;
        for (let lx = 0; lx < w; lx++) {
          const uc = (lx + 0.5) / w;
          const xC = ch.minX + uc * ch.spanX;
          let inside = pointInPolygon2D(xC, yC, coords);
          if (!inside) {
            const x0 = ch.minX + Math.max(0, uc - halfDu) * ch.spanX;
            const x1 = ch.minX + Math.min(1, uc + halfDu) * ch.spanX;
            inside =
              pointInPolygon2D(x0, y0, coords) ||
              pointInPolygon2D(x1, y0, coords) ||
              pointInPolygon2D(x0, y1, coords) ||
              pointInPolygon2D(x1, y1, coords);
          }
          if (inside) m[ly * w + lx] = 1;
          else anySkipped = true;
        }
      }
      if (anySkipped) mask = m;
    }

    return {
      nx,
      ny,
      nz,
      tx: frame[0],
      ty: frame[1],
      tz: frame[2],
      bx: frame[3],
      by: frame[4],
      bz: frame[5],
      mask,
    };
  });
}

/**
 * Edge-preserving 3x3 spatial blur strictly within each chart rectangle + 1-texel gutter dilation.
 */
function smoothAndPackAtlas(srcRGB, charts, chartPrecomp, atlasSize, lightMapScale) {
  const tmp = new Float32Array(srcRGB.length);

  // 1. Mild intra-chart Gaussian/bilateral filter so Monte Carlo noise disappears while corners stay crisp
  for (let c = 0; c < charts.length; c++) {
    const ch = charts[c];
    const mask = chartPrecomp[c]?.mask || null;
    const cw = ch.w;
    const chH = ch.h;

    for (let ly = 0; ly < chH; ly++) {
      const ay = ch.y + ly;
      for (let lx = 0; lx < cw; lx++) {
        if (mask && mask[ly * cw + lx] === 0) continue;
        const ax = ch.x + lx;
        const cIdx = (ay * atlasSize + ax) * 3;
        const cr = srcRGB[cIdx];
        const cg = srcRGB[cIdx + 1];
        const cb = srcRGB[cIdx + 2];
        const cLum = cr * 0.299 + cg * 0.587 + cb * 0.114;

        let sr = 0, sg = 0, sb = 0, sw = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = ly + dy;
          if (ny < 0 || ny >= chH) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = lx + dx;
            if (nx < 0 || nx >= cw) continue;
            if (mask && mask[ny * cw + nx] === 0) continue;
            const nIdx = ((ch.y + ny) * atlasSize + (ch.x + nx)) * 3;
            const nr = srcRGB[nIdx];
            const ng = srcRGB[nIdx + 1];
            const nb = srcRGB[nIdx + 2];
            const nLum = nr * 0.299 + ng * 0.587 + nb * 0.114;
            const spatialW = dx === 0 && dy === 0 ? 1.0 : dx === 0 || dy === 0 ? 0.55 : 0.3;
            const rangeW = Math.exp(-Math.abs(nLum - cLum) * 2.2);
            const w = spatialW * rangeW;
            sr += nr * w;
            sg += ng * w;
            sb += nb * w;
            sw += w;
          }
        }
        tmp[cIdx] = sr / sw;
        tmp[cIdx + 1] = sg / sw;
        tmp[cIdx + 2] = sb / sw;
      }
    }

    // Fill 1-texel seam around masked-out concave polygon edges so bilinear sampling never bleeds black
    if (mask) {
      for (let ly = 0; ly < chH; ly++) {
        for (let lx = 0; lx < cw; lx++) {
          if (mask[ly * cw + lx] !== 0) continue;
          let sr = 0, sg = 0, sb = 0, cnt = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = ly + dy;
            if (ny < 0 || ny >= chH) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = lx + dx;
              if (nx < 0 || nx >= cw || mask[ny * cw + nx] === 0) continue;
              const nIdx = ((ch.y + ny) * atlasSize + (ch.x + nx)) * 3;
              sr += tmp[nIdx];
              sg += tmp[nIdx + 1];
              sb += tmp[nIdx + 2];
              cnt += 1;
            }
          }
          if (cnt > 0) {
            const dstIdx = ((ch.y + ly) * atlasSize + (ch.x + lx)) * 3;
            tmp[dstIdx] = sr / cnt;
            tmp[dstIdx + 1] = sg / cnt;
            tmp[dstIdx + 2] = sb / cnt;
          }
        }
      }
    }
  }

  // 2. Dilate 1-texel padding gutter around every chart (safely within CHART_PAD = 3 without cross-chart overwrite)
  const pad = 1;
  for (let c = 0; c < charts.length; c++) {
    const ch = charts[c];
    const x0 = Math.max(0, ch.x - pad);
    const y0 = Math.max(0, ch.y - pad);
    const x1 = Math.min(atlasSize - 1, ch.x + ch.w - 1 + pad);
    const y1 = Math.min(atlasSize - 1, ch.y + ch.h - 1 + pad);
    for (let ay = y0; ay <= y1; ay++) {
      const cy = Math.max(ch.y, Math.min(ch.y + ch.h - 1, ay));
      for (let ax = x0; ax <= x1; ax++) {
        if (ax >= ch.x && ax < ch.x + ch.w && ay >= ch.y && ay < ch.y + ch.h) continue;
        const cx = Math.max(ch.x, Math.min(ch.x + ch.w - 1, ax));
        const srcIdx = (cy * atlasSize + cx) * 3;
        const dstIdx = (ay * atlasSize + ax) * 3;
        tmp[dstIdx] = tmp[srcIdx];
        tmp[dstIdx + 1] = tmp[srcIdx + 1];
        tmp[dstIdx + 2] = tmp[srcIdx + 2];
      }
    }
  }

  // 3. Encode linear irradiance into RGBA Uint8ClampedArray using fast sRGB LUT
  const out = new Uint8ClampedArray(atlasSize * atlasSize * 4);
  const invScale = 1 / Math.max(lightMapScale, 0.25);
  for (let i = 0, p = 0; i < tmp.length; i += 3, p += 4) {
    out[p] = encodeLinearToSRGBByte(tmp[i] * invScale);
    out[p + 1] = encodeLinearToSRGBByte(tmp[i + 1] * invScale);
    out[p + 2] = encodeLinearToSRGBByte(tmp[i + 2] * invScale);
    out[p + 3] = 255;
  }
  return out;
}

/**
 * Pure bake function (also importable/testable in Node without Worker globals).
 */
export function bakeGlobalIllumination(payload, onProgress = null) {
  const { jobId, charts, atlasSize, lighting, samplesPerTexel = 16 } = payload;
  const sc = buildTraceScene(payload);
  const chartPrecomp = buildChartPrecomp(charts, sc);

  // pass1 = full direct irradiance (Sun + Sky + Downlights) used ONLY to source realistic bounce energy
  const pass1 = new Float32Array(atlasSize * atlasSize * 3);
  // skyAndDown = Sky + Downlights WITHOUT direct sun (since real-time sunLight renders direct sun!)
  const skyAndDown = new Float32Array(atlasSize * atlasSize * 3);
  const pass2 = new Float32Array(atlasSize * atlasSize * 3);

  const [sdx, sdy, sdz] = lighting.sunDir;
  const [sr, sg, sb] = lighting.sunColor;
  const sunStrength = lighting.sunIntensity * 0.85;
  const downScale = lighting.downlightScale ?? 0.65;
  const lightMapScale = 1.45;
  const baseFillR = lighting.skyHorizon[0] * 0.6 + 0.35;
  const baseFillG = lighting.skyHorizon[1] * 0.6 + 0.35;
  const baseFillB = lighting.skyHorizon[2] * 0.6 + 0.35;

  // Stratified hemisphere ray layout (nU * nV = samplesPerTexel)
  const nU = samplesPerTexel >= 36 ? 8 : 4;
  const nV = Math.max(2, Math.round(samplesPerTexel / nU));
  const totalRays = nU * nV;
  const invRays = 1 / totalRays;

  // --- PASS 1: Direct Sun + Sky Visibility + Ceiling Downlights + Corner AO ---
  for (let c = 0; c < charts.length; c++) {
    const ch = charts[c];
    const pc = chartPrecomp[c];
    const { nx, ny, nz, tx, ty, tz, bx, by, bz, mask } = pc;
    const cw = ch.w;
    const chH = ch.h;
    const isFloor = ch.kind === 'floor';
    const isCeiling = ch.kind === 'ceiling';
    const sunNdotL = nx * sdx + ny * sdy + nz * sdz;
    const checkSun = sunNdotL > 0.01 && sunStrength > 0.02;
    const dSun = sunNdotL * sunStrength;
    const lzWall = isFloor || isCeiling ? 0 : ch.side * (ch.halfT + 0.018);

    for (let ly = 0; ly < chH; ly++) {
      const v = (ly + 0.5) / chH;
      const ay = ch.y + ly;
      const yFp = isFloor || isCeiling ? ch.minY + v * ch.spanY : 0;
      const wyConst = isFloor
        ? 0.02
        : isCeiling
          ? ch.wallH - 0.02
          : Math.max(0.02, Math.min(ch.height - 0.02, v * ch.height));

      for (let lx = 0; lx < cw; lx++) {
        if (mask && mask[ly * cw + lx] === 0) continue;
        const u = (lx + 0.5) / cw;
        const ax = ch.x + lx;

        let wx, wy, wz;
        if (isFloor || isCeiling) {
          wx = ch.minX + u * ch.spanX;
          wy = wyConst;
          wz = -yFp;
        } else {
          const lPos = u * ch.length;
          wx = ch.x0 + lPos * ch.ux + lzWall * ch.uy;
          wy = wyConst;
          wz = ch.z0 - lPos * ch.uy + lzWall * ch.ux;
        }

        const rand = makeHashRand(c * 19349663 + ly * 83492791 + lx * 73856093);

        let sunR = 0, sunG = 0, sunB = 0;
        let dlR = 0, dlG = 0, dlB = 0;

        // A. Direct Sunlight (kept separate to drive rich warm oak/wall bounce without double-exposing direct sun)
        if (checkSun && !isOccluded(sc, wx, wy, wz, sdx, sdy, sdz, 45.0)) {
          sunR = sr * dSun;
          sunG = sg * dSun;
          sunB = sb * dSun;
        }

        // B. Recessed Ceiling Downlights (baked into GI ONLY when ceiling lights are ON at Night!)
        if (downScale > 0.001) {
          const lights = sc.lights;
          for (let k = 0; k < lights.length; k++) {
            const lt = lights[k];
            const vx = lt.x - wx;
            const vy = lt.y - wy;
            const vz = lt.z - wz;
            const distSq = vx * vx + vy * vy + vz * vz;
            if (distSq > 42.0) continue;
            const dist = Math.sqrt(distSq);

            if (isCeiling) {
              if (
                dist < 2.6 &&
                !isOccluded(
                  sc,
                  wx,
                  wy - 0.04,
                  wz,
                  vx / Math.max(dist, 0.05),
                  0,
                  vz / Math.max(dist, 0.05),
                  Math.max(0.01, dist - 0.08)
                )
              ) {
                const halo = Math.exp(-distSq * 0.55) * 0.42 * downScale;
                dlR += lt.r * halo;
                dlG += lt.g * halo;
                dlB += lt.b * halo;
              }
              continue;
            }

            const invD = 1 / Math.max(dist, 0.12);
            const ldx = vx * invD;
            const ldy = vy * invD;
            const ldz = vz * invD;
            const ndotl = nx * ldx + ny * ldy + nz * ldz;
            const cone = Math.max(0, -ldy);
            if (ndotl <= 0.01 || cone <= 0.04) continue;
            if (!isOccluded(sc, wx, wy, wz, ldx, ldy, ldz, dist - 0.06)) {
              const atten = (ndotl * Math.pow(cone, 0.55) * downScale * 1.18) / (0.62 + distSq * 0.34);
              dlR += lt.r * atten;
              dlG += lt.g * atten;
              dlB += lt.b * atten;
            }
          }
        }

        // C. Hemisphere Sky Radiance + Sculpted Corner/Crevice AO
        let skyR = 0, skyG = 0, skyB = 0;
        let aoAccum = 0;
        for (let j = 0; j < nV; j++) {
          for (let i = 0; i < nU; i++) {
            const r1 = (i + rand()) / nU;
            const r2 = (j + rand()) / nV;
            const phi = TWO_PI * r1;
            const sinTheta = Math.sqrt(r2);
            const cosTheta = Math.sqrt(Math.max(0, 1 - r2));
            const sxL = sinTheta * Math.cos(phi);
            const syL = sinTheta * Math.sin(phi);
            const dx = tx * sxL + bx * syL + nx * cosTheta;
            const dy = ty * sxL + by * syL + ny * cosTheta;
            const dz = tz * sxL + bz * syL + nz * cosTheta;

            if (!traceClosestHit(sc, wx, wy, wz, dx, dy, dz)) {
              const sk = sampleSky(dx, dy, dz, lighting);
              skyR += sk[0];
              skyG += sk[1];
              skyB += sk[2];
              aoAccum += 1.0;
            } else {
              aoAccum += Math.min(1.0, 0.16 + (_hitOut.t / 1.25) * 0.84);
            }
          }
        }

        const ao = aoAccum * invRays;
        const baseFill = 0.065 * ao;
        const sdR = dlR + skyR * invRays * 0.72 + baseFill * baseFillR;
        const sdG = dlG + skyG * invRays * 0.72 + baseFill * baseFillG;
        const sdB = dlB + skyB * invRays * 0.72 + baseFill * baseFillB;

        const idx = (ay * atlasSize + ax) * 3;
        pass1[idx] = sdR + sunR;
        pass1[idx + 1] = sdG + sunG;
        pass1[idx + 2] = sdB + sunB;

        skyAndDown[idx] = sdR;
        skyAndDown[idx + 1] = sdG;
        skyAndDown[idx + 2] = sdB;

        const p1AO = 0.42 + 0.58 * ao;
        pass2[idx] = sdR * p1AO;
        pass2[idx + 1] = sdG * p1AO;
        pass2[idx + 2] = sdB * p1AO;
      }
    }
  }

  // Emit progressive Pass 1 preview right away!
  if (onProgress) {
    const rgba1 = smoothAndPackAtlas(pass2, charts, chartPrecomp, atlasSize, lightMapScale);
    onProgress({ jobId, pass: 1, atlasSize, lightMapScale, rgba: rgba1 });
  }

  // --- PASS 2: Indirect Multi-Bounce Radiosity Gather ---
  const bounceSamples = samplesPerTexel >= 36 ? 32 : 16;
  const bU = bounceSamples >= 32 ? 8 : 4;
  const bV = Math.max(2, Math.round(bounceSamples / bU));
  const invB = 1 / (bU * bV);

  for (let c = 0; c < charts.length; c++) {
    const ch = charts[c];
    const pc = chartPrecomp[c];
    const { nx, ny, nz, tx, ty, tz, bx, by, bz, mask } = pc;
    const cw = ch.w;
    const chH = ch.h;
    const isFloor = ch.kind === 'floor';
    const isCeiling = ch.kind === 'ceiling';
    const directKeep = isCeiling ? 0.58 : 0.68;
    const lzWall = isFloor || isCeiling ? 0 : ch.side * (ch.halfT + 0.018);

    for (let ly = 0; ly < chH; ly++) {
      const v = (ly + 0.5) / chH;
      const ay = ch.y + ly;
      const yFp = isFloor || isCeiling ? ch.minY + v * ch.spanY : 0;
      const wyConst = isFloor
        ? 0.02
        : isCeiling
          ? ch.wallH - 0.02
          : Math.max(0.02, Math.min(ch.height - 0.02, v * ch.height));

      for (let lx = 0; lx < cw; lx++) {
        if (mask && mask[ly * cw + lx] === 0) continue;
        const u = (lx + 0.5) / cw;
        const ax = ch.x + lx;

        let wx, wy, wz;
        if (isFloor || isCeiling) {
          wx = ch.minX + u * ch.spanX;
          wy = wyConst;
          wz = -yFp;
        } else {
          const lPos = u * ch.length;
          wx = ch.x0 + lPos * ch.ux + lzWall * ch.uy;
          wy = wyConst;
          wz = ch.z0 - lPos * ch.uy + lzWall * ch.ux;
        }

        const rand = makeHashRand(c * 49979687 + ly * 15485863 + lx * 32452843);

        let indR = 0, indG = 0, indB = 0;
        let aoSum = 0;
        for (let j = 0; j < bV; j++) {
          for (let i = 0; i < bU; i++) {
            const r1 = (i + rand()) / bU;
            const r2 = (j + rand()) / bV;
            const phi = TWO_PI * r1;
            const sinTheta = Math.sqrt(r2);
            const cosTheta = Math.sqrt(Math.max(0, 1 - r2));
            const sxL = sinTheta * Math.cos(phi);
            const syL = sinTheta * Math.sin(phi);
            const dx = tx * sxL + bx * syL + nx * cosTheta;
            const dy = ty * sxL + by * syL + ny * cosTheta;
            const dz = tz * sxL + bz * syL + nz * cosTheta;

            if (!traceClosestHit(sc, wx, wy, wz, dx, dy, dz)) {
              aoSum += 1.0;
            } else {
              aoSum += Math.min(1.0, 0.25 + (_hitOut.t / 1.1) * 0.75);
              if (_hitOut.chartIdx >= 0) {
                const hChart = charts[_hitOut.chartIdx];
                const txIdx = Math.max(0, Math.min(hChart.w - 1, (_hitOut.u * hChart.w) | 0));
                const tyIdx = Math.max(0, Math.min(hChart.h - 1, (_hitOut.v * hChart.h) | 0));
                const pIdx = ((hChart.y + tyIdx) * atlasSize + (hChart.x + txIdx)) * 3;
                const hAlb = hChart.albedo;
                const aR = hAlb ? hAlb[0] : 0.75;
                const aG = hAlb ? hAlb[1] : 0.74;
                const aB = hAlb ? hAlb[2] : 0.72;
                indR += pass1[pIdx] * aR;
                indG += pass1[pIdx + 1] * aG;
                indB += pass1[pIdx + 2] * aB;
              }
            }
          }
        }

        const ao = aoSum * invB;
        const idx = (ay * atlasSize + ax) * 3;
        const bounceGain = 1.22;
        const aoMod = 0.34 + 0.66 * ao;
        pass2[idx] = (skyAndDown[idx] * directKeep + indR * invB * bounceGain) * aoMod;
        pass2[idx + 1] = (skyAndDown[idx + 1] * directKeep + indG * invB * bounceGain) * aoMod;
        pass2[idx + 2] = (skyAndDown[idx + 2] * directKeep + indB * invB * bounceGain) * aoMod;
      }
    }
  }

  const rgbaFinal = smoothAndPackAtlas(pass2, charts, chartPrecomp, atlasSize, lightMapScale);
  return { jobId, pass: 2, atlasSize, lightMapScale, rgba: rgbaFinal };
}

// Web Worker message loop (guarded so this module can also be imported in Node unit tests)
if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  self.onmessage = (ev) => {
    const msg = ev.data;
    if (!msg || msg.type !== 'bake') return;
    try {
      const finalResult = bakeGlobalIllumination(msg.payload, (prog) => {
        self.postMessage(
          { type: 'progress', ...prog },
          [prog.rgba.buffer]
        );
      });
      self.postMessage(
        { type: 'complete', ...finalResult },
        [finalResult.rgba.buffer]
      );
    } catch (err) {
      self.postMessage({
        type: 'error',
        jobId: msg.payload?.jobId,
        error: err?.message || String(err),
      });
    }
  };
}
