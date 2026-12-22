import * as THREE from 'three';
import { getRoomBounceAlbedo } from './materials.js';

/**
 * Lightmap Atlas Packer & Progressive Web Worker GI Baker Coordinator.
 *
 * Packs every floor, ceiling, and wall face into a single non-overlapping 2D UV1 atlas,
 * assigns exact `uv1` attributes to scene meshes, and streams baked GI lightmaps from
 * `giWorker.js` directly into a shared `THREE.DataTexture` with zero main-thread blocking.
 */

const CHART_PAD = 3; // Texel gutter between charts (>= 2px dilation prevents bilinear bleed)

/**
 * Deterministic shelf packer producing strictly non-overlapping integer texel rectangles
 * inside [0, atlasSize)^2. Automatically scales texels-per-meter if a large plan overflows.
 */
export function packLightmapCharts(rawCharts, atlasSize = 512, targetTexelsPerMeter = 9.0) {
  let scale = targetTexelsPerMeter;
  for (let attempt = 0; attempt < 8; attempt++) {
    const sized = rawCharts.map((c, idx) => ({
      ...c,
      _origIdx: idx,
      w: Math.max(4, Math.min(atlasSize - CHART_PAD * 2, Math.round(c.worldW * scale))),
      h: Math.max(4, Math.min(atlasSize - CHART_PAD * 2, Math.round(c.worldH * scale))),
    }));
    // Tallest-first shelf packing yields tight atlas utilization
    sized.sort((a, b) => b.h - a.h || b.w - a.w);

    let penX = CHART_PAD;
    let penY = CHART_PAD;
    let shelfH = 0;
    let fits = true;

    for (const ch of sized) {
      if (penX + ch.w + CHART_PAD > atlasSize) {
        penX = CHART_PAD;
        penY += shelfH + CHART_PAD;
        shelfH = 0;
      }
      if (penY + ch.h + CHART_PAD > atlasSize) {
        fits = false;
        break;
      }
      ch.x = penX;
      ch.y = penY;
      penX += ch.w + CHART_PAD;
      if (ch.h > shelfH) shelfH = ch.h;
    }

    if (fits) {
      // Restore original chart indexing so wall/floor/ceiling indices stay stable
      const ordered = new Array(rawCharts.length);
      for (const ch of sized) {
        const u0 = (ch.x + 0.5) / atlasSize;
        const v0 = (ch.y + 0.5) / atlasSize;
        const u1 = (ch.x + ch.w - 0.5) / atlasSize;
        const v1 = (ch.y + ch.h - 0.5) / atlasSize;
        ch.uvRect = [u0, v0, u1, v1];
        ordered[ch._origIdx] = ch;
      }
      return { atlasSize, texelsPerMeter: scale, charts: ordered };
    }
    scale *= 0.78;
  }

  // Emergency fallback: uniform tiny tiles (never throws)
  const cols = Math.max(1, Math.ceil(Math.sqrt(rawCharts.length)));
  const cell = Math.max(4, Math.floor((atlasSize - CHART_PAD) / cols) - CHART_PAD);
  const charts = rawCharts.map((c, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x = CHART_PAD + col * (cell + CHART_PAD);
    const y = CHART_PAD + row * (cell + CHART_PAD);
    return {
      ...c,
      x,
      y,
      w: cell,
      h: cell,
      uvRect: [
        (x + 0.5) / atlasSize,
        (y + 0.5) / atlasSize,
        (x + cell - 0.5) / atlasSize,
        (y + cell - 0.5) / atlasSize,
      ],
    };
  });
  return { atlasSize, texelsPerMeter: scale, charts };
}

/**
 * Build lightmap chart descriptors for a `ViewerScene` and pack them into an atlas layout.
 */
export function buildAtlasLayoutForScene(sceneData, { atlasSize = 512, texelsPerMeter = 9.0 } = {}) {
  const wallH = sceneData.config?.wall_height_m ?? 2.8;
  const rawCharts = [];
  const floorChartMap = new Map();
  const ceilingChartMap = new Map();
  const wallChartMap = new Map(); // wall.id -> { posIdx, negIdx }
  const floorSurfaces = [];
  const ceilingSurfaces = [];

  // 1. Floors (all rooms + balconies)
  for (const room of sceneData.rooms || []) {
    const coords = room.coords;
    if (!coords || coords.length < 3) continue;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const pt of coords) {
      if (pt[0] < minX) minX = pt[0];
      if (pt[0] > maxX) maxX = pt[0];
      if (pt[1] < minY) minY = pt[1];
      if (pt[1] > maxY) maxY = pt[1];
    }
    const spanX = Math.max(maxX - minX, 0.2);
    const spanY = Math.max(maxY - minY, 0.2);
    const chartIdx = rawCharts.length;
    rawCharts.push({
      kind: 'floor',
      refId: room.id,
      minX,
      maxX,
      minY,
      maxY,
      spanX,
      spanY,
      worldW: spanX,
      worldH: spanY,
      albedo: getRoomBounceAlbedo(room.type),
    });
    floorChartMap.set(room.id, chartIdx);
    floorSurfaces.push({ chartIdx, coords, minX, maxX, minY, maxY, spanX, spanY });

    // 2. Ceilings (interior rooms only — balconies remain open to the sky)
    if (!room.is_external) {
      const ceilIdx = rawCharts.length;
      rawCharts.push({
        kind: 'ceiling',
        refId: room.id,
        minX,
        maxX,
        minY,
        maxY,
        spanX,
        spanY,
        wallH,
        worldW: spanX,
        worldH: spanY,
        albedo: [0.84, 0.83, 0.80], // Matte white plaster ceiling bounce
      });
      ceilingChartMap.set(room.id, ceilIdx);
      ceilingSurfaces.push({ chartIdx: ceilIdx, coords, minX, maxX, minY, maxY, spanX, spanY });
    }
  }

  // 3. Wall primary faces (+normal and -normal)
  const wallPayload = [];
  for (const wall of sceneData.walls || []) {
    const L = Math.max(wall.length, 0.1);
    const H = Math.max(wall.height, 0.5);
    const halfT = 0.5 * Math.max(wall.thickness, 0.06);
    const [x0, y0] = wall.p0;
    const [ux, uy] = wall.tangent;
    const wallAlb = wall.is_external ? [0.76, 0.76, 0.77] : [0.82, 0.81, 0.79];

    const posIdx = rawCharts.length;
    rawCharts.push({
      kind: 'wall',
      refId: wall.id,
      side: 1,
      x0,
      z0: -y0,
      ux,
      uy,
      length: L,
      height: H,
      halfT,
      worldW: L,
      worldH: H,
      albedo: wallAlb,
    });

    const negIdx = rawCharts.length;
    rawCharts.push({
      kind: 'wall',
      refId: wall.id,
      side: -1,
      x0,
      z0: -y0,
      ux,
      uy,
      length: L,
      height: H,
      halfT,
      worldW: L,
      worldH: H,
      albedo: wallAlb,
    });

    wallChartMap.set(wall.id, { posIdx, negIdx });
    wallPayload.push({
      id: wall.id,
      axis: wall.axis,
      coord: wall.coord,
      p0: wall.p0,
      p1: wall.p1,
      tangent: wall.tangent,
      length: L,
      height: H,
      thickness: wall.thickness,
      openings: wall.openings || [],
      chartPos: posIdx,
      chartNeg: negIdx,
    });
  }

  const packed = packLightmapCharts(rawCharts, atlasSize, texelsPerMeter);
  return {
    atlasSize: packed.atlasSize,
    texelsPerMeter: packed.texelsPerMeter,
    charts: packed.charts,
    floorChartMap,
    ceilingChartMap,
    wallChartMap,
    floorSurfaces,
    ceilingSurfaces,
    wallPayload,
    wallH,
  };
}

/**
 * Assign `uv1` attribute to a horizontal floor or ceiling `ShapeGeometry` from its chart rect.
 * Floor vertices live in (x_fp, y_fp, 0); ceiling vertices live in (x_fp, -y_fp, 0).
 */
export function assignPlanarLightmapUV1(geo, chart, invertLocalY = false) {
  const pos = geo.attributes.position;
  const uv1 = new Float32Array(pos.count * 2);
  const [u0, v0, u1, v1] = chart.uvRect;
  const du = u1 - u0;
  const dv = v1 - v0;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const yFp = invertLocalY ? -pos.getY(i) : pos.getY(i);
    const lu = Math.max(0, Math.min(1, (x - chart.minX) / chart.spanX));
    const lv = Math.max(0, Math.min(1, (yFp - chart.minY) / chart.spanY));
    uv1[i * 2] = u0 + lu * du;
    uv1[i * 2 + 1] = v0 + lv * dv;
  }
  geo.setAttribute('uv1', new THREE.BufferAttribute(uv1, 2));
}

/**
 * Assign `uv1` attribute to an extruded wall `BufferGeometry` splitting +Z and -Z faces cleanly.
 */
export function assignWallLightmapUV1(geo, posChart, negChart) {
  const pos = geo.attributes.position;
  const norm = geo.attributes.normal;
  const uv1 = new Float32Array(pos.count * 2);
  const L = Math.max(posChart.length, 1e-4);
  const H = Math.max(posChart.height, 1e-4);

  for (let i = 0; i < pos.count; i++) {
    const lx = pos.getX(i);
    const ly = pos.getY(i);
    const nz = norm ? norm.getZ(i) : pos.getZ(i);
    const ch = nz >= 0 ? posChart : negChart;
    const [u0, v0, u1, v1] = ch.uvRect;
    const lu = Math.max(0, Math.min(1, lx / L));
    const lv = Math.max(0, Math.min(1, ly / H));
    uv1[i * 2] = u0 + lu * (u1 - u0);
    uv1[i * 2 + 1] = v0 + lv * (v1 - v0);
  }
  geo.setAttribute('uv1', new THREE.BufferAttribute(uv1, 2));
}

/**
 * Manages the background GI Web Worker, progressive texture updates, and debounced re-bakes.
 */
export class GIBakerController {
  constructor({ onStatusChange, onLightmapReady } = {}) {
    this.onStatusChange = onStatusChange || (() => {});
    this.onLightmapReady = onLightmapReady || (() => {});
    this.worker = null;
    this.jobId = 0;
    this.debounceTimer = null;
    this.currentTexture = this._createAtlasTexture(512);
    this.attachedMaterials = [];
    this.lastSceneData = null;
    this.lastLayout = null;
    this.lastLightingParams = null;
    this.lastIncludeRoof = true;
    this._activeCacheKey = null;
    this._lastLightMapIntensity = 0.65;
    this._bakeCache = new Map(); // cacheKey -> { atlasSize, rgba: Uint8ClampedArray, lightMapScale, isHQ }
    this._maxCacheEntries = 6;

    this._initWorker();
  }

  _makeCacheKey(lightingParams, includeRoof, highQuality) {
    const pk = lightingParams?.presetKey || 'custom';
    const dl = Math.round((lightingParams?.downlightScale ?? 0) * 100);
    return `${pk}|r${includeRoof ? 1 : 0}|hq${highQuality ? 1 : 0}|dl${dl}`;
  }

  _createAtlasTexture(atlasSize) {
    const rgba = new Uint8ClampedArray(atlasSize * atlasSize * 4);
    // Neutral warm baseline before the first GI bake completes
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = 115;
      rgba[i + 1] = 110;
      rgba[i + 2] = 104;
      rgba[i + 3] = 255;
    }
    const tex = new THREE.DataTexture(rgba, atlasSize, atlasSize, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.channel = 1; // CRITICAL in Three.js r187 WebGPURenderer: sample packed `uv1`, NOT world-meter `uv`!
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.flipY = false;
    tex.needsUpdate = true;
    return tex;
  }

  _initWorker() {
    try {
      this.worker = new Worker('/static/giWorker.js', { type: 'module' });
      this.worker.onmessage = (ev) => this._handleWorkerMessage(ev.data);
      this.worker.onerror = (err) => {
        console.warn('GI Worker error:', err);
        this.onStatusChange('error', 'GI bake unavailable');
      };
    } catch (err) {
      console.warn('Web Worker unavailable for GI baking:', err);
      this.worker = null;
    }
  }

  _handleWorkerMessage(msg) {
    if (!msg || msg.jobId !== this.jobId) return; // Ignore stale jobs
    if (msg.type === 'error') {
      this.onStatusChange('error', 'GI bake error');
      return;
    }

    const { atlasSize, rgba, lightMapScale, pass } = msg;
    this._applyBakedTexture(atlasSize, rgba, lightMapScale);

    if (msg.type === 'progress') {
      this.onStatusChange('refining', `Baking GI (pass ${pass}/2)…`);
    } else if (msg.type === 'complete') {
      if (this._activeCacheKey) {
        // Store a copy in the per-topology LRU cache so preset revisits are instant (0 ms)
        if (this._bakeCache.has(this._activeCacheKey)) {
          this._bakeCache.delete(this._activeCacheKey);
        }
        this._bakeCache.set(this._activeCacheKey, {
          atlasSize,
          rgba: new Uint8ClampedArray(rgba),
          lightMapScale,
          isHQ: Boolean(this._isHQJob),
        });
        while (this._bakeCache.size > this._maxCacheEntries) {
          const oldestKey = this._bakeCache.keys().next().value;
          this._bakeCache.delete(oldestKey);
        }
      }
      this.onStatusChange('ready', this._isHQJob ? 'GI Baked (HQ) ✓' : 'GI Baked ✓');
      this.onLightmapReady(true);
    }
  }

  _applyBakedTexture(atlasSize, rgba, lightMapScale) {
    if (
      !this.currentTexture ||
      this.currentTexture.image.width !== atlasSize ||
      this.currentTexture.image.height !== atlasSize
    ) {
      if (this.currentTexture) this.currentTexture.dispose();
      this.currentTexture = this._createAtlasTexture(atlasSize);
    }
    this.currentTexture.image.data.set(rgba);
    this.currentTexture.channel = 1;
    this.currentTexture.needsUpdate = true;

    // Calibrated for AgX tone mapping: rich bounced GI & corner AO without washing out wood or walls
    const intensity = Math.max(0.65, Math.min(1.25, lightMapScale * 0.68));
    this._lastLightMapIntensity = intensity;
    for (const mat of this.attachedMaterials) {
      if (!mat) continue;
      const changedRef = mat.lightMap !== this.currentTexture;
      mat.lightMap = this.currentTexture;
      mat.lightMapIntensity = intensity;
      if (changedRef) mat.needsUpdate = true;
    }
  }

  /**
   * Update the live list of bakeable materials (e.g. after custom floor/ceiling finishes replace defaults)
   * and immediately bind the currently active GI lightmap texture + intensity onto them.
   */
  setAttachedMaterials(materials) {
    this.attachedMaterials = materials || [];
    if (!this.currentTexture) return;
    const intensity = this._lastLightMapIntensity || 0.65;
    for (const mat of this.attachedMaterials) {
      if (!mat) continue;
      const changedRef = mat.lightMap !== this.currentTexture;
      mat.lightMap = this.currentTexture;
      mat.lightMapIntensity = intensity;
      if (changedRef) mat.needsUpdate = true;
    }
  }

  /**
   * Bind the list of scene materials that share the packed `uv1` atlas.
   */
  bindScene(sceneData, atlasLayout, materials) {
    // Invalidate any in-flight bake and clear per-topology preset cache immediately
    this.jobId += 1;
    clearTimeout(this.debounceTimer);
    this._bakeCache.clear();
    this._activeCacheKey = null;
    this.lastSceneData = sceneData;
    this.lastLayout = atlasLayout;
    this.attachedMaterials = materials || [];

    const size = atlasLayout?.atlasSize || 512;
    if (!this.currentTexture || this.currentTexture.image.width !== size) {
      if (this.currentTexture) this.currentTexture.dispose();
      this.currentTexture = this._createAtlasTexture(size);
    } else {
      // Reset atlas to soft neutral fill until the new topology's bake arrives
      const d = this.currentTexture.image.data;
      for (let i = 0; i < d.length; i += 4) {
        d[i] = 115;
        d[i + 1] = 110;
        d[i + 2] = 104;
        d[i + 3] = 255;
      }
      this.currentTexture.needsUpdate = true;
    }

    // Bind persistent `channel = 1` atlas BEFORE first frame so WebGPURenderer always compiles with uv1 lightMap
    for (const mat of this.attachedMaterials) {
      if (!mat) continue;
      mat.lightMap = this.currentTexture;
      mat.lightMapIntensity = 0.65;
      mat.needsUpdate = true;
    }
  }

  /**
   * Schedule an automatic debounced GI bake (cancels any pending debounce or stale job).
   */
  scheduleBake(lightingParams, { delayMs = 220, highQuality = false, includeRoof = true } = {}) {
    clearTimeout(this.debounceTimer);
    this.jobId += 1;
    this.lastLightingParams = lightingParams;
    this.lastIncludeRoof = includeRoof;
    if (!this.worker || !this.lastSceneData || !this.lastLayout) return;

    // Instant 0ms cache hit if we already baked this preset (or HQ version of it) for the current floorplan!
    const exactKey = this._makeCacheKey(lightingParams, includeRoof, highQuality);
    const hqKey = !highQuality ? this._makeCacheKey(lightingParams, includeRoof, true) : null;
    const hitKey = this._bakeCache.has(exactKey) ? exactKey : hqKey && this._bakeCache.has(hqKey) ? hqKey : null;
    if (hitKey) {
      const cached = this._bakeCache.get(hitKey);
      // Refresh LRU recency
      this._bakeCache.delete(hitKey);
      this._bakeCache.set(hitKey, cached);
      this._applyBakedTexture(cached.atlasSize, cached.rgba, cached.lightMapScale);
      this.onStatusChange('ready', cached.isHQ ? 'GI Baked (HQ) ✓' : 'GI Baked ✓');
      this.onLightmapReady(true);
      return;
    }

    this.onStatusChange('queued', highQuality ? 'HQ Baking GI…' : 'Baking GI…');
    this.debounceTimer = setTimeout(() => {
      this._startBake(lightingParams, { highQuality, includeRoof });
    }, delayMs);
  }

  triggerHighQualityBake(lightingParams = null, includeRoof = null) {
    const lp = lightingParams || this.lastLightingParams;
    const roof = includeRoof !== null ? includeRoof : this.lastIncludeRoof;
    if (!lp) return;
    this.scheduleBake(lp, { delayMs: 20, highQuality: true, includeRoof: roof });
  }

  _startBake(lightingParams, { highQuality = false, includeRoof = true } = {}) {
    if (!this.worker || !this.lastSceneData || !this.lastLayout) return;
    this.jobId += 1;
    this._isHQJob = Boolean(highQuality);
    this._activeCacheKey = this._makeCacheKey(lightingParams, includeRoof, highQuality);

    // Note: atlasSize matches the UV1 packing size already baked into the current geometries.
    // High-Quality mode boosts hemisphere ray count 3x (48 rays/texel + 32 bounce rays/texel)
    // for ultra-clean shadows & indirect bounce without needing to rebuild scene geometries!
    const samplesPerTexel = highQuality ? 48 : 16;
    const payload = {
      jobId: this.jobId,
      atlasSize: this.lastLayout.atlasSize,
      charts: this.lastLayout.charts,
      walls: this.lastLayout.wallPayload,
      floorSurfaces: this.lastLayout.floorSurfaces,
      ceilingSurfaces: this.lastLayout.ceilingSurfaces,
      roofPolygons: this.lastSceneData.roof_polygons || [],
      ceilingLights: this.lastSceneData.ceiling_lights || [],
      wallH: this.lastLayout.wallH,
      lighting: lightingParams,
      samplesPerTexel,
      includeRoof,
    };
    this.onStatusChange('baking', highQuality ? 'Baking HQ GI…' : 'Baking GI…');
    this.worker.postMessage({ type: 'bake', payload });
  }

  dispose() {
    clearTimeout(this.debounceTimer);
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    if (this.currentTexture) {
      this.currentTexture.dispose();
      this.currentTexture = null;
    }
  }
}
