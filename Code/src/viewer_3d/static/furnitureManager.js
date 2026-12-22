import * as THREE from 'three';
import { GLTFLoader } from './vendor/GLTFLoader.js';

const MAX_CONCURRENT_LOADS = 4;
const MAX_PRACTICAL_POINT_LIGHTS = 6;

let _sharedLampGlowTex = null;
function getLampGlowTexture() {
  if (_sharedLampGlowTex) return _sharedLampGlowTex;
  const size = 96;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 2, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(255, 240, 200, 0.92)');
  grad.addColorStop(0.32, 'rgba(255, 204, 128, 0.48)');
  grad.addColorStop(0.70, 'rgba(255, 178, 92, 0.12)');
  grad.addColorStop(1.0, 'rgba(255, 165, 80, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.userData = { sharedLib: true };
  _sharedLampGlowTex = tex;
  return tex;
}

const LAMP_CATEGORIES = new Set([
  'floor_lamp',
  'table_lamp',
  'ceiling_light',
  'wall_sconce',
  'pendant_light',
  'chandelier',
  'lamp',
]);

const BED_CATEGORIES = new Set([
  'bed', 'king_bed', 'queen_bed', 'single_bed', 'double_bed', 'bunk_bed', 'bed_frame', 'mattress',
]);

const SEATING_CATEGORIES = new Set([
  'sofa', 'couch', 'loveseat', 'sectional', 'three_seat_sofa', 'l_shaped_sofa',
  'armchair', 'lounge_chair', 'accent_chair', 'recliner', 'chaise_lounge', 'chair', 'bench',
]);

const SINK_CATEGORIES = new Set(['bathroom_sink', 'kitchen_sink', 'sink', 'washbasin']);

function _isBedItem(item) {
  const cat = String(item?.category || '').toLowerCase();
  const sym = String(item?.svg_symbol || '').toLowerCase();
  return BED_CATEGORIES.has(cat) || sym === 'bed';
}

function _isSeatingItem(item) {
  const cat = String(item?.category || '').toLowerCase();
  const sym = String(item?.svg_symbol || '').toLowerCase();
  return SEATING_CATEGORIES.has(cat) || sym === 'sofa' || sym === 'armchair' || sym === 'chair';
}

function _isVanityOrSinkItem(item) {
  const cat = String(item?.category || '').toLowerCase();
  const sym = String(item?.svg_symbol || '').toLowerCase();
  return cat === 'vanity' || SINK_CATEGORIES.has(cat) || sym === 'bathroom_sink';
}

/**
 * Compute realistic base elevation (meters) for an item before 3D mesh raycast refinement:
 * - Elevates wall-hung / basin-only sinks (height < 0.65 m sitting at z ≈ 0) to standard 0.85 m rim height.
 * - Drops `on_surface` items resting on tall-headboard beds, tall-backrest sofas/chairs, or faucet-topped
 *   vanities from the parent's full bounding-box height down to realistic mattress / seat / counter height.
 */
export function computeFallbackElevationM(item, parentSpec = null) {
  const pos = item?.world_position_m || [0, 0, 0];
  let z = Number(pos[2]) || 0;
  const dims = item?.dimensions_m || {};
  const h = Number(dims.height) || 0;
  const layer = String(item?.placement_layer || 'floor').toLowerCase();
  const cat = String(item?.category || '').toLowerCase();
  const nameLow = String(item?.name || '').toLowerCase();

  // 1. Short wall-hung washbasin / sink bowl mistakenly saved at floor level (z ≈ 0)
  const isShortBasin =
    h > 0.05 &&
    h < 0.65 &&
    (SINK_CATEGORIES.has(cat) ||
      (cat === 'vanity' && (nameLow.includes('washbasin') || nameLow.includes('basin') || nameLow.includes('lavatory'))));
  if (isShortBasin && z < 0.05 && layer !== 'on_surface') {
    return Math.max(0.0, Number((0.85 - h).toFixed(4)));
  }

  // 2. `on_surface` item whose z was auto-derived as parent.height_m (top of headboard / backrest / faucet)
  if (layer === 'on_surface' && parentSpec) {
    const pPos = parentSpec.world_position_m || [0, 0, 0];
    const pBaseZ = Number(pPos[2]) || 0;
    const pH = Number(parentSpec.dimensions_m?.height) || 0;
    const looksLikeBboxTop = pH > 0 && Math.abs(z - (pBaseZ + pH)) <= 0.03;

    if (looksLikeBboxTop) {
      if (_isBedItem(parentSpec) && pH > 0.65) {
        return pBaseZ + 0.50;
      }
      if (_isSeatingItem(parentSpec) && pH > 0.60) {
        return pBaseZ + 0.44;
      }
      if (_isVanityOrSinkItem(parentSpec) && pH > 0.86 && pH < 1.25) {
        return pBaseZ + 0.83;
      }
    }
  }

  return z;
}

const CATEGORY_TINTS = {
  sofa: 0x8a9aa8,
  sectional: 0x8a9aa8,
  armchair: 0x9aa494,
  bed: 0x99a6bd,
  dining_table: 0xa68c6e,
  coffee_table: 0xa68c6e,
  desk: 0xa68c6e,
  rug: 0xb8a898,
  plant: 0x6f9972,
  floor_lamp: 0xd9b978,
  table_lamp: 0xd9b978,
  ceiling_light: 0xdfd4a8,
  toilet: 0xd8dee6,
  bathtub: 0xd8dee6,
  shower: 0xd8dee6,
  bathroom_sink: 0xd8dee6,
  kitchen_counter: 0xb5afa6,
  kitchen_sink: 0xb5afa6,
  fridge: 0xc8cfd6,
  stove: 0x707780,
  tv: 0x3a404a,
};

export function furnitureItemKey(roomId, instanceId) {
  return `${roomId}::${instanceId}`;
}

export function isLightingFurniture(item) {
  const cat = String(item?.category || '').toLowerCase();
  const sym = String(item?.svg_symbol || '').toLowerCase();
  return LAMP_CATEGORIES.has(cat) || LAMP_CATEGORIES.has(sym) || cat.includes('lamp') || cat.includes('light');
}

function makeSelectionOutline(w, h, d, colorHex, opacity = 0.95) {
  const tmpBox = new THREE.BoxGeometry(w + 0.03, Math.max(h, 0.04) + 0.02, d + 0.03);
  const geo = new THREE.EdgesGeometry(tmpBox);
  tmpBox.dispose();
  const mat = new THREE.LineBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity,
    depthTest: true,
  });
  const lines = new THREE.LineSegments(geo, mat);
  lines.position.y = Math.max(h, 0.04) * 0.5;
  lines.renderOrder = 25;
  lines.visible = false;
  return lines;
}

function make2DFootprintGraphic(w, d, category, layer) {
  const group = new THREE.Group();
  const tint = CATEGORY_TINTS[category] || 0x8b95a5;
  const isRug = layer === 'rug';
  const yBase = isRug ? 0.025 : layer === 'on_surface' ? 0.065 : layer === 'ceiling' ? 0.075 : 0.045;

  const fillGeo = new THREE.PlaneGeometry(w, d);
  fillGeo.rotateX(-Math.PI / 2);
  const fillMat = new THREE.MeshBasicMaterial({
    color: tint,
    transparent: true,
    opacity: isRug ? 0.24 : layer === 'ceiling' ? 0.16 : 0.42,
    depthWrite: false,
  });
  const fillMesh = new THREE.Mesh(fillGeo, fillMat);
  fillMesh.position.y = yBase;
  group.add(fillMesh);

  // Perimeter outline + small front-direction chevron on +Z (canonical front)
  const hw = 0.5 * w;
  const hd = 0.5 * d;
  const borderPts = [
    new THREE.Vector3(-hw, yBase + 0.004, -hd),
    new THREE.Vector3(hw, yBase + 0.004, -hd),
    new THREE.Vector3(hw, yBase + 0.004, hd),
    new THREE.Vector3(-hw, yBase + 0.004, hd),
    new THREE.Vector3(-hw, yBase + 0.004, -hd),
  ];
  const borderGeo = new THREE.BufferGeometry().setFromPoints(borderPts);
  const borderMat = new THREE.LineBasicMaterial({
    color: 0xe2e8f0,
    transparent: true,
    opacity: isRug ? 0.45 : 0.85,
  });
  group.add(new THREE.Line(borderGeo, borderMat));

  if (!isRug && Math.min(w, d) >= 0.18) {
    const tick = Math.min(0.12, 0.25 * d);
    const frontPts = [
      new THREE.Vector3(-Math.min(0.12, 0.22 * w), yBase + 0.006, hd - tick),
      new THREE.Vector3(0, yBase + 0.006, hd),
      new THREE.Vector3(Math.min(0.12, 0.22 * w), yBase + 0.006, hd - tick),
    ];
    const frontGeo = new THREE.BufferGeometry().setFromPoints(frontPts);
    const frontMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 });
    group.add(new THREE.Line(frontGeo, frontMat));
  }

  group.visible = false;
  return group;
}

function makePlaceholderMesh(w, h, d, category, layer) {
  const safeH = Math.max(h, 0.02);
  const tint = CATEGORY_TINTS[category] || 0x8b95a5;
  const group = new THREE.Group();

  const geo = new THREE.BoxGeometry(w, safeH, d);
  const mat = new THREE.MeshStandardMaterial({
    color: tint,
    roughness: 0.78,
    metalness: 0.04,
    transparent: true,
    opacity: layer === 'rug' ? 0.55 : 0.42,
  });
  const box = new THREE.Mesh(geo, mat);
  box.position.y = safeH * 0.5;
  box.castShadow = layer !== 'rug';
  box.receiveShadow = true;
  group.add(box);

  const wireGeo = new THREE.EdgesGeometry(geo);
  const wireMat = new THREE.LineBasicMaterial({
    color: 0xdbeafe,
    transparent: true,
    opacity: 0.35,
  });
  const wire = new THREE.LineSegments(wireGeo, wireMat);
  wire.position.y = safeH * 0.5;
  group.add(wire);

  return group;
}

function normalizeLoadedGltfScene(gltfScene, spec) {
  const root = new THREE.Group();
  root.add(gltfScene);

  // Align optional non-standard front_axis to canonical +Z (all ABO & SH3D are already +Y up, +Z front)
  const frontAxis = String(spec?.asset_ref?.front_axis || '+Z').toUpperCase();
  if (frontAxis === '-Z') gltfScene.rotation.y = Math.PI;
  else if (frontAxis === '+X') gltfScene.rotation.y = -Math.PI / 2;
  else if (frontAxis === '-X') gltfScene.rotation.y = Math.PI / 2;

  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(gltfScene);
  if (!box.isEmpty()) {
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);

    // Center X & Z around 0 and place exact mesh bottom (min.y) at Y = 0
    gltfScene.position.x -= center.x;
    gltfScene.position.y -= box.min.y;
    gltfScene.position.z -= center.z;

    // Gentle safety check: if mesh size diverges drastically (>20%) from catalogue dimensions_m, fit cleanly
    const dims = spec?.dimensions_m;
    if (dims && size.x > 1e-4 && size.y > 1e-4 && size.z > 1e-4) {
      const targetW = Number(dims.width) || size.x;
      const targetH = Number(dims.height) || size.y;
      const targetD = Number(dims.depth) || size.z;
      const rx = targetW / size.x;
      const ry = targetH / size.y;
      const rz = targetD / size.z;
      if (Math.abs(rx - 1) > 0.2 || Math.abs(ry - 1) > 0.2 || Math.abs(rz - 1) > 0.2) {
        const wrapper = new THREE.Group();
        root.scale.set(rx, ry, rz);
        wrapper.add(root);
        return wrapper;
      }
    }
  }

  return root;
}

function configureMeshMaterials(object3D, { isRug = false } = {}) {
  object3D.traverse((node) => {
    if (!node.isMesh) return;
    node.castShadow = !isRug;
    node.receiveShadow = true;

    const mats = Array.isArray(node.material) ? node.material : [node.material];
    for (const m of mats) {
      if (!m) continue;
      if (typeof m.envMapIntensity === 'number') {
        m.envMapIntensity = 0.85;
      }
      if (m.map) {
        m.map.anisotropy = 4;
      }
    }
  });
}

function disposeLocalResources(obj, { preserveSharedAsset = false } = {}) {
  obj.traverse((node) => {
    if (preserveSharedAsset && node.userData?.sharedAssetMesh) return;
    if (node.geometry && !node.userData?.sharedGeometry) {
      node.geometry.dispose();
    }
    if (node.material && !node.userData?.sharedMaterial) {
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      for (const m of mats) {
        if (m && typeof m.dispose === 'function') m.dispose();
      }
    }
  });
}

/**
 * Manages asynchronous GLB streaming, caching, instancing/cloning, 2D/3D mode visibility,
 * selection outlines, and warm practical lamp lighting for all furniture placements.
 */
export class FurnitureManager {
  constructor(scene, { onVisualDirty, onLoadProgress } = {}) {
    this.scene = scene;
    this.onVisualDirty = onVisualDirty || (() => {});
    this.onLoadProgress = onLoadProgress || (() => {});

    this.root = new THREE.Group();
    this.root.name = 'FurnitureRoot';
    this.scene.add(this.root);

    this.loader = new GLTFLoader();
    this.visible = true;
    this.cameraMode = '3d';
    this.showCeilingItems = false;
    this.qualityTier = 'medium';
    this.presetKey = 'golden';
    this.lampsMode = 'auto'; // 'auto' | 'on' | 'off'
    this.autoLampScale = 0.0;

    // catalogue_id -> { status: 'loading'|'ready', template: THREE.Group|null }
    this._assetCache = new Map();
    this._loadQueue = [];
    this._activeLoads = 0;
    this._batchTotal = 0;
    this._batchDone = 0;
    this._loadEpoch = 0;
    this._abortControllers = new Set();
    this._lastLightSig = '';
    this._surfaceRaycaster = new THREE.Raycaster();
    this._downDir = new THREE.Vector3(0, -1, 0);

    // itemKey -> { spec, group, mesh3dSlot, placeholder, loadedClone, footprint2d, pickTarget, outline, lampGlow, pointLight, resolvedZ }
    this.entries = new Map();
    this.furnitureGroups = new Map(); // itemKey -> root group (for InteractionController)
  }

  /**
   * Cancel queued & in-flight GLB fetches when switching floorplan files so stale requests
   * from the previous plan never 404 or pollute the cache / progress counter.
   */
  resetForPlanSwitch() {
    this._loadEpoch += 1;
    this._loadQueue.length = 0;
    for (const ctrl of this._abortControllers) {
      try {
        ctrl.abort();
      } catch (_) {}
    }
    this._abortControllers.clear();
    // Clear any in-progress 'loading' markers so switching back later retries cleanly
    for (const [cid, rec] of Array.from(this._assetCache.entries())) {
      if (rec.status !== 'ready') {
        this._assetCache.delete(cid);
      }
    }
    this._batchTotal = 0;
    this._batchDone = 0;
    this.onLoadProgress({ loaded: 0, total: 0, active: false });
  }

  setVisible(flag) {
    this.visible = Boolean(flag);
    this.root.visible = this.visible;
    this._syncPracticalLights();
    this.onVisualDirty(true);
  }

  setCeilingVisible(flag) {
    this.showCeilingItems = Boolean(flag);
    this._syncEntryLayerVisibility();
    this._syncPracticalLights();
  }

  setCameraMode(mode) {
    this.cameraMode = mode;
    this._syncEntryLayerVisibility();
    this._syncPracticalLights();
    this.onVisualDirty(false);
  }

  _syncEntryLayerVisibility() {
    const is2D = this.cameraMode === '2d';
    for (const entry of this.entries.values()) {
      const isCeiling = String(entry.spec?.placement_layer || 'floor') === 'ceiling';
      entry.mesh3dSlot.visible = !is2D && (!isCeiling || this.showCeilingItems);
      entry.footprint2d.visible = is2D;
    }
  }

  setLightingAndQuality(presetKey, qualityTier, { lampsMode = null, autoLampScale = null } = {}) {
    if (presetKey) this.presetKey = presetKey;
    if (qualityTier) this.qualityTier = qualityTier;
    if (lampsMode === 'auto' || lampsMode === 'on' || lampsMode === 'off') {
      this.lampsMode = lampsMode;
    }
    if (typeof autoLampScale === 'number' && Number.isFinite(autoLampScale)) {
      this.autoLampScale = autoLampScale;
    }
    this._syncPracticalLights();
  }

  clearAssetCache() {
    for (const cached of this._assetCache.values()) {
      if (cached.template) {
        cached.template.traverse((node) => {
          if (node.geometry) node.geometry.dispose();
          if (node.material) {
            const mats = Array.isArray(node.material) ? node.material : [node.material];
            for (const m of mats) {
              if (!m) continue;
              for (const key of Object.keys(m)) {
                const v = m[key];
                if (v && v.isTexture) v.dispose();
              }
              m.dispose();
            }
          }
        });
      }
    }
    this._assetCache.clear();
  }

  /**
   * Synchronize rendered furniture objects with a `furniture` array from `/api/plan`.
   * Performs incremental diffing so moves/rotations/deletes are instantaneous and never re-download GLBs.
   */
  syncPlacements(furnitureList) {
    const list = Array.isArray(furnitureList) ? furnitureList : [];
    const nextKeys = new Set();

    // Remove deleted placements first
    for (const item of list) {
      nextKeys.add(furnitureItemKey(item.room_id, item.instance_id));
    }
    for (const [key, entry] of Array.from(this.entries.entries())) {
      if (!nextKeys.has(key)) {
        this._removeEntry(key, entry);
      }
    }

    const itemByKey = new Map();
    for (const item of list) {
      itemByKey.set(furnitureItemKey(item.room_id, item.instance_id), item);
    }

    const toFetch = [];
    for (const item of list) {
      const key = furnitureItemKey(item.room_id, item.instance_id);
      const parentSpec = item.on_instance_id
        ? itemByKey.get(furnitureItemKey(item.room_id, item.on_instance_id)) || null
        : null;
      const fallbackZ = computeFallbackElevationM(item, parentSpec);
      const existing = this.entries.get(key);
      if (existing) {
        existing.spec = item;
        existing.group.userData.spec = item;
        existing.pickTarget.userData.spec = item;
        existing.resolvedZ = fallbackZ;
        this._applyTransform(existing.group, item, existing.resolvedZ);
        continue;
      }

      const entry = this._createEntry(key, item, fallbackZ);
      this.entries.set(key, entry);
      this.furnitureGroups.set(key, entry.group);
      this.root.add(entry.group);

      const cid = item.catalogue_id;
      if (cid && item.asset_ref) {
        const cached = this._assetCache.get(cid);
        if (cached?.status === 'ready' && cached.template) {
          this._attachTemplateToEntry(entry, cached.template);
        } else if (!cached) {
          toFetch.push({ cid, spec: item });
        }
      }
    }

    // Refine elevations for any `on_surface` items whose parent GLB mesh is already loaded
    for (const entry of this.entries.values()) {
      if (entry.spec.on_instance_id && entry.spec.placement_layer === 'on_surface') {
        this._snapSurfaceChildToParentMesh(entry);
      }
    }

    // Re-budget practical point lights ONLY when the set of lighting items actually changes
    // (avoids tearing down / recompiling Three.js WebGPU light shaders during furniture drags!)
    const lightKeys = [];
    for (const [k, e] of this.entries) {
      if (isLightingFurniture(e.spec)) lightKeys.push(k);
    }
    lightKeys.sort();
    const lightSig = lightKeys.join('|');
    if (lightSig !== this._lastLightSig) {
      this._lastLightSig = lightSig;
      this._rebuildPracticalPointLights();
    }
    this._syncEntryLayerVisibility();
    this._syncPracticalLights();

    // Enqueue unique uncached GLB assets (prioritize larger floor pieces first for instant visual payoff)
    if (toFetch.length > 0) {
      const seen = new Set();
      const uniqueJobs = [];
      for (const job of toFetch) {
        if (seen.has(job.cid) || this._assetCache.has(job.cid)) continue;
        seen.add(job.cid);
        uniqueJobs.push(job);
      }
      uniqueJobs.sort((a, b) => {
        const volA =
          (a.spec.dimensions_m?.width || 0.3) *
          (a.spec.dimensions_m?.depth || 0.3) *
          (a.spec.dimensions_m?.height || 0.3);
        const volB =
          (b.spec.dimensions_m?.width || 0.3) *
          (b.spec.dimensions_m?.depth || 0.3) *
          (b.spec.dimensions_m?.height || 0.3);
        return volB - volA;
      });

      if (this._activeLoads === 0 && this._loadQueue.length === 0) {
        this._batchTotal = uniqueJobs.length;
        this._batchDone = 0;
      } else {
        this._batchTotal += uniqueJobs.length;
      }

      for (const job of uniqueJobs) {
        this._assetCache.set(job.cid, { status: 'loading', template: null });
        this._loadQueue.push(job);
      }
      this._emitProgress();
      this._pumpLoadQueue();
    }

    this.onVisualDirty(true);
  }

  _applyTransform(group, item, zOverride = null) {
    const pos = item.world_position_m || [0, 0, 0];
    const rotDeg = Number(item.rotation_deg || 0);
    const zVal = typeof zOverride === 'number' && Number.isFinite(zOverride) ? zOverride : Number(pos[2]);
    group.position.set(Number(pos[0]), zVal, -Number(pos[1]));
    group.rotation.y = Math.PI - THREE.MathUtils.degToRad(rotDeg);
  }

  /**
   * Raycast straight down onto the parent's actual loaded 3D GLB mesh so pillows, lamps, vases,
   * and bathroom candles sit flush on the real mattress / seat cushion / vanity counter surface
   * instead of floating at the top of a headboard, backrest, or faucet spout.
   */
  _snapSurfaceChildToParentMesh(childEntry) {
    const spec = childEntry?.spec;
    if (!spec || spec.placement_layer !== 'on_surface' || !spec.on_instance_id) return false;
    const parentKey = furnitureItemKey(spec.room_id, spec.on_instance_id);
    const parentEntry = this.entries.get(parentKey);
    if (!parentEntry || !parentEntry.loadedClone) return false;

    const pSpec = parentEntry.spec;
    const pBaseY = parentEntry.group.position.y;
    const pH = Number(pSpec.dimensions_m?.height) || 0.8;
    const cPos = spec.world_position_m || [0, 0, 0];
    const cx = Number(cPos[0]);
    const cy = Number(cPos[1]);
    const cDims = spec.dimensions_m || {};
    const cw = Math.min(0.45, Math.max(0.08, Number(cDims.width) || 0.25));
    const cd = Math.min(0.45, Math.max(0.08, Number(cDims.depth) || 0.25));
    const cRot = THREE.MathUtils.degToRad(Number(spec.rotation_deg || 0));
    const rx = Math.cos(cRot);
    const ry = -Math.sin(cRot);
    const fx = Math.sin(cRot);
    const fy = Math.cos(cRot);

    parentEntry.group.updateMatrixWorld(true);
    const rayStartY = pBaseY + pH + 0.25;

    const samplePoints = [
      [cx, cy],
      [cx + 0.25 * cw * rx, cy + 0.25 * cw * ry],
      [cx - 0.25 * cw * rx, cy - 0.25 * cw * ry],
      [cx + 0.25 * cd * fx, cy + 0.25 * cd * fy],
      [cx - 0.25 * cd * fx, cy - 0.25 * cd * fy],
    ];

    // For seating/beds, also probe slightly forward toward the seat/mattress center in case a pillow touches the backrest
    const isBed = _isBedItem(pSpec);
    const isSeat = _isSeatingItem(pSpec);
    const isVanity = _isVanityOrSinkItem(pSpec);
    if (isBed || isSeat) {
      const pRot = THREE.MathUtils.degToRad(Number(pSpec.rotation_deg || 0));
      const pfx = Math.sin(pRot);
      const pfy = Math.cos(pRot);
      const pPos = pSpec.world_position_m || [cx, cy, 0];
      samplePoints.push([cx + 0.22 * pfx, cy + 0.22 * pfy]);
      samplePoints.push([Number(pPos[0]) + 0.15 * pfx, Number(pPos[1]) + 0.15 * pfy]);
    }

    let minValidY = pBaseY + pH * 0.45;
    let maxValidY = pBaseY + pH + 0.02;
    if (isBed) {
      minValidY = pBaseY + 0.22;
      maxValidY = pH > 0.72 ? pBaseY + Math.min(0.70, pH * 0.68) : pBaseY + pH + 0.02;
    } else if (isSeat) {
      minValidY = pBaseY + 0.20;
      maxValidY = pH > 0.65 ? pBaseY + Math.min(0.58, pH * 0.62) : pBaseY + pH + 0.02;
    } else if (isVanity && pH > 0.86 && pH < 1.25) {
      minValidY = pBaseY + 0.55;
      maxValidY = pBaseY + 0.90;
    }

    const hitsY = [];
    const origin = new THREE.Vector3();
    for (const [sx, sy] of samplePoints) {
      origin.set(sx, rayStartY, -sy);
      this._surfaceRaycaster.set(origin, this._downDir);
      const hits = this._surfaceRaycaster.intersectObject(parentEntry.loadedClone, true);
      for (const h of hits) {
        const hy = h.point.y;
        if (hy >= minValidY && hy <= maxValidY) {
          hitsY.push(hy);
          break; // highest valid surface hit at this XY sample
        }
      }
    }

    if (hitsY.length === 0) return false;
    hitsY.sort((a, b) => a - b);
    // Use median for beds/sofas/vanities (robust against a single backrest/faucet graze) and upper-median for flat tables
    const pickIdx = isBed || isSeat || isVanity ? Math.floor(hitsY.length * 0.5) : Math.min(hitsY.length - 1, Math.floor(hitsY.length * 0.75));
    const snappedZ = hitsY[pickIdx];
    if (Math.abs(snappedZ - childEntry.group.position.y) > 0.003) {
      childEntry.resolvedZ = snappedZ;
      childEntry.group.position.y = snappedZ;
      return true;
    }
    return false;
  }

  _snapChildrenOfParent(parentEntry) {
    const pRoom = parentEntry?.spec?.room_id;
    const pIid = parentEntry?.spec?.instance_id;
    if (!pRoom || !pIid) return false;
    let movedAny = false;
    for (const cand of this.entries.values()) {
      if (cand.spec?.room_id === pRoom && cand.spec?.on_instance_id === pIid) {
        if (this._snapSurfaceChildToParentMesh(cand)) {
          movedAny = true;
        }
      }
    }
    return movedAny;
  }

  _createEntry(key, item, resolvedZ = null) {
    const dims = item.dimensions_m || { width: 0.6, depth: 0.6, height: 0.6 };
    const w = Math.max(0.05, Number(dims.width) || 0.5);
    const d = Math.max(0.05, Number(dims.depth) || 0.5);
    const h = Math.max(0.01, Number(dims.height) || 0.5);
    const layer = String(item.placement_layer || 'floor');
    const cat = String(item.category || '');

    const group = new THREE.Group();
    group.name = `furniture_${key}`;
    const effZ = typeof resolvedZ === 'number' ? resolvedZ : Number((item.world_position_m || [0, 0, 0])[2] || 0);
    this._applyTransform(group, item, effZ);

    const mesh3dSlot = new THREE.Group();
    const isCeiling = layer === 'ceiling';
    mesh3dSlot.visible = this.cameraMode !== '2d' && (!isCeiling || this.showCeilingItems);
    const placeholder = makePlaceholderMesh(w, h, d, cat, layer);
    mesh3dSlot.add(placeholder);
    group.add(mesh3dSlot);

    const footprint2d = make2DFootprintGraphic(w, d, cat, layer);
    footprint2d.visible = this.cameraMode === '2d';
    group.add(footprint2d);

    const pickH = Math.max(h, 0.05);
    const pickGeo = new THREE.BoxGeometry(w, pickH, d);
    const pickMat = new THREE.MeshBasicMaterial({ visible: false });
    const pickTarget = new THREE.Mesh(pickGeo, pickMat);
    pickTarget.position.y = pickH * 0.5;
    pickTarget.userData = {
      kind: 'furniture',
      furnitureKey: key,
      roomId: item.room_id,
      instanceId: item.instance_id,
      spec: item,
    };
    group.add(pickTarget);

    const outline = makeSelectionOutline(w, h, d, 0x4f8cff, 0.95);
    group.add(outline);

    // Soft additive warm glow sprite for lamps / ceiling fixtures (never clips through thin shades)
    let lampGlow = null;
    if (isLightingFurniture(item)) {
      const spriteMat = new THREE.SpriteMaterial({
        map: getLampGlowTexture(),
        color: 0xffd296,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      lampGlow = new THREE.Sprite(spriteMat);
      const glowSpan = Math.min(0.42, Math.max(0.18, Math.min(w, d) * 0.75));
      lampGlow.scale.set(glowSpan, glowSpan, 1);
      const bulbY = layer === 'ceiling' ? Math.max(0.03, h * 0.25) : Math.max(0.14, h * 0.78);
      lampGlow.position.y = bulbY;
      lampGlow.visible = false;
      mesh3dSlot.add(lampGlow);
    }

    group.userData = {
      kind: 'furniture',
      furnitureKey: key,
      roomId: item.room_id,
      instanceId: item.instance_id,
      spec: item,
      pickTarget,
      outline,
    };

    return {
      key,
      spec: item,
      group,
      mesh3dSlot,
      placeholder,
      loadedClone: null,
      footprint2d,
      pickTarget,
      outline,
      lampGlow,
      pointLight: null,
      resolvedZ: effZ,
    };
  }

  _attachTemplateToEntry(entry, template) {
    if (entry.loadedClone) return;
    const isRug = String(entry.spec.placement_layer || 'floor') === 'rug' || Number(entry.spec.dimensions_m?.height || 0) < 0.03;
    const clone = template.clone(true);
    clone.traverse((node) => {
      if (node.isMesh) {
        node.userData.sharedAssetMesh = true;
        node.userData.sharedGeometry = true;
        node.userData.sharedMaterial = true;
        node.castShadow = !isRug;
        node.receiveShadow = true;
      }
    });
    entry.loadedClone = clone;
    entry.mesh3dSlot.add(clone);
    if (entry.placeholder) {
      entry.mesh3dSlot.remove(entry.placeholder);
      disposeLocalResources(entry.placeholder);
      entry.placeholder = null;
    }
    // Snap any `on_surface` children resting on this parent onto its real 3D mesh surface!
    this._snapChildrenOfParent(entry);
  }

  _removeEntry(key, entry) {
    this.root.remove(entry.group);
    if (entry.pointLight) {
      entry.mesh3dSlot.remove(entry.pointLight);
      entry.pointLight = null;
    }
    disposeLocalResources(entry.group, { preserveSharedAsset: true });
    this.entries.delete(key);
    this.furnitureGroups.delete(key);
  }

  _pumpLoadQueue() {
    while (this._activeLoads < MAX_CONCURRENT_LOADS && this._loadQueue.length > 0) {
      const job = this._loadQueue.shift();
      const epoch = this._loadEpoch;
      this._activeLoads += 1;
      this._loadSingleAsset(job.cid, job.spec, epoch)
        .catch(() => {})
        .finally(() => {
          this._activeLoads -= 1;
          if (epoch === this._loadEpoch) {
            this._batchDone += 1;
            this._emitProgress();
            this._pumpLoadQueue();
          }
        });
    }
  }

  async _loadSingleAsset(cid, sampleSpec, epoch) {
    const url = `/api/furniture-asset/${encodeURIComponent(cid)}`;
    const controller = new AbortController();
    this._abortControllers.add(controller);
    try {
      const resp = await fetch(url, { signal: controller.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buffer = await resp.arrayBuffer();
      if (epoch !== this._loadEpoch) {
        if (this._assetCache.get(cid)?.status !== 'ready') this._assetCache.delete(cid);
        return;
      }
      const gltf = await new Promise((resolve, reject) => {
        this.loader.parse(buffer, '', resolve, reject);
      });
      const template = normalizeLoadedGltfScene(gltf.scene, sampleSpec);
      configureMeshMaterials(template, {
        isRug: String(sampleSpec.placement_layer || '') === 'rug',
      });
      this._assetCache.set(cid, { status: 'ready', template });

      let attachedAny = false;
      for (const entry of this.entries.values()) {
        if (entry.spec.catalogue_id === cid && !entry.loadedClone) {
          this._attachTemplateToEntry(entry, template);
          attachedAny = true;
        }
      }
      if (attachedAny) {
        this.onVisualDirty(true);
      }
    } catch (err) {
      // Never permanently cache aborted or transient HTTP failures so switching plans retries cleanly
      if (this._assetCache.get(cid)?.status !== 'ready') {
        this._assetCache.delete(cid);
      }
      if (err?.name !== 'AbortError' && epoch === this._loadEpoch) {
        console.warn(`Failed to load furniture GLB ${cid}:`, err);
      }
    } finally {
      this._abortControllers.delete(controller);
    }
  }

  _emitProgress() {
    const active = this._activeLoads > 0 || this._loadQueue.length > 0;
    this.onLoadProgress({
      loaded: Math.min(this._batchDone, this._batchTotal),
      total: this._batchTotal,
      active,
    });
    if (!active) {
      this._batchTotal = 0;
      this._batchDone = 0;
    }
  }

  _rebuildPracticalPointLights() {
    // Clear existing practical lights first
    for (const entry of this.entries.values()) {
      if (entry.pointLight) {
        entry.mesh3dSlot.remove(entry.pointLight);
        entry.pointLight = null;
      }
    }

    // Prioritize floor/table lamps first, then ceiling fixtures, spread evenly across rooms
    const candidates = [];
    for (const entry of this.entries.values()) {
      if (!isLightingFurniture(entry.spec)) continue;
      const cat = String(entry.spec.category || '').toLowerCase();
      const prio = cat.includes('floor_lamp') ? 0 : cat.includes('table_lamp') ? 1 : 2;
      candidates.push({ entry, prio, room: entry.spec.room_id });
    }
    candidates.sort((a, b) => a.prio - b.prio);

    // Round-robin across rooms so every room with a lamp gets warm practical light before doubling up
    const byRoom = new Map();
    for (const c of candidates) {
      if (!byRoom.has(c.room)) byRoom.set(c.room, []);
      byRoom.get(c.room).push(c.entry);
    }

    const chosen = [];
    let added = true;
    while (chosen.length < MAX_PRACTICAL_POINT_LIGHTS && added) {
      added = false;
      for (const roomList of byRoom.values()) {
        if (roomList.length > 0 && chosen.length < MAX_PRACTICAL_POINT_LIGHTS) {
          chosen.push(roomList.shift());
          added = true;
        }
      }
    }

    for (const entry of chosen) {
      const dims = entry.spec.dimensions_m || {};
      const h = Number(dims.height) || 1.2;
      const layer = String(entry.spec.placement_layer || 'floor');
      const light = new THREE.PointLight(0xffcb8c, 0.0, 5.2, 2.0);
      light.castShadow = false;
      const ly = layer === 'ceiling' ? Math.max(-0.08, h * 0.15) : Math.max(0.25, h * 0.80);
      light.position.set(0, ly, 0);
      light.visible = false;
      entry.mesh3dSlot.add(light);
      entry.pointLight = light;
    }
  }

  _syncPracticalLights() {
    const scaleByPreset = {
      sunrise: 0.0,
      daylight: 0.0,
      golden: 0.0,
      sunset: 0.45,
      blue_hour: 0.90,
      night: 0.70, // Supplements architectural room downlights without double-exposing Night interiors
    };
    let scale = 0.0;
    if (this.lampsMode === 'on') {
      scale = 0.95;
    } else if (this.lampsMode === 'off') {
      scale = 0.0;
    } else if (Object.prototype.hasOwnProperty.call(scaleByPreset, this.presetKey)) {
      scale = scaleByPreset[this.presetKey];
    } else {
      scale = Number(this.autoLampScale || 0.0);
    }
    const isVisible3D = this.visible && this.cameraMode !== '2d';
    const glowOn = isVisible3D && scale > 0.01;
    const pointLightsOn = glowOn && this.qualityTier !== 'low';

    for (const entry of this.entries.values()) {
      const isCeiling = String(entry.spec?.placement_layer || 'floor') === 'ceiling';
      const entryVisible = isVisible3D && (!isCeiling || this.showCeilingItems);
      if (entry.lampGlow) {
        entry.lampGlow.visible = glowOn && entryVisible;
        entry.lampGlow.material.opacity = glowOn && entryVisible ? Math.min(0.82, 0.55 * scale + 0.18) : 0.0;
      }
      if (entry.pointLight) {
        const layer = String(entry.spec.placement_layer || 'floor');
        const baseI = layer === 'ceiling' ? 0.85 : 0.95;
        const on = pointLightsOn && entryVisible;
        entry.pointLight.intensity = on ? baseI * scale : 0.0;
        entry.pointLight.visible = on;
      }
    }
  }

  /**
   * Update hover/selection outline colors without mutating shared GLB materials.
   */
  setHighlightState(selectedKey, hoveredKey) {
    for (const [key, entry] of this.entries) {
      const outline = entry.outline;
      if (!outline) continue;
      if (selectedKey === key) {
        outline.visible = true;
        outline.material.color.setHex(0x4f8cff);
        outline.material.opacity = 1.0;
      } else if (hoveredKey === key) {
        outline.visible = true;
        outline.material.color.setHex(0x38bdf8);
        outline.material.opacity = 0.72;
      } else {
        outline.visible = false;
      }
    }
  }

  /**
   * Return 2D oriented bounding-box colliders for solid floor furniture in Walkthrough mode.
   * Excludes rugs, ceiling fixtures, on_surface items, and thin wall-mounted decor (depth <= 0.14 m).
   */
  getWalkColliders() {
    if (!this.visible) return [];
    const obbs = [];
    for (const entry of this.entries.values()) {
      const item = entry.spec;
      const layer = String(item.placement_layer || 'floor');
      if (layer === 'rug' || layer === 'ceiling' || layer === 'on_surface') continue;
      const dims = item.dimensions_m || {};
      const w = Number(dims.width) || 0;
      const d = Number(dims.depth) || 0;
      const h = Number(dims.height) || 0;
      const pos = item.world_position_m || [0, 0, 0];
      const zBottom = Number(pos[2]) || 0;

      // Skip overhead / thin wall items and flat floor mats
      if (layer === 'wall_mounted' && (d <= 0.16 || zBottom >= 1.75)) continue;
      if (h < 0.12 || w < 0.08 || d < 0.08) continue;

      const rotRad = THREE.MathUtils.degToRad(Number(item.rotation_deg || 0));
      // Front unit vector f = (sin, cos), Right unit vector r = (cos, -sin) in floorplan 2D coords
      obbs.push({
        kind: 'furniture',
        cx: Number(pos[0]),
        cy: Number(pos[1]),
        rx: Math.cos(rotRad),
        ry: -Math.sin(rotRad),
        fx: Math.sin(rotRad),
        fy: Math.cos(rotRad),
        hw: 0.5 * w,
        hd: 0.5 * d,
      });
    }
    return obbs;
  }
}
