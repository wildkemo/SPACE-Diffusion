import * as THREE from 'three';
import { float, mix, pass, vec4 } from 'three/tsl';
import { OrbitControls } from './vendor/OrbitControls.js';
import { ao } from './vendor/GTAONode.js';
import { MaterialLibrary } from './materials.js';
import {
  LightingRig,
  describeTimeOfDay,
  formatTimeHours,
} from './lighting.js';
import { GIBakerController } from './giBaker.js';
import { UrbanScenery } from './scenery.js';
import { buildSceneObjects, disposeObject3D } from './sceneBuilder.js';
import { FurnitureManager, furnitureItemKey } from './furnitureManager.js';
import {
  SurfaceFinishManager,
  getRoomWallGeometries,
  matchRoomWallIdForStructuralWall,
} from './surfaceFinishes.js';
import { InteractionController } from './interaction.js';
import { WalkthroughController } from './walkthrough.js';

const canvas = document.getElementById('canvas3d');
const viewport = document.getElementById('viewport');
const fileSelect = document.getElementById('fileSelect');
const dirtyDot = document.getElementById('dirtyDot');

const btnMode3D = document.getElementById('btnMode3D');
const btnMode2D = document.getElementById('btnMode2D');
const btnModeWalk = document.getElementById('btnModeWalk');
const btnResetCam = document.getElementById('btnResetCam');
const btnRoof = document.getElementById('btnRoof');
const btnScenery = document.getElementById('btnScenery');
const btnFurniture = document.getElementById('btnFurniture');
const furnitureLoadBadge = document.getElementById('furnitureLoadBadge');
const btnRenderMenu = document.getElementById('btnRenderMenu');
const renderPopover = document.getElementById('renderPopover');
const backendBadge = document.getElementById('backendBadge');
const timeOfDaySlider = document.getElementById('timeOfDaySlider');
const timeOfDayReadout = document.getElementById('timeOfDayReadout');
const sunAzimuthSlider = document.getElementById('sunAzimuthSlider');
const sunAzimuthReadout = document.getElementById('sunAzimuthReadout');
const lightingPills = document.getElementById('lightingPills');
const ceilingLightsPills = document.getElementById('ceilingLightsPills');
const lampsPills = document.getElementById('lampsPills');
const materialPills = document.getElementById('materialPills');
const qualityPills = document.getElementById('qualityPills');
const giStatusBadge = document.getElementById('giStatusBadge');
const btnBakeHQ = document.getElementById('btnBakeHQ');

const btnSnap = document.getElementById('btnSnap');
const btnLabels = document.getElementById('btnLabels');
const btnFixed = document.getElementById('btnFixed');
const btnUndo = document.getElementById('btnUndo');
const btnRedo = document.getElementById('btnRedo');
const btnSave = document.getElementById('btnSave');
const btnSaveAs = document.getElementById('btnSaveAs');
const btnPhoto = document.getElementById('btnPhoto');
const btnWalkPhoto = document.getElementById('btnWalkPhoto');
const btnExportGlb = document.getElementById('btnExportGlb');
const btnReload = document.getElementById('btnReload');

const photoModalBackdrop = document.getElementById('photoModalBackdrop');
const pmEngineBadge = document.getElementById('pmEngineBadge');
const pmClose = document.getElementById('pmClose');
const pmTierGroup = document.getElementById('pmTierGroup');
const pmResolution = document.getElementById('pmResolution');
const pmExposure = document.getElementById('pmExposure');
const pmExpVal = document.getElementById('pmExpVal');
const pmProgressWrap = document.getElementById('pmProgressWrap');
const pmStageText = document.getElementById('pmStageText');
const pmElapsedText = document.getElementById('pmElapsedText');
const pmProgressBar = document.getElementById('pmProgressBar');
const pmPreviewWrap = document.getElementById('pmPreviewWrap');
const pmPreviewImg = document.getElementById('pmPreviewImg');
const pmSavedInfo = document.getElementById('pmSavedInfo');
const pmRenderBtn = document.getElementById('pmRenderBtn');
const pmCancelBtn = document.getElementById('pmCancelBtn');
const pmDownloadBtn = document.getElementById('pmDownloadBtn');

const hudLeft = document.getElementById('hudLeft');
const finishPicker = document.getElementById('finishPicker');
const fpTitle = document.getElementById('fpTitle');
const fpClose = document.getElementById('fpClose');
const fpTargetSelect = document.getElementById('fpTargetSelect');
const fpTabProc = document.getElementById('fpTabProc');
const fpTabAcg = document.getElementById('fpTabAcg');
const fpProcPane = document.getElementById('fpProcPane');
const fpAcgPane = document.getElementById('fpAcgPane');
const fpFinishType = document.getElementById('fpFinishType');
const fpColor = document.getElementById('fpColor');
const fpAccentColor = document.getElementById('fpAccentColor');
const fpSheen = document.getElementById('fpSheen');
const fpSwatches = document.getElementById('fpSwatches');
const fpApplyProc = document.getElementById('fpApplyProc');
const fpReset = document.getElementById('fpReset');
const fpAcgQuery = document.getElementById('fpAcgQuery');
const fpAcgCat = document.getElementById('fpAcgCat');
const fpAcgGrid = document.getElementById('fpAcgGrid');
const fpResetAcg = document.getElementById('fpResetAcg');
const shortcutsHud = document.getElementById('shortcuts');
const contextBar = document.getElementById('contextBar');
const inspTitle = document.getElementById('inspTitle');
const inspSub = document.getElementById('inspSub');
const inspMetrics = document.getElementById('inspMetrics');
const walkHud = document.getElementById('walkHud');
const walkRoomLabel = document.getElementById('walkRoomLabel');
const walkLockHint = document.getElementById('walkLockHint');
const walkCrosshair = document.getElementById('walkCrosshair');
const walkDoorPrompt = document.getElementById('walkDoorPrompt');
const toastEl = document.getElementById('toast');

const INTERIOR_ROOM_CLASSES = [
  ['living', 'Living'],
  ['bedroom', 'Bedroom'],
  ['bathroom', 'Bathroom'],
  ['kitchen', 'Kitchen'],
  ['storage', 'Storage'],
  ['corridor', 'Corridor'],
  ['foyer', 'Foyer'],
  ['stair', 'Stair'],
];

const DOOR_WIDTH_PRESETS = [0.8, 0.9, 1.0, 1.4];
const WINDOW_WIDTH_PRESETS = [0.8, 1.2, 1.6, 2.0];

let toastTimer = null;
function showToast(msg, kind = 'info') {
  toastEl.textContent = msg;
  toastEl.className = `toast ${kind === 'error' ? 'error' : kind === 'ok' ? 'ok' : ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add('hidden'), 2400);
}

// --- Unified Three.js r187 WebGPURenderer (WebGPU primary, transparent WebGL 2.0 fallback) ---
const renderer = new THREE.WebGPURenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 0.96;

const scene = new THREE.Scene();

// --- Cameras: 3D Perspective Orbit, 2D Top Orthographic, and Human-Scale First-Person Walk ---
let cameraMode = '3d'; // '3d' | '2d' | 'walk'
const perspCamera = new THREE.PerspectiveCamera(44, 1, 0.1, 680);
const orthoCamera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 250);
const walkCamera = new THREE.PerspectiveCamera(68, 1, 0.06, 680);
let activeCamera = perspCamera;

const controls = new OrbitControls(perspCamera, canvas);
controls.enableDamping = false;
controls.maxPolarAngle = Math.PI * 0.49;
controls.minDistance = 2.0;
controls.maxDistance = 85.0;

// --- Rendering Subsystems (initialized cleanly after renderer.init()) ---
const materialLibrary = new MaterialLibrary();
let lightingRig = null;
let giBaker = null;
let urbanScenery = null;
let sceneryNeedsRebuild = false;
let renderPipeline = null;
let activeScenePass = null;
let activeAoPass = null;
let gtaoDisabledByError = false;
let rendererReady = false;
let activeBackend = 'WebGL 2.0';

// Demand-driven rendering state (0% idle GPU when stationary or hidden)
let renderFramesRemaining = 0;
let rafId = null;

function markRenderDirty(frames = 4, { invalidateShadows = false } = {}) {
  if (invalidateShadows && lightingRig) {
    lightingRig.invalidateShadows();
  }
  if (frames > renderFramesRemaining) {
    renderFramesRemaining = frames;
  }
  if (rendererReady && rafId === null && !document.hidden) {
    lastFrameTs = performance.now();
    rafId = requestAnimationFrame(animate);
  }
}

controls.addEventListener('change', () => markRenderDirty(4));
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) markRenderDirty(4);
});

let materialMode = 'realistic'; // 'realistic' | 'plan'
let qualityTier = 'medium'; // 'low' | 'medium' | 'high'
let ceilingLightsMode = 'auto'; // 'auto' | 'on' | 'off'
let lampsMode = 'auto'; // 'auto' | 'on' | 'off'
let userOrbitRoof = false; // Manual roof toggle in 3D Orbit mode (Walk always shows roof)
let userOrbitScenery = false; // Manual 5th-floor scenery toggle in 3D Orbit mode (Walk always shows scenery)
let lastBounds = { center_x: 7, center_y: 6, span: 15 };

// --- Application State ---
let state = {
  file: '',
  dirty: false,
  furniture_dirty: false,
  finishes_dirty: false,
  furnished_plan_path: null,
  can_undo: false,
  can_redo: false,
  respect_fixed: false,
  scene: null,
  furniture: [],
  surface_finishes: {},
  room_wall_geometries: {},
};
let currentSelection = null;
let finishPickerRoomId = null;
let acgCatalogLoaded = false;
let showLabels = true;
let showFurniture = true;
let snapEnabled = true;
let planGroup = null;
let builtRefs = null;
let firstLoad = true;
let lastSceneJson = '';

const surfaceFinishManager = new SurfaceFinishManager(scene, {
  onVisualDirty: (shadowDirty) => markRenderDirty(4, { invalidateShadows: Boolean(shadowDirty) }),
});

const furnitureManager = new FurnitureManager(scene, {
  onVisualDirty: (shadowDirty) => markRenderDirty(4, { invalidateShadows: Boolean(shadowDirty) }),
  onLoadProgress: ({ loaded, total, active }) => {
    if (active && total > 0) {
      furnitureLoadBadge.textContent = `3D Models ${loaded}/${total}`;
      furnitureLoadBadge.classList.remove('hidden');
    } else {
      furnitureLoadBadge.classList.add('hidden');
    }
  },
});

function shouldShowRoof() {
  if (cameraMode === 'walk') return true;
  if (cameraMode === '2d') return false;
  return userOrbitRoof;
}

function shouldShowScenery() {
  if (cameraMode === 'walk') return true;
  if (cameraMode === '2d') return false;
  return userOrbitScenery;
}

function ensureUrbanScenery() {
  if (!urbanScenery) {
    urbanScenery = new UrbanScenery(scene);
    urbanScenery.setQuality(qualityTier);
    sceneryNeedsRebuild = true;
  }
  if (sceneryNeedsRebuild && state.scene) {
    urbanScenery.rebuildForScene(state.scene);
    urbanScenery.setQuality(qualityTier);
    if (lightingRig) urbanScenery.updateMood(lightingRig.getPreset());
    sceneryNeedsRebuild = false;
  }
  return urbanScenery;
}

function updateRoofAndEditVisuals() {
  const roofOn = shouldShowRoof();
  const sceneryOn = shouldShowScenery();
  if (builtRefs) {
    if (builtRefs.roofGroup) builtRefs.roofGroup.visible = roofOn;
    if (builtRefs.labelGroup) builtRefs.labelGroup.visible = showLabels && cameraMode !== 'walk';

    // Hide subtle CAD wall outline lines in Walk mode for a photorealistic interior view
    const showEdges = cameraMode !== 'walk';
    for (const edge of builtRefs.wallEdgeLines || []) {
      edge.visible = showEdges;
    }
  }
  if (sceneryOn) {
    ensureUrbanScenery().setVisible(true);
  } else if (urbanScenery) {
    urbanScenery.setVisible(false);
  }
  if (lightingRig) lightingRig.setCameraAndSceneryMode(cameraMode, sceneryOn);

  // Allow tilting slightly down toward the 5th-floor skyline when Scenery is active in Orbit mode
  controls.maxPolarAngle = cameraMode === '3d' && sceneryOn ? Math.PI * 0.58 : Math.PI * 0.49;

  btnRoof.classList.toggle('active', roofOn);
  btnRoof.disabled = cameraMode !== '3d';
  btnScenery.classList.toggle('active', sceneryOn);
  btnScenery.disabled = cameraMode !== '3d';

  const hasFurn = Array.isArray(state.furniture) && state.furniture.length > 0;
  btnFurniture.classList.toggle('hidden', !hasFurn);
  btnFurniture.classList.toggle('active', showFurniture);
  furnitureManager.setCeilingVisible(roofOn);
  furnitureManager.setCameraMode(cameraMode);
  furnitureManager.setVisible(showFurniture && hasFurn);
  interaction.refreshFurniturePickLists();
  walkthrough.setFurnitureColliders(furnitureManager.getWalkColliders());
  markRenderDirty(4, { invalidateShadows: true });
}

function disposePostProcessing({ destroyPipeline = false } = {}) {
  if (activeAoPass) {
    try {
      activeAoPass.dispose?.();
    } catch (_) {}
    activeAoPass = null;
  }
  if (activeScenePass) {
    try {
      activeScenePass.dispose?.();
    } catch (_) {}
    activeScenePass = null;
  }
  if (destroyPipeline && renderPipeline) {
    try {
      renderPipeline.dispose?.();
    } catch (_) {}
    renderPipeline = null;
  }
}

function rebuildPostProcessing() {
  disposePostProcessing({ destroyPipeline: false });
  if (!rendererReady || gtaoDisabledByError) return;
  try {
    // Keep ONE single RenderPipeline instance across Low/Medium/High and 2D/3D/Walk
    // (Three.js r187 warns against mixing RenderPipeline.render() and direct renderer.render()).
    if (!renderPipeline) {
      renderPipeline = new THREE.RenderPipeline(renderer);
    }
    // On Low quality (or 2D Top), skip off-screen MSAA & GTAO while keeping full crisp native 1.0 resolution
    // (WebGPU only permits samples 0 or 4 — never 2!) and staying on our ONE unified RenderPipeline.
    const passOpts = qualityTier === 'low' || cameraMode === '2d' ? { samples: 0 } : {};
    const scenePass = pass(scene, activeCamera, passOpts);
    activeScenePass = scenePass;

    // On Low quality or 2D Top orthographic view, bypass GTAO completely while staying on RenderPipeline
    if (qualityTier === 'low' || cameraMode === '2d') {
      renderPipeline.outputNode = scenePass;
      renderPipeline.needsUpdate = true;
      return;
    }

    const sceneColor = scenePass.getTextureNode('output');
    const sceneDepth = scenePass.getTextureNode('depth');

    const aoPass = ao(sceneDepth, null, activeCamera);
    aoPass.resolutionScale = qualityTier === 'high' ? 0.75 : 0.5;
    aoPass.radius.value = cameraMode === 'walk' ? 0.22 : 0.26;
    aoPass.distanceExponent.value = 1.8;
    aoPass.thickness.value = 1.0;
    aoPass.scale.value = 1.0;
    aoPass.samples.value = qualityTier === 'high' ? 12 : 8;

    const aoTex = aoPass.getTextureNode();
    // Clean subtle contact darkening (avoids stipple noise on close-up Walk textures; Baked GI provides soft room AO)
    const aoStrength = qualityTier === 'high' ? 0.30 : 0.24;
    const aoFactor = mix(float(1.0), aoTex.r, float(aoStrength));
    activeAoPass = aoPass;
    renderPipeline.outputNode = vec4(sceneColor.rgb.mul(aoFactor), sceneColor.a);
    renderPipeline.needsUpdate = true;
  } catch (err) {
    console.warn('RenderPipeline/GTAO unavailable on this GPU/driver, falling back to direct render:', err);
    gtaoDisabledByError = true;
    disposePostProcessing({ destroyPipeline: true });
  }
}

function applyQualityTier(tier, { notify = false } = {}) {
  if (!['low', 'medium', 'high'].includes(tier)) tier = 'medium';
  qualityTier = tier;
  const maxDpr = tier === 'high' ? 1.5 : 1.0;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
  if (rendererReady) {
    renderer.setRenderTarget(null);
    updateRendererSize();
  }
  if (lightingRig) lightingRig.setQuality(tier);
  if (urbanScenery) urbanScenery.setQuality(tier);
  furnitureManager.setLightingAndQuality(lightingRig?.presetKey || 'golden', tier, {
    lampsMode,
    autoLampScale: lightingRig?.getPreset()?.autoLampScale ?? 0.0,
  });
  // On Low mode, disable extra real-time interior PointLights (Baked GI + emissive lenses light Night cleanly!)
  if (builtRefs?.interiorPointLights && lightingRig) {
    const downScale = lightingRig.getEffectiveDownlightScale();
    const lightsOn = downScale > 0.001 && tier !== 'low';
    for (const pl of builtRefs.interiorPointLights) {
      pl.light.intensity = lightsOn ? pl.baseIntensity * downScale : 0.0;
      pl.light.visible = lightsOn;
    }
  }
  rebuildPostProcessing();

  for (const btn of qualityPills.querySelectorAll('.pill-btn')) {
    btn.classList.toggle('active', btn.dataset.quality === tier);
  }
  if (notify) {
    const note = tier === 'low' ? 'Low (SSAO off)' : tier === 'medium' ? 'Medium (GTAO 0.65×)' : 'High (GTAO Full)';
    showToast(`Quality: ${note}`);
  }
  markRenderDirty(4, { invalidateShadows: true });
}

function syncInteriorLightingVisuals({ rebake = false } = {}) {
  if (!lightingRig) return;
  const preset = lightingRig.getPreset();
  if (urbanScenery) urbanScenery.updateMood(preset);
  furnitureManager.setLightingAndQuality(lightingRig.presetKey, qualityTier, {
    lampsMode,
    autoLampScale: preset.autoLampScale ?? 0.0,
  });
  const downScale = lightingRig.getEffectiveDownlightScale();
  const lightsOn = downScale > 0.001;
  if (builtRefs?.ceilingLightDiffusers) {
    for (const d of builtRefs.ceilingLightDiffusers) {
      d.material.color.setHex(lightsOn ? 0xfffaf0 : 0xe4e2dc);
      d.material.emissiveIntensity = lightsOn ? (d.isWindowless ? 1.85 : 1.35) * downScale : 0.0;
      if (d.haloMat) {
        d.haloMat.opacity = lightsOn ? Math.min(0.85, downScale * 0.40) : 0.0;
      }
      if (d.haloMesh) {
        d.haloMesh.visible = lightsOn;
      }
    }
  }
  if (builtRefs?.interiorPointLights) {
    const realLightsOn = lightsOn && qualityTier !== 'low';
    for (const pl of builtRefs.interiorPointLights) {
      pl.light.intensity = realLightsOn ? pl.baseIntensity * downScale : 0.0;
      pl.light.visible = realLightsOn;
    }
  }
  if (rebake && giBaker && state.scene) {
    giBaker.scheduleBake(lightingRig.getGIBakeParams(), { delayMs: 140, includeRoof: true });
  }
  markRenderDirty(4, { invalidateShadows: true });
}

function syncSolarReadouts() {
  if (!lightingRig) return;
  const h = lightingRig.timeHours;
  timeOfDaySlider.value = String(h);
  timeOfDayReadout.textContent = `${formatTimeHours(h)} · ${describeTimeOfDay(h)}`;
  const az = Math.round(lightingRig.azimuthOffsetDeg);
  sunAzimuthSlider.value = String(az);
  sunAzimuthReadout.textContent = `${az}°`;
}

function applyLightingPreset(presetKey, { rebake = true } = {}) {
  if (!lightingRig) return;
  lightingRig.applyPreset(presetKey);
  syncSolarReadouts();
  for (const btn of lightingPills.querySelectorAll('.pill-btn')) {
    btn.classList.toggle('active', btn.dataset.preset === presetKey);
  }
  syncInteriorLightingVisuals({ rebake });
}

let todSkyDebounce = null;
function applyCustomSolarTime(hours, azDeg, { immediateSky = false, rebake = false } = {}) {
  if (!lightingRig) return;
  lightingRig.applyTimeOfDay(hours, azDeg, { rebuildSky: immediateSky });
  syncSolarReadouts();
  for (const btn of lightingPills.querySelectorAll('.pill-btn')) {
    btn.classList.remove('active');
  }
  syncInteriorLightingVisuals({ rebake });
  if (!immediateSky) {
    clearTimeout(todSkyDebounce);
    todSkyDebounce = setTimeout(() => {
      lightingRig.applyTimeOfDay(lightingRig.timeHours, lightingRig.azimuthOffsetDeg, { rebuildSky: true });
      syncInteriorLightingVisuals({ rebake: true });
    }, 110);
  }
}

function setCeilingLightsMode(mode, { notify = false } = {}) {
  ceilingLightsMode = mode;
  if (lightingRig) lightingRig.setCeilingLightsMode(mode);
  for (const btn of ceilingLightsPills.querySelectorAll('.pill-btn')) {
    btn.classList.toggle('active', btn.dataset.clmode === mode);
  }
  syncInteriorLightingVisuals({ rebake: true });
  if (notify) showToast(`Ceiling lights: ${mode.toUpperCase()}`);
}

function setLampsMode(mode, { notify = false } = {}) {
  lampsMode = mode;
  for (const btn of lampsPills.querySelectorAll('.pill-btn')) {
    btn.classList.toggle('active', btn.dataset.lampmode === mode);
  }
  syncInteriorLightingVisuals({ rebake: false });
  if (notify) showToast(`Furniture lamps: ${mode.toUpperCase()}`);
}

function toggleAllInteriorLights() {
  const currentlyOn = (lightingRig?.getEffectiveDownlightScale() ?? 0) > 0.01 || lampsMode === 'on';
  const next = currentlyOn ? 'off' : 'on';
  setCeilingLightsMode(next, { notify: false });
  setLampsMode(next, { notify: false });
  showToast(next === 'on' ? 'Interior lights switched ON' : 'Interior lights switched OFF');
}

function applyMaterialMode(mode, { notify = false } = {}) {
  if (mode !== 'realistic' && mode !== 'plan') mode = 'realistic';
  materialMode = mode;
  if (builtRefs?.roomMeshes) {
    for (const mesh of builtRefs.roomMeshes.values()) {
      const room = mesh.userData?.spec;
      if (room) materialLibrary.applyMaterialModeToFloor(mesh.material, room, materialMode);
    }
  }
  applyAllSurfaceFinishes();
  for (const btn of materialPills.querySelectorAll('.pill-btn')) {
    btn.classList.toggle('active', btn.dataset.mat === mode);
  }
  if (notify) {
    showToast(mode === 'realistic' ? 'Materials: Realistic PBR' : 'Materials: Plan Colors');
  }
  markRenderDirty(4);
}

function collectLiveBakeableMaterials() {
  if (!builtRefs) return [];
  const mats = [];
  if (builtRefs.roomMeshes) {
    for (const mesh of builtRefs.roomMeshes.values()) {
      if (mesh?.material) mats.push(mesh.material);
    }
  }
  if (builtRefs.wallGroups) {
    for (const wg of builtRefs.wallGroups.values()) {
      if (wg?.userData?.mesh?.material) mats.push(wg.userData.mesh.material);
    }
  }
  if (builtRefs.roofGroup) {
    builtRefs.roofGroup.traverse((node) => {
      if (node.isMesh && node.userData?.kind === 'ceiling' && node.material) {
        mats.push(node.material);
      }
    });
  }
  return mats;
}

function applyAllSurfaceFinishes() {
  if (!builtRefs || !state.scene) return;
  const ownedSet = new Set(surfaceFinishManager._ownedMaterials || []);
  // Restore default room floor/ceiling materials before applying active custom overrides (disposing replaced default materials cleanly)
  if (builtRefs.roomMeshes) {
    for (const [rid, mesh] of builtRefs.roomMeshes.entries()) {
      const room = mesh.userData?.spec;
      if (!room) continue;
      const hasCustomFloor = materialMode === 'realistic' && Boolean(state.surface_finishes?.[rid]?.floor);
      if (!hasCustomFloor) {
        const prevMat = mesh.material;
        const fresh = materialLibrary.createFloorMaterial(room, materialMode);
        if (prevMat?.lightMap) {
          fresh.lightMap = prevMat.lightMap;
          fresh.lightMapIntensity = prevMat.lightMapIntensity;
        }
        mesh.material = fresh;
        if (prevMat && prevMat !== fresh && !ownedSet.has(prevMat)) prevMat.dispose();
      }
    }
  }
  if (builtRefs.roofGroup) {
    builtRefs.roofGroup.traverse((node) => {
      if (node.isMesh && node.userData?.kind === 'ceiling') {
        const rid = node.userData.roomId;
        if (!state.surface_finishes?.[rid]?.ceiling) {
          const prevMat = node.material;
          const fresh = materialLibrary.createCeilingMaterial();
          if (prevMat?.lightMap) {
            fresh.lightMap = prevMat.lightMap;
            fresh.lightMapIntensity = prevMat.lightMapIntensity;
          }
          node.material = fresh;
          if (prevMat && prevMat !== fresh && !ownedSet.has(prevMat)) prevMat.dispose();
        }
      }
    });
  }
  // Dispose previous default materials that are about to be replaced by custom floor/ceiling finishes
  const prevCustomFloorTargets = [];
  if (materialMode === 'realistic' && builtRefs.roomMeshes) {
    for (const [rid, mesh] of builtRefs.roomMeshes.entries()) {
      if (state.surface_finishes?.[rid]?.floor && mesh.material && !ownedSet.has(mesh.material)) {
        prevCustomFloorTargets.push(mesh.material);
      }
    }
  }
  const prevCustomCeilTargets = [];
  if (builtRefs.roofGroup) {
    builtRefs.roofGroup.traverse((node) => {
      if (node.isMesh && node.userData?.kind === 'ceiling') {
        const rid = node.userData.roomId;
        if (state.surface_finishes?.[rid]?.ceiling && node.material && !ownedSet.has(node.material)) {
          prevCustomCeilTargets.push(node.material);
        }
      }
    });
  }

  surfaceFinishManager.applyFinishes({
    sceneData: state.scene,
    builtRefs,
    surfaceFinishes: state.surface_finishes || {},
    roomWallGeometries: state.room_wall_geometries || {},
    materialMode,
  });

  for (const m of prevCustomFloorTargets) m.dispose();
  for (const m of prevCustomCeilTargets) m.dispose();

  builtRefs.bakeableMaterials = collectLiveBakeableMaterials();
  if (giBaker) {
    giBaker.setAttachedMaterials(builtRefs.bakeableMaterials);
  }
}

function updateRendererSize() {
  const w = Math.max(1, viewport.clientWidth);
  const h = Math.max(1, viewport.clientHeight);
  renderer.setSize(w, h, false);
  const aspect = w / h;

  perspCamera.aspect = aspect;
  perspCamera.updateProjectionMatrix();

  walkCamera.aspect = aspect;
  walkCamera.updateProjectionMatrix();

  const halfH = Math.max(4, lastBounds.span * 0.68);
  orthoCamera.left = -halfH * aspect;
  orthoCamera.right = halfH * aspect;
  orthoCamera.top = halfH;
  orthoCamera.bottom = -halfH;
  orthoCamera.updateProjectionMatrix();
  markRenderDirty(4);
}

function fitCameraToBounds(bounds) {
  lastBounds = bounds;
  const cx = bounds.center_x;
  const cz = -bounds.center_y;
  const span = Math.max(bounds.span, 6);

  perspCamera.position.set(cx + span * 0.62, span * 0.92, cz + span * 0.85);
  perspCamera.lookAt(cx, 0, cz);

  const aspect = Math.max(1, viewport.clientWidth) / Math.max(1, viewport.clientHeight);
  const halfH = span * 0.68;
  orthoCamera.left = -halfH * aspect;
  orthoCamera.right = halfH * aspect;
  orthoCamera.top = halfH;
  orthoCamera.bottom = -halfH;
  orthoCamera.zoom = 1;
  orthoCamera.position.set(cx, 40, cz + 0.001);
  orthoCamera.lookAt(cx, 0, cz);
  orthoCamera.updateProjectionMatrix();

  controls.target.set(cx, 0, cz);
  controls.update();
  markRenderDirty(4);
}

// --- Human-Scale First-Person Walkthrough Controller ---
const walkthrough = new WalkthroughController({
  domElement: canvas,
  camera: walkCamera,
  onRoomChange: (room) => {
    walkRoomLabel.textContent = room
      ? `${room.display_name} · ${room.area_sqm.toFixed(1)} m²`
      : 'Exterior / Balcony';
  },
  onDoorPrompt: (text) => {
    if (text && cameraMode === 'walk') {
      walkDoorPrompt.textContent = text;
      walkDoorPrompt.classList.remove('hidden');
    } else {
      walkDoorPrompt.classList.add('hidden');
    }
  },
  onPointerLockChange: (locked) => {
    walkCrosshair.classList.toggle('hidden', !locked || cameraMode !== 'walk');
    walkLockHint.classList.toggle('hidden', locked);
  },
  onRequestExit: () => {
    if (!photoModalBackdrop.classList.contains('hidden')) {
      closePhotoModal();
      return;
    }
    if (!renderPopover.classList.contains('hidden')) {
      renderPopover.classList.add('hidden');
      btnRenderMenu.classList.remove('active');
      return;
    }
    setCameraMode('3d');
  },
  onVisualDirty: (shadowDirty) => markRenderDirty(4, { invalidateShadows: Boolean(shadowDirty) }),
});

function setCameraMode(mode, { resetWalkSpawn = true } = {}) {
  const prevMode = cameraMode;
  if (prevMode === 'walk' && mode !== 'walk') {
    walkthrough.exit();
  }

  cameraMode = mode;
  const cx = controls.target.x;
  const cz = controls.target.z;

  btnMode3D.classList.toggle('active', mode === '3d');
  btnMode2D.classList.toggle('active', mode === '2d');
  btnModeWalk.classList.toggle('active', mode === 'walk');

  if (mode === 'walk') {
    activeCamera = walkCamera;
    // Disable interaction FIRST so any active drag cancellation cannot re-enable OrbitControls!
    interaction.setEnabled(false);
    controls.enabled = false;
    hudLeft.classList.add('hidden');
    shortcutsHud.classList.add('hidden');
    walkHud.classList.remove('hidden');
    walkthrough.enter({ resetPosition: resetWalkSpawn });
  } else {
    walkHud.classList.add('hidden');
    walkDoorPrompt.classList.add('hidden');
    walkCrosshair.classList.add('hidden');
    hudLeft.classList.remove('hidden');
    shortcutsHud.classList.remove('hidden');
    interaction.setEnabled(true);
    controls.enabled = true;

    if (mode === '2d') {
      activeCamera = orthoCamera;
      orthoCamera.position.set(cx, 40, cz + 0.001);
      orthoCamera.lookAt(cx, 0, cz);
      controls.object = orthoCamera;
      controls.enableRotate = false;
      controls.screenSpacePanning = true;
    } else {
      activeCamera = perspCamera;
      controls.object = perspCamera;
      controls.enableRotate = true;
      controls.screenSpacePanning = false;
    }
    controls.update();
  }

  updateRoofAndEditVisuals();
  updateRendererSize();
  rebuildPostProcessing();
  markRenderDirty(6, { invalidateShadows: true });
}

// --- API & Plan Mutations ---
async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}

async function runMutation(url, payload, { selectAfter = null, toastOk = null, furnitureOnly = false } = {}) {
  if (interaction.busy) return;
  interaction.setBusy(true);
  try {
    const next = await apiJson(url, {
      method: 'POST',
      body: JSON.stringify({ ...payload, respect_fixed: state.respect_fixed }),
    });
    applyPlanState(next, { refitCamera: false, furnitureOnly });
    if (selectAfter) {
      const ref = typeof selectAfter === 'function' ? selectAfter(next) : selectAfter;
      if (ref) interaction.selectByRef(ref.kind, ref.id);
    }
    if (toastOk) showToast(toastOk, 'ok');
  } catch (err) {
    showToast(err.message, 'error');
    if (furnitureOnly) {
      furnitureManager.syncPlacements(state.furniture);
      interaction.attachFurniture(furnitureManager);
    } else {
      rebuildPlanVisuals();
    }
  } finally {
    interaction.setBusy(false);
  }
}

function makeCtxBtn(label, { cls = '', title = '', onClick } = {}) {
  const btn = document.createElement('button');
  btn.className = `ctx-btn ${cls}`.trim();
  btn.textContent = label;
  if (title) btn.title = title;
  btn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    onClick();
  });
  return btn;
}

function makeCtxSep() {
  const sep = document.createElement('span');
  sep.className = 'ctx-sep';
  return sep;
}

function renderContextBar(info) {
  contextBar.innerHTML = '';
  if (!info || !info.spec) {
    contextBar.classList.add('hidden');
    return;
  }

  const s = info.spec;
  const locked = state.respect_fixed && s.is_fixed;
  if (locked) {
    contextBar.classList.add('hidden');
    return;
  }

  if (info.kind === 'wall') {
    contextBar.appendChild(
      makeCtxBtn('+ Door', {
        cls: 'accent',
        title: 'Add a standard architectural door onto this wall',
        onClick: () =>
          runMutation(
            '/api/plan/add-opening',
            { wall_id: s.id, type: 'door' },
            {
              selectAfter: (res) =>
                res.created_opening_id ? { kind: 'opening', id: res.created_opening_id } : null,
              toastOk: 'Added door',
            }
          ),
      })
    );
    contextBar.appendChild(
      makeCtxBtn('+ Window', {
        cls: 'accent',
        title: 'Add a room-sized window onto this wall',
        onClick: () =>
          runMutation(
            '/api/plan/add-opening',
            { wall_id: s.id, type: 'window' },
            {
              selectAfter: (res) =>
                res.created_opening_id ? { kind: 'opening', id: res.created_opening_id } : null,
              toastOk: 'Added window',
            }
          ),
      })
    );
    if (s.can_open_plan) {
      contextBar.appendChild(makeCtxSep());
      contextBar.appendChild(
        makeCtxBtn('Open Up', {
          cls: 'warn',
          title: 'Remove this interior partition wall to make an open-plan passage',
          onClick: () =>
            runMutation('/api/plan/toggle-wall', { wall_id: s.id }, { toastOk: 'Opened into open-plan' }),
        })
      );
    }
    if (s.adjacent_rooms?.length > 0) {
      contextBar.appendChild(makeCtxSep());
      for (const adjRid of s.adjacent_rooms.slice(0, 2)) {
        const adjRoom = (state.scene?.rooms || []).find((r) => r.id === adjRid);
        const btnLabel =
          s.adjacent_rooms.length > 1
            ? `Finish (${adjRoom?.display_name || adjRid})`
            : 'Paint / Wallpaper';
        contextBar.appendChild(
          makeCtxBtn(btnLabel, {
            cls: 'accent',
            title: `Customize wall color, wallpaper, or ambientCG PBR finish for ${adjRoom?.display_name || adjRid}`,
            onClick: () => {
              const matchedWid = matchRoomWallIdForStructuralWall(
                state.scene,
                state.room_wall_geometries,
                adjRid,
                s
              );
              openFinishPicker(adjRid, matchedWid ? `wall:${matchedWid}` : 'wall_default');
            },
          })
        );
      }
    }
    contextBar.classList.remove('hidden');
    return;
  }

  if (info.kind === 'seam') {
    contextBar.appendChild(
      makeCtxBtn('Close Wall', {
        cls: 'accent',
        title: 'Close this open-plan opening into a solid partition wall',
        onClick: () =>
          runMutation('/api/plan/toggle-wall', { seam_id: s.id, add_door: false }, { toastOk: 'Closed partition wall' }),
      })
    );
    contextBar.appendChild(
      makeCtxBtn('Close + Door', {
        cls: 'accent',
        title: 'Close this open-plan opening with a solid wall and a standard door',
        onClick: () =>
          runMutation('/api/plan/toggle-wall', { seam_id: s.id, add_door: true }, { toastOk: 'Added partition wall with door' }),
      })
    );
    contextBar.classList.remove('hidden');
    return;
  }

  if (info.kind === 'opening') {
    const isWindow = s.type === 'window';
    const presets = isWindow ? WINDOW_WIDTH_PRESETS : DOOR_WIDTH_PRESETS;

    const lbl = document.createElement('span');
    lbl.className = 'ctx-label';
    lbl.textContent = 'Width';
    contextBar.appendChild(lbl);

    for (const wVal of presets) {
      const isCurrent = Math.abs(s.width - wVal) < 0.03;
      contextBar.appendChild(
        makeCtxBtn(`${wVal.toFixed(1)}m`, {
          cls: isCurrent ? 'active' : '',
          title: `Set width to ${wVal.toFixed(2)} m`,
          onClick: () =>
            runMutation('/api/plan/resize-opening', { opening_id: s.id, width: wVal, anchor: 'center' }),
        })
      );
    }

    contextBar.appendChild(makeCtxSep());

    if (s.host_wall_id) {
      contextBar.appendChild(
        makeCtxBtn('Center', {
          title: 'Center on host wall (Key C)',
          onClick: () => centerSelectedOpening(),
        })
      );
    }

    if (!isWindow) {
      contextBar.appendChild(
        makeCtxBtn('Flip', {
          title: 'Flip door swing direction (Key F)',
          onClick: () => flipSelectedOpening(),
        })
      );
    }

    contextBar.appendChild(
      makeCtxBtn('Delete', {
        cls: 'danger',
        title: 'Remove this opening (Key Del)',
        onClick: () => deleteSelectedOpening(),
      })
    );

    contextBar.classList.remove('hidden');
    return;
  }

  if (info.kind === 'room' && !s.is_external) {
    const palette = state.scene?.room_palette || {};
    const lbl = document.createElement('span');
    lbl.className = 'ctx-label';
    lbl.textContent = 'Room';
    contextBar.appendChild(lbl);

    for (const [rtype, rlabel] of INTERIOR_ROOM_CLASSES) {
      const btn = document.createElement('button');
      btn.className = `ctx-btn ${s.type === rtype ? 'active' : ''}`.trim();
      btn.title = `Change room type to ${rlabel}`;
      const dot = document.createElement('span');
      dot.className = 'room-dot';
      dot.style.background = palette[rtype] || '#cccccc';
      btn.appendChild(dot);
      btn.appendChild(document.createTextNode(rlabel));
      btn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        if (s.type === rtype) return;
        runMutation(
          '/api/plan/update-room',
          { room_id: s.id, type: rtype },
          { selectAfter: { kind: 'room', id: s.id }, toastOk: `Changed to ${rlabel}` }
        );
      });
      contextBar.appendChild(btn);
    }
    contextBar.appendChild(makeCtxSep());
    contextBar.appendChild(
      makeCtxBtn('Finishes ▾', {
        cls: 'accent',
        title: 'Customize wall paint, wallpaper, floor, and ceiling PBR materials for this room',
        onClick: () => openFinishPicker(s.id, 'wall_default'),
      })
    );
    contextBar.classList.remove('hidden');
    return;
  }

  if (info.kind === 'furniture') {
    const lbl = document.createElement('span');
    lbl.className = 'ctx-label';
    lbl.textContent = 'Rotate';
    contextBar.appendChild(lbl);

    for (const [delta, text] of [
      [-90, '-90°'],
      [-15, '-15°'],
      [15, '+15°'],
      [90, '+90°'],
    ]) {
      contextBar.appendChild(
        makeCtxBtn(text, {
          title: `Rotate ${text} (Q/E keys)`,
          onClick: () => rotateSelectedFurniture(delta),
        })
      );
    }

    contextBar.appendChild(makeCtxSep());
    contextBar.appendChild(
      makeCtxBtn('Delete', {
        cls: 'danger',
        title: 'Remove this furniture item (Key Del)',
        onClick: () => deleteSelectedFurniture(),
      })
    );
    contextBar.classList.remove('hidden');
    return;
  }

  contextBar.classList.add('hidden');
}

function renderInspector(info, dragInfo = null) {
  if (!dragInfo) {
    currentSelection = info;
    renderContextBar(info);
  }

  if (!info || !info.spec) {
    inspTitle.textContent = state.scene ? `${state.scene.plan_id}` : 'No plan loaded';
    const wCount = state.scene?.walls?.length ?? 0;
    const oCount =
      (state.scene?.walls?.reduce((acc, w) => acc + (w.openings?.length || 0), 0) ?? 0) +
      (state.scene?.unhosted_openings?.length ?? 0);
    const rCount = state.scene?.rooms?.length ?? 0;
    const fCount = state.furniture?.length ?? 0;
    inspSub.textContent = fCount
      ? 'Drag walls, openings, or furniture · Q/E rotates selected item · Press 1 to walk inside.'
      : 'Drag walls, corners, railings, or openings · Press 1 to walk inside.';
    inspMetrics.innerHTML =
      `<span class="metric-chip">${rCount} rooms</span>` +
      `<span class="metric-chip">${wCount} walls</span>` +
      `<span class="metric-chip">${oCount} openings</span>` +
      (fCount ? `<span class="metric-chip">${fCount} furniture</span>` : '');
    return;
  }

  const s = info.spec;
  const chips = [];

  if (info.kind === 'wall') {
    const kindLabel = s.is_external ? 'Exterior Wall' : 'Interior Wall';
    const axisLabel = s.axis === 'H' ? 'Slide Y' : 'Slide X';
    inspTitle.textContent = `${s.id} · ${kindLabel}`;
    inspSub.textContent = s.adjacent_rooms?.length
      ? `Rooms: ${s.adjacent_rooms.join(', ')}`
      : 'Building perimeter wall';
    chips.push(`<span class="metric-chip">${axisLabel}</span>`);
    chips.push(`<span class="metric-chip">len ${s.length.toFixed(2)}m</span>`);
    chips.push(`<span class="metric-chip">${s.axis === 'H' ? 'Y' : 'X'} = ${(s.coord + (dragInfo?.delta || 0)).toFixed(2)}m</span>`);
    if (s.is_fixed && state.respect_fixed) chips.push(`<span class="metric-chip locked">LOCKED</span>`);
    if (dragInfo) {
      const sign = dragInfo.delta >= 0 ? '+' : '';
      chips.push(`<span class="metric-chip delta">Δ ${sign}${dragInfo.delta.toFixed(2)}m</span>`);
      if (dragInfo.snapLabel) chips.push(`<span class="metric-chip snap">${dragInfo.snapLabel}</span>`);
    }
  } else if (info.kind === 'corner') {
    inspTitle.textContent = `Corner · 2-Axis Reshape`;
    inspSub.textContent = `Moves ${s.wall_v_id} & ${s.wall_h_id} together · Hold Alt for free drag`;
    const cx = s.pos[0] + (dragInfo?.dx || 0);
    const cy = s.pos[1] + (dragInfo?.dy || 0);
    chips.push(`<span class="metric-chip">X ${cx.toFixed(2)}m</span>`);
    chips.push(`<span class="metric-chip">Y ${cy.toFixed(2)}m</span>`);
    if (dragInfo) {
      const sx = dragInfo.dx >= 0 ? '+' : '';
      const sy = dragInfo.dy >= 0 ? '+' : '';
      chips.push(`<span class="metric-chip delta">Δ ${sx}${dragInfo.dx.toFixed(2)}, ${sy}${dragInfo.dy.toFixed(2)}m</span>`);
      if (dragInfo.snapLabel) chips.push(`<span class="metric-chip snap">${dragInfo.snapLabel}</span>`);
    }
  } else if (info.kind === 'railing') {
    const balc = state.scene?.rooms?.find((r) => r.id === s.balcony_id);
    inspTitle.textContent = `Balcony Edge · ${balc?.display_name || s.balcony_id}`;
    inspSub.textContent = 'Drag outward or inward to resize balcony depth or width';
    chips.push(`<span class="metric-chip">len ${s.length.toFixed(2)}m</span>`);
    if (balc) chips.push(`<span class="metric-chip">${balc.area_sqm.toFixed(1)} m²</span>`);
    if (dragInfo) {
      const outward = dragInfo.delta * (s.outward_sign || 1);
      const sign = outward >= 0 ? '+' : '';
      chips.push(`<span class="metric-chip delta">${sign}${outward.toFixed(2)}m</span>`);
      if (dragInfo.snapLabel) chips.push(`<span class="metric-chip snap">${dragInfo.snapLabel}</span>`);
    }
  } else if (info.kind === 'seam') {
    inspTitle.textContent = `Open-Plan Passage`;
    inspSub.textContent = `Between ${s.room_a} & ${s.room_b} · Close into a partition wall anytime`;
    chips.push(`<span class="metric-chip">span ${s.length.toFixed(2)}m</span>`);
  } else if (info.kind === 'room') {
    inspTitle.textContent = `${s.display_name} · ${s.type}`;
    inspSub.textContent = s.is_external
      ? 'Exterior balcony · Drag outer railings to resize'
      : 'Pick a room type above to relabel this space';
    chips.push(`<span class="metric-chip">${s.area_sqm.toFixed(1)} m²</span>`);
    if (s.width_m && s.height_m) {
      chips.push(`<span class="metric-chip">${s.width_m.toFixed(2)} × ${s.height_m.toFixed(2)} m</span>`);
    }
  } else if (info.kind === 'opening') {
    const labelMap = { door: 'Door', front_door: 'Front Door', window: 'Window' };
    inspTitle.textContent = `${s.id} · ${labelMap[s.type] || s.type}`;
    const hostId = dragInfo?.targetWallId || s.host_wall_id || 'unhosted';
    inspSub.textContent = dragInfo?.resizing
      ? 'Dragging jamb handle · Hold Alt for free width'
      : dragInfo?.transferred
        ? `Snap to new host wall: ${hostId}`
        : `Host: ${hostId}${s.connected_rooms?.length ? ` · ${s.connected_rooms.join(' ↔ ')}` : ''} · Drag side handles to resize`;

    const curW = dragInfo?.resizing ? dragInfo.width : s.width;
    const off = dragInfo && typeof dragInfo.offset === 'number' ? dragInfo.offset : s.local_offset;
    chips.push(`<span class="metric-chip">w ${curW.toFixed(2)}m</span>`);
    chips.push(`<span class="metric-chip">pos ${off.toFixed(2)}m</span>`);
    if (dragInfo) {
      const sign = dragInfo.delta >= 0 ? '+' : '';
      chips.push(
        `<span class="metric-chip delta">${
          dragInfo.resizing
            ? `w ${curW.toFixed(2)}m`
            : dragInfo.transferred
              ? 'Transfer wall'
              : `Δ ${sign}${dragInfo.delta.toFixed(2)}m`
        }</span>`
      );
      if (dragInfo.snapLabel) chips.push(`<span class="metric-chip snap">${dragInfo.snapLabel}</span>`);
    }
  } else if (info.kind === 'furniture') {
    const title = s.label || s.name || s.instance_id;
    const dims = s.dimensions_m || {};
    const pos = s.world_position_m || [0, 0, 0];
    const wx = dragInfo?.worldX ?? Number(pos[0]);
    const wy = dragInfo?.worldY ?? Number(pos[1]);
    const wz = Number(pos[2] || 0);
    inspTitle.textContent = `${title}`;
    inspSub.textContent = `${s.room_id} · ${s.category || 'furniture'} · ${s.catalogue_id} · Drag to move, Q/E to rotate`;
    if (dims.width && dims.depth && dims.height) {
      chips.push(
        `<span class="metric-chip">${Number(dims.width).toFixed(2)}×${Number(dims.depth).toFixed(2)}×${Number(dims.height).toFixed(2)}m</span>`
      );
    }
    chips.push(`<span class="metric-chip">${s.placement_layer || 'floor'}</span>`);
    chips.push(`<span class="metric-chip">${Math.round(Number(s.rotation_deg || 0))}°</span>`);
    if (wz > 0.01) chips.push(`<span class="metric-chip">z ${wz.toFixed(2)}m</span>`);
    chips.push(`<span class="metric-chip">(${wx.toFixed(2)}, ${wy.toFixed(2)})</span>`);
    if (dragInfo) {
      const sx = dragInfo.dx >= 0 ? '+' : '';
      const sy = dragInfo.dy >= 0 ? '+' : '';
      chips.push(`<span class="metric-chip delta">Δ ${sx}${dragInfo.dx.toFixed(2)}, ${sy}${dragInfo.dy.toFixed(2)}m</span>`);
      if (dragInfo.snapLabel) chips.push(`<span class="metric-chip snap">${dragInfo.snapLabel}</span>`);
    }
  }

  inspMetrics.innerHTML = chips.join('');
}

// --- Opening Quick Actions ---
function centerSelectedOpening() {
  if (currentSelection?.kind !== 'opening') return;
  const op = currentSelection.spec;
  const wall = state.scene?.walls?.find((w) => w.id === op.host_wall_id);
  if (!wall) return;
  const midOff = Math.max(0.03, 0.5 * (wall.length - op.width));
  runMutation(
    '/api/plan/move-opening',
    { opening_id: op.id, target_wall_id: wall.id, local_offset: midOff },
    { selectAfter: { kind: 'opening', id: op.id }, toastOk: 'Centered on wall' }
  );
}

function flipSelectedOpening() {
  if (currentSelection?.kind !== 'opening') return;
  const op = currentSelection.spec;
  if (op.type === 'window') return;
  runMutation(
    '/api/plan/flip-opening',
    { opening_id: op.id },
    { selectAfter: { kind: 'opening', id: op.id }, toastOk: 'Flipped door swing' }
  );
}

function deleteSelectedOpening() {
  if (currentSelection?.kind !== 'opening') return;
  const op = currentSelection.spec;
  runMutation('/api/plan/delete-opening', { opening_id: op.id }, { toastOk: `Deleted ${op.id}` });
}

// --- Furniture Quick Actions ---
function rotateSelectedFurniture(deltaDeg) {
  if (currentSelection?.kind !== 'furniture') return;
  const item = currentSelection.spec;
  const nextRot = ((Number(item.rotation_deg || 0) + deltaDeg) % 360 + 360) % 360;
  const key = furnitureItemKey(item.room_id, item.instance_id);
  runMutation(
    '/api/furniture/rotate',
    { room_id: item.room_id, instance_id: item.instance_id, rotation_deg: nextRot },
    { selectAfter: { kind: 'furniture', id: key }, furnitureOnly: true }
  );
}

function deleteSelectedFurniture() {
  if (currentSelection?.kind !== 'furniture') return;
  const item = currentSelection.spec;
  runMutation(
    '/api/furniture/delete',
    { room_id: item.room_id, instance_id: item.instance_id },
    { toastOk: `Removed ${item.label || item.instance_id}`, furnitureOnly: true }
  );
}

// --- Interaction Controller ---
const interaction = new InteractionController({
  domElement: canvas,
  getCamera: () => activeCamera,
  getControls: () => controls,
  onSelectionChange: (sel) => {
    renderInspector(sel, null);
    markRenderDirty(3);
  },
  onDragPreview: (preview) => {
    renderInspector(preview, preview);
    markRenderDirty(4, { invalidateShadows: true });
  },
  onVisualDirty: (shadowDirty) => markRenderDirty(3, { invalidateShadows: Boolean(shadowDirty) }),
  onCommitWallMove: (wallId, delta) =>
    runMutation('/api/plan/move-wall', { wall_id: wallId, delta }),
  onCommitCornerMove: (cornerId, dx, dy) =>
    runMutation('/api/plan/move-corner', { corner_id: cornerId, dx, dy }),
  onCommitBalconyResize: (railingId, delta) =>
    runMutation('/api/plan/resize-balcony', { railing_id: railingId, delta }),
  onCommitOpeningMove: (openingId, targetWallId, localOffset) =>
    runMutation(
      '/api/plan/move-opening',
      { opening_id: openingId, target_wall_id: targetWallId, local_offset: localOffset },
      { selectAfter: { kind: 'opening', id: openingId } }
    ),
  onCommitOpeningResize: (openingId, width, anchor) =>
    runMutation(
      '/api/plan/resize-opening',
      { opening_id: openingId, width, anchor },
      { selectAfter: { kind: 'opening', id: openingId } }
    ),
  onCommitFurnitureMove: (roomId, instanceId, worldX, worldY) =>
    runMutation(
      '/api/furniture/move',
      { room_id: roomId, instance_id: instanceId, world_x: worldX, world_y: worldY },
      {
        selectAfter: { kind: 'furniture', id: furnitureItemKey(roomId, instanceId) },
        furnitureOnly: true,
      }
    ),
  onNotice: (msg, kind) => showToast(msg, kind),
});

function rebuildPlanVisuals({ resetWalkSpawn = false } = {}) {
  if (!state.scene) return;
  if (planGroup) {
    scene.remove(planGroup);
    disposeObject3D(planGroup);
  }
  const downScale = lightingRig ? lightingRig.getEffectiveDownlightScale() : 0.6;
  builtRefs = buildSceneObjects(state.scene, {
    showLabels: showLabels && cameraMode !== 'walk',
    materialLibrary,
    materialMode,
    showRoof: shouldShowRoof(),
    downlightEmissiveScale: downScale,
  });
  planGroup = builtRefs.root;
  scene.add(planGroup);

  if (lightingRig) {
    lightingRig.setGIActive(false);
    lightingRig.fitBounds(state.scene.bounds);
  }
  sceneryNeedsRebuild = true;
  if (urbanScenery && shouldShowScenery()) {
    urbanScenery.rebuildForScene(state.scene);
    if (lightingRig) urbanScenery.updateMood(lightingRig.getPreset());
    sceneryNeedsRebuild = false;
  }
  interaction.attachScene(state.scene, builtRefs, scene);
  interaction.attachFurniture(furnitureManager);
  applyAllSurfaceFinishes();
  walkthrough.setFurnitureColliders(furnitureManager.getWalkColliders());
  walkthrough.attachScene(state.scene, builtRefs.openingGroups, { resetPosition: resetWalkSpawn });
  updateRoofAndEditVisuals();

  // Bind packed `uv1` atlas and launch non-blocking automatic GI lightmap bake
  if (giBaker && lightingRig) {
    giBaker.bindScene(state.scene, builtRefs.atlasLayout, builtRefs.bakeableMaterials);
    giBaker.scheduleBake(lightingRig.getGIBakeParams(), { delayMs: 280, includeRoof: true });
  }
  markRenderDirty(6, { invalidateShadows: true });
}

function syncToolbar() {
  dirtyDot.classList.toggle('hidden', !state.dirty);
  btnUndo.disabled = !state.can_undo;
  btnRedo.disabled = !state.can_redo;
  btnSave.disabled = !state.dirty;
  btnFixed.classList.toggle('active', state.respect_fixed);
  btnSnap.classList.toggle('active', snapEnabled);
  btnLabels.classList.toggle('active', showLabels);
  interaction.setRespectFixed(state.respect_fixed);
  interaction.setSnap(snapEnabled);
}

function applyPlanState(next, { refitCamera = false, furnitureOnly = false } = {}) {
  const switchedFile = next.file && next.file !== state.file;
  const nextSceneStr = next.scene ? JSON.stringify(next.scene) : '';
  const sceneUnchanged = Boolean(planGroup && nextSceneStr && nextSceneStr === lastSceneJson);
  lastSceneJson = nextSceneStr;

  state = { ...state, ...next };
  if (fileSelect.value !== state.file) {
    const optExists = Array.from(fileSelect.options).some((o) => o.value === state.file);
    if (optExists) fileSelect.value = state.file;
  }
  syncToolbar();

  // Cancel stale GLB fetches & close open finish/photo modals on file switch
  if (switchedFile) {
    furnitureManager.resetForPlanSwitch();
    closeFinishPicker();
    closePhotoModal();
    pmPreviewWrap.classList.add('hidden');
    pmDownloadBtn.classList.add('hidden');
  }

  // Sync 3D furniture visibility & meshes BEFORE attaching pick lists
  const hasFurn = Array.isArray(state.furniture) && state.furniture.length > 0;
  furnitureManager.setCeilingVisible(shouldShowRoof());
  furnitureManager.setCameraMode(cameraMode);
  furnitureManager.setVisible(showFurniture && hasFurn);
  furnitureManager.syncPlacements(state.furniture || []);
  furnitureManager.setLightingAndQuality(lightingRig?.presetKey || 'golden', qualityTier, {
    lampsMode,
    autoLampScale: lightingRig?.getPreset()?.autoLampScale ?? 0.0,
  });

  if ((furnitureOnly || sceneUnchanged) && !switchedFile && !refitCamera) {
    interaction.attachFurniture(furnitureManager);
    applyAllSurfaceFinishes();
    walkthrough.setFurnitureColliders(furnitureManager.getWalkColliders());
    updateRoofAndEditVisuals();
    markRenderDirty(4, { invalidateShadows: true });
    return;
  }

  rebuildPlanVisuals({ resetWalkSpawn: switchedFile || refitCamera });
  if (refitCamera || firstLoad) {
    fitCameraToBounds(state.scene.bounds);
    firstLoad = false;
  }
}

async function refreshFileList() {
  const data = await apiJson('/api/files');
  fileSelect.innerHTML = '';
  for (const f of data.files) {
    const opt = document.createElement('option');
    opt.value = f.name;
    opt.textContent = f.name;
    fileSelect.appendChild(opt);
  }
  if (data.active_file) {
    fileSelect.value = data.active_file;
  }
}

async function loadPlan(filename = null, { refitCamera = true } = {}) {
  interaction.setBusy(true);
  try {
    const params = new URLSearchParams();
    if (filename) params.set('file', filename);
    params.set('respect_fixed', state.respect_fixed ? '1' : '0');
    const data = await apiJson(`/api/plan?${params.toString()}`);
    applyPlanState(data, { refitCamera });
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    interaction.setBusy(false);
  }
}

// --- Toolbar, Popover & Keyboard Wiring ---
fileSelect.addEventListener('change', async () => {
  const nextFile = fileSelect.value;
  if (state.dirty && !window.confirm(`Discard unsaved changes to ${state.file}?`)) {
    fileSelect.value = state.file;
    return;
  }
  await loadPlan(nextFile, { refitCamera: true });
});

btnMode3D.addEventListener('click', () => setCameraMode('3d'));
btnMode2D.addEventListener('click', () => setCameraMode('2d'));
btnModeWalk.addEventListener('click', () => setCameraMode('walk', { resetWalkSpawn: true }));

btnResetCam.addEventListener('click', () => {
  if (cameraMode === 'walk') {
    walkthrough.spawnAtDefault();
    showToast('Respawned at apartment entrance');
  } else if (state.scene) {
    fitCameraToBounds(state.scene.bounds);
  }
});

btnRoof.addEventListener('click', () => {
  if (cameraMode !== '3d') return;
  userOrbitRoof = !userOrbitRoof;
  updateRoofAndEditVisuals();
  showToast(userOrbitRoof ? 'Roof visible' : 'Dollhouse cutaway (roof hidden)');
});

btnScenery.addEventListener('click', () => {
  if (cameraMode !== '3d') return;
  userOrbitScenery = !userOrbitScenery;
  updateRoofAndEditVisuals();
  showToast(userOrbitScenery ? '5th-floor Urban Parkside scenery visible' : 'Studio editing backdrop');
});

btnFurniture.addEventListener('click', () => {
  showFurniture = !showFurniture;
  updateRoofAndEditVisuals();
  interaction.attachFurniture(furnitureManager);
  showToast(showFurniture ? '3D furniture visible' : '3D furniture hidden');
});

// --- Interactive Hybrid Surface Finish Picker ---
const DESIGNER_SWATCHES = [
  ['Warm Linen', '#EAE4DA'],
  ['Alabaster', '#F5F2EC'],
  ['Sage Green', '#8FA18E'],
  ['Eucalyptus', '#5E7B68'],
  ['Terracotta', '#C2745A'],
  ['Warm Taupe', '#B8AA9B'],
  ['Dusty Blue', '#768B9E'],
  ['Slate Navy', '#2F3E52'],
  ['Charcoal', '#3A3D42'],
  ['Natural Oak', '#C59E72'],
  ['Walnut', '#6E4C32'],
  ['Blush Clay', '#D4AFA2'],
];

for (const [label, hex] of DESIGNER_SWATCHES) {
  const sw = document.createElement('button');
  sw.className = 'fp-swatch';
  sw.style.background = hex;
  sw.title = `${label} (${hex})`;
  sw.addEventListener('click', () => {
    fpColor.value = hex;
  });
  fpSwatches.appendChild(sw);
}

function getSelectedFinishTarget() {
  const raw = fpTargetSelect.value || 'wall_default';
  if (raw.startsWith('wall:')) {
    return { target: 'wall_override', wall_id: raw.slice(5) };
  }
  return { target: raw, wall_id: null };
}

let lastAcgSurface = null;

function getActiveFinishSpecForPicker() {
  if (!finishPickerRoomId) return null;
  const block = state.surface_finishes?.[finishPickerRoomId];
  if (!block) return null;
  const { target, wall_id } = getSelectedFinishTarget();
  if (target === 'wall_default') return block.walls?.default || null;
  if (target === 'wall_override') return block.walls?.overrides?.[wall_id] || block.walls?.default || null;
  if (target === 'floor') return block.floor || null;
  if (target === 'ceiling') return block.ceiling || null;
  return null;
}

function syncProceduralPickerControlsFromActive() {
  const spec = getActiveFinishSpecForPicker();
  if (spec && spec.source === 'procedural') {
    if (spec.finish_type && Array.from(fpFinishType.options).some((o) => o.value === spec.finish_type)) {
      fpFinishType.value = spec.finish_type;
    }
    if (spec.color) fpColor.value = spec.color;
    if (spec.accent_color) fpAccentColor.value = spec.accent_color;
    if (spec.sheen && Array.from(fpSheen.options).some((o) => o.value === spec.sheen)) {
      fpSheen.value = spec.sheen;
    }
  }
}

function closeFinishPicker() {
  finishPicker.classList.add('hidden');
  finishPickerRoomId = null;
}

function openFinishPicker(roomId, initialTarget = 'wall_default') {
  if (!roomId) return;
  finishPickerRoomId = roomId;
  const roomSpec = (state.scene?.rooms || []).find((r) => r.id === roomId);
  fpTitle.textContent = `Finishes · ${roomSpec?.display_name || roomId}`;

  fpTargetSelect.innerHTML = '';
  const opts = [
    ['wall_default', 'All Room Walls (Default)'],
    ['floor', 'Floor'],
    ['ceiling', 'Ceiling'],
  ];
  const wallGeoms = getRoomWallGeometries(state.scene, state.room_wall_geometries, roomId);
  for (const wg of wallGeoms) {
    const sideStr = wg.side ? ` (${wg.side})` : '';
    opts.splice(opts.length - 2, 0, [`wall:${wg.wall_id}`, `Accent Wall ${wg.wall_id}${sideStr}`]);
  }
  for (const [val, text] of opts) {
    const o = document.createElement('option');
    o.value = val;
    o.textContent = text;
    fpTargetSelect.appendChild(o);
  }
  if (Array.from(fpTargetSelect.options).some((o) => o.value === initialTarget)) {
    fpTargetSelect.value = initialTarget;
  } else {
    fpTargetSelect.value = 'wall_default';
  }
  syncProceduralPickerControlsFromActive();
  finishPicker.classList.remove('hidden');
  refreshAmbientCgPicker();
}

async function applySurfaceFinishChange(finishSpec) {
  if (!finishPickerRoomId) return;
  const { target, wall_id } = getSelectedFinishTarget();
  await runMutation(
    '/api/finishes/set',
    {
      room_id: finishPickerRoomId,
      target,
      wall_id,
      finish: finishSpec,
    },
    {
      furnitureOnly: true,
      toastOk: finishSpec ? 'Updated surface finish' : 'Reset surface to default',
    }
  );
}

async function refreshAmbientCgPicker() {
  const { target } = getSelectedFinishTarget();
  const surf = target === 'floor' ? 'floor' : target === 'ceiling' ? 'ceiling' : 'wall';
  if (lastAcgSurface !== null && lastAcgSurface !== surf) {
    fpAcgCat.value = '';
  }
  lastAcgSurface = surf;

  const params = new URLSearchParams();
  params.set('surface', surf);
  if (fpAcgQuery.value.trim()) params.set('q', fpAcgQuery.value.trim());
  if (fpAcgCat.value) params.set('category', fpAcgCat.value);
  params.set('limit', '48');
  try {
    const data = await apiJson(`/api/surface-materials?${params.toString()}`);
    acgCatalogLoaded = true;
    const prevCat = fpAcgCat.value;
    const catsObj = data.categories || {};
    fpAcgCat.innerHTML = '<option value="">All types</option>';
    for (const [cat, cnt] of Object.entries(catsObj)) {
      const o = document.createElement('option');
      o.value = cat;
      o.textContent = `${cat.replace(/_/g, ' ')} (${cnt})`;
      fpAcgCat.appendChild(o);
    }
    if (prevCat && Array.from(fpAcgCat.options).some((o) => o.value === prevCat)) {
      fpAcgCat.value = prevCat;
    }

    fpAcgGrid.innerHTML = '';
    if (!data.materials || data.materials.length === 0) {
      const hasAnyForSurface = Object.keys(catsObj).length > 0;
      const msg = hasAnyForSurface
        ? 'No matching materials found. Try clearing the search or category filter.'
        : 'No ambientCG textures downloaded yet. Run ingest-ambientcg to populate.';
      fpAcgGrid.innerHTML = `<div style="grid-column:1/-1;color:var(--muted);font-size:11px;padding:8px;">${msg}</div>`;
      return;
    }
    for (const m of data.materials) {
      const card = document.createElement('button');
      card.className = 'fp-acg-card';
      card.title = `${m.name} (${m.material_id})`;
      const img = document.createElement('img');
      img.className = 'fp-acg-thumb';
      img.loading = 'lazy';
      const colorRel = m.maps?.color || '';
      const fname = colorRel.split('/').pop() || 'color.jpg';
      img.src = `/api/surface-texture/${encodeURIComponent(m.source_asset_id)}/${encodeURIComponent(fname)}`;
      const lbl = document.createElement('span');
      lbl.className = 'fp-acg-name';
      lbl.textContent = m.name;
      card.appendChild(img);
      card.appendChild(lbl);
      card.addEventListener('click', () => {
        applySurfaceFinishChange({
          source: 'ambientcg',
          material_id: m.material_id,
          tile_scale_m: m.tile_width_m || 1.2,
        });
      });
      fpAcgGrid.appendChild(card);
    }
  } catch (err) {
    console.warn('Failed to load ambientCG picker:', err);
  }
}

fpClose.addEventListener('click', closeFinishPicker);
fpTabProc.addEventListener('click', () => {
  fpTabProc.classList.add('active');
  fpTabAcg.classList.remove('active');
  fpProcPane.classList.remove('hidden');
  fpAcgPane.classList.add('hidden');
});
fpTabAcg.addEventListener('click', () => {
  fpTabAcg.classList.add('active');
  fpTabProc.classList.remove('active');
  fpAcgPane.classList.remove('hidden');
  fpProcPane.classList.add('hidden');
  refreshAmbientCgPicker();
});
fpTargetSelect.addEventListener('change', () => {
  syncProceduralPickerControlsFromActive();
  refreshAmbientCgPicker();
});
let fpSearchTimer = null;
fpAcgQuery.addEventListener('input', () => {
  clearTimeout(fpSearchTimer);
  fpSearchTimer = setTimeout(refreshAmbientCgPicker, 220);
});
fpAcgCat.addEventListener('change', refreshAmbientCgPicker);
fpApplyProc.addEventListener('click', () => {
  const ftype = fpFinishType.value || 'paint';
  const spec = {
    source: 'procedural',
    finish_type: ftype,
    color: fpColor.value.toUpperCase(),
    sheen: fpSheen.value || 'matte',
  };
  if (ftype !== 'paint' && ftype !== 'limewash' && ftype !== 'venetian_plaster') {
    spec.accent_color = fpAccentColor.value.toUpperCase();
  }
  applySurfaceFinishChange(spec);
});
fpReset.addEventListener('click', () => applySurfaceFinishChange(null));
fpResetAcg.addEventListener('click', () => applySurfaceFinishChange(null));

btnRenderMenu.addEventListener('click', (ev) => {
  ev.stopPropagation();
  const isOpen = !renderPopover.classList.contains('hidden');
  renderPopover.classList.toggle('hidden', isOpen);
  btnRenderMenu.classList.toggle('active', !isOpen);
});

renderPopover.addEventListener('click', (ev) => ev.stopPropagation());
window.addEventListener('click', () => {
  renderPopover.classList.add('hidden');
  btnRenderMenu.classList.remove('active');
});

lightingPills.addEventListener('click', (ev) => {
  const btn = ev.target.closest('.pill-btn');
  if (!btn?.dataset?.preset) return;
  applyLightingPreset(btn.dataset.preset, { rebake: true });
});

timeOfDaySlider.addEventListener('input', () => {
  applyCustomSolarTime(parseFloat(timeOfDaySlider.value), parseFloat(sunAzimuthSlider.value), {
    immediateSky: false,
    rebake: false,
  });
});
timeOfDaySlider.addEventListener('change', () => {
  applyCustomSolarTime(parseFloat(timeOfDaySlider.value), parseFloat(sunAzimuthSlider.value), {
    immediateSky: true,
    rebake: true,
  });
});

sunAzimuthSlider.addEventListener('input', () => {
  applyCustomSolarTime(parseFloat(timeOfDaySlider.value), parseFloat(sunAzimuthSlider.value), {
    immediateSky: false,
    rebake: false,
  });
});
sunAzimuthSlider.addEventListener('change', () => {
  applyCustomSolarTime(parseFloat(timeOfDaySlider.value), parseFloat(sunAzimuthSlider.value), {
    immediateSky: true,
    rebake: true,
  });
});

ceilingLightsPills.addEventListener('click', (ev) => {
  const btn = ev.target.closest('.pill-btn');
  if (!btn?.dataset?.clmode) return;
  setCeilingLightsMode(btn.dataset.clmode, { notify: true });
});

lampsPills.addEventListener('click', (ev) => {
  const btn = ev.target.closest('.pill-btn');
  if (!btn?.dataset?.lampmode) return;
  setLampsMode(btn.dataset.lampmode, { notify: true });
});

materialPills.addEventListener('click', (ev) => {
  const btn = ev.target.closest('.pill-btn');
  if (!btn?.dataset?.mat) return;
  applyMaterialMode(btn.dataset.mat, { notify: true });
});

qualityPills.addEventListener('click', (ev) => {
  const btn = ev.target.closest('.pill-btn');
  if (!btn?.dataset?.quality) return;
  applyQualityTier(btn.dataset.quality, { notify: true });
});

btnBakeHQ.addEventListener('click', () => {
  if (!giBaker || !lightingRig) return;
  giBaker.triggerHighQualityBake(lightingRig.getGIBakeParams(), true);
  showToast('Running High-Quality GI lightmap bake…');
});

btnSnap.addEventListener('click', () => {
  snapEnabled = !snapEnabled;
  syncToolbar();
  showToast(snapEnabled ? 'Smart magnetic snap enabled' : 'Snapping disabled (free drag)');
});

btnLabels.addEventListener('click', () => {
  showLabels = !showLabels;
  updateRoofAndEditVisuals();
  syncToolbar();
});

btnFixed.addEventListener('click', async () => {
  state.respect_fixed = !state.respect_fixed;
  syncToolbar();
  await loadPlan(null, { refitCamera: false });
  showToast(state.respect_fixed ? 'Respecting is_fixed locks' : 'All elements editable');
});

async function doUndo() {
  if (!state.can_undo || interaction.busy) return;
  interaction.setBusy(true);
  try {
    const next = await apiJson('/api/plan/undo', { method: 'POST', body: '{}' });
    applyPlanState(next, { refitCamera: false });
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    interaction.setBusy(false);
  }
}

async function doRedo() {
  if (!state.can_redo || interaction.busy) return;
  interaction.setBusy(true);
  try {
    const next = await apiJson('/api/plan/redo', { method: 'POST', body: '{}' });
    applyPlanState(next, { refitCamera: false });
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    interaction.setBusy(false);
  }
}

async function doSave(filename = null) {
  if (interaction.busy) return;
  interaction.setBusy(true);
  try {
    const body = filename ? { filename } : {};
    const next = await apiJson('/api/plan/save', { method: 'POST', body: JSON.stringify(body) });
    if (filename) await refreshFileList();
    applyPlanState(next, { refitCamera: false });
    showToast(`Saved ${next.file}`, 'ok');
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    interaction.setBusy(false);
  }
}

btnUndo.addEventListener('click', doUndo);
btnRedo.addEventListener('click', doRedo);
btnSave.addEventListener('click', () => doSave(null));
btnSaveAs.addEventListener('click', async () => {
  const base = (state.file || 'floorplan.json').replace(/\.json$/i, '');
  const entered = window.prompt('Save copy as (.json filename in workspace):', `${base}_edited.json`);
  if (!entered || !entered.trim()) return;
  await doSave(entered.trim());
});

btnExportGlb.addEventListener('click', async () => {
  if (btnExportGlb.disabled) return;
  const origLabel = btnExportGlb.textContent;
  btnExportGlb.disabled = true;
  btnExportGlb.textContent = 'Exporting…';
  showToast('Building 3ds Max-ready .glb scene…');
  try {
    const resp = await fetch('/api/export/glb');
    if (!resp.ok) {
      let msg = `Export failed (${resp.status})`;
      try {
        const errData = await resp.json();
        if (errData?.error) msg = errData.error;
      } catch (_) {}
      throw new Error(msg);
    }
    const blob = await resp.blob();
    const cd = resp.headers.get('Content-Disposition') || '';
    const match = /filename="([^"]+)"/.exec(cd);
    const fname = match ? match[1] : `${state.scene?.plan_id || 'floorplan'}.glb`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fname;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    const mb = (blob.size / (1024 * 1024)).toFixed(1);
    showToast(`Exported ${fname} (${mb} MB)`, 'ok');
  } catch (err) {
    showToast(err.message || 'GLB export failed', 'error');
  } finally {
    btnExportGlb.disabled = false;
    btnExportGlb.textContent = origLabel;
  }
});

// --- 3-Tier Offline Photorealistic Photo Renderer (Walking View & 3D Orbit) ---
let selectedRenderTier = 'medium';
let activeRenderJobId = null;
let renderPollTimer = null;
let renderCapsLoaded = false;

async function loadRenderCapabilities() {
  try {
    const caps = await apiJson('/api/render/capabilities');
    renderCapsLoaded = true;
    const hasBlender = Boolean(caps.blender_available);
    pmEngineBadge.textContent = hasBlender
      ? `Offline Path Tracer Ready · ${caps.blender_version || 'Blender Cycles + Intel OIDN'}`
      : 'Light tier ready (install Blender in tools/blender/ for Cycles Medium/Heavy)';
    for (const btn of pmTierGroup.querySelectorAll('.pm-tier-card')) {
      const t = btn.dataset.tier;
      const avail = t === 'light' || hasBlender;
      btn.disabled = !avail;
    }
    if (!hasBlender && selectedRenderTier !== 'light') {
      selectRenderTier('light');
    }
  } catch (_) {
    pmEngineBadge.textContent = 'Light tier available';
  }
}

function selectRenderTier(tier) {
  selectedRenderTier = tier;
  for (const btn of pmTierGroup.querySelectorAll('.pm-tier-card')) {
    btn.classList.toggle('active', btn.dataset.tier === tier);
  }
  if (tier === 'medium') pmResolution.value = '1280x720';
  else pmResolution.value = '1920x1080';
}

function openPhotoModal() {
  if (document.pointerLockElement) {
    document.exitPointerLock?.();
  }
  walkthrough.setPaused(true);
  photoModalBackdrop.classList.remove('hidden');
  if (!renderCapsLoaded) {
    loadRenderCapabilities();
  }
}

function closePhotoModal() {
  photoModalBackdrop.classList.add('hidden');
  walkthrough.setPaused(false);
}

function captureActiveCameraParams() {
  const cam = cameraMode === 'walk' ? walkCamera : perspCamera;
  cam.updateMatrixWorld(true);
  const eye = new THREE.Vector3();
  const dir = new THREE.Vector3();
  cam.getWorldPosition(eye);
  cam.getWorldDirection(dir);
  const target = eye.clone().add(dir.multiplyScalar(4.0));
  return {
    eye: [Number(eye.x.toFixed(5)), Number(eye.y.toFixed(5)), Number(eye.z.toFixed(5))],
    target: [Number(target.x.toFixed(5)), Number(target.y.toFixed(5)), Number(target.z.toFixed(5))],
    fov_deg: Number(cam.fov || 68),
  };
}

async function captureLightSupersampledPng(targetW, targetH, exposureEv = 0.0) {
  const prevW = Math.max(1, viewport.clientWidth);
  const prevH = Math.max(1, viewport.clientHeight);
  const prevPr = renderer.getPixelRatio();
  const prevExposure = renderer.toneMappingExposure;
  const cam = cameraMode === 'walk' ? walkCamera : activeCamera;
  const prevAspect = cam.aspect;
  const prevLeft = cam.left;
  const prevRight = cam.right;
  const prevLabels = builtRefs?.labelGroup ? builtRefs.labelGroup.visible : false;

  try {
    if (builtRefs?.labelGroup) builtRefs.labelGroup.visible = false;
    renderer.toneMappingExposure = prevExposure * Math.pow(2, Number(exposureEv || 0));
    renderer.setPixelRatio(1.0);
    renderer.setSize(targetW, targetH, false);
    if (cam.isPerspectiveCamera) {
      cam.aspect = targetW / targetH;
      cam.updateProjectionMatrix();
    } else if (cam.isOrthographicCamera) {
      const halfH = Math.abs(cam.top || 10);
      const asp = targetW / targetH;
      cam.left = -halfH * asp;
      cam.right = halfH * asp;
      cam.updateProjectionMatrix();
    }
    // Render synchronously/explicitly right before reading the drawing buffer so canvas.toDataURL() is never blank
    if (renderPipeline && typeof renderPipeline.renderAsync === 'function') {
      await renderPipeline.renderAsync();
    } else if (renderPipeline) {
      renderPipeline.render();
    } else {
      renderer.render(scene, cam);
    }
    return canvas.toDataURL('image/png');
  } finally {
    if (builtRefs?.labelGroup) builtRefs.labelGroup.visible = prevLabels;
    renderer.toneMappingExposure = prevExposure;
    renderer.setPixelRatio(prevPr);
    renderer.setSize(prevW, prevH, false);
    if (cam.isPerspectiveCamera) {
      cam.aspect = prevAspect;
      cam.updateProjectionMatrix();
    } else if (cam.isOrthographicCamera) {
      cam.left = prevLeft;
      cam.right = prevRight;
      cam.updateProjectionMatrix();
    }
    markRenderDirty(3);
  }
}

function showCompletedPhoto(job) {
  pmProgressWrap.classList.add('hidden');
  pmCancelBtn.classList.add('hidden');
  pmRenderBtn.disabled = false;
  pmRenderBtn.textContent = 'Render Again';
  pmPreviewWrap.classList.remove('hidden');
  const imgUrl = `${job.image_url}?t=${Date.now()}`;
  pmPreviewImg.src = imgUrl;
  pmSavedInfo.textContent = `Saved: ${job.saved_path || job.filename} (${job.width}×${job.height} · ${job.elapsed_s}s)`;
  pmDownloadBtn.href = `${job.image_url}?download=1`;
  pmDownloadBtn.download = job.filename || 'render.png';
  pmDownloadBtn.classList.remove('hidden');
  showToast(`Rendered ${job.filename} (${job.elapsed_s}s)`, 'ok');
}

async function startPhotoRender() {
  if (activeRenderJobId) return;
  const [wStr, hStr] = String(pmResolution.value || '1920x1080').split('x');
  const width = parseInt(wStr, 10) || 1920;
  const height = parseInt(hStr, 10) || 1080;
  const exposureEv = parseFloat(pmExposure.value || '0') || 0.0;

  pmRenderBtn.disabled = true;
  pmDownloadBtn.classList.add('hidden');
  pmProgressWrap.classList.remove('hidden');
  pmProgressBar.style.width = '5%';
  pmElapsedText.textContent = '0.0s';

  if (selectedRenderTier === 'light') {
    pmStageText.textContent = `Capturing ${width}×${height} HQ snapshot…`;
    try {
      const dataUrl = await captureLightSupersampledPng(width, height, exposureEv);
      pmProgressBar.style.width = '75%';
      const job = await apiJson('/api/render/start', {
        method: 'POST',
        body: JSON.stringify({ tier: 'light', width, height, png_base64: dataUrl }),
      });
      showCompletedPhoto(job);
    } catch (err) {
      pmProgressWrap.classList.add('hidden');
      pmRenderBtn.disabled = false;
      showToast(err.message || 'Light snapshot failed', 'error');
    }
    return;
  }

  pmStageText.textContent = 'Exporting / loading cached 3D scene…';
  pmCancelBtn.classList.remove('hidden');
  try {
    const job = await apiJson('/api/render/start', {
      method: 'POST',
      body: JSON.stringify({
        tier: selectedRenderTier,
        width,
        height,
        exposure_ev: exposureEv,
        lighting_preset: lightingRig?.presetKey || 'golden',
        sun_elevation_deg: lightingRig?.getPreset()?.elevationDeg ?? 14.5,
        sun_azimuth_deg: lightingRig?.getPreset()?.azimuthDeg ?? -58.0,
        ceiling_lights_mode: ceilingLightsMode,
        lamps_mode: lampsMode,
        camera: captureActiveCameraParams(),
      }),
    });
    activeRenderJobId = job.job_id;
    const poll = async () => {
      if (!activeRenderJobId) return;
      try {
        const st = await apiJson(`/api/render/status/${encodeURIComponent(activeRenderJobId)}`);
        pmProgressBar.style.width = `${Math.max(4, Math.round((st.progress || 0) * 100))}%`;
        pmStageText.textContent = st.stage || st.status;
        pmElapsedText.textContent = `${Number(st.elapsed_s || 0).toFixed(1)}s`;
        if (st.status === 'completed') {
          activeRenderJobId = null;
          clearTimeout(renderPollTimer);
          showCompletedPhoto(st);
          return;
        }
        if (st.status === 'cancelled' || st.status === 'error') {
          activeRenderJobId = null;
          clearTimeout(renderPollTimer);
          pmProgressWrap.classList.add('hidden');
          pmCancelBtn.classList.add('hidden');
          pmRenderBtn.disabled = false;
          if (st.status === 'error') showToast(st.error || 'Cycles render failed', 'error');
          else showToast('Render cancelled');
          return;
        }
        renderPollTimer = setTimeout(poll, 850);
      } catch (err) {
        activeRenderJobId = null;
        pmCancelBtn.classList.add('hidden');
        pmRenderBtn.disabled = false;
        showToast(err.message, 'error');
      }
    };
    renderPollTimer = setTimeout(poll, 600);
  } catch (err) {
    activeRenderJobId = null;
    pmProgressWrap.classList.add('hidden');
    pmCancelBtn.classList.add('hidden');
    pmRenderBtn.disabled = false;
    showToast(err.message || 'Failed to start Cycles render', 'error');
  }
}

pmTierGroup.addEventListener('click', (ev) => {
  const card = ev.target.closest('.pm-tier-card');
  if (!card || card.disabled) return;
  selectRenderTier(card.dataset.tier);
});
pmExposure.addEventListener('input', () => {
  const v = parseFloat(pmExposure.value || '0');
  pmExpVal.textContent = (v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1));
});
btnPhoto.addEventListener('click', openPhotoModal);
btnWalkPhoto.addEventListener('click', (ev) => {
  ev.stopPropagation();
  openPhotoModal();
});
pmClose.addEventListener('click', closePhotoModal);
photoModalBackdrop.addEventListener('click', (ev) => {
  if (ev.target === photoModalBackdrop) closePhotoModal();
});
pmRenderBtn.addEventListener('click', startPhotoRender);
pmCancelBtn.addEventListener('click', async () => {
  if (!activeRenderJobId) return;
  const jid = activeRenderJobId;
  try {
    await apiJson(`/api/render/cancel/${encodeURIComponent(jid)}`, { method: 'POST', body: '{}' });
  } catch (_) {}
});

btnReload.addEventListener('click', async () => {
  if (state.dirty && !window.confirm(`Reload ${state.file} from disk and discard unsaved changes?`)) return;
  interaction.setBusy(true);
  try {
    const next = await apiJson('/api/plan/reload', { method: 'POST', body: '{}' });
    applyPlanState(next, { refitCamera: false });
    showToast(`Reloaded ${next.file}`);
  } catch (err) {
    showToast(err.message, 'error');
  } finally {
    interaction.setBusy(false);
  }
});

window.addEventListener('keydown', (ev) => {
  if (ev.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(ev.target.tagName)) return;

  const mod = ev.ctrlKey || ev.metaKey;
  const keyLower = ev.key.toLowerCase();

  // Global camera mode & lighting shortcuts work from any mode (including Walk mode)
  if (!mod && keyLower === 'p') {
    ev.preventDefault();
    if (!photoModalBackdrop.classList.contains('hidden')) closePhotoModal();
    else openPhotoModal();
    return;
  }
  if (!mod && keyLower === 'i') {
    ev.preventDefault();
    toggleAllInteriorLights();
    return;
  }
  if (!mod && ev.key === '1') {
    setCameraMode('walk', { resetWalkSpawn: cameraMode !== 'walk' });
    return;
  }
  if (!mod && ev.key === '2') {
    setCameraMode('2d');
    return;
  }
  if (!mod && ev.key === '3') {
    setCameraMode('3d');
    return;
  }
  if (!mod && keyLower === 'm') {
    applyMaterialMode(materialMode === 'realistic' ? 'plan' : 'realistic', { notify: true });
    return;
  }
  if (!mod && keyLower === 'r') {
    if (cameraMode === 'walk') {
      walkthrough.spawnAtDefault();
      showToast('Respawned inside apartment');
    } else if (state.scene) {
      fitCameraToBounds(state.scene.bounds);
    }
    return;
  }

  // In Walk mode, skip editing shortcuts so WASD/E/Shift stay clean
  if (cameraMode === 'walk') return;

  if (mod && keyLower === 'z') {
    ev.preventDefault();
    if (ev.shiftKey) doRedo();
    else doUndo();
    return;
  }
  if (mod && keyLower === 'y') {
    ev.preventDefault();
    doRedo();
    return;
  }
  if (mod && keyLower === 's') {
    ev.preventDefault();
    if (state.dirty) doSave(null);
    return;
  }
  if (ev.key === 'Escape') {
    if (!photoModalBackdrop.classList.contains('hidden')) {
      closePhotoModal();
      return;
    }
    renderPopover.classList.add('hidden');
    btnRenderMenu.classList.remove('active');
    closeFinishPicker();
    interaction.deselect();
  } else if (ev.key === 'Delete' || ev.key === 'Backspace') {
    if (currentSelection?.kind === 'opening') {
      ev.preventDefault();
      deleteSelectedOpening();
    } else if (currentSelection?.kind === 'furniture') {
      ev.preventDefault();
      deleteSelectedFurniture();
    }
  } else if (keyLower === 'q') {
    if (currentSelection?.kind === 'furniture') {
      ev.preventDefault();
      rotateSelectedFurniture(ev.shiftKey ? -15 : -90);
    }
  } else if (keyLower === 'e') {
    if (currentSelection?.kind === 'furniture') {
      ev.preventDefault();
      rotateSelectedFurniture(ev.shiftKey ? 15 : 90);
    }
  } else if (keyLower === 'f') {
    if (currentSelection?.kind === 'opening' && currentSelection.spec?.type !== 'window') {
      ev.preventDefault();
      flipSelectedOpening();
    } else if (state.furniture?.length > 0) {
      ev.preventDefault();
      btnFurniture.click();
    }
  } else if (keyLower === 'c') {
    if (currentSelection?.kind === 'opening') {
      ev.preventDefault();
      centerSelectedOpening();
    }
  } else if (keyLower === 't') {
    btnRoof.click();
  } else if (keyLower === 'v') {
    btnScenery.click();
  } else if (keyLower === 'g') {
    btnSnap.click();
  } else if (keyLower === 'l') {
    btnLabels.click();
  }
});

window.addEventListener('resize', updateRendererSize);

function detectDefaultQuality(isWebGPU) {
  try {
    if (isWebGPU) return 'high';
    const gl = renderer.backend?.gl;
    if (gl) {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const rName = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : '';
      if (/swiftshader|llvmpipe|software|microsoft basic/i.test(rName)) {
        return 'low';
      }
    }
  } catch (_) {
    // Default safely to medium
  }
  return 'medium';
}

let lastFrameTs = performance.now();
function renderOneFrame() {
  if (renderPipeline) {
    try {
      renderPipeline.render();
      return;
    } catch (err) {
      console.warn('GTAO render error, switching to direct render:', err);
      gtaoDisabledByError = true;
      disposePostProcessing({ destroyPipeline: true });
    }
  }
  renderer.render(scene, activeCamera);
}

function animate(now) {
  rafId = null;
  if (!rendererReady || document.hidden) return;
  const dt = Math.min((now - lastFrameTs) / 1000, 0.05);
  lastFrameTs = now;

  let keepAnimating = false;
  if (cameraMode === 'walk') {
    const res = walkthrough.update(dt);
    if (res.doorsMoving && lightingRig) {
      lightingRig.invalidateShadows();
    }
    if (res.moved || res.doorsMoving || walkthrough.keys.size > 0 || walkthrough.dragLooking) {
      keepAnimating = true;
      renderFramesRemaining = Math.max(renderFramesRemaining, 3);
    }
  } else {
    controls.update();
  }

  if (renderFramesRemaining > 0) {
    renderFramesRemaining -= 1;
    renderOneFrame();
  }

  if (keepAnimating || renderFramesRemaining > 0) {
    rafId = requestAnimationFrame(animate);
  }
}

// --- Async Bootstrap ---
(async function init() {
  try {
    // Launch off-thread procedural PBR synthesis IN PARALLEL with WebGPU/WebGL init and file list fetch!
    const texturesReady = materialLibrary.prepareAsync();
    const filesReady = refreshFileList();
    await renderer.init();
    rendererReady = true;

    const isWebGPU = Boolean(renderer.backend?.isWebGPUBackend);
    activeBackend = isWebGPU ? 'WebGPU' : 'WebGL 2.0';
    backendBadge.textContent = activeBackend;
    backendBadge.classList.toggle('webgpu', isWebGPU);

    lightingRig = new LightingRig(renderer, scene);
    // UrbanScenery is lazily constructed on first Walk mode or Scenery toggle (`V`)
    giBaker = new GIBakerController({
      onStatusChange: (status, label) => {
        giStatusBadge.textContent = label;
        giStatusBadge.className = `gi-status ${status === 'ready' ? 'ready' : status === 'baking' || status === 'refining' || status === 'queued' ? 'baking' : ''}`;
        if (status === 'refining' || status === 'ready') {
          markRenderDirty(3);
        }
      },
      onLightmapReady: (ready) => {
        if (lightingRig) lightingRig.setGIActive(ready);
        markRenderDirty(4);
      },
    });

    applyQualityTier(detectDefaultQuality(isWebGPU), { notify: false });
    applyLightingPreset('golden', { rebake: false });
    updateRoofAndEditVisuals();
    updateRendererSize();
    markRenderDirty(4, { invalidateShadows: true });

    await Promise.all([texturesReady, filesReady]);
    await loadPlan(null, { refitCamera: true });
  } catch (err) {
    console.error('3D Viewer initialization failed:', err);
    showToast(err?.message || 'Failed to initialize 3D renderer', 'error');
  }
})();
