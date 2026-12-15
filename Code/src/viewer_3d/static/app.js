import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { buildSceneObjects, disposeObject3D } from './sceneBuilder.js';
import { InteractionController } from './interaction.js';

const canvas = document.getElementById('canvas3d');
const viewport = document.getElementById('viewport');
const fileSelect = document.getElementById('fileSelect');
const dirtyDot = document.getElementById('dirtyDot');
const btnCamera = document.getElementById('btnCamera');
const btnCameraLabel = document.getElementById('btnCameraLabel');
const btnResetCam = document.getElementById('btnResetCam');
const btnSnap = document.getElementById('btnSnap');
const btnLabels = document.getElementById('btnLabels');
const btnFixed = document.getElementById('btnFixed');
const btnUndo = document.getElementById('btnUndo');
const btnRedo = document.getElementById('btnRedo');
const btnSave = document.getElementById('btnSave');
const btnSaveAs = document.getElementById('btnSaveAs');
const btnReload = document.getElementById('btnReload');
const inspTitle = document.getElementById('inspTitle');
const inspSub = document.getElementById('inspSub');
const inspMetrics = document.getElementById('inspMetrics');
const toastEl = document.getElementById('toast');

let toastTimer = null;
function showToast(msg, kind = 'info') {
  toastEl.textContent = msg;
  toastEl.className = `toast ${kind === 'error' ? 'error' : kind === 'ok' ? 'ok' : ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add('hidden'), 2400);
}

// --- Three.js Renderer, Scene & Lighting ---
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x181c24);

const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x3b4456, 0.95);
scene.add(hemiLight);

const dirLight = new THREE.DirectionalLight(0xfff9f0, 1.05);
dirLight.position.set(16, 26, 14);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(2048, 2048);
dirLight.shadow.camera.near = 1;
dirLight.shadow.camera.far = 90;
dirLight.shadow.bias = -0.0005;
scene.add(dirLight);

const fillLight = new THREE.DirectionalLight(0xcbd9f5, 0.35);
fillLight.position.set(-14, 14, -18);
scene.add(fillLight);

let gridHelper = null;
function rebuildGrid(bounds) {
  if (gridHelper) {
    scene.remove(gridHelper);
    gridHelper.geometry.dispose();
    gridHelper.material.dispose();
  }
  const size = Math.max(30, Math.ceil((bounds.span + 10) / 5) * 5);
  gridHelper = new THREE.GridHelper(size, size, 0x374151, 0x262d3a);
  gridHelper.position.set(bounds.center_x, -0.21, -bounds.center_y);
  scene.add(gridHelper);

  const d = Math.max(14, bounds.span * 0.9);
  dirLight.position.set(bounds.center_x + d * 0.8, 24, -bounds.center_y + d * 0.7);
  dirLight.target.position.set(bounds.center_x, 0, -bounds.center_y);
  scene.add(dirLight.target);
  dirLight.shadow.camera.left = -d;
  dirLight.shadow.camera.right = d;
  dirLight.shadow.camera.top = d;
  dirLight.shadow.camera.bottom = -d;
  dirLight.shadow.camera.updateProjectionMatrix();
}

// --- Cameras & OrbitControls (3D Perspective + 2D Orthographic Top-Down) ---
let cameraMode = '3d'; // '3d' | '2d'
const perspCamera = new THREE.PerspectiveCamera(44, 1, 0.1, 250);
const orthoCamera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 250);
let activeCamera = perspCamera;

const controls = new OrbitControls(activeCamera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.49;
controls.minDistance = 2.0;
controls.maxDistance = 85.0;

let lastBounds = { center_x: 7, center_y: 6, span: 15 };

function updateRendererSize() {
  const w = Math.max(1, viewport.clientWidth);
  const h = Math.max(1, viewport.clientHeight);
  renderer.setSize(w, h, false);
  const aspect = w / h;

  perspCamera.aspect = aspect;
  perspCamera.updateProjectionMatrix();

  const halfH = Math.max(4, lastBounds.span * 0.68);
  orthoCamera.left = -halfH * aspect;
  orthoCamera.right = halfH * aspect;
  orthoCamera.top = halfH;
  orthoCamera.bottom = -halfH;
  orthoCamera.updateProjectionMatrix();
}

function fitCameraToBounds(bounds) {
  lastBounds = bounds;
  const cx = bounds.center_x;
  const cz = -bounds.center_y;
  const span = Math.max(bounds.span, 6);

  // Perspective framing
  perspCamera.position.set(cx + span * 0.62, span * 0.92, cz + span * 0.85);
  perspCamera.lookAt(cx, 0, cz);

  // Orthographic top-down framing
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
}

function setCameraMode(mode) {
  cameraMode = mode;
  const cx = controls.target.x;
  const cz = controls.target.z;

  if (mode === '2d') {
    activeCamera = orthoCamera;
    orthoCamera.position.set(cx, 40, cz + 0.001);
    orthoCamera.lookAt(cx, 0, cz);
    controls.object = orthoCamera;
    controls.enableRotate = false;
    controls.screenSpacePanning = true;
    btnCameraLabel.textContent = '2D Top';
    btnCamera.classList.add('active');
  } else {
    activeCamera = perspCamera;
    controls.object = perspCamera;
    controls.enableRotate = true;
    controls.screenSpacePanning = false;
    btnCameraLabel.textContent = '3D Orbit';
    btnCamera.classList.remove('active');
  }
  updateRendererSize();
  controls.update();
}

// --- Application State & Inspector HUD ---
let state = {
  file: '',
  dirty: false,
  can_undo: false,
  can_redo: false,
  respect_fixed: false,
  scene: null,
};
let showLabels = true;
let snapEnabled = true;
let planGroup = null;
let labelGroupRef = null;
let firstLoad = true;

function renderInspector(info, dragInfo = null) {
  if (!info) {
    inspTitle.textContent = state.scene ? `${state.scene.plan_id}` : 'No plan loaded';
    const wCount = state.scene?.walls?.length ?? 0;
    const oCount =
      (state.scene?.walls?.reduce((acc, w) => acc + (w.openings?.length || 0), 0) ?? 0) +
      (state.scene?.unhosted_openings?.length ?? 0);
    inspSub.textContent = 'Click a wall, door, or window to select and drag its position.';
    inspMetrics.innerHTML = `<span class="metric-chip">${wCount} walls</span><span class="metric-chip">${oCount} openings</span>`;
    return;
  }

  const s = info.spec;
  if (info.kind === 'wall') {
    const kindLabel = s.is_external ? 'Exterior Wall' : 'Interior Wall';
    const axisLabel = s.axis === 'H' ? 'Slide Y' : 'Slide X';
    inspTitle.textContent = `${s.id} · ${kindLabel}`;
    inspSub.textContent = s.adjacent_rooms?.length
      ? `Rooms: ${s.adjacent_rooms.join(', ')}`
      : 'Building perimeter wall';

    const chips = [
      `<span class="metric-chip">${axisLabel}</span>`,
      `<span class="metric-chip">len ${s.length.toFixed(2)}m</span>`,
      `<span class="metric-chip">${s.axis === 'H' ? 'Y' : 'X'} = ${(s.coord + (dragInfo?.delta || 0)).toFixed(2)}m</span>`,
    ];
    if (s.is_fixed && state.respect_fixed) {
      chips.push(`<span class="metric-chip locked">LOCKED</span>`);
    }
    if (dragInfo) {
      const sign = dragInfo.delta >= 0 ? '+' : '';
      chips.push(`<span class="metric-chip delta">Δ ${sign}${dragInfo.delta.toFixed(2)}m</span>`);
    }
    inspMetrics.innerHTML = chips.join('');
  } else {
    const labelMap = { door: 'Door', front_door: 'Front Door', window: 'Window' };
    inspTitle.textContent = `${s.id} · ${labelMap[s.type] || s.type}`;
    const hostId = dragInfo?.targetWallId || s.host_wall_id || 'unhosted';
    inspSub.textContent = dragInfo?.transferred
      ? `Snap to new host wall: ${hostId}`
      : `Host: ${hostId}${s.connected_rooms?.length ? ` · ${s.connected_rooms.join(' ↔ ')}` : ''}`;

    const off = dragInfo ? dragInfo.offset : s.local_offset;
    const chips = [
      `<span class="metric-chip">w ${s.width.toFixed(2)}m</span>`,
      `<span class="metric-chip">pos ${off.toFixed(2)}m</span>`,
    ];
    if (dragInfo) {
      const sign = dragInfo.delta >= 0 ? '+' : '';
      chips.push(
        `<span class="metric-chip delta">${dragInfo.transferred ? 'Transfer wall' : `Δ ${sign}${dragInfo.delta.toFixed(2)}m`}</span>`
      );
    }
    inspMetrics.innerHTML = chips.join('');
  }
}

// --- API Helpers ---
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

const interaction = new InteractionController({
  domElement: canvas,
  getCamera: () => activeCamera,
  getControls: () => controls,
  onSelectionChange: (sel) => renderInspector(sel, null),
  onDragPreview: (preview) => renderInspector(preview, preview),
  onCommitWallMove: async (wallId, delta) => {
    interaction.setBusy(true);
    try {
      const next = await apiJson('/api/plan/move-wall', {
        method: 'POST',
        body: JSON.stringify({ wall_id: wallId, delta, respect_fixed: state.respect_fixed }),
      });
      applyPlanState(next, { refitCamera: false });
    } catch (err) {
      showToast(err.message, 'error');
      // Restore exact geometry on rejection
      rebuildPlanVisuals();
    } finally {
      interaction.setBusy(false);
    }
  },
  onCommitOpeningMove: async (openingId, targetWallId, localOffset) => {
    interaction.setBusy(true);
    try {
      const next = await apiJson('/api/plan/move-opening', {
        method: 'POST',
        body: JSON.stringify({
          opening_id: openingId,
          target_wall_id: targetWallId,
          local_offset: localOffset,
          respect_fixed: state.respect_fixed,
        }),
      });
      applyPlanState(next, { refitCamera: false });
    } catch (err) {
      showToast(err.message, 'error');
      rebuildPlanVisuals();
    } finally {
      interaction.setBusy(false);
    }
  },
  onNotice: (msg, kind) => showToast(msg, kind),
});

function rebuildPlanVisuals() {
  if (!state.scene) return;
  if (planGroup) {
    scene.remove(planGroup);
    disposeObject3D(planGroup);
  }
  const built = buildSceneObjects(state.scene, { showLabels });
  planGroup = built.root;
  labelGroupRef = built.labelGroup;
  scene.add(planGroup);
  rebuildGrid(state.scene.bounds);
  interaction.attachScene(state.scene, built.wallGroups, built.openingGroups, scene);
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

function applyPlanState(next, { refitCamera = false } = {}) {
  state = { ...state, ...next };
  if (fileSelect.value !== state.file) {
    const optExists = Array.from(fileSelect.options).some((o) => o.value === state.file);
    if (optExists) fileSelect.value = state.file;
  }
  syncToolbar();
  rebuildPlanVisuals();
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

// --- Toolbar & Keyboard Wiring ---
fileSelect.addEventListener('change', async () => {
  const nextFile = fileSelect.value;
  if (state.dirty && !window.confirm(`Discard unsaved changes to ${state.file}?`)) {
    fileSelect.value = state.file;
    return;
  }
  await loadPlan(nextFile, { refitCamera: true });
});

btnCamera.addEventListener('click', () => setCameraMode(cameraMode === '3d' ? '2d' : '3d'));
btnResetCam.addEventListener('click', () => {
  if (state.scene) fitCameraToBounds(state.scene.bounds);
});

btnSnap.addEventListener('click', () => {
  snapEnabled = !snapEnabled;
  syncToolbar();
  showToast(snapEnabled ? 'Grid snap enabled (0.05 m)' : 'Grid snap disabled');
});

btnLabels.addEventListener('click', () => {
  showLabels = !showLabels;
  if (labelGroupRef) labelGroupRef.visible = showLabels;
  syncToolbar();
});

btnFixed.addEventListener('click', async () => {
  state.respect_fixed = !state.respect_fixed;
  syncToolbar();
  await loadPlan(null, { refitCamera: false });
  showToast(state.respect_fixed ? 'Respecting is_fixed locks' : 'All walls & openings editable');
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
  if (mod && ev.key.toLowerCase() === 'z') {
    ev.preventDefault();
    if (ev.shiftKey) doRedo();
    else doUndo();
    return;
  }
  if (mod && ev.key.toLowerCase() === 'y') {
    ev.preventDefault();
    doRedo();
    return;
  }
  if (mod && ev.key.toLowerCase() === 's') {
    ev.preventDefault();
    if (state.dirty) doSave(null);
    return;
  }
  if (ev.key === 'Escape') {
    interaction.deselect();
  } else if (ev.key === '2') {
    setCameraMode('2d');
  } else if (ev.key === '3') {
    setCameraMode('3d');
  } else if (ev.key.toLowerCase() === 'r') {
    if (state.scene) fitCameraToBounds(state.scene.bounds);
  } else if (ev.key.toLowerCase() === 'g') {
    btnSnap.click();
  } else if (ev.key.toLowerCase() === 'l') {
    btnLabels.click();
  }
});

window.addEventListener('resize', updateRendererSize);

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, activeCamera);
}

// --- Bootstrap ---
(async function init() {
  updateRendererSize();
  animate();
  try {
    await refreshFileList();
    await loadPlan(null, { refitCamera: true });
  } catch (err) {
    showToast(err.message, 'error');
  }
})();
