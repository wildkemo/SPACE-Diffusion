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
const contextBar = document.getElementById('contextBar');
const inspTitle = document.getElementById('inspTitle');
const inspSub = document.getElementById('inspSub');
const inspMetrics = document.getElementById('inspMetrics');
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

// --- Application State & Contextual HUD ---
let state = {
  file: '',
  dirty: false,
  can_undo: false,
  can_redo: false,
  respect_fixed: false,
  scene: null,
};
let currentSelection = null;
let showLabels = true;
let snapEnabled = true;
let planGroup = null;
let labelGroupRef = null;
let firstLoad = true;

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

async function runMutation(url, payload, { selectAfter = null, toastOk = null } = {}) {
  if (interaction.busy) return;
  interaction.setBusy(true);
  try {
    const next = await apiJson(url, {
      method: 'POST',
      body: JSON.stringify({ ...payload, respect_fixed: state.respect_fixed }),
    });
    applyPlanState(next, { refitCamera: false });
    if (selectAfter) {
      const ref = typeof selectAfter === 'function' ? selectAfter(next) : selectAfter;
      if (ref) interaction.selectByRef(ref.kind, ref.id);
    }
    if (toastOk) showToast(toastOk, 'ok');
  } catch (err) {
    showToast(err.message, 'error');
    rebuildPlanVisuals();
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
    inspSub.textContent = 'Drag walls, corners, railings, or openings · Click rooms or open passages to tweak.';
    inspMetrics.innerHTML =
      `<span class="metric-chip">${rCount} rooms</span>` +
      `<span class="metric-chip">${wCount} walls</span>` +
      `<span class="metric-chip">${oCount} openings</span>`;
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
  }

  inspMetrics.innerHTML = chips.join('');
}

// --- Opening Quick Actions (used by both contextual bar and keyboard shortcuts) ---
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

// --- Interaction Controller ---
const interaction = new InteractionController({
  domElement: canvas,
  getCamera: () => activeCamera,
  getControls: () => controls,
  onSelectionChange: (sel) => renderInspector(sel, null),
  onDragPreview: (preview) => renderInspector(preview, preview),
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
  interaction.attachScene(state.scene, built, scene);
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
  showToast(snapEnabled ? 'Smart magnetic snap enabled' : 'Snapping disabled (free drag)');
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
    interaction.deselect();
  } else if (ev.key === 'Delete' || ev.key === 'Backspace') {
    if (currentSelection?.kind === 'opening') {
      ev.preventDefault();
      deleteSelectedOpening();
    }
  } else if (keyLower === 'f') {
    if (currentSelection?.kind === 'opening' && currentSelection.spec?.type !== 'window') {
      ev.preventDefault();
      flipSelectedOpening();
    }
  } else if (keyLower === 'c') {
    if (currentSelection?.kind === 'opening') {
      ev.preventDefault();
      centerSelectedOpening();
    }
  } else if (ev.key === '2') {
    setCameraMode('2d');
  } else if (ev.key === '3') {
    setCameraMode('3d');
  } else if (keyLower === 'r') {
    if (state.scene) fitCameraToBounds(state.scene.bounds);
  } else if (keyLower === 'g') {
    btnSnap.click();
  } else if (keyLower === 'l') {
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
