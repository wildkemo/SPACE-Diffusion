import * as THREE from 'three';
import {
  makeFloatingBadgeSprite,
  threeToFp,
  updateRoomLabelSprite,
} from './sceneBuilder.js';

const SNAP_STEP_M = 0.05;
const WALL_FLUSH_SNAP_M = 0.18;
const OPENING_CENTER_SNAP_M = 0.15;
const OPENING_ALIGN_SNAP_M = 0.15;
const OPENING_DETENT_SNAP_M = 0.045;
const CROSS_WALL_SNAP_DIST_M = 0.55;
const OPENING_GAP_M = 0.03;
const OPENING_END_MARGIN_M = 0.03;

const DOOR_DETENTS = [0.75, 0.80, 0.90, 1.00, 1.20, 1.40, 1.60, 1.80];
const WINDOW_DETENTS = [0.60, 0.80, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00, 2.40];

const COLOR_HOVER = new THREE.Color(0x3a64b0);
const COLOR_SELECT = new THREE.Color(0x4f8cff);
const COLOR_TARGET = new THREE.Color(0x22c55e);
const COLOR_ZERO = new THREE.Color(0x000000);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function snapGrid(v, enabled) {
  return enabled ? Math.round(v / SNAP_STEP_M) * SNAP_STEP_M : v;
}

function shoelaceArea(coords) {
  if (!coords || coords.length < 3) return 0;
  let sum = 0;
  const n = coords.length;
  for (let i = 0; i < n; i++) {
    const [x0, y0] = coords[i];
    const [x1, y1] = coords[(i + 1) % n];
    sum += x0 * y1 - x1 * y0;
  }
  return Math.abs(0.5 * sum);
}

/**
 * Lightweight client-side area estimator for a room polygon when shifting one or two walls.
 * Matches vertices lying on the shifted wall centerline within 4 cm and computes shoelace area.
 */
function estimateRoomAreaAfterWallShifts(coords, shifts) {
  if (!coords || coords.length < 3) return 0;
  const n = coords.length;
  const pts = coords.map((p) => [p[0], p[1]]);
  for (const sh of shifts) {
    if (!sh || Math.abs(sh.delta) < 1e-5) continue;
    const perp = sh.axis === 'H' ? 1 : 0;
    const par = sh.axis === 'H' ? 0 : 1;
    const [s0, s1] = sh.raw_span;
    const c = sh.coord;
    const touched = new Array(n).fill(false);
    for (let i = 0; i < n; i++) {
      const a = coords[i];
      const b = coords[(i + 1) % n];
      if (Math.abs(a[perp] - c) <= 0.045 && Math.abs(b[perp] - c) <= 0.045) {
        const lo = Math.min(a[par], b[par]);
        const hi = Math.max(a[par], b[par]);
        if (Math.min(hi, s1) - Math.max(lo, s0) >= 0.04) {
          touched[i] = true;
          touched[(i + 1) % n] = true;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      if (touched[i]) pts[i][perp] += sh.delta;
    }
  }
  return shoelaceArea(pts);
}

/**
 * Manages smart picking, magnetic snapping with live 3D guides, elastic wall previews,
 * 2-axis corner dragging, balcony resizing, opening jamb resizing, and click-only room/seam selection.
 */
export class InteractionController {
  constructor({
    domElement,
    getCamera,
    getControls,
    onSelectionChange,
    onDragPreview,
    onCommitWallMove,
    onCommitCornerMove,
    onCommitBalconyResize,
    onCommitOpeningMove,
    onCommitOpeningResize,
    onCommitFurnitureMove,
    onNotice,
    onVisualDirty,
  }) {
    this.domElement = domElement;
    this.getCamera = getCamera;
    this.getControls = getControls;
    this.onSelectionChange = onSelectionChange;
    this.onDragPreview = onDragPreview;
    this.onCommitWallMove = onCommitWallMove;
    this.onCommitCornerMove = onCommitCornerMove;
    this.onCommitBalconyResize = onCommitBalconyResize;
    this.onCommitOpeningMove = onCommitOpeningMove;
    this.onCommitOpeningResize = onCommitOpeningResize;
    this.onCommitFurnitureMove = onCommitFurnitureMove || (() => {});
    this.onNotice = onNotice;
    this.onVisualDirty = onVisualDirty || (() => {});

    this.sceneData = null;
    this.furnitureManager = null;
    this.wallGroups = new Map();
    this.openingGroups = new Map();
    this.cornerGroups = new Map();
    this.railingGroups = new Map();
    this.roomMeshes = new Map();
    this.roomLabels = new Map();
    this.seamGroups = new Map();

    this.snapEnabled = true;
    this.respectFixed = false;
    this.busy = false;
    this.enabled = true;

    this.hovered = null;
    this.selected = null;
    this.snapHighlightWallId = null;
    this.drag = null;
    this.pendingClick = null; // For click-only targets (room, seam, background) so OrbitControls stays free!

    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2();
    this.dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    this.guideGroup = new THREE.Group();
    this.dynamicGuideGroup = new THREE.Group();

    // Cached flat pick-target lists & viewport rect (eliminates per-event allocations and layout queries)
    this._pickOpenings = [];
    this._pickCorners = [];
    this._pickWalls = [];
    this._pickRailings = [];
    this._pickSeams = [];
    this._pickRooms = [];
    this._pickFurnitureSolid = [];
    this._pickFurnitureCeiling = [];
    this._pickFurnitureRugs = [];
    this._cachedRect = null;
    this._pendingMove = null;
    this._moveRafId = null;

    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._invalidateRect = () => {
      this._cachedRect = null;
    };

    domElement.addEventListener('pointermove', this._onPointerMove);
    domElement.addEventListener('pointerdown', this._onPointerDown);
    window.addEventListener('pointerup', this._onPointerUp);
    window.addEventListener('resize', this._invalidateRect);
  }

  _cancelPendingMove() {
    if (this._moveRafId !== null) {
      cancelAnimationFrame(this._moveRafId);
      this._moveRafId = null;
    }
    this._pendingMove = null;
  }

  _rebuildPickLists() {
    this._pickOpenings = [];
    for (const og of this.openingGroups.values()) {
      this._pickOpenings.push(og.userData?.pickTarget || og);
    }
    this._pickCorners = [];
    for (const cg of this.cornerGroups.values()) {
      this._pickCorners.push(cg.userData?.pickTarget || cg);
    }
    this._pickWalls = [];
    for (const wg of this.wallGroups.values()) {
      this._pickWalls.push(wg.userData?.mesh || wg);
    }
    this._pickRailings = [];
    for (const rg of this.railingGroups.values()) {
      this._pickRailings.push(rg.userData?.pickTarget || rg);
    }
    this._pickSeams = [];
    for (const sg of this.seamGroups.values()) {
      this._pickSeams.push(sg.userData?.pickTarget || sg);
    }
    this._pickRooms = Array.from(this.roomMeshes.values());
    this._rebuildFurniturePickLists();
  }

  _rebuildFurniturePickLists() {
    this._pickFurnitureSolid = [];
    this._pickFurnitureCeiling = [];
    this._pickFurnitureRugs = [];
    if (!this.furnitureManager || !this.furnitureManager.visible) return;
    const is2D = this.furnitureManager.cameraMode === '2d';
    for (const entry of this.furnitureManager.entries.values()) {
      if (!entry.pickTarget) continue;
      const layer = String(entry.spec?.placement_layer || 'floor');
      if (layer === 'rug') {
        this._pickFurnitureRugs.push(entry.pickTarget);
      } else if (layer === 'ceiling') {
        // Exclude hidden ceiling fixtures in 3D dollhouse cutaway; keep deprioritized in 2D
        if (is2D || entry.mesh3dSlot?.visible) {
          this._pickFurnitureCeiling.push(entry.pickTarget);
        }
      } else {
        this._pickFurnitureSolid.push(entry.pickTarget);
      }
    }
  }

  refreshFurniturePickLists() {
    this._rebuildFurniturePickLists();
    if (this.selected?.kind === 'furniture') {
      const entry = this.furnitureManager?.entries?.get(this.selected.id);
      const isHiddenCeiling =
        entry &&
        String(entry.spec?.placement_layer || 'floor') === 'ceiling' &&
        this.furnitureManager?.cameraMode !== '2d' &&
        !entry.mesh3dSlot?.visible;
      if (!entry || !this.furnitureManager?.visible || isHiddenCeiling) {
        this.selected = null;
        this._refreshHighlights();
        this._emitSelection();
      }
    }
  }

  attachFurniture(furnitureManager) {
    this.furnitureManager = furnitureManager || null;
    this._rebuildFurniturePickLists();
    if (this.selected?.kind === 'furniture' && !this._refExists(this.selected)) {
      this.selected = null;
    }
    this._refreshHighlights();
    this._emitSelection();
  }

  attachScene(sceneData, built, sceneRoot) {
    this.cancelDrag();
    this._cancelPendingMove();
    this._cachedRect = null;
    this.sceneData = sceneData;
    this.wallGroups = built.wallGroups || new Map();
    this.openingGroups = built.openingGroups || new Map();
    this.cornerGroups = built.cornerGroups || new Map();
    this.railingGroups = built.railingGroups || new Map();
    this.roomMeshes = built.roomMeshes || new Map();
    this.roomLabels = built.roomLabels || new Map();
    this.seamGroups = built.seamGroups || new Map();
    this._rebuildPickLists();

    this.hovered = null;
    this.snapHighlightWallId = null;

    for (const grp of [this.guideGroup, this.dynamicGuideGroup]) {
      if (grp.parent) grp.parent.remove(grp);
      this._clearGroup(grp);
      sceneRoot.add(grp);
    }

    if (this.selected && !this._refExists(this.selected)) {
      this.selected = null;
    }
    this._refreshHighlights();
    this._emitSelection();
  }

  _refExists(ref) {
    if (!ref) return false;
    switch (ref.kind) {
      case 'wall':
        return this.wallGroups.has(ref.id);
      case 'opening':
        return this.openingGroups.has(ref.id);
      case 'corner':
        return this.cornerGroups.has(ref.id);
      case 'railing':
        return this.railingGroups.has(ref.id);
      case 'room':
        return this.roomMeshes.has(ref.id);
      case 'seam':
        return this.seamGroups.has(ref.id);
      case 'furniture':
        return Boolean(this.furnitureManager?.entries?.has(ref.id));
      default:
        return false;
    }
  }

  selectByRef(kind, id) {
    const ref = { kind, id };
    if (!this._refExists(ref)) return;
    this.selected = ref;
    this._refreshHighlights();
    this._emitSelection();
  }

  setSnap(enabled) {
    this.snapEnabled = Boolean(enabled);
  }

  setRespectFixed(enabled) {
    this.respectFixed = Boolean(enabled);
  }

  setBusy(flag) {
    this.busy = Boolean(flag);
    this.domElement.style.cursor = this.busy ? 'wait' : 'default';
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    if (!this.enabled) {
      this._cancelPendingMove();
      this.cancelDrag();
      this.hovered = null;
      this.selected = null;
      this.pendingClick = null;
      this._refreshHighlights();
      this.domElement.style.cursor = 'default';
    }
  }

  deselect() {
    this.cancelDrag();
    this.selected = null;
    this._refreshHighlights();
    this._emitSelection();
  }

  cancelDrag() {
    if (!this.drag) return;
    this._restoreDragVisuals();
    this.drag = null;
    this.snapHighlightWallId = null;
    this._clearGroup(this.guideGroup);
    this._clearGroup(this.dynamicGuideGroup);
    const ctrl = this.getControls();
    if (ctrl) ctrl.enabled = true;
    this.domElement.style.cursor = 'default';
    this._refreshHighlights();
    this._emitSelection();
  }

  _clearGroup(grp) {
    while (grp.children.length > 0) {
      const ch = grp.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) {
        if (ch.material.map) ch.material.map.dispose();
        ch.material.dispose();
      }
    }
  }

  _updatePointer(ev) {
    if (!this._cachedRect) {
      this._cachedRect = this.domElement.getBoundingClientRect();
    }
    const rect = this._cachedRect;
    this.pointerNdc.x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    this.pointerNdc.y = -((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
  }

  _pickInteractive(ev) {
    if (!this.sceneData) return null;
    this._updatePointer(ev);
    this.raycaster.setFromCamera(this.pointerNdc, this.getCamera());

    // 1. Selected opening jamb resize handles (highest priority)
    if (this.selected?.kind === 'opening') {
      const og = this.openingGroups.get(this.selected.id);
      if (og && og.userData.handleContainer?.visible) {
        const hHits = this.raycaster.intersectObjects(og.userData.resizeHandles || [], true);
        for (const h of hHits) {
          if (h.object?.userData?.kind === 'opening-handle') {
            return {
              kind: 'opening-handle',
              id: h.object.userData.openingId,
              side: h.object.userData.side,
              point: h.point,
            };
          }
        }
      }
    }

    // 2. Openings (single flat pick volume per door/window)
    const opHits = this.raycaster.intersectObjects(this._pickOpenings, false);
    for (const h of opHits) {
      if (h.object?.userData?.kind === 'opening') {
        return { kind: 'opening', id: h.object.userData.openingId, point: h.point };
      }
    }

    // 3. Wall corners (single flat cylinder pick volume per corner)
    const cornerHits = this.raycaster.intersectObjects(this._pickCorners, false);
    for (const h of cornerHits) {
      if (h.object?.userData?.kind === 'corner') {
        return { kind: 'corner', id: h.object.userData.cornerId, point: h.point };
      }
    }

    // 4. Compare nearest hit among Walls, Balcony Railings, and Solid Furniture so foreground objects win!
    let bestHit = null;
    const consider = (hit, kind, id) => {
      if (!bestHit || hit.distance < bestHit.distance) {
        bestHit = { kind, id, point: hit.point, distance: hit.distance };
      }
    };

    const wallHits = this.raycaster.intersectObjects(this._pickWalls, false);
    for (const h of wallHits) {
      if (h.object?.userData?.kind === 'wall') {
        consider(h, 'wall', h.object.userData.wallId);
        break;
      }
    }

    const railHits = this.raycaster.intersectObjects(this._pickRailings, false);
    for (const h of railHits) {
      if (h.object?.userData?.kind === 'railing') {
        consider(h, 'railing', h.object.userData.railingId);
        break;
      }
    }

    if (this.furnitureManager?.visible && this._pickFurnitureSolid.length > 0) {
      const furnHits = this.raycaster.intersectObjects(this._pickFurnitureSolid, false);
      for (const h of furnHits) {
        if (h.object?.userData?.kind === 'furniture') {
          consider(h, 'furniture', h.object.userData.furnitureKey);
          break;
        }
      }
    }

    // In 3D mode (when Roof is ON), ceiling fixtures compete fairly by camera distance
    const is2DMode = this.furnitureManager?.cameraMode === '2d';
    if (!is2DMode && this.furnitureManager?.visible && this._pickFurnitureCeiling.length > 0) {
      const ceilHits = this.raycaster.intersectObjects(this._pickFurnitureCeiling, false);
      for (const h of ceilHits) {
        if (h.object?.userData?.kind === 'furniture') {
          consider(h, 'furniture', h.object.userData.furnitureKey);
          break;
        }
      }
    }

    if (bestHit) {
      return { kind: bestHit.kind, id: bestHit.id, point: bestHit.point };
    }

    // 5a. In 2D Top-Down mode, check ceiling fixtures AFTER floor/surface furniture so tables/beds underneath win clicks
    if (is2DMode && this.furnitureManager?.visible && this._pickFurnitureCeiling.length > 0) {
      const ceilHits = this.raycaster.intersectObjects(this._pickFurnitureCeiling, false);
      for (const h of ceilHits) {
        if (h.object?.userData?.kind === 'furniture') {
          return { kind: 'furniture', id: h.object.userData.furnitureKey, point: h.point };
        }
      }
    }

    // 5b. Rugs (checked after solid furniture/walls so items resting on rugs always pick first)
    if (this.furnitureManager?.visible && this._pickFurnitureRugs.length > 0) {
      const rugHits = this.raycaster.intersectObjects(this._pickFurnitureRugs, false);
      for (const h of rugHits) {
        if (h.object?.userData?.kind === 'furniture') {
          return { kind: 'furniture', id: h.object.userData.furnitureKey, point: h.point };
        }
      }
    }

    // 6. Open-plan seams (single flat pick strip per seam)
    const seamHits = this.raycaster.intersectObjects(this._pickSeams, false);
    for (const h of seamHits) {
      if (h.object?.userData?.kind === 'seam') {
        return { kind: 'seam', id: h.object.userData.seamId, point: h.point };
      }
    }

    // 7. Room floors (click-only selection)
    const roomHits = this.raycaster.intersectObjects(this._pickRooms, false);
    for (const h of roomHits) {
      if (h.object?.userData?.kind === 'room') {
        return { kind: 'room', id: h.object.userData.roomId, point: h.point };
      }
    }

    return null;
  }

  _rayOnPlane(ev, planeY) {
    this._updatePointer(ev);
    this.dragPlane.set(new THREE.Vector3(0, 1, 0), -planeY);
    this.raycaster.setFromCamera(this.pointerNdc, this.getCamera());
    const hit = new THREE.Vector3();
    return this.raycaster.ray.intersectPlane(this.dragPlane, hit) ? hit : null;
  }

  _getSpec(ref) {
    if (!ref) return null;
    switch (ref.kind) {
      case 'wall':
        return this.wallGroups.get(ref.id)?.userData?.spec || null;
      case 'opening':
        return this.openingGroups.get(ref.id)?.userData?.spec || null;
      case 'corner':
        return this.cornerGroups.get(ref.id)?.userData?.spec || null;
      case 'railing':
        return this.railingGroups.get(ref.id)?.userData?.spec || null;
      case 'room':
        return this.roomMeshes.get(ref.id)?.userData?.spec || null;
      case 'seam':
        return this.seamGroups.get(ref.id)?.userData?.spec || null;
      case 'furniture':
        return this.furnitureManager?.entries?.get(ref.id)?.spec || null;
      default:
        return null;
    }
  }

  _emitSelection() {
    if (!this.selected) {
      this.onSelectionChange(null);
      return;
    }
    this.onSelectionChange({
      kind: this.selected.kind,
      id: this.selected.id,
      spec: this._getSpec(this.selected),
    });
  }

  _setEmissiveList(meshes, color, intensity) {
    for (const mesh of meshes) {
      const m = mesh?.material;
      if (m && m.emissive) {
        m.emissive.copy(color);
        m.emissiveIntensity = intensity;
      }
    }
  }

  _refreshHighlights() {
    const activeCornerWalls = new Set();
    if (this.selected?.kind === 'corner') {
      const cSpec = this._getSpec(this.selected);
      for (const wid of cSpec?.wall_ids || []) activeCornerWalls.add(wid);
    } else if (this.hovered?.kind === 'corner') {
      const cSpec = this._getSpec(this.hovered);
      for (const wid of cSpec?.wall_ids || []) activeCornerWalls.add(wid);
    }

    // Walls
    for (const [id, wg] of this.wallGroups) {
      const mesh = wg.userData.mesh;
      if (this.snapHighlightWallId === id) {
        this._setEmissiveList([mesh], COLOR_TARGET, 0.36);
      } else if ((this.selected?.kind === 'wall' && this.selected.id === id) || (this.selected?.kind === 'corner' && activeCornerWalls.has(id))) {
        this._setEmissiveList([mesh], COLOR_SELECT, 0.30);
      } else if ((this.hovered?.kind === 'wall' && this.hovered.id === id) || (this.hovered?.kind === 'corner' && activeCornerWalls.has(id))) {
        this._setEmissiveList([mesh], COLOR_HOVER, 0.17);
      } else {
        this._setEmissiveList([mesh], COLOR_ZERO, 0.0);
      }
    }

    // Openings & resize handles visibility
    for (const [id, og] of this.openingGroups) {
      const isSel = this.selected?.kind === 'opening' && this.selected.id === id;
      const isHov = this.hovered?.kind === 'opening' && this.hovered.id === id;
      if (isSel) {
        this._setEmissiveList(og.userData.highlightParts || [], COLOR_SELECT, 0.45);
      } else if (isHov) {
        this._setEmissiveList(og.userData.highlightParts || [], COLOR_HOVER, 0.24);
      } else {
        this._setEmissiveList(og.userData.highlightParts || [], COLOR_ZERO, 0.0);
      }
      if (og.userData.handleContainer) {
        og.userData.handleContainer.visible = isSel && Boolean(og.userData.hostWallId);
      }
      for (const h of og.userData.resizeHandles || []) {
        const isHandleHov =
          this.hovered?.kind === 'opening-handle' &&
          this.hovered.id === id &&
          this.hovered.side === h.userData.side;
        const pillMat = h.userData.pill?.material;
        if (pillMat) {
          pillMat.color.setHex(isHandleHov ? 0x7dd3fc : 0x38bdf8);
          pillMat.emissiveIntensity = isHandleHov ? 0.95 : 0.55;
        }
      }
    }

    // Corners (subtle when adjacent wall hovered/selected; bright when corner itself hovered/selected)
    for (const [id, cg] of this.cornerGroups) {
      const cSpec = cg.userData.spec;
      const isSel = this.selected?.kind === 'corner' && this.selected.id === id;
      const isHov = this.hovered?.kind === 'corner' && this.hovered.id === id;
      const wallRelated =
        (this.selected?.kind === 'wall' && cSpec.wall_ids.includes(this.selected.id)) ||
        (this.hovered?.kind === 'wall' && cSpec.wall_ids.includes(this.hovered.id));
      const capMat = cg.userData.cap?.material;
      const rodMat = cg.userData.rod?.material;
      if (capMat && rodMat) {
        if (isSel) {
          capMat.opacity = 0.96;
          rodMat.opacity = 0.72;
          capMat.color.setHex(0x60a5fa);
        } else if (isHov) {
          capMat.opacity = 0.9;
          rodMat.opacity = 0.55;
          capMat.color.setHex(0x38bdf8);
        } else if (wallRelated) {
          capMat.opacity = 0.42;
          rodMat.opacity = 0.22;
          capMat.color.setHex(0x38bdf8);
        } else {
          capMat.opacity = 0.0;
          rodMat.opacity = 0.0;
        }
        cg.userData.cap.visible = capMat.opacity > 0.005;
        cg.userData.rod.visible = rodMat.opacity > 0.005;
      }
    }

    // Balcony railings
    for (const [id, rg] of this.railingGroups) {
      if (this.selected?.kind === 'railing' && this.selected.id === id) {
        this._setEmissiveList(rg.userData.highlightParts || [], COLOR_SELECT, 0.55);
      } else if (this.hovered?.kind === 'railing' && this.hovered.id === id) {
        this._setEmissiveList(rg.userData.highlightParts || [], COLOR_HOVER, 0.30);
      } else {
        this._setEmissiveList(rg.userData.highlightParts || [], COLOR_ZERO, 0.0);
      }
    }

    // Open-plan seams
    for (const [id, sg] of this.seamGroups) {
      const isSel = this.selected?.kind === 'seam' && this.selected.id === id;
      const isHov = this.hovered?.kind === 'seam' && this.hovered.id === id;
      const ribMat = sg.userData.ribbon?.material;
      const lineMat = sg.userData.line?.material;
      if (ribMat && lineMat) {
        if (isSel) {
          ribMat.opacity = 0.45;
          lineMat.color.setHex(0x60a5fa);
          lineMat.opacity = 0.95;
        } else if (isHov) {
          ribMat.opacity = 0.25;
          lineMat.color.setHex(0x38bdf8);
          lineMat.opacity = 0.9;
        } else {
          ribMat.opacity = 0.0;
          lineMat.color.setHex(0x64748b);
          lineMat.opacity = 0.55;
        }
        sg.userData.ribbon.visible = ribMat.opacity > 0.005;
      }
    }

    // Room floors (very subtle highlight when selected)
    for (const [id, rm] of this.roomMeshes) {
      if (this.selected?.kind === 'room' && this.selected.id === id) {
        this._setEmissiveList([rm], COLOR_SELECT, 0.16);
      } else {
        this._setEmissiveList([rm], COLOR_ZERO, 0.0);
      }
    }

    // Furniture outlines
    if (this.furnitureManager) {
      const selKey = this.selected?.kind === 'furniture' ? this.selected.id : null;
      const hovKey = this.hovered?.kind === 'furniture' ? this.hovered.id : null;
      this.furnitureManager.setHighlightState(selKey, hovKey);
    }

    this.onVisualDirty(false);
  }

  // --- Guide & Laser Helpers ---
  _addDashedLaser(p0, p1, yElev, colorHex = 0x22c55e) {
    const pts = [new THREE.Vector3(p0[0], yElev, -p0[1]), new THREE.Vector3(p1[0], yElev, -p1[1])];
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineDashedMaterial({
      color: colorHex,
      dashSize: 0.22,
      gapSize: 0.12,
      transparent: true,
      opacity: 0.95,
    });
    const line = new THREE.Line(geo, mat);
    line.computeLineDistances();
    this.dynamicGuideGroup.add(line);
  }

  _addFloatingBadge(text, fpX, fpY, yElev, style = {}) {
    const sprite = makeFloatingBadgeSprite(text, style);
    sprite.position.set(fpX, yElev, -fpY);
    this.dynamicGuideGroup.add(sprite);
  }

  _showWallSlideGuide(wall) {
    this._clearGroup(this.guideGroup);
    const [minD, maxD] = wall.drag_bounds;
    const midX = 0.5 * (wall.p0[0] + wall.p1[0]);
    const midY = 0.5 * (wall.p0[1] + wall.p1[1]);
    const [sx, sy] = wall.slide_axis;
    const yElev = wall.height + 0.06;

    const a = new THREE.Vector3(midX + sx * minD, yElev, -(midY + sy * minD));
    const b = new THREE.Vector3(midX + sx * maxD, yElev, -(midY + sy * maxD));
    this.guideGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([a, b]),
        new THREE.LineBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.75 })
      )
    );
    const capGeo = new THREE.SphereGeometry(0.065, 10, 10);
    const capMat = new THREE.MeshBasicMaterial({ color: 0x60a5fa });
    for (const pt of [a, b]) {
      const s = new THREE.Mesh(capGeo, capMat);
      s.position.copy(pt);
      this.guideGroup.add(s);
    }
  }

  // --- Elastic Wall & Live Room Area Helpers ---
  _collectConnectedElasticWalls(movingWall) {
    const items = [];
    const [s0, s1] = movingWall.raw_span;
    const c0 = movingWall.coord;
    for (const pw of this.sceneData.walls || []) {
      if (pw.id === movingWall.id || pw.axis === movingWall.axis) continue;
      if (pw.coord < s0 - 0.08 || pw.coord > s1 + 0.08) continue;
      const [pLo, pHi] = pw.raw_span;
      const atLo = Math.abs(pLo - c0) <= 0.08;
      const atHi = Math.abs(pHi - c0) <= 0.08;
      if (!atLo && !atHi) continue;
      const wg = this.wallGroups.get(pw.id);
      if (!wg) continue;
      // Determine whether p0 or p1 is the touching end along pw's tangent
      const perpIdx = movingWall.axis === 'H' ? 1 : 0;
      const p0Touches = Math.abs(pw.p0[perpIdx] - c0) <= 0.25;
      const p1Touches = Math.abs(pw.p1[perpIdx] - c0) <= 0.25;
      if (!p0Touches && !p1Touches) continue;
      items.push({
        wall: pw,
        group: wg,
        origPos: wg.position.clone(),
        origScaleX: wg.scale.x,
        p0Touches,
        hasOpenings: (pw.openings || []).length > 0,
      });
    }
    return items;
  }

  _applyElasticWalls(elasticItems, movingWall, delta) {
    const [sx, sy] = movingWall.slide_axis;
    for (const item of elasticItems) {
      const pw = item.wall;
      const [ux, uy] = pw.tangent;
      // Signed projection of wall shift onto pw's tangent direction
      const proj = sx * ux + sy * uy;
      const L = pw.length;
      if (L < 0.05) continue;

      if (!item.hasOpenings) {
        if (item.p0Touches) {
          // Move p0 along tangent by `proj * delta`, shortening length by `-proj * delta`
          const newLen = Math.max(0.05, L - proj * delta);
          item.group.scale.x = newLen / L;
          item.group.position.set(
            item.origPos.x + sx * delta,
            item.origPos.y,
            item.origPos.z - sy * delta
          );
        } else {
          // p1 moves along tangent by `proj * delta`, keeping p0 fixed
          const newLen = Math.max(0.05, L + proj * delta);
          item.group.scale.x = newLen / L;
        }
      } else if (Math.abs(delta) > 0.01) {
        // Wall has openings: draw a clean elastic bridge cap so there's never a visual gap!
        const endPt = item.p0Touches ? pw.p0 : pw.p1;
        const movingAway = item.p0Touches ? proj * delta < 0 : proj * delta > 0;
        if (movingAway) {
          const bridgeLen = Math.abs(delta);
          const midX = endPt[0] + 0.5 * sx * delta;
          const midY = endPt[1] + 0.5 * sy * delta;
          const mat = new THREE.MeshStandardMaterial({
            color: pw.is_external ? 0xd9dde4 : 0xf1f3f7,
            transparent: true,
            opacity: 0.72,
            roughness: 0.8,
          });
          const bx = pw.axis === 'H' ? bridgeLen : pw.thickness;
          const bz = pw.axis === 'H' ? pw.thickness : bridgeLen;
          const cap = new THREE.Mesh(new THREE.BoxGeometry(bx, pw.height, bz), mat);
          cap.position.set(midX, 0.5 * pw.height, -midY);
          this.dynamicGuideGroup.add(cap);
        }
      }
    }
  }

  _updateLiveRoomLabels(roomIds, wallShifts) {
    const seen = new Set();
    for (const rid of roomIds) {
      if (seen.has(rid)) continue;
      seen.add(rid);
      const rm = this.roomMeshes.get(rid);
      const sprite = this.roomLabels.get(rid);
      if (!rm || !sprite) continue;
      const spec = rm.userData.spec;
      const liveArea = estimateRoomAreaAfterWallShifts(spec.coords, wallShifts);
      if (liveArea > 0.1) {
        updateRoomLabelSprite(sprite, spec.display_name, liveArea);
      }
    }
  }

  _restoreLiveRoomLabels(roomIds) {
    for (const rid of roomIds || []) {
      const rm = this.roomMeshes.get(rid);
      const sprite = this.roomLabels.get(rid);
      if (rm && sprite) {
        updateRoomLabelSprite(sprite, rm.userData.spec.display_name, rm.userData.spec.area_sqm);
      }
    }
  }

  // --- Smart Magnetic Snap Solvers ---
  _solveWallSnap(wall, rawDelta, bypassSnap) {
    const [minD, maxD] = wall.drag_bounds || [0, 0];
    if (!this.snapEnabled || bypassSnap) {
      return { delta: clamp(rawDelta, minD, maxD), snapHit: null };
    }

    // 1. Magnetic Flush Snap to collinear parallel walls
    let bestTarget = null;
    let bestDist = WALL_FLUSH_SNAP_M;
    for (const st of wall.snap_targets || []) {
      if (st.delta < minD - 0.015 || st.delta > maxD + 0.015) continue;
      const dist = Math.abs(rawDelta - st.delta);
      if (dist <= bestDist) {
        bestDist = dist;
        bestTarget = st;
      }
    }
    if (bestTarget) {
      return {
        delta: clamp(bestTarget.delta, minD, maxD),
        snapHit: bestTarget,
      };
    }

    // 2. Clean 0.05 m grid snap
    return {
      delta: clamp(snapGrid(rawDelta, true), minD, maxD),
      snapHit: null,
    };
  }

  _drawFlushLaserForWall(wall, delta, snapHit) {
    if (!snapHit) return;
    const [sx, sy] = wall.slide_axis;
    const curP0 = [wall.p0[0] + sx * delta, wall.p0[1] + sy * delta];
    const curP1 = [wall.p1[0] + sx * delta, wall.p1[1] + sy * delta];
    const refP0 = snapHit.ref_p0;
    const refP1 = snapHit.ref_p1;
    const allPts = [curP0, curP1, refP0, refP1];
    const parIdx = wall.axis === 'H' ? 0 : 1;
    let minP = allPts[0];
    let maxP = allPts[0];
    for (const pt of allPts) {
      if (pt[parIdx] < minP[parIdx]) minP = pt;
      if (pt[parIdx] > maxP[parIdx]) maxP = pt;
    }
    this._addDashedLaser(minP, maxP, wall.height + 0.09, 0x22c55e);
  }

  _restoreDragVisuals() {
    if (!this.drag) return;
    const d = this.drag;
    if (d.kind === 'wall') {
      const wg = this.wallGroups.get(d.id);
      if (wg) wg.position.copy(d.origWallPos);
      for (const item of d.hostedOpenings) item.group.position.copy(item.origPos);
      for (const el of d.elasticWalls) {
        el.group.position.copy(el.origPos);
        el.group.scale.x = el.origScaleX;
      }
      this._restoreLiveRoomLabels(d.affectedRoomIds);
    } else if (d.kind === 'corner') {
      if (d.wallVGroup) d.wallVGroup.position.copy(d.origVPos);
      if (d.wallHGroup) d.wallHGroup.position.copy(d.origHPos);
      if (d.cornerGroup) d.cornerGroup.position.copy(d.origCornerPos);
      for (const item of d.hostedOpenings) item.group.position.copy(item.origPos);
      this._restoreLiveRoomLabels(d.affectedRoomIds);
    } else if (d.kind === 'railing') {
      const rg = this.railingGroups.get(d.id);
      if (rg) rg.position.copy(d.origPos);
    } else if (d.kind === 'opening') {
      const og = this.openingGroups.get(d.id);
      if (og) {
        og.position.copy(d.origPos);
        og.rotation.y = d.origRotY;
      }
    } else if (d.kind === 'opening-resize') {
      const og = this.openingGroups.get(d.id);
      if (og) {
        og.position.copy(d.origPos);
        og.scale.x = 1;
      }
    } else if (d.kind === 'furniture') {
      const fg = this.furnitureManager?.furnitureGroups?.get(d.id);
      if (fg) fg.position.copy(d.origPos);
      for (const ch of d.surfaceChildren || []) {
        ch.group.position.copy(ch.origPos);
      }
    }
  }

  _onPointerDown(ev) {
    if (!this.enabled || this.busy || ev.button !== 0) return;
    this._cachedRect = this.domElement.getBoundingClientRect();
    const hit = this._pickInteractive(ev);

    // Click-only targets (room floor, open-plan seam, empty background) MUST NOT hijack OrbitControls!
    if (!hit || hit.kind === 'room' || hit.kind === 'seam') {
      this.pendingClick = {
        hit,
        downX: ev.clientX,
        downY: ev.clientY,
      };
      return;
    }

    this.pendingClick = null;

    // Opening jamb resize drag
    if (hit.kind === 'opening-handle') {
      const og = this.openingGroups.get(hit.id);
      const spec = og?.userData?.spec;
      const hostWall = this.sceneData.walls.find((w) => w.id === spec?.host_wall_id);
      if (!spec || !hostWall) return;
      if (this.respectFixed && spec.is_fixed) {
        this.onNotice(`${spec.id} is locked (is_fixed=true).`, 'error');
        return;
      }
      const planeY = Math.max(0.2, hit.point.y);
      const startPt = this._rayOnPlane(ev, planeY);
      if (!startPt) return;

      // Compute local free [freeLo, freeHi] on host wall around this opening
      const origStart = spec.local_offset;
      const origEnd = spec.local_offset + spec.width;
      let freeLo = OPENING_END_MARGIN_M;
      let freeHi = hostWall.length - OPENING_END_MARGIN_M;
      for (const sib of hostWall.openings || []) {
        if (sib.id === spec.id) continue;
        if (sib.local_offset + sib.width <= origStart + 0.02) {
          freeLo = Math.max(freeLo, sib.local_offset + sib.width + OPENING_GAP_M);
        } else if (sib.local_offset >= origEnd - 0.02) {
          freeHi = Math.min(freeHi, sib.local_offset - OPENING_GAP_M);
        }
      }

      this.drag = {
        kind: 'opening-resize',
        id: spec.id,
        side: hit.side,
        anchor: hit.side === 'left' ? 'right' : 'left',
        spec,
        hostWall,
        planeY,
        origPos: og.position.clone(),
        origStart,
        origEnd,
        origWidth: spec.width,
        freeLo,
        freeHi,
        newWidth: spec.width,
        moved: false,
      };
      const ctrl = this.getControls();
      if (ctrl) ctrl.enabled = false;
      this.domElement.style.cursor = 'ew-resize';
      return;
    }

    this.selected = { kind: hit.kind, id: hit.id };
    this._refreshHighlights();
    this._emitSelection();

    const spec = this._getSpec(this.selected);
    if (!spec) return;

    if (this.respectFixed && spec.is_fixed) {
      this.onNotice(`${spec.id} is locked (is_fixed=true). Uncheck "Lock Fixed" to edit.`, 'error');
      return;
    }

    if (hit.kind === 'wall') {
      const [minD, maxD] = spec.drag_bounds || [0, 0];
      if (Math.abs(minD) < 1e-4 && Math.abs(maxD) < 1e-4) {
        this.onNotice(`${spec.id} cannot slide further without colliding with neighboring rooms or openings.`, 'error');
        return;
      }
      const planeY = Math.max(0.05, hit.point.y);
      const startPt = this._rayOnPlane(ev, planeY);
      if (!startPt) return;

      const wg = this.wallGroups.get(hit.id);
      const hostedOpenings = [];
      for (const op of spec.openings || []) {
        const og = this.openingGroups.get(op.id);
        if (og) hostedOpenings.push({ group: og, origPos: og.position.clone() });
      }
      const elasticWalls = this._collectConnectedElasticWalls(spec);

      this.drag = {
        kind: 'wall',
        id: hit.id,
        spec,
        planeY,
        startFp: threeToFp(startPt),
        origWallPos: wg.position.clone(),
        hostedOpenings,
        elasticWalls,
        affectedRoomIds: [...(spec.adjacent_rooms || [])],
        currentDelta: 0,
        moved: false,
      };
      this._showWallSlideGuide(spec);
      const ctrl = this.getControls();
      if (ctrl) ctrl.enabled = false;
      this.domElement.style.cursor = 'grabbing';
    } else if (hit.kind === 'corner') {
      const [minX, maxX] = spec.drag_bounds_x || [0, 0];
      const [minY, maxY] = spec.drag_bounds_y || [0, 0];
      if (Math.abs(minX) < 1e-4 && Math.abs(maxX) < 1e-4 && Math.abs(minY) < 1e-4 && Math.abs(maxY) < 1e-4) {
        this.onNotice('This corner cannot move further in either direction.', 'error');
        return;
      }
      const planeY = Math.max(0.05, hit.point.y);
      const startPt = this._rayOnPlane(ev, planeY);
      if (!startPt) return;

      const cg = this.cornerGroups.get(hit.id);
      const wallV = this.sceneData.walls.find((w) => w.id === spec.wall_v_id);
      const wallH = this.sceneData.walls.find((w) => w.id === spec.wall_h_id);
      const wallVGroup = this.wallGroups.get(spec.wall_v_id);
      const wallHGroup = this.wallGroups.get(spec.wall_h_id);
      const hostedOpenings = [];
      for (const [w, axis] of [[wallV, 'V'], [wallH, 'H']]) {
        for (const op of w?.openings || []) {
          const og = this.openingGroups.get(op.id);
          if (og) hostedOpenings.push({ group: og, origPos: og.position.clone(), axis });
        }
      }
      const affectedRoomIds = Array.from(
        new Set([...(wallV?.adjacent_rooms || []), ...(wallH?.adjacent_rooms || [])])
      );

      this.drag = {
        kind: 'corner',
        id: hit.id,
        spec,
        wallV,
        wallH,
        wallVGroup,
        wallHGroup,
        cornerGroup: cg,
        origVPos: wallVGroup ? wallVGroup.position.clone() : null,
        origHPos: wallHGroup ? wallHGroup.position.clone() : null,
        origCornerPos: cg.position.clone(),
        hostedOpenings,
        affectedRoomIds,
        planeY,
        startFp: threeToFp(startPt),
        dx: 0,
        dy: 0,
        moved: false,
      };
      const ctrl = this.getControls();
      if (ctrl) ctrl.enabled = false;
      this.domElement.style.cursor = 'move';
    } else if (hit.kind === 'railing') {
      const [minD, maxD] = spec.drag_bounds || [0, 0];
      if (Math.abs(minD) < 1e-4 && Math.abs(maxD) < 1e-4) {
        this.onNotice('This balcony edge cannot move further.', 'error');
        return;
      }
      const planeY = Math.max(0.1, hit.point.y);
      const startPt = this._rayOnPlane(ev, planeY);
      if (!startPt) return;
      const rg = this.railingGroups.get(hit.id);

      this.drag = {
        kind: 'railing',
        id: hit.id,
        spec,
        planeY,
        startFp: threeToFp(startPt),
        origPos: rg.position.clone(),
        currentDelta: 0,
        moved: false,
      };
      const ctrl = this.getControls();
      if (ctrl) ctrl.enabled = false;
      this.domElement.style.cursor = 'grabbing';
    } else if (hit.kind === 'furniture') {
      const entry = this.furnitureManager?.entries?.get(hit.id);
      if (!entry) return;
      const wpos = spec.world_position_m || [0, 0, 0];
      const planeY = Math.max(0.02, entry.group.position.y + 0.15);
      const startPt = this._rayOnPlane(ev, planeY);
      if (!startPt) return;

      // Collect transitive `on_surface` descendants in the same room so lamps/vases ride along during drag
      const surfaceChildren = [];
      const visited = new Set([spec.instance_id]);
      const frontier = [spec.instance_id];
      while (frontier.length > 0) {
        const curParent = frontier.shift();
        for (const cand of this.furnitureManager.entries.values()) {
          const cs = cand.spec;
          if (!cs || cs.room_id !== spec.room_id) continue;
          if (cs.on_instance_id !== curParent || visited.has(cs.instance_id)) continue;
          visited.add(cs.instance_id);
          surfaceChildren.push({ group: cand.group, origPos: cand.group.position.clone() });
          frontier.push(cs.instance_id);
        }
      }

      this.drag = {
        kind: 'furniture',
        id: hit.id,
        spec,
        planeY,
        startFp: threeToFp(startPt),
        origPos: entry.group.position.clone(),
        surfaceChildren,
        origWorldX: Number(wpos[0]),
        origWorldY: Number(wpos[1]),
        newWorldX: Number(wpos[0]),
        newWorldY: Number(wpos[1]),
        moved: false,
      };
      const ctrl = this.getControls();
      if (ctrl) ctrl.enabled = false;
      this.domElement.style.cursor = 'grabbing';
    } else if (hit.kind === 'opening') {
      const planeY = Math.max(0.1, hit.point.y);
      const startPt = this._rayOnPlane(ev, planeY);
      if (!startPt) return;
      const og = this.openingGroups.get(hit.id);

      this.drag = {
        kind: 'opening',
        id: hit.id,
        spec,
        planeY,
        origPos: og.position.clone(),
        origRotY: og.rotation.y,
        origWallId: spec.host_wall_id,
        origOffset: spec.local_offset,
        targetWallId: spec.host_wall_id,
        targetOffset: spec.local_offset,
        moved: false,
      };
      const ctrl = this.getControls();
      if (ctrl) ctrl.enabled = false;
      this.domElement.style.cursor = 'grabbing';
    }
  }

  _findValidOpeningOffset(wall, desiredOffset, openingId, width) {
    const wlen = wall.length;
    const margin = Math.min(OPENING_END_MARGIN_M, Math.max(0.01, 0.5 * (wlen - width)));
    if (width > wlen - 0.02) return null;

    const minOff = margin;
    const maxOff = wlen - width - margin;
    const siblings = (wall.openings || [])
      .filter((o) => o.id !== openingId)
      .sort((a, b) => a.local_offset - b.local_offset);

    const intervals = [];
    let cur = minOff;
    for (const s of siblings) {
      const hi = s.local_offset - OPENING_GAP_M - width;
      if (hi >= cur) intervals.push([cur, hi]);
      cur = Math.max(cur, s.local_offset + s.width + OPENING_GAP_M);
    }
    if (maxOff >= cur) intervals.push([cur, maxOff]);
    if (intervals.length === 0) return null;

    let bestOff = null;
    let bestDist = Infinity;
    for (const [lo, hi] of intervals) {
      const cand = clamp(desiredOffset, lo, hi);
      const d = Math.abs(cand - desiredOffset);
      if (d < bestDist) {
        bestDist = d;
        bestOff = cand;
      }
    }
    return bestOff;
  }

  _updateOpeningDrag(fpPt, bypassSnap) {
    const d = this.drag;
    const op = d.spec;
    const W = op.width;
    const walls = this.sceneData.walls || [];
    this._clearGroup(this.dynamicGuideGroup);

    const evalWall = (wall) => {
      const [x0, y0] = wall.p0;
      const [ux, uy] = wall.tangent;
      const wlen = wall.length;
      const dx = fpPt.x - x0;
      const dy = fpPt.y - y0;
      const tCenterRaw = dx * ux + dy * uy;
      const tClamped = clamp(tCenterRaw, 0, wlen);
      const projX = x0 + tClamped * ux;
      const projY = y0 + tClamped * uy;
      const dist = Math.hypot(fpPt.x - projX, fpPt.y - projY);

      let desiredOff = tCenterRaw - 0.5 * W;
      let snapLabel = null;
      let alignLine = null;

      if (this.snapEnabled && !bypassSnap) {
        // 1. Wall Center Magnetic Snap
        const midOff = 0.5 * (wlen - W);
        if (Math.abs(desiredOff - midOff) <= OPENING_CENTER_SNAP_M) {
          desiredOff = midOff;
          snapLabel = 'Centered ✓';
        } else {
          // 2. Cross-Room Alignment with openings on parallel walls
          let bestAlignDist = OPENING_ALIGN_SNAP_M;
          let bestAlignOff = null;
          let bestOtherCenter = null;
          for (const ow of walls) {
            if (ow.id === wall.id || ow.axis !== wall.axis) continue;
            if (Math.abs(ow.coord - wall.coord) > 9.0) continue;
            for (const other of ow.openings || []) {
              if (other.id === op.id) continue;
              const [ox, oy] = other.world_center;
              const tAlign = (ox - x0) * ux + (oy - y0) * uy;
              const offAlign = tAlign - 0.5 * W;
              const dAlign = Math.abs(desiredOff - offAlign);
              if (dAlign <= bestAlignDist) {
                bestAlignDist = dAlign;
                bestAlignOff = offAlign;
                bestOtherCenter = [ox, oy];
              }
            }
          }
          if (bestAlignOff !== null) {
            desiredOff = bestAlignOff;
            snapLabel = 'Aligned ✓';
            alignLine = bestOtherCenter;
          } else {
            desiredOff = snapGrid(desiredOff, true);
          }
        }
      }

      const validOff = this._findValidOpeningOffset(wall, desiredOff, op.id, W);
      if (validOff === null) return null;
      const snapKept = snapLabel && Math.abs(validOff - desiredOff) < 0.015;
      return {
        wall,
        dist,
        offset: validOff,
        snapLabel: snapKept ? snapLabel : null,
        alignLine: snapKept ? alignLine : null,
      };
    };

    const hostWall = walls.find((w) => w.id === d.origWallId) || null;
    const hostCand = hostWall ? evalWall(hostWall) : null;

    let bestOther = null;
    for (const w of walls) {
      if (w.id === d.origWallId) continue;
      const cand = evalWall(w);
      if (!cand) continue;
      if (cand.dist <= CROSS_WALL_SNAP_DIST_M && (!bestOther || cand.dist < bestOther.dist)) {
        bestOther = cand;
      }
    }

    let chosen = hostCand;
    if (bestOther && (!hostCand || bestOther.dist + 0.12 < hostCand.dist)) {
      chosen = bestOther;
    }
    if (!chosen) return;

    const w = chosen.wall;
    const [x0, y0] = w.p0;
    const [ux, uy] = w.tangent;
    const cx = x0 + (chosen.offset + 0.5 * W) * ux;
    const cy = y0 + (chosen.offset + 0.5 * W) * uy;

    const og = this.openingGroups.get(d.id);
    if (og) {
      og.position.set(cx, 0, -cy);
      og.rotation.y = Math.atan2(uy, ux);
    }

    // Visual alignment guides & badges
    if (chosen.snapLabel === 'Centered ✓') {
      const [nx, ny] = w.normal;
      this._addDashedLaser(
        [cx - 0.55 * nx, cy - 0.55 * ny],
        [cx + 0.55 * nx, cy + 0.55 * ny],
        w.height + 0.08,
        0x38bdf8
      );
      this._addFloatingBadge('Centered ✓', cx, cy, w.height + 0.36, { borderColor: '#38bdf8' });
    } else if (chosen.snapLabel === 'Aligned ✓' && chosen.alignLine) {
      this._addDashedLaser([cx, cy], chosen.alignLine, Math.max(op.sill_z + 0.5 * op.height, 1.1), 0x22c55e);
      this._addFloatingBadge('Aligned ✓', cx, cy, w.height + 0.36, { borderColor: '#22c55e' });
    }

    d.targetWallId = w.id;
    d.targetOffset = chosen.offset;
    d.moved = w.id !== d.origWallId || Math.abs(chosen.offset - d.origOffset) > 0.005;

    const newSnapId = w.id !== d.origWallId ? w.id : null;
    if (newSnapId !== this.snapHighlightWallId) {
      this.snapHighlightWallId = newSnapId;
      this._refreshHighlights();
    }

    this.onDragPreview({
      kind: 'opening',
      id: d.id,
      spec: op,
      targetWallId: w.id,
      transferred: w.id !== d.origWallId,
      offset: chosen.offset,
      delta: chosen.offset - d.origOffset,
      snapLabel: chosen.snapLabel,
    });
  }

  _updateOpeningResizeDrag(fpPt, bypassSnap) {
    const d = this.drag;
    const w = d.hostWall;
    const op = d.spec;
    const [x0, y0] = w.p0;
    const [ux, uy] = w.tangent;
    const tPointer = (fpPt.x - x0) * ux + (fpPt.y - y0) * uy;

    const isWin = op.type === 'window';
    const minW = isWin ? 0.50 : 0.65;
    const maxW = isWin ? 3.60 : 2.40;
    const detents = isWin ? WINDOW_DETENTS : DOOR_DETENTS;

    let rawWidth;
    let maxAvail;
    if (d.side === 'right') {
      rawWidth = tPointer - d.origStart;
      maxAvail = Math.min(maxW, d.freeHi - d.origStart);
    } else {
      rawWidth = d.origEnd - tPointer;
      maxAvail = Math.min(maxW, d.origEnd - d.freeLo);
    }
    rawWidth = clamp(rawWidth, minW, Math.max(minW, maxAvail));

    let width = rawWidth;
    let snapLabel = null;
    if (this.snapEnabled && !bypassSnap) {
      let bestDetent = null;
      let bestDist = OPENING_DETENT_SNAP_M;
      for (const det of detents) {
        if (det > maxAvail + 1e-4) continue;
        const dd = Math.abs(rawWidth - det);
        if (dd <= bestDist) {
          bestDist = dd;
          bestDetent = det;
        }
      }
      if (bestDetent !== null) {
        width = bestDetent;
        snapLabel = `${width.toFixed(2)} m · Standard`;
      } else {
        width = clamp(snapGrid(rawWidth, true), minW, Math.max(minW, maxAvail));
      }
    }

    const newStart = d.side === 'right' ? d.origStart : d.origEnd - width;
    const newCenterT = newStart + 0.5 * width;
    const cx = x0 + newCenterT * ux;
    const cy = y0 + newCenterT * uy;

    const og = this.openingGroups.get(d.id);
    if (og) {
      og.position.set(cx, 0, -cy);
      og.scale.x = width / Math.max(d.origWidth, 0.1);
    }

    this._clearGroup(this.dynamicGuideGroup);
    this._addFloatingBadge(
      snapLabel || `${width.toFixed(2)} m`,
      cx,
      cy,
      w.height + 0.34,
      { borderColor: snapLabel ? '#22c55e' : '#38bdf8' }
    );

    d.newWidth = width;
    d.moved = Math.abs(width - d.origWidth) > 0.008;

    this.onDragPreview({
      kind: 'opening',
      id: d.id,
      spec: op,
      resizing: true,
      width,
      offset: newStart,
      delta: width - d.origWidth,
      snapLabel,
    });
  }

  _onPointerMove(ev) {
    if (!this.enabled || this.busy) return;
    // Skip hover raycasting while OrbitControls owns an active mouse drag (orbit / pan / zoom)!
    if (!this.drag && ev.buttons !== 0) return;
    this._pendingMove = {
      clientX: ev.clientX,
      clientY: ev.clientY,
      altKey: Boolean(ev.altKey),
      buttons: ev.buttons || 0,
    };
    if (this._moveRafId === null) {
      this._moveRafId = requestAnimationFrame(() => {
        this._moveRafId = null;
        const latest = this._pendingMove;
        this._pendingMove = null;
        if (latest) this._processPointerMove(latest);
      });
    }
  }

  _processPointerMove(ev) {
    if (!this.enabled || this.busy) return;
    const bypassSnap = Boolean(ev.altKey);

    if (this.drag) {
      const pt = this._rayOnPlane(ev, this.drag.planeY);
      if (!pt) return;
      const fpPt = threeToFp(pt);

      if (this.drag.kind === 'wall') {
        const d = this.drag;
        const [sx, sy] = d.spec.slide_axis;
        const rawDelta = (fpPt.x - d.startFp.x) * sx + (fpPt.y - d.startFp.y) * sy;
        const { delta, snapHit } = this._solveWallSnap(d.spec, rawDelta, bypassSnap);

        const moveX = sx * delta;
        const moveZ = -(sy * delta);
        const wg = this.wallGroups.get(d.id);
        if (wg) {
          wg.position.set(d.origWallPos.x + moveX, d.origWallPos.y, d.origWallPos.z + moveZ);
        }
        for (const item of d.hostedOpenings) {
          item.group.position.set(item.origPos.x + moveX, item.origPos.y, item.origPos.z + moveZ);
        }

        this._clearGroup(this.dynamicGuideGroup);
        this._applyElasticWalls(d.elasticWalls, d.spec, delta);
        this._updateLiveRoomLabels(d.affectedRoomIds, [
          { axis: d.spec.axis, coord: d.spec.coord, raw_span: d.spec.raw_span, delta },
        ]);

        const midX = 0.5 * (d.spec.p0[0] + d.spec.p1[0]) + moveX;
        const midY = 0.5 * (d.spec.p0[1] + d.spec.p1[1]) + sy * delta;
        if (snapHit) {
          this._drawFlushLaserForWall(d.spec, delta, snapHit);
          this._addFloatingBadge('Flush ✓', midX, midY, d.spec.height + 0.36, { borderColor: '#22c55e' });
        } else if (Math.abs(delta) > 0.005) {
          const sign = delta >= 0 ? '+' : '';
          this._addFloatingBadge(`${sign}${delta.toFixed(2)} m`, midX, midY, d.spec.height + 0.34, {
            borderColor: bypassSnap ? '#f59e0b' : '#4f8cff',
          });
        }

        d.currentDelta = delta;
        d.moved = Math.abs(delta) > 0.004;
        this.onDragPreview({
          kind: 'wall',
          id: d.id,
          spec: d.spec,
          delta,
          snapLabel: snapHit ? 'Flush ✓' : bypassSnap ? 'Free' : null,
          clamped: Math.abs(rawDelta - delta) > 0.06,
        });
      } else if (this.drag.kind === 'corner') {
        const d = this.drag;
        const rawDx = fpPt.x - d.startFp.x;
        const rawDy = fpPt.y - d.startFp.y;
        const resX = d.wallV ? this._solveWallSnap(d.wallV, rawDx, bypassSnap) : { delta: 0, snapHit: null };
        const resY = d.wallH ? this._solveWallSnap(d.wallH, rawDy, bypassSnap) : { delta: 0, snapHit: null };
        const dx = resX.delta;
        const dy = resY.delta;

        if (d.wallVGroup) {
          d.wallVGroup.position.set(d.origVPos.x + dx, d.origVPos.y, d.origVPos.z);
        }
        if (d.wallHGroup) {
          d.wallHGroup.position.set(d.origHPos.x, d.origHPos.y, d.origHPos.z - dy);
        }
        if (d.cornerGroup) {
          d.cornerGroup.position.set(d.origCornerPos.x + dx, d.origCornerPos.y, d.origCornerPos.z - dy);
        }
        for (const item of d.hostedOpenings) {
          if (item.axis === 'V') {
            item.group.position.set(item.origPos.x + dx, item.origPos.y, item.origPos.z);
          } else {
            item.group.position.set(item.origPos.x, item.origPos.y, item.origPos.z - dy);
          }
        }

        this._clearGroup(this.dynamicGuideGroup);
        const wallShifts = [];
        if (d.wallV) wallShifts.push({ axis: 'V', coord: d.wallV.coord, raw_span: d.wallV.raw_span, delta: dx });
        if (d.wallH) wallShifts.push({ axis: 'H', coord: d.wallH.coord, raw_span: d.wallH.raw_span, delta: dy });
        this._updateLiveRoomLabels(d.affectedRoomIds, wallShifts);

        if (resX.snapHit && d.wallV) this._drawFlushLaserForWall(d.wallV, dx, resX.snapHit);
        if (resY.snapHit && d.wallH) this._drawFlushLaserForWall(d.wallH, dy, resY.snapHit);

        const cx = d.spec.pos[0] + dx;
        const cy = d.spec.pos[1] + dy;
        const wallH = this.sceneData.config?.wall_height_m ?? 2.8;
        const badgeText =
          resX.snapHit && resY.snapHit
            ? 'Flush X & Y ✓'
            : resX.snapHit || resY.snapHit
              ? 'Flush ✓'
              : `${dx >= 0 ? '+' : ''}${dx.toFixed(2)}, ${dy >= 0 ? '+' : ''}${dy.toFixed(2)}m`;
        this._addFloatingBadge(badgeText, cx, cy, wallH + 0.42, {
          borderColor: resX.snapHit || resY.snapHit ? '#22c55e' : '#38bdf8',
        });

        d.dx = dx;
        d.dy = dy;
        d.moved = Math.abs(dx) > 0.004 || Math.abs(dy) > 0.004;
        this.onDragPreview({
          kind: 'corner',
          id: d.id,
          spec: d.spec,
          dx,
          dy,
          snapLabel: resX.snapHit || resY.snapHit ? 'Flush ✓' : null,
        });
      } else if (this.drag.kind === 'railing') {
        const d = this.drag;
        const [sx, sy] = d.spec.slide_axis;
        const [minD, maxD] = d.spec.drag_bounds || [0, 0];
        const rawDelta = (fpPt.x - d.startFp.x) * sx + (fpPt.y - d.startFp.y) * sy;
        let delta = clamp(
          this.snapEnabled && !bypassSnap ? snapGrid(rawDelta, true) : rawDelta,
          minD,
          maxD
        );
        let snapHit = null;
        if (this.snapEnabled && !bypassSnap) {
          for (const ow of this.sceneData.walls || []) {
            if (!ow.is_external || ow.axis !== d.spec.axis) continue;
            const targetD = ow.coord - d.spec.coord;
            if (targetD < minD - 0.015 || targetD > maxD + 0.015) continue;
            if (Math.abs(rawDelta - targetD) <= WALL_FLUSH_SNAP_M) {
              delta = clamp(targetD, minD, maxD);
              snapHit = ow;
              break;
            }
          }
        }

        const rg = this.railingGroups.get(d.id);
        if (rg) {
          rg.position.set(d.origPos.x + sx * delta, d.origPos.y, d.origPos.z - sy * delta);
        }
        this._clearGroup(this.dynamicGuideGroup);
        const midX = 0.5 * (d.spec.p0[0] + d.spec.p1[0]) + sx * delta;
        const midY = 0.5 * (d.spec.p0[1] + d.spec.p1[1]) + sy * delta;
        if (snapHit) {
          this._addDashedLaser([midX, midY], snapHit.p0, d.spec.height + 0.15, 0x22c55e);
          this._addFloatingBadge('Flush ✓', midX, midY, d.spec.height + 0.42, { borderColor: '#22c55e' });
        } else if (Math.abs(delta) > 0.005) {
          const outward = delta * (d.spec.outward_sign || 1);
          const sign = outward >= 0 ? '+' : '';
          this._addFloatingBadge(`${sign}${outward.toFixed(2)} m`, midX, midY, d.spec.height + 0.40, {
            borderColor: '#4f8cff',
          });
        }

        d.currentDelta = delta;
        d.moved = Math.abs(delta) > 0.004;
        this.onDragPreview({
          kind: 'railing',
          id: d.id,
          spec: d.spec,
          delta,
          snapLabel: snapHit ? 'Flush ✓' : null,
        });
      } else if (this.drag.kind === 'opening') {
        this._updateOpeningDrag(fpPt, bypassSnap);
      } else if (this.drag.kind === 'opening-resize') {
        this._updateOpeningResizeDrag(fpPt, bypassSnap);
      } else if (this.drag.kind === 'furniture') {
        const d = this.drag;
        const rawDx = fpPt.x - d.startFp.x;
        const rawDy = fpPt.y - d.startFp.y;
        const newX = this.snapEnabled && !bypassSnap ? snapGrid(d.origWorldX + rawDx, true) : d.origWorldX + rawDx;
        const newY = this.snapEnabled && !bypassSnap ? snapGrid(d.origWorldY + rawDy, true) : d.origWorldY + rawDy;

        const fg = this.furnitureManager?.furnitureGroups?.get(d.id);
        if (fg) {
          fg.position.set(newX, d.origPos.y, -newY);
        }

        const dx = newX - d.origWorldX;
        const dy = newY - d.origWorldY;
        for (const ch of d.surfaceChildren || []) {
          ch.group.position.set(ch.origPos.x + dx, ch.origPos.y, ch.origPos.z - dy);
        }
        const h = Number(d.spec.dimensions_m?.height || 0.8);
        const zBase = d.origPos.y;
        this._clearGroup(this.dynamicGuideGroup);
        if (Math.hypot(dx, dy) > 0.004) {
          this._addFloatingBadge(
            `${dx >= 0 ? '+' : ''}${dx.toFixed(2)}, ${dy >= 0 ? '+' : ''}${dy.toFixed(2)}m`,
            newX,
            newY,
            zBase + h + 0.25,
            { borderColor: bypassSnap ? '#f59e0b' : '#4f8cff' }
          );
        }

        d.newWorldX = newX;
        d.newWorldY = newY;
        d.moved = Math.hypot(dx, dy) > 0.004;
        this.onDragPreview({
          kind: 'furniture',
          id: d.id,
          spec: d.spec,
          dx,
          dy,
          worldX: newX,
          worldY: newY,
          snapLabel: bypassSnap ? 'Free' : this.snapEnabled ? '5cm Grid' : null,
        });
      }
      return;
    }

    // Hover picking when idle (never run while a mouse button is held for OrbitControls)
    if (ev.buttons) return;
    const hit = this._pickInteractive(ev);
    const prevKey = this.hovered ? `${this.hovered.kind}:${this.hovered.id}:${this.hovered.side || ''}` : '';
    const nextKey = hit ? `${hit.kind}:${hit.id}:${hit.side || ''}` : '';
    if (prevKey !== nextKey) {
      this.hovered = hit ? { kind: hit.kind, id: hit.id, side: hit.side } : null;
      if (!this.hovered) {
        this.domElement.style.cursor = 'default';
      } else if (this.hovered.kind === 'opening-handle') {
        this.domElement.style.cursor = 'ew-resize';
      } else if (this.hovered.kind === 'corner') {
        this.domElement.style.cursor = 'move';
      } else if (this.hovered.kind === 'room' || this.hovered.kind === 'seam') {
        this.domElement.style.cursor = 'pointer';
      } else {
        this.domElement.style.cursor = 'grab';
      }
      this._refreshHighlights();
    }
  }

  _onPointerUp(ev) {
    if (!this.enabled) return;
    if (this.drag && this._pendingMove) {
      const latest = this._pendingMove;
      this._cancelPendingMove();
      this._processPointerMove(latest);
    } else {
      this._cancelPendingMove();
    }
    // Handle click-only selection (room / open-plan seam / background deselect)
    if (this.pendingClick) {
      const pc = this.pendingClick;
      this.pendingClick = null;
      const movePx = Math.hypot((ev.clientX ?? pc.downX) - pc.downX, (ev.clientY ?? pc.downY) - pc.downY);
      if (movePx < 6) {
        if (pc.hit && (pc.hit.kind === 'room' || pc.hit.kind === 'seam')) {
          this.selected = { kind: pc.hit.kind, id: pc.hit.id };
        } else {
          this.selected = null;
        }
        this._refreshHighlights();
        this._emitSelection();
      }
      return;
    }

    if (!this.drag) return;
    const finished = this.drag;
    this.drag = null;
    this.snapHighlightWallId = null;
    this._clearGroup(this.guideGroup);
    this._clearGroup(this.dynamicGuideGroup);

    const ctrl = this.getControls();
    if (ctrl) ctrl.enabled = true;
    this.domElement.style.cursor = 'default';

    if (!finished.moved) {
      if (finished.affectedRoomIds) this._restoreLiveRoomLabels(finished.affectedRoomIds);
      this._refreshHighlights();
      this._emitSelection();
      return;
    }

    if (finished.kind === 'wall') {
      this.onCommitWallMove(finished.id, finished.currentDelta);
    } else if (finished.kind === 'corner') {
      this.onCommitCornerMove(finished.id, finished.dx, finished.dy);
    } else if (finished.kind === 'railing') {
      this.onCommitBalconyResize(finished.id, finished.currentDelta);
    } else if (finished.kind === 'opening') {
      this.onCommitOpeningMove(finished.id, finished.targetWallId, finished.targetOffset);
    } else if (finished.kind === 'opening-resize') {
      this.onCommitOpeningResize(finished.id, finished.newWidth, finished.anchor);
    } else if (finished.kind === 'furniture') {
      this.onCommitFurnitureMove(
        finished.spec.room_id,
        finished.spec.instance_id,
        finished.newWorldX,
        finished.newWorldY
      );
    }
  }
}
