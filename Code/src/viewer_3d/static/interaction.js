import * as THREE from './vendor/three.module.min.js';
import { threeToFp } from './sceneBuilder.js';

const SNAP_STEP_M = 0.05;
const CROSS_WALL_SNAP_DIST_M = 0.55;
const OPENING_GAP_M = 0.03;
const OPENING_END_MARGIN_M = 0.03;

const COLOR_HOVER = new THREE.Color(0x3a64b0);
const COLOR_SELECT = new THREE.Color(0x4f8cff);
const COLOR_TARGET = new THREE.Color(0x22c55e);
const COLOR_ZERO = new THREE.Color(0x000000);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function snapValue(v, enabled) {
  return enabled ? Math.round(v / SNAP_STEP_M) * SNAP_STEP_M : v;
}

/**
 * Manages mouse raycasting, hover/selection highlights, 3D slide guides,
 * and locked-60fps local dragging for walls and openings.
 */
export class InteractionController {
  constructor({
    domElement,
    getCamera,
    getControls,
    onSelectionChange,
    onDragPreview,
    onCommitWallMove,
    onCommitOpeningMove,
    onNotice,
  }) {
    this.domElement = domElement;
    this.getCamera = getCamera;
    this.getControls = getControls;
    this.onSelectionChange = onSelectionChange;
    this.onDragPreview = onDragPreview;
    this.onCommitWallMove = onCommitWallMove;
    this.onCommitOpeningMove = onCommitOpeningMove;
    this.onNotice = onNotice;

    this.sceneData = null;
    this.wallGroups = new Map();
    this.openingGroups = new Map();
    this.snapEnabled = true;
    this.respectFixed = false;
    this.busy = false;

    this.hovered = null; // { kind: 'wall'|'opening', id }
    this.selected = null;
    this.snapHighlightWallId = null;
    this.drag = null;

    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2();
    this.dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    this.guideGroup = new THREE.Group();

    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);

    domElement.addEventListener('pointermove', this._onPointerMove);
    domElement.addEventListener('pointerdown', this._onPointerDown);
    window.addEventListener('pointerup', this._onPointerUp);
  }

  attachScene(sceneData, wallGroups, openingGroups, sceneRoot) {
    this.cancelDrag();
    this.sceneData = sceneData;
    this.wallGroups = wallGroups;
    this.openingGroups = openingGroups;
    this.hovered = null;
    this.snapHighlightWallId = null;

    if (this.guideGroup.parent) {
      this.guideGroup.parent.remove(this.guideGroup);
    }
    this._clearGuide();
    sceneRoot.add(this.guideGroup);

    // Keep selection if ID still exists after commit
    if (this.selected) {
      const exists =
        this.selected.kind === 'wall'
          ? this.wallGroups.has(this.selected.id)
          : this.openingGroups.has(this.selected.id);
      if (!exists) {
        this.selected = null;
      }
    }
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
    this._clearGuide();
    const ctrl = this.getControls();
    if (ctrl) ctrl.enabled = true;
    this.domElement.style.cursor = 'default';
    this._refreshHighlights();
    this._emitSelection();
  }

  _updatePointer(ev) {
    const rect = this.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  }

  _pickInteractive(ev) {
    if (!this.sceneData) return null;
    this._updatePointer(ev);
    const cam = this.getCamera();
    this.raycaster.setFromCamera(this.pointerNdc, cam);

    // Prioritize openings over walls so doors/windows inside walls are effortless to grab
    const openingRoots = Array.from(this.openingGroups.values());
    const opHits = this.raycaster.intersectObjects(openingRoots, true);
    for (const h of opHits) {
      if (h.object?.userData?.kind === 'opening') {
        return { kind: 'opening', id: h.object.userData.openingId, point: h.point };
      }
    }

    const wallRoots = Array.from(this.wallGroups.values());
    const wallHits = this.raycaster.intersectObjects(wallRoots, true);
    for (const h of wallHits) {
      if (h.object?.userData?.kind === 'wall') {
        return { kind: 'wall', id: h.object.userData.wallId, point: h.point };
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
    if (ref.kind === 'wall') return this.wallGroups.get(ref.id)?.userData?.spec || null;
    return this.openingGroups.get(ref.id)?.userData?.spec || null;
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

  _setGroupEmissive(group, color, intensity) {
    if (!group) return;
    if (group.userData.kind === 'wall') {
      const m = group.userData.mesh?.material;
      if (m && m.emissive) {
        m.emissive.copy(color);
        m.emissiveIntensity = intensity;
      }
    } else if (group.userData.kind === 'opening') {
      for (const mesh of group.userData.highlightParts || []) {
        const m = mesh.material;
        if (m && m.emissive) {
          m.emissive.copy(color);
          m.emissiveIntensity = intensity;
        }
      }
    }
  }

  _refreshHighlights() {
    for (const [id, wg] of this.wallGroups) {
      if (this.snapHighlightWallId === id) {
        this._setGroupEmissive(wg, COLOR_TARGET, 0.35);
      } else if (this.selected?.kind === 'wall' && this.selected.id === id) {
        this._setGroupEmissive(wg, COLOR_SELECT, 0.32);
      } else if (this.hovered?.kind === 'wall' && this.hovered.id === id) {
        this._setGroupEmissive(wg, COLOR_HOVER, 0.18);
      } else {
        this._setGroupEmissive(wg, COLOR_ZERO, 0.0);
      }
    }
    for (const [id, og] of this.openingGroups) {
      if (this.selected?.kind === 'opening' && this.selected.id === id) {
        this._setGroupEmissive(og, COLOR_SELECT, 0.45);
      } else if (this.hovered?.kind === 'opening' && this.hovered.id === id) {
        this._setGroupEmissive(og, COLOR_HOVER, 0.25);
      } else {
        this._setGroupEmissive(og, COLOR_ZERO, 0.0);
      }
    }
  }

  _clearGuide() {
    while (this.guideGroup.children.length > 0) {
      const ch = this.guideGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
  }

  _showWallSlideGuide(wall) {
    this._clearGuide();
    const [minD, maxD] = wall.drag_bounds;
    const midX = 0.5 * (wall.p0[0] + wall.p1[0]);
    const midY = 0.5 * (wall.p0[1] + wall.p1[1]);
    const [sx, sy] = wall.slide_axis;
    const yElev = wall.height + 0.06;

    const a = new THREE.Vector3(midX + sx * minD, yElev, -(midY + sy * minD));
    const b = new THREE.Vector3(midX + sx * maxD, yElev, -(midY + sy * maxD));
    const lineGeo = new THREE.BufferGeometry().setFromPoints([a, b]);
    const lineMat = new THREE.LineBasicMaterial({ color: 0x60a5fa });
    this.guideGroup.add(new THREE.Line(lineGeo, lineMat));

    const capGeo = new THREE.SphereGeometry(0.08, 12, 12);
    const capMat = new THREE.MeshBasicMaterial({ color: 0x60a5fa });
    for (const pt of [a, b]) {
      const s = new THREE.Mesh(capGeo, capMat);
      s.position.copy(pt);
      this.guideGroup.add(s);
    }
  }

  _restoreDragVisuals() {
    if (!this.drag) return;
    if (this.drag.kind === 'wall') {
      const wg = this.wallGroups.get(this.drag.id);
      if (wg) wg.position.copy(this.drag.origWallPos);
      for (const item of this.drag.hostedOpenings) {
        item.group.position.copy(item.origPos);
      }
    } else if (this.drag.kind === 'opening') {
      const og = this.openingGroups.get(this.drag.id);
      if (og) {
        og.position.copy(this.drag.origPos);
        og.rotation.y = this.drag.origRotY;
      }
    }
  }

  _onPointerDown(ev) {
    if (this.busy || ev.button !== 0) return;
    const hit = this._pickInteractive(ev);
    if (!hit) {
      if (this.selected) this.deselect();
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

      this.drag = {
        kind: 'wall',
        id: hit.id,
        spec,
        planeY,
        startFp: threeToFp(startPt),
        origWallPos: wg.position.clone(),
        hostedOpenings,
        currentDelta: 0,
        moved: false,
      };
      this._showWallSlideGuide(spec);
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

    // Build free intervals [lo, hi] for opening start offset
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

  _updateOpeningDrag(fpPt) {
    const d = this.drag;
    const op = d.spec;
    const W = op.width;
    const walls = this.sceneData.walls || [];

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
      desiredOff = snapValue(desiredOff, this.snapEnabled);
      const validOff = this._findValidOpeningOffset(wall, desiredOff, op.id, W);
      if (validOff === null) return null;
      return { wall, dist, offset: validOff };
    };

    const hostWall = walls.find((w) => w.id === d.origWallId) || null;
    const hostCand = hostWall ? evalWall(hostWall) : null;

    // Look for a closer wall to snap/transfer onto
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
    });
  }

  _onPointerMove(ev) {
    if (this.busy) return;

    if (this.drag) {
      const pt = this._rayOnPlane(ev, this.drag.planeY);
      if (!pt) return;
      const fpPt = threeToFp(pt);

      if (this.drag.kind === 'wall') {
        const d = this.drag;
        const [sx, sy] = d.spec.slide_axis;
        const [minD, maxD] = d.spec.drag_bounds;
        const rawDelta = (fpPt.x - d.startFp.x) * sx + (fpPt.y - d.startFp.y) * sy;
        let delta = snapValue(rawDelta, this.snapEnabled);
        delta = clamp(delta, minD, maxD);

        const moveX = sx * delta;
        const moveZ = -(sy * delta);
        const wg = this.wallGroups.get(d.id);
        if (wg) {
          wg.position.set(d.origWallPos.x + moveX, d.origWallPos.y, d.origWallPos.z + moveZ);
        }
        for (const item of d.hostedOpenings) {
          item.group.position.set(item.origPos.x + moveX, item.origPos.y, item.origPos.z + moveZ);
        }

        d.currentDelta = delta;
        d.moved = Math.abs(delta) > 0.004;
        this.onDragPreview({
          kind: 'wall',
          id: d.id,
          spec: d.spec,
          delta,
          clamped: Math.abs(rawDelta - delta) > 0.06,
        });
      } else if (this.drag.kind === 'opening') {
        this._updateOpeningDrag(fpPt);
      }
      return;
    }

    // Hover picking when idle
    const hit = this._pickInteractive(ev);
    const prevKey = this.hovered ? `${this.hovered.kind}:${this.hovered.id}` : '';
    const nextKey = hit ? `${hit.kind}:${hit.id}` : '';
    if (prevKey !== nextKey) {
      this.hovered = hit ? { kind: hit.kind, id: hit.id } : null;
      this.domElement.style.cursor = this.hovered ? 'grab' : 'default';
      this._refreshHighlights();
    }
  }

  _onPointerUp() {
    if (!this.drag) return;
    const finished = this.drag;
    this.drag = null;
    this.snapHighlightWallId = null;
    this._clearGuide();

    const ctrl = this.getControls();
    if (ctrl) ctrl.enabled = true;
    this.domElement.style.cursor = 'default';

    if (!finished.moved) {
      this._refreshHighlights();
      this._emitSelection();
      return;
    }

    if (finished.kind === 'wall') {
      this.onCommitWallMove(finished.id, finished.currentDelta);
    } else if (finished.kind === 'opening') {
      this.onCommitOpeningMove(finished.id, finished.targetWallId, finished.targetOffset);
    }
  }
}
