import * as THREE from 'three';

/**
 * Human-scale First-Person Walkthrough Controller.
 *
 * - Adult human eye height: 1.65 m (normalized to a ~1.75 m person inside a 2.80 m ceiling space)
 * - Slim collision cylinder: 0.23 m radius (glides cleanly through 0.80 m bathroom doors)
 * - Game-style FPS controls: WASD / Arrow keys + Pointer-Lock mouse look (with click-drag fallback)
 * - Smooth iterative circle-vs-segment wall & balcony-railing sliding collision
 * - Auto-swinging doors as you approach, plus manual [E] toggle
 */

export const EYE_HEIGHT_M = 1.65;
export const COLLISION_RADIUS_M = 0.23;
const WALK_SPEED_MPS = 1.85;
const SPRINT_SPEED_MPS = 3.25;
const DOOR_AUTO_OPEN_DIST = 1.45;
const DOOR_AUTO_CLOSE_DIST = 2.15;
const DOOR_INTERACT_DIST = 2.15;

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

/**
 * Return true if an opening is a passable interior or balcony doorway in Walk mode.
 * `front_door` (and any exterior door with no balcony outside it) stays closed & solid
 * so the user cannot walk out of the 5th-floor apartment into mid-air.
 */
export function isPassableWalkDoor(op, wallIsExternal, balconyRoomIds) {
  if (!op || op.type === 'window' || op.type === 'front_door') return false;
  if (op.sill_z > 0.05 || op.height < 1.65) return false;
  if (wallIsExternal) {
    const conn = op.connected_rooms || [];
    return conn.some((rid) => balconyRoomIds.has(rid));
  }
  return true;
}

/**
 * Build 2D solid wall & balcony-railing capsule segments in floorplan coordinates (meters),
 * carving out passable interior & balcony doorways while keeping `front_door` solid on the 5th floor.
 */
export function buildWalkColliders(sceneData) {
  const colliders = [];
  if (!sceneData) return colliders;

  const balconyRoomIds = new Set(
    (sceneData.rooms || []).filter((r) => r.is_external || r.type === 'balcony').map((r) => r.id)
  );

  for (const wall of sceneData.walls || []) {
    const [x0, y0] = wall.p0;
    const [ux, uy] = wall.tangent;
    const L = wall.length;
    const halfT = 0.5 * Math.max(wall.thickness, 0.08);

    // Only passable interior & balcony doors carve open intervals; front_door stays solid!
    const doorOps = [...(wall.openings || [])]
      .filter((op) => isPassableWalkDoor(op, Boolean(wall.is_external), balconyRoomIds))
      .sort((a, b) => a.local_offset - b.local_offset);

    let cursor = 0;
    for (const op of doorOps) {
      const s0 = cursor;
      // Slightly relax jamb collider by 3 cm so walking through 0.80m doors feels effortless
      const s1 = Math.max(s0, op.local_offset - 0.03);
      if (s1 - s0 > 0.03) {
        colliders.push({
          ax: x0 + ux * s0,
          ay: y0 + uy * s0,
          bx: x0 + ux * s1,
          by: y0 + uy * s1,
          halfT,
          kind: 'wall',
        });
      }
      cursor = Math.max(cursor, Math.min(L, op.local_offset + op.width + 0.03));
    }
    if (L - cursor > 0.03) {
      colliders.push({
        ax: x0 + ux * cursor,
        ay: y0 + uy * cursor,
        bx: x0 + ux * L,
        by: y0 + uy * L,
        halfT,
        kind: 'wall',
      });
    }
  }

  for (const r of sceneData.railings || []) {
    colliders.push({
      ax: r.p0[0],
      ay: r.p0[1],
      bx: r.p1[0],
      by: r.p1[1],
      halfT: 0.055,
      kind: 'railing',
    });
  }

  return colliders;
}

/**
 * Iterative circle-vs-capsule (walls/railings) + circle-vs-OBB (solid floor furniture)
 * projection returning resolved [x, y] with smooth sliding.
 */
export function resolveWalkCollision(px, py, radius, colliders, furnitureColliders = []) {
  let x = px;
  let y = py;
  const furnRadius = Math.max(0.14, radius - 0.02);
  for (let pass = 0; pass < 4; pass++) {
    let pushed = false;

    // 1. Resolve solid floor furniture OBBs FIRST so walls/railings always win as the final hard boundary
    for (let i = 0; i < furnitureColliders.length; i++) {
      const obb = furnitureColliders[i];
      const dx = x - obb.cx;
      const dy = y - obb.cy;
      const lx = dx * obb.rx + dy * obb.ry;
      const ly = dx * obb.fx + dy * obb.fy;
      const qx = Math.max(-obb.hw, Math.min(obb.hw, lx));
      const qy = Math.max(-obb.hd, Math.min(obb.hd, ly));
      const ex = lx - qx;
      const ey = ly - qy;
      const distSq = ex * ex + ey * ey;
      if (distSq < furnRadius * furnRadius) {
        let plx = 0;
        let ply = 0;
        if (distSq > 1e-9) {
          const dist = Math.sqrt(distSq);
          const push = furnRadius - dist;
          plx = (ex / dist) * push;
          ply = (ey / dist) * push;
        } else {
          const penX = obb.hw - Math.abs(lx);
          const penY = obb.hd - Math.abs(ly);
          if (penX < penY) {
            plx = (lx >= 0 ? 1 : -1) * (penX + furnRadius);
          } else {
            ply = (ly >= 0 ? 1 : -1) * (penY + furnRadius);
          }
        }
        x += plx * obb.rx + ply * obb.fx;
        y += plx * obb.ry + ply * obb.fy;
        pushed = true;
      }
    }

    // 2. Resolve solid wall & balcony railing capsules SECOND (authoritative outer boundary)
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      const abx = c.bx - c.ax;
      const aby = c.by - c.ay;
      const abLenSq = abx * abx + aby * aby;
      let t = 0;
      if (abLenSq > 1e-9) {
        t = ((x - c.ax) * abx + (y - c.ay) * aby) / abLenSq;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
      }
      const cx = c.ax + t * abx;
      const cy = c.ay + t * aby;
      const dx = x - cx;
      const dy = y - cy;
      const minDist = radius + c.halfT;
      const distSq = dx * dx + dy * dy;
      if (distSq < minDist * minDist) {
        const dist = Math.sqrt(distSq);
        if (dist > 1e-6) {
          const push = (minDist - dist) / dist;
          x += dx * push;
          y += dy * push;
        } else {
          const invL = abLenSq > 1e-9 ? 1 / Math.sqrt(abLenSq) : 1;
          x += -aby * invL * minDist;
          y += abx * invL * minDist;
        }
        pushed = true;
      }
    }

    if (!pushed) break;
  }
  return [x, y];
}

export class WalkthroughController {
  constructor({ domElement, camera, onRoomChange, onDoorPrompt, onPointerLockChange, onRequestExit, onVisualDirty }) {
    this.domElement = domElement;
    this.camera = camera;
    this.camera.rotation.order = 'YXZ';

    this.onRoomChange = onRoomChange || (() => {});
    this.onDoorPrompt = onDoorPrompt || (() => {});
    this.onPointerLockChange = onPointerLockChange || (() => {});
    this.onRequestExit = onRequestExit || (() => {});
    this.onVisualDirty = onVisualDirty || (() => {});

    this.active = false;
    this.paused = false;
    this.pointerLocked = false;
    this.dragLooking = false;
    this.lastPointer = { x: 0, y: 0 };

    this.sceneData = null;
    this.openingGroups = new Map();
    this.colliders = [];
    this.furnitureColliders = [];

    this.posX = 0;
    this.posY = 0; // floorplan Y (maps to Three.js -Z)
    this.yaw = 0;
    this.pitch = 0;
    this.velX = 0;
    this.velY = 0;

    this.keys = new Set();
    this.doorStates = new Map(); // openingId -> { manual: null | 'open' | 'closed', angle: number }
    this.nearestDoor = null;
    this.currentRoomId = null;

    this._onKeyDown = this._onKeyDown.bind(this);
    this._onKeyUp = this._onKeyUp.bind(this);
    this._onMouseMove = this._onMouseMove.bind(this);
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onPointerLockChange = this._onPointerLockChange.bind(this);
    this._onWindowBlur = this._onWindowBlur.bind(this);

    window.addEventListener('keydown', this._onKeyDown);
    window.addEventListener('keyup', this._onKeyUp);
    window.addEventListener('mousemove', this._onMouseMove);
    domElement.addEventListener('pointerdown', this._onPointerDown);
    window.addEventListener('pointerup', this._onPointerUp);
    window.addEventListener('blur', this._onWindowBlur);
    document.addEventListener('pointerlockchange', this._onPointerLockChange);
  }

  setPaused(flag) {
    this.paused = Boolean(flag);
    if (this.paused) {
      this.keys.clear();
      this.dragLooking = false;
      if (document.pointerLockElement === this.domElement) {
        document.exitPointerLock?.();
      }
    }
  }

  _onWindowBlur() {
    this.keys.clear();
    this.dragLooking = false;
  }

  _isDoorPassable(og) {
    const sp = og?.userData?.spec;
    if (!sp) return false;
    const wall = (this.sceneData?.walls || []).find((w) => w.id === sp.host_wall_id);
    const balcIds = new Set(
      (this.sceneData?.rooms || []).filter((r) => r.is_external || r.type === 'balcony').map((r) => r.id)
    );
    return isPassableWalkDoor(sp, Boolean(wall?.is_external ?? sp.is_external), balcIds);
  }

  setFurnitureColliders(obbs) {
    this.furnitureColliders = Array.isArray(obbs) ? obbs : [];
  }

  attachScene(sceneData, openingGroups, { resetPosition = false } = {}) {
    this.sceneData = sceneData;
    this.openingGroups = openingGroups || new Map();
    this.colliders = buildWalkColliders(sceneData);
    this.doorStates.clear();
    this.currentRoomId = null;

    for (const [id, og] of this.openingGroups) {
      if (og.userData?.doorPivot) {
        const passable = this._isDoorPassable(og);
        const walkPose = passable ? og.userData.ajarAngle : 0.0;
        const initAngle = this.active ? walkPose : og.userData.orbitAngle;
        this.doorStates.set(id, { manual: null, angle: initAngle, passable });
        if (this.active) og.userData.doorPivot.rotation.y = initAngle;
      }
      if (og.userData?.swingArcLine) {
        og.userData.swingArcLine.visible = !this.active;
      }
    }

    if (resetPosition || !this._isInsideAnyRoom(this.posX, this.posY)) {
      this.spawnAtDefault();
    } else if (this.active) {
      this._updateCurrentRoom();
    }
  }

  spawnAtDefault() {
    if (!this.sceneData) return;
    const sp = this.sceneData.walk_spawn;
    if (sp && Array.isArray(sp.pos)) {
      this.posX = sp.pos[0];
      this.posY = sp.pos[1];
      this.yaw = typeof sp.yaw_rad === 'number' ? sp.yaw_rad : 0;
    } else {
      const b = this.sceneData.bounds || { center_x: 5, center_y: 4 };
      this.posX = b.center_x;
      this.posY = b.center_y;
      this.yaw = 0;
    }
    this.pitch = -0.04; // Slight natural downward gaze
    this.velX = 0;
    this.velY = 0;
    const resolved = resolveWalkCollision(
      this.posX,
      this.posY,
      COLLISION_RADIUS_M,
      this.colliders,
      this.furnitureColliders
    );
    this.posX = resolved[0];
    this.posY = resolved[1];
    this._syncCamera();
    this._updateCurrentRoom();
    this.onVisualDirty(true);
  }

  enter({ resetPosition = true } = {}) {
    if (this.active) return;
    this.active = true;
    this.keys.clear();
    this.dragLooking = false;
    this.currentRoomId = null;

    // Set passable interior/balcony door leaves to ajar pose; keep 5th-floor front_door closed!
    for (const [id, og] of this.openingGroups) {
      if (og.userData?.doorPivot) {
        const passable = this._isDoorPassable(og);
        const startAngle = passable ? og.userData.ajarAngle : 0.0;
        const st = this.doorStates.get(id) || { manual: null, angle: startAngle, passable };
        st.manual = null;
        st.passable = passable;
        st.angle = startAngle;
        this.doorStates.set(id, st);
        og.userData.doorPivot.rotation.y = st.angle;
      }
      if (og.userData?.swingArcLine) {
        og.userData.swingArcLine.visible = false;
      }
    }

    if (resetPosition || !this._isInsideAnyRoom(this.posX, this.posY)) {
      this.spawnAtDefault();
    } else {
      this._syncCamera();
      this._updateCurrentRoom();
    }
  }

  exit() {
    if (!this.active) return;
    this.active = false;
    this.keys.clear();
    this.dragLooking = false;
    if (document.pointerLockElement === this.domElement) {
      document.exitPointerLock?.();
    }
    // Restore architectural orbit door angles & swing arcs
    for (const og of this.openingGroups.values()) {
      if (og.userData?.doorPivot) {
        og.userData.doorPivot.rotation.y = og.userData.orbitAngle;
      }
      if (og.userData?.swingArcLine) {
        og.userData.swingArcLine.visible = true;
      }
    }
    this.nearestDoor = null;
    this.onDoorPrompt(null);
    this.onPointerLockChange(false);
  }

  requestPointerLock() {
    if (!this.active) return;
    try {
      this.domElement.requestPointerLock?.();
    } catch (_) {
      // Fallback click-drag look remains active
    }
  }

  _onPointerLockChange() {
    this.pointerLocked = document.pointerLockElement === this.domElement;
    // Always clear click-drag fallback on pointer lock transition so Esc never leaves dragLooking stuck
    this.dragLooking = false;
    this.onPointerLockChange(this.pointerLocked);
  }

  _onPointerDown(ev) {
    if (!this.active || this.paused || ev.button !== 0) return;
    if (!this.pointerLocked) {
      this.requestPointerLock();
      this.dragLooking = true;
      this.lastPointer = { x: ev.clientX, y: ev.clientY };
    }
  }

  _onPointerUp() {
    this.dragLooking = false;
  }

  _onMouseMove(ev) {
    if (!this.active || this.paused) return;
    let dx = 0;
    let dy = 0;
    if (this.pointerLocked) {
      dx = ev.movementX || 0;
      dy = ev.movementY || 0;
    } else if (this.dragLooking) {
      dx = ev.clientX - this.lastPointer.x;
      dy = ev.clientY - this.lastPointer.y;
      this.lastPointer = { x: ev.clientX, y: ev.clientY };
    } else {
      return;
    }

    const sensitivity = this.pointerLocked ? 0.0022 : 0.0042;
    this.yaw -= dx * sensitivity;
    this.pitch = Math.max(-1.38, Math.min(1.38, this.pitch - dy * sensitivity));
    this._syncCamera();
    if (dx !== 0 || dy !== 0) this.onVisualDirty(false);
  }

  _onKeyDown(ev) {
    if (!this.active) return;
    if (ev.code === 'Escape' && !this.pointerLocked) {
      this.onRequestExit();
      return;
    }
    if (this.paused) return;
    if (ev.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(ev.target.tagName)) return;
    const code = ev.code;
    if (
      [
        'KeyW',
        'KeyA',
        'KeyS',
        'KeyD',
        'ArrowUp',
        'ArrowDown',
        'ArrowLeft',
        'ArrowRight',
        'ShiftLeft',
        'ShiftRight',
      ].includes(code)
    ) {
      this.keys.add(code);
      this.onVisualDirty(false);
      if (code.startsWith('Arrow')) ev.preventDefault();
      return;
    }
    if (code === 'KeyE') {
      ev.preventDefault();
      this._toggleNearestDoor();
      this.onVisualDirty(true);
    } else if (code === 'Escape' && !this.pointerLocked) {
      this.onRequestExit();
    }
  }

  _onKeyUp(ev) {
    this.keys.delete(ev.code);
  }

  _toggleNearestDoor() {
    if (!this.nearestDoor) return;
    const { id, og } = this.nearestDoor;
    const st = this.doorStates.get(id);
    if (!st || !og.userData?.doorPivot) return;
    const isCurrentlyOpen = Math.abs(st.angle) > 0.7;
    st.manual = isCurrentlyOpen ? 'closed' : 'open';
    this._refreshDoorPrompt();
  }

  _isInsideAnyRoom(px, py) {
    for (const room of this.sceneData?.rooms || []) {
      if (room.coords && room.coords.length >= 3 && pointInPolygon2D(px, py, room.coords)) {
        return true;
      }
    }
    return false;
  }

  _updateCurrentRoom() {
    let found = null;
    for (const room of this.sceneData?.rooms || []) {
      if (room.coords && room.coords.length >= 3 && pointInPolygon2D(this.posX, this.posY, room.coords)) {
        found = room;
        break;
      }
    }
    const nextId = found ? found.id : null;
    if (nextId !== this.currentRoomId) {
      this.currentRoomId = nextId;
      this.onRoomChange(found);
    }
  }

  _refreshDoorPrompt() {
    if (!this.nearestDoor) {
      this.onDoorPrompt(null);
      return;
    }
    const st = this.doorStates.get(this.nearestDoor.id);
    const isOpen = st && Math.abs(st.angle) > 0.7;
    this.onDoorPrompt(isOpen ? '[E] Close Door' : '[E] Open Door');
  }

  _syncCamera() {
    this.camera.position.set(this.posX, EYE_HEIGHT_M, -this.posY);
    this.camera.rotation.y = this.yaw;
    this.camera.rotation.x = this.pitch;
    this.camera.rotation.z = 0;
  }

  update(dtSeconds) {
    if (!this.active) return { moved: false, doorsMoving: false };
    const dt = Math.min(Math.max(dtSeconds, 0.001), 0.05);

    // 1. Movement input in horizontal floorplan (x, y) plane
    let fwdInput = 0;
    let rightInput = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) fwdInput += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) fwdInput -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) rightInput += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) rightInput -= 1;

    const len = Math.hypot(fwdInput, rightInput);
    const sprinting = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    const speed = sprinting ? SPRINT_SPEED_MPS : WALK_SPEED_MPS;

    let targetVx = 0;
    let targetVy = 0;
    if (len > 0.01) {
      fwdInput /= len;
      rightInput /= len;
      // Forward in floorplan 2D = (-sin(yaw), cos(yaw)); Right = (cos(yaw), sin(yaw))
      const sinY = Math.sin(this.yaw);
      const cosY = Math.cos(this.yaw);
      targetVx = (-sinY * fwdInput + cosY * rightInput) * speed;
      targetVy = (cosY * fwdInput + sinY * rightInput) * speed;
    }

    const damping = 1 - Math.exp(-14 * dt);
    this.velX += (targetVx - this.velX) * damping;
    this.velY += (targetVy - this.velY) * damping;

    let moved = false;
    if (Math.hypot(this.velX, this.velY) > 1e-4) {
      const nextX = this.posX + this.velX * dt;
      const nextY = this.posY + this.velY * dt;
      const resolved = resolveWalkCollision(
        nextX,
        nextY,
        COLLISION_RADIUS_M,
        this.colliders,
        this.furnitureColliders
      );
      if (Math.abs(resolved[0] - this.posX) > 1e-5 || Math.abs(resolved[1] - this.posY) > 1e-5) {
        moved = true;
      }
      this.posX = resolved[0];
      this.posY = resolved[1];
      this._syncCamera();
      this._updateCurrentRoom();
    } else {
      this.velX = 0;
      this.velY = 0;
    }

    // 2. Smooth auto-opening doors & nearest interactive door prompt
    let closest = null;
    let closestDist = DOOR_INTERACT_DIST;
    let doorsMoving = false;
    const doorEase = 1 - Math.exp(-7.5 * dt);

    for (const [id, og] of this.openingGroups) {
      const ud = og.userData;
      if (!ud?.doorPivot || !ud?.spec) continue;
      let st = this.doorStates.get(id);
      if (!st) {
        const passable = this._isDoorPassable(og);
        st = { manual: null, angle: passable ? ud.ajarAngle : 0.0, passable };
        this.doorStates.set(id, st);
      }
      // Keep 5th-floor exterior front_door cleanly latched closed
      if (!st.passable) {
        ud.doorPivot.rotation.y = 0.0;
        continue;
      }

      const [dxC, dyC] = ud.spec.world_center;
      const dist = Math.hypot(this.posX - dxC, this.posY - dyC);

      if (dist < closestDist) {
        closestDist = dist;
        closest = { id, og, dist };
      }

      // Release manual closed latch once player walks well away so door auto-opens naturally next time
      if (st.manual && dist > DOOR_AUTO_CLOSE_DIST + 0.65) {
        st.manual = null;
      }

      let targetAngle = st.angle;
      if (st.manual === 'open') {
        targetAngle = ud.openAngle;
      } else if (st.manual === 'closed') {
        targetAngle = 0.0;
      } else if (dist <= DOOR_AUTO_OPEN_DIST) {
        targetAngle = ud.openAngle;
      } else if (dist >= DOOR_AUTO_CLOSE_DIST) {
        targetAngle = ud.ajarAngle;
      }

      const deltaAngle = targetAngle - st.angle;
      if (Math.abs(deltaAngle) > 1e-3) {
        st.angle += deltaAngle * doorEase;
        ud.doorPivot.rotation.y = st.angle;
        doorsMoving = true;
      } else if (st.angle !== targetAngle) {
        st.angle = targetAngle;
        ud.doorPivot.rotation.y = st.angle;
        doorsMoving = true;
      }
    }

    const prevId = this.nearestDoor?.id || null;
    const nextId = closest?.id || null;
    this.nearestDoor = closest;
    if (prevId !== nextId || closest) {
      this._refreshDoorPrompt();
    }
    return { moved, doorsMoving };
  }

  dispose() {
    this.exit();
    window.removeEventListener('keydown', this._onKeyDown);
    window.removeEventListener('keyup', this._onKeyUp);
    window.removeEventListener('mousemove', this._onMouseMove);
    this.domElement.removeEventListener('pointerdown', this._onPointerDown);
    window.removeEventListener('pointerup', this._onPointerUp);
    window.removeEventListener('blur', this._onWindowBlur);
    document.removeEventListener('pointerlockchange', this._onPointerLockChange);
  }
}
