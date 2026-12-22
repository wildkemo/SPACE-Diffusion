import * as THREE from 'three';
import { MaterialLibrary, isSharedLibraryTexture } from './materials.js';
import {
  assignPlanarLightmapUV1,
  assignWallLightmapUV1,
  buildAtlasLayoutForScene,
} from './giBaker.js';

/**
 * Coordinate convention:
 *   Floorplan 2D (x, y) at elevation h  ->  Three.js (x, h, -y)
 *   - 2D +X (East)  -> 3D +X
 *   - 2D +Y (North) -> 3D -Z
 *   - Elevation     -> 3D +Y
 */
export function fpTo3D(x, y, elevation = 0) {
  return new THREE.Vector3(x, elevation, -y);
}

export function threeToFp(vec3) {
  return { x: vec3.x, y: -vec3.z };
}

function drawRoomLabelCanvas(canvas, text, areaSqm) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = 'rgba(20, 24, 32, 0.80)';
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
  ctx.lineWidth = 2;
  const r = 14;
  ctx.beginPath();
  ctx.moveTo(8 + r, 8);
  ctx.lineTo(248 - r, 8);
  ctx.quadraticCurveTo(248, 8, 248, 8 + r);
  ctx.lineTo(248, 76 - r);
  ctx.quadraticCurveTo(248, 76, 248 - r, 76);
  ctx.lineTo(8 + r, 76);
  ctx.quadraticCurveTo(8, 76, 8, 76 - r);
  ctx.lineTo(8, 8 + r);
  ctx.quadraticCurveTo(8, 8, 8 + r, 8);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f8fafc';
  ctx.font = '600 24px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 128, 33);

  ctx.fillStyle = '#a8b3c4';
  ctx.font = '500 18px ui-monospace, Menlo, monospace';
  ctx.fillText(`${areaSqm.toFixed(1)} m²`, 128, 58);
}

function makeRoomLabelSprite(text, areaSqm) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 84;
  drawRoomLabelCanvas(canvas, text, areaSqm);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.55, 0.52, 1);
  sprite.renderOrder = 20;
  sprite.userData = { canvas, texture: tex, displayName: text, origArea: areaSqm };
  return sprite;
}

export function updateRoomLabelSprite(sprite, text, areaSqm) {
  if (!sprite || !sprite.userData?.canvas || !sprite.userData?.texture) return;
  drawRoomLabelCanvas(sprite.userData.canvas, text, areaSqm);
  sprite.userData.texture.needsUpdate = true;
}

export function makeFloatingBadgeSprite(
  text,
  {
    bgColor = 'rgba(16, 22, 34, 0.92)',
    borderColor = '#4f8cff',
    textColor = '#ffffff',
  } = {}
) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = bgColor;
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 3;
  const r = 16;
  ctx.beginPath();
  ctx.moveTo(10 + r, 10);
  ctx.lineTo(246 - r, 10);
  ctx.quadraticCurveTo(246, 10, 246, 10 + r);
  ctx.lineTo(246, 54 - r);
  ctx.quadraticCurveTo(246, 54, 246 - r, 54);
  ctx.lineTo(10 + r, 54);
  ctx.quadraticCurveTo(10, 54, 10, 54 - r);
  ctx.lineTo(10, 10 + r);
  ctx.quadraticCurveTo(10, 10, 10 + r, 10);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = textColor;
  ctx.font = '600 23px ui-monospace, SFMono-Regular, Menlo, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 128, 33);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.42, 0.36, 1);
  sprite.renderOrder = 40;
  return sprite;
}

function buildWallExtrusionGeometry(wall) {
  const L = wall.length;
  const H = wall.height;
  const T = wall.thickness;

  // Separate floor-reaching openings (doors) from elevated openings (windows)
  const ops = [...(wall.openings || [])].sort((a, b) => a.local_offset - b.local_offset);
  const floorOps = ops.filter((o) => o.sill_z <= 0.015);
  const holeOps = ops.filter((o) => o.sill_z > 0.015);

  const shape = new THREE.Shape();
  shape.moveTo(0, 0);

  let cursor = 0;
  for (const op of floorOps) {
    const x0 = Math.max(cursor + 0.005, Math.min(op.local_offset, L - 0.02));
    const x1 = Math.max(x0 + 0.01, Math.min(op.local_offset + op.width, L - 0.005));
    const topY = Math.min(op.height, H - 0.04);
    shape.lineTo(x0, 0);
    shape.lineTo(x0, topY);
    shape.lineTo(x1, topY);
    shape.lineTo(x1, 0);
    cursor = x1;
  }

  shape.lineTo(L, 0);
  shape.lineTo(L, H);
  shape.lineTo(0, H);
  shape.closePath();

  for (const op of holeOps) {
    const x0 = Math.max(0.01, Math.min(op.local_offset, L - 0.03));
    const x1 = Math.max(x0 + 0.02, Math.min(op.local_offset + op.width, L - 0.01));
    const y0 = Math.max(0.05, op.sill_z);
    const y1 = Math.min(H - 0.05, op.sill_z + op.height);
    if (x1 - x0 < 0.02 || y1 - y0 < 0.05) continue;
    const hole = new THREE.Path();
    hole.moveTo(x0, y0);
    hole.lineTo(x1, y0);
    hole.lineTo(x1, y1);
    hole.lineTo(x0, y1);
    hole.closePath();
    shape.holes.push(hole);
  }

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: T,
    bevelEnabled: false,
    steps: 1,
  });
  // Center extrusion thickness around local Z = 0
  geo.translate(0, 0, -0.5 * T);
  geo.computeVertexNormals();

  // Ensure clean real-world metric UVs on all wall faces
  const pos = geo.attributes.position;
  const norm = geo.attributes.normal;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = Math.abs(norm.getX(i));
    const ny = Math.abs(norm.getY(i));
    if (ny > 0.7) {
      uv[i * 2] = x;
      uv[i * 2 + 1] = z;
    } else if (nx > 0.7) {
      uv[i * 2] = z;
      uv[i * 2 + 1] = y;
    } else {
      uv[i * 2] = x;
      uv[i * 2 + 1] = y;
    }
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  return geo;
}

/**
 * Merge multiple BufferGeometries (Box/Cylinder primitives) sharing one material into a single
 * non-indexed BufferGeometry, disposing the temporary inputs. Zero external dependencies.
 */
function mergeBufferGeometries(geos) {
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
 * Add subtle architectural skirting/baseboards along solid floor-level segments of a wall,
 * merged into a single draw call per wall while preserving elastic drag scaling.
 */
function addBaseboardsToWallGroup(wGroup, wall, baseboardMat) {
  const L = wall.length;
  const T = wall.thickness;
  const baseH = 0.095;
  const baseProj = 0.014;
  const floorOps = [...(wall.openings || [])]
    .filter((o) => o.sill_z <= 0.015)
    .sort((a, b) => a.local_offset - b.local_offset);

  const spans = [];
  let cursor = 0.02;
  for (const op of floorOps) {
    const s0 = Math.max(cursor, 0.02);
    const s1 = Math.min(op.local_offset - 0.01, L - 0.02);
    if (s1 - s0 >= 0.08) spans.push([s0, s1]);
    cursor = Math.max(cursor, op.local_offset + op.width + 0.01);
  }
  if (L - 0.02 - cursor >= 0.08) spans.push([cursor, L - 0.02]);
  if (spans.length === 0) return;

  const geos = spans.map(([s0, s1]) => {
    const g = new THREE.BoxGeometry(s1 - s0, baseH, T + baseProj * 2);
    g.translate(0.5 * (s0 + s1), 0.5 * baseH + 0.002, 0);
    return g;
  });
  const mergedGeo = mergeBufferGeometries(geos);
  const mesh = new THREE.Mesh(mergedGeo, baseboardMat);
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.userData = { kind: 'wall', wallId: wall.id };
  wGroup.add(mesh);
}

function buildOpeningGroup(op, matLib) {
  const group = new THREE.Group();
  const [cx, cy] = op.world_center;
  const [tx, ty] = op.world_tangent;
  group.position.set(cx, 0, -cy);
  group.rotation.y = Math.atan2(ty, tx);

  const W = op.width;
  const H = op.height;
  const sill = op.sill_z;
  const T = Math.max(op.thickness, 0.1);
  const frameDepth = T + 0.036;
  const frameThick = 0.048;

  const isWindow = op.type === 'window';
  const isFront = op.type === 'front_door';

  const frameMat = matLib.createOpeningFrameMaterial(op.type);
  const parts = [];

  const makeBoxGeo = (w, h, d, x, y, z) => {
    const g = new THREE.BoxGeometry(w, h, d);
    g.translate(x, y, z);
    return g;
  };

  // Left jamb, right jamb, head lintel (batched into 1 frame mesh per opening)
  const frameGeos = [
    makeBoxGeo(frameThick, H, frameDepth, -0.5 * W + 0.5 * frameThick, sill + 0.5 * H, 0),
    makeBoxGeo(frameThick, H, frameDepth, +0.5 * W - 0.5 * frameThick, sill + 0.5 * H, 0),
    makeBoxGeo(W, frameThick, frameDepth, 0, sill + H - 0.5 * frameThick, 0),
  ];

  let doorPivot = null;
  let swingArcLine = null;
  let swingZSign = -Math.sign(op.swing_sign || 1);
  if (swingZSign === 0) swingZSign = -1;

  if (isWindow) {
    // Bottom sash rail + optional center vertical mullion merged into the frame geometry
    frameGeos.push(makeBoxGeo(Math.max(W - frameThick, 0.1), 0.036, frameDepth * 0.65, 0, sill + 0.052, 0));
    if (W >= 1.05) {
      frameGeos.push(
        makeBoxGeo(0.036, Math.max(H - frameThick * 1.5, 0.1), frameDepth * 0.52, 0, sill + 0.5 * H, 0)
      );
    }

    const frameMesh = new THREE.Mesh(mergeBufferGeometries(frameGeos), frameMat);
    frameMesh.castShadow = true;
    frameMesh.receiveShadow = true;
    frameMesh.userData = { kind: 'opening', openingId: op.id };
    group.add(frameMesh);
    parts.push(frameMesh);

    // Deeper architectural window sill board
    const sillMat = matLib.createBaseboardMaterial();
    const sillMesh = new THREE.Mesh(
      makeBoxGeo(W + 0.07, 0.038, frameDepth + 0.075, 0, sill + 0.019, 0),
      sillMat
    );
    sillMesh.castShadow = true;
    sillMesh.receiveShadow = true;
    sillMesh.userData = { kind: 'opening', openingId: op.id };
    group.add(sillMesh);
    parts.push(sillMesh);

    // Reflective architectural glass pane
    const glassMat = matLib.createGlassMaterial(0.24);
    const glassMesh = new THREE.Mesh(
      makeBoxGeo(
        Math.max(W - 2 * frameThick, 0.05),
        Math.max(H - 2 * frameThick, 0.05),
        0.016,
        0,
        sill + 0.5 * H,
        0
      ),
      glassMat
    );
    glassMesh.castShadow = false;
    glassMesh.receiveShadow = true;
    glassMesh.userData = { kind: 'opening', openingId: op.id };
    group.add(glassMesh);
    parts.push(glassMesh);
  } else {
    // Merged door frame
    const frameMesh = new THREE.Mesh(mergeBufferGeometries(frameGeos), frameMat);
    frameMesh.castShadow = true;
    frameMesh.receiveShadow = true;
    frameMesh.userData = { kind: 'opening', openingId: op.id };
    group.add(frameMesh);
    parts.push(frameMesh);

    // Architectural door leaf with subtle recessed panels & brushed metal lever handle
    const leafW = Math.max(W - 2 * frameThick, 0.2);
    const leafH = Math.max(H - frameThick - 0.01, 0.5);
    const leafT = 0.044;
    const leafMat = matLib.createDoorLeafMaterial(isFront);
    const metalMat = matLib.createBrushedMetalMaterial(0xd4dbe3);

    const pivot = new THREE.Group();
    pivot.position.set(-0.5 * W + frameThick, 0, 0);
    pivot.rotation.y = swingZSign < 0 ? 0.56 : -0.56;
    doorPivot = pivot;

    // Main leaf slab + raised perimeter stiles/rails merged into 1 leaf mesh
    const stileW = Math.min(0.085, leafW * 0.16);
    const trimDepth = leafT + 0.012;
    const leafGeos = [
      makeBoxGeo(leafW, leafH, leafT, 0.5 * leafW, 0.5 * leafH + 0.006, 0),
      makeBoxGeo(stileW, leafH - 0.04, trimDepth, 0.5 * stileW + 0.008, 0.5 * leafH + 0.006, 0),
      makeBoxGeo(stileW, leafH - 0.04, trimDepth, leafW - 0.5 * stileW - 0.008, 0.5 * leafH + 0.006, 0),
      makeBoxGeo(leafW - 0.02, 0.11, trimDepth, 0.5 * leafW, leafH * 0.45, 0),
    ];
    const leafMesh = new THREE.Mesh(mergeBufferGeometries(leafGeos), leafMat);
    leafMesh.castShadow = true;
    leafMesh.receiveShadow = true;
    leafMesh.userData = { kind: 'opening', openingId: op.id };
    pivot.add(leafMesh);
    parts.push(leafMesh);

    // Brushed metal lever handles on both faces merged into 1 mesh (6 parts -> 1 draw call!)
    const handleX = Math.max(0.12, leafW - 0.085);
    const handleY = Math.min(1.02, leafH * 0.52);
    const handleGeos = [];
    for (const side of [-1, 1]) {
      const rose = new THREE.CylinderGeometry(0.024, 0.024, 0.014, 12);
      rose.rotateX(Math.PI / 2);
      rose.translate(handleX, handleY, side * (0.5 * leafT + 0.006));
      handleGeos.push(rose);

      const neck = new THREE.CylinderGeometry(0.008, 0.008, 0.042, 10);
      neck.rotateX(Math.PI / 2);
      neck.translate(handleX, handleY, side * (0.5 * leafT + 0.028));
      handleGeos.push(neck);

      handleGeos.push(makeBoxGeo(0.115, 0.016, 0.014, handleX - 0.048, handleY, side * (0.5 * leafT + 0.048)));
    }
    const handleMesh = new THREE.Mesh(mergeBufferGeometries(handleGeos), metalMat);
    handleMesh.castShadow = false;
    handleMesh.receiveShadow = true;
    handleMesh.userData = { kind: 'opening', openingId: op.id };
    pivot.add(handleMesh);

    group.add(pivot);

    // Subtle 90-degree floor swing arc (shown in Orbit/2D edit modes, hidden in Walk mode)
    const arcPts = [];
    const segs = 18;
    const hingeX = -0.5 * W + frameThick;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * (Math.PI * 0.5);
      const px = hingeX + Math.cos(a) * leafW;
      const pz = swingZSign * Math.sin(a) * leafW;
      arcPts.push(new THREE.Vector3(px, 0.015, pz));
    }
    const arcGeo = new THREE.BufferGeometry().setFromPoints(arcPts);
    const arcMat = new THREE.LineBasicMaterial({
      color: isFront ? 0xd97745 : 0x94a3b8,
      transparent: true,
      opacity: 0.5,
    });
    swingArcLine = new THREE.Line(arcGeo, arcMat);
    group.add(swingArcLine);
  }

  // Single lean invisible pick volume filling the entire opening (used by InteractionController)
  const hitMat = new THREE.MeshBasicMaterial({ visible: false });
  const hitBox = new THREE.Mesh(new THREE.BoxGeometry(W + 0.04, H + 0.04, frameDepth + 0.08), hitMat);
  hitBox.position.set(0, sill + 0.5 * H, 0);
  hitBox.userData = { kind: 'opening', openingId: op.id };
  group.add(hitBox);

  // Left & Right Jamb Resize Handles (shown only when this opening is selected in Edit mode)
  const resizeHandles = [];
  const handleContainer = new THREE.Group();
  handleContainer.visible = false;
  const handleY = sill + 0.5 * H;
  const handleH = Math.min(H * 0.52, 0.72);
  for (const [side, sx] of [['left', -0.5 * W], ['right', +0.5 * W]]) {
    const hGroup = new THREE.Group();
    hGroup.position.set(sx, handleY, 0);

    const pillMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: new THREE.Color(0x0284c7),
      emissiveIntensity: 0.55,
      roughness: 0.25,
      metalness: 0.1,
    });
    const pill = new THREE.Mesh(new THREE.BoxGeometry(0.065, handleH, frameDepth + 0.10), pillMat);
    pill.userData = { kind: 'opening-handle', openingId: op.id, side };
    hGroup.add(pill);

    const hitH = new THREE.Mesh(
      new THREE.BoxGeometry(0.18, Math.max(handleH + 0.3, 0.9), frameDepth + 0.24),
      new THREE.MeshBasicMaterial({ visible: false })
    );
    hitH.userData = { kind: 'opening-handle', openingId: op.id, side };
    hGroup.add(hitH);

    hGroup.userData = { kind: 'opening-handle', openingId: op.id, side, pill };
    handleContainer.add(hGroup);
    resizeHandles.push(hGroup);
  }
  group.add(handleContainer);

  const orbitAngle = swingZSign < 0 ? 0.56 : -0.56;
  const openAngle = swingZSign < 0 ? 1.48 : -1.48;
  const ajarAngle = swingZSign < 0 ? 0.16 : -0.16;

  group.userData = {
    kind: 'opening',
    openingId: op.id,
    hostWallId: op.host_wall_id,
    spec: op,
    highlightParts: parts,
    pickTarget: hitBox,
    handleContainer,
    resizeHandles,
    doorPivot,
    swingArcLine,
    orbitAngle,
    openAngle,
    ajarAngle,
    swingZSign,
  };
  return group;
}

function buildFloorPolygonMesh(room, yPos, matLib, materialMode, chart) {
  const coords = room.coords;
  if (!coords || coords.length < 3) return null;
  const shape = new THREE.Shape();
  shape.moveTo(coords[0][0], coords[0][1]);
  for (let i = 1; i < coords.length; i++) {
    shape.lineTo(coords[i][0], coords[i][1]);
  }
  shape.closePath();

  const geo = new THREE.ShapeGeometry(shape);
  // Real-world metric UV coordinates (ShapeGeometry already outputs position.xy in meters)
  const pos = geo.attributes.position;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    uv[i * 2] = pos.getX(i);
    uv[i * 2 + 1] = pos.getY(i);
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  if (chart) assignPlanarLightmapUV1(geo, chart, false);

  const mat = matLib.createFloorMaterial(room, materialMode);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = yPos;
  mesh.receiveShadow = true;
  mesh.userData = {
    kind: 'room',
    roomId: room.id,
    spec: room,
    baseColor: room.color,
  };
  return mesh;
}

function buildCeilingPolygonMesh(room, wallH, matLib, chart) {
  const coords = room.coords;
  if (!coords || coords.length < 3) return null;
  // Invert local Y and rotate +PI/2 around X so outward normal faces strictly downward (0, -1, 0)
  // while vertex (x, -y, 0) lands cleanly at Three.js world (x, wallH, -y)!
  const shape = new THREE.Shape();
  shape.moveTo(coords[0][0], -coords[0][1]);
  for (let i = 1; i < coords.length; i++) {
    shape.lineTo(coords[i][0], -coords[i][1]);
  }
  shape.closePath();

  const geo = new THREE.ShapeGeometry(shape);
  const pos = geo.attributes.position;
  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    uv[i * 2] = pos.getX(i);
    uv[i * 2 + 1] = -pos.getY(i);
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  if (chart) assignPlanarLightmapUV1(geo, chart, true);

  const mat = matLib.createCeilingMaterial();
  const mesh = new THREE.Mesh(geo, mat);
  mesh.rotation.x = Math.PI / 2;
  mesh.position.y = wallH - 0.002;
  mesh.receiveShadow = true;
  mesh.castShadow = false;
  mesh.userData = { kind: 'ceiling', roomId: room.id };
  return mesh;
}

// Cached soft radial warm halo texture for architectural ceiling downlight bloom
let _downlightHaloTex = null;
function getDownlightHaloTexture() {
  if (_downlightHaloTex) return _downlightHaloTex;
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 4, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(255, 222, 168, 0.72)');
  grad.addColorStop(0.28, 'rgba(255, 206, 138, 0.34)');
  grad.addColorStop(0.65, 'rgba(255, 190, 115, 0.08)');
  grad.addColorStop(1.0, 'rgba(255, 180, 100, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.userData = { sharedLib: true };
  _downlightHaloTex = tex;
  return tex;
}

function buildRoofAndCeilingGroup(sceneData, wallH, matLib, atlasLayout, bakeableMaterials, downlightEmissiveScale = 0.6) {
  const roofGroup = new THREE.Group();
  const interiorLightsGroup = new THREE.Group();
  const ceilingLightDiffusers = [];
  const interiorPointLights = [];

  // 1. Interior room matte plaster ceiling undersides (with GI lightmap uv1!)
  for (const room of sceneData.rooms || []) {
    if (room.is_external) continue;
    const chartIdx = atlasLayout.ceilingChartMap.get(room.id);
    const chart = chartIdx !== undefined ? atlasLayout.charts[chartIdx] : null;
    const ceilMesh = buildCeilingPolygonMesh(room, wallH, matLib, chart);
    if (ceilMesh) {
      roofGroup.add(ceilMesh);
      bakeableMaterials.push(ceilMesh.material);
    }
  }

  // 2. Watertight structural roof slab capping exterior walls & interior rooms (balconies stay open!)
  const roofPolys =
    sceneData.roof_polygons && sceneData.roof_polygons.length > 0
      ? sceneData.roof_polygons
      : sceneData.boundary_coords && sceneData.boundary_coords.length >= 3
        ? [sceneData.boundary_coords]
        : [];
  const roofSlabT = 0.22;
  const roofMat = matLib.createRoofTopMaterial();
  for (const poly of roofPolys) {
    if (!poly || poly.length < 3) continue;
    const shape = new THREE.Shape();
    shape.moveTo(poly[0][0], poly[0][1]);
    for (let i = 1; i < poly.length; i++) shape.lineTo(poly[i][0], poly[i][1]);
    shape.closePath();

    const geo = new THREE.ExtrudeGeometry(shape, { depth: roofSlabT, bevelEnabled: false });
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, wallH + 0.002, 0);
    const slab = new THREE.Mesh(geo, roofMat);
    slab.castShadow = true;
    slab.receiveShadow = true;
    roofGroup.add(slab);
  }

  // 3. Designer recessed architectural ceiling downlights (instanced: 84 draw calls -> ~4-6 draw calls!)
  const allLights = sceneData.ceiling_lights || [];
  if (allLights.length > 0) {
    const flangeMat = matLib.createBaseboardMaterial();
    const baffleMat = new THREE.MeshStandardMaterial({ color: 0x262a31, roughness: 0.65, metalness: 0.35 });
    const flangeGeo = new THREE.CylinderGeometry(0.115, 0.115, 0.010, 20);
    const baffleGeo = new THREE.CylinderGeometry(0.088, 0.082, 0.014, 20);
    const lensGeo = new THREE.CylinderGeometry(0.072, 0.072, 0.016, 20);
    const haloGeo = new THREE.PlaneGeometry(1.15, 1.15);
    haloGeo.rotateX(Math.PI / 2);
    const haloTex = getDownlightHaloTexture();

    const isLit = downlightEmissiveScale > 0.001;
    const nLights = allLights.length;
    const flangeInst = new THREE.InstancedMesh(flangeGeo, flangeMat, nLights);
    const baffleInst = new THREE.InstancedMesh(baffleGeo, baffleMat, nLights);

    // Group lenses & halos by (isWindowless, isWarmLiving) — at most 4 buckets (typically 2-3)
    const buckets = new Map();
    const dummy = new THREE.Object3D();

    // Cap real-time non-shadow PointLights cleanly (max 6) so night PBR fragment shaders stay fast across the whole scene
    const maxRealLights = 6;
    const realLightStep = nLights > maxRealLights ? Math.ceil(nLights / maxRealLights) : 1;

    for (let idx = 0; idx < nLights; idx++) {
      const lt = allLights[idx];
      const [lx, ly] = lt.pos;
      const lz = lt.z ?? wallH - 0.012;
      const isWarmLiving = (lt.color_temp_k || 3200) <= 3100;
      const isWindowless = Boolean(lt.is_windowless);
      const warmHex = isWarmLiving ? 0xffcf94 : 0xffe4bc;

      dummy.position.set(lx, lz + 0.006, -ly);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      flangeInst.setMatrixAt(idx, dummy.matrix);

      dummy.position.set(lx, lz + 0.004, -ly);
      dummy.updateMatrix();
      baffleInst.setMatrixAt(idx, dummy.matrix);

      const bKey = `${isWindowless ? 1 : 0}_${isWarmLiving ? 1 : 0}`;
      let bucket = buckets.get(bKey);
      if (!bucket) {
        bucket = { isWindowless, warmHex, items: [] };
        buckets.set(bKey, bucket);
      }
      bucket.items.push({ lx, ly, lz });

      // Real-time warm PBR PointLight (ON only when downlightEmissiveScale > 0, i.e. Night time!)
      if (idx % realLightStep === 0) {
        const baseIntensity = (isWindowless ? 3.2 : 2.65) * ((lt.lumens || 750) / 750);
        const ptLight = new THREE.PointLight(warmHex, isLit ? baseIntensity * downlightEmissiveScale : 0.0, 8.8, 1.75);
        ptLight.position.set(lx, wallH - 0.30, -ly);
        ptLight.castShadow = false;
        ptLight.visible = isLit;
        interiorLightsGroup.add(ptLight);
        interiorPointLights.push({
          light: ptLight,
          baseIntensity,
          isWindowless,
        });
      }
    }

    flangeInst.instanceMatrix.needsUpdate = true;
    baffleInst.instanceMatrix.needsUpdate = true;
    roofGroup.add(flangeInst);
    roofGroup.add(baffleInst);

    for (const bucket of buckets.values()) {
      const count = bucket.items.length;
      const lensMat = new THREE.MeshStandardMaterial({
        color: isLit ? 0xfffaf0 : 0xe4e2dc,
        emissive: new THREE.Color(bucket.warmHex),
        emissiveIntensity: isLit ? (bucket.isWindowless ? 1.85 : 1.35) * downlightEmissiveScale : 0.0,
        roughness: 0.22,
        metalness: 0.0,
      });
      const haloMat = new THREE.MeshBasicMaterial({
        map: haloTex,
        color: new THREE.Color(bucket.warmHex),
        transparent: true,
        opacity: isLit ? Math.min(0.85, downlightEmissiveScale * 0.40) : 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      });

      const lensInst = new THREE.InstancedMesh(lensGeo, lensMat, count);
      const haloInst = new THREE.InstancedMesh(haloGeo, haloMat, count);
      haloInst.visible = isLit;

      for (let i = 0; i < count; i++) {
        const { lx, ly, lz } = bucket.items[i];
        dummy.position.set(lx, lz + 0.001, -ly);
        dummy.updateMatrix();
        lensInst.setMatrixAt(i, dummy.matrix);

        dummy.position.set(lx, lz - 0.004, -ly);
        dummy.updateMatrix();
        haloInst.setMatrixAt(i, dummy.matrix);
      }
      lensInst.instanceMatrix.needsUpdate = true;
      haloInst.instanceMatrix.needsUpdate = true;
      roofGroup.add(lensInst);
      roofGroup.add(haloInst);

      ceilingLightDiffusers.push({
        material: lensMat,
        haloMat,
        haloMesh: haloInst,
        isWindowless: bucket.isWindowless,
      });
    }
  }

  return { roofGroup, interiorLightsGroup, ceilingLightDiffusers, interiorPointLights };
}

function buildRailingGroup(railing, matLib) {
  const group = new THREE.Group();
  const [x0, y0] = railing.p0;
  const [x1, y1] = railing.p1;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const L = Math.hypot(dx, dy);
  if (L < 0.05) return group;

  const H = railing.height;
  group.position.set(x0, 0, -y0);
  group.rotation.y = Math.atan2(dy, dx);

  const railMat = matLib.createBrushedMetalMaterial(0x4b5563);
  const panelMat = matLib.createGlassMaterial(0.22);

  // Merge top bar + curb + all vertical posts into 1 metal mesh per railing (7 -> 2 draw calls!)
  const metalGeos = [];
  const topGeo = new THREE.BoxGeometry(L, 0.05, 0.06);
  topGeo.translate(0.5 * L, H - 0.025, 0);
  metalGeos.push(topGeo);

  const curbGeo = new THREE.BoxGeometry(L, 0.07, 0.075);
  curbGeo.translate(0.5 * L, 0.035, 0);
  metalGeos.push(curbGeo);

  const postCount = Math.max(2, Math.round(L / 1.1) + 1);
  for (let i = 0; i < postCount; i++) {
    const t = (i / (postCount - 1)) * L;
    const pGeo = new THREE.BoxGeometry(0.035, H, 0.035);
    pGeo.translate(t, 0.5 * H, 0);
    metalGeos.push(pGeo);
  }

  const metalMesh = new THREE.Mesh(mergeBufferGeometries(metalGeos), railMat);
  metalMesh.castShadow = true;
  metalMesh.receiveShadow = true;
  metalMesh.userData = { kind: 'railing', railingId: railing.id };
  group.add(metalMesh);
  const parts = [metalMesh];

  const panel = new THREE.Mesh(
    new THREE.BoxGeometry(Math.max(L - 0.04, 0.02), Math.max(H - 0.14, 0.1), 0.016),
    panelMat
  );
  panel.position.set(0.5 * L, 0.07 + 0.5 * Math.max(H - 0.14, 0.1), 0);
  panel.userData = { kind: 'railing', railingId: railing.id };
  group.add(panel);

  const hitBox = new THREE.Mesh(
    new THREE.BoxGeometry(L, H + 0.12, 0.22),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitBox.position.set(0.5 * L, 0.5 * H, 0);
  hitBox.userData = { kind: 'railing', railingId: railing.id };
  group.add(hitBox);

  group.userData = {
    kind: 'railing',
    railingId: railing.id,
    spec: railing,
    highlightParts: parts,
    pickTarget: hitBox,
  };
  return group;
}

function buildCornerGroup(corner, wallHeight) {
  const group = new THREE.Group();
  const [cx, cy] = corner.pos;
  group.position.set(cx, 0, -cy);

  const capMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: new THREE.Color(0x0ea5e9),
    emissiveIntensity: 0.45,
    transparent: true,
    opacity: 0.0,
    roughness: 0.25,
  });

  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.08, 18), capMat);
  cap.position.set(0, wallHeight + 0.05, 0);
  cap.visible = false; // Culled when opacity=0 to eliminate ~70 wasted transparent draw calls/frame
  cap.userData = { kind: 'corner', cornerId: corner.id };
  group.add(cap);

  const rodMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: new THREE.Color(0x0ea5e9),
    emissiveIntensity: 0.35,
    transparent: true,
    opacity: 0.0,
  });
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, wallHeight + 0.02, 12), rodMat);
  rod.position.set(0, 0.5 * wallHeight, 0);
  rod.visible = false;
  rod.userData = { kind: 'corner', cornerId: corner.id };
  group.add(rod);

  const hitCyl = new THREE.Mesh(
    new THREE.CylinderGeometry(0.22, 0.22, wallHeight + 0.24, 12),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitCyl.position.set(0, 0.5 * wallHeight + 0.05, 0);
  hitCyl.userData = { kind: 'corner', cornerId: corner.id };
  group.add(hitCyl);

  group.userData = {
    kind: 'corner',
    cornerId: corner.id,
    spec: corner,
    cap,
    rod,
    pickTarget: hitCyl,
  };
  return group;
}

function buildOpenSeamGroup(seam) {
  const group = new THREE.Group();
  const [x0, y0] = seam.p0;
  const [x1, y1] = seam.p1;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const L = Math.hypot(dx, dy);
  if (L < 0.15) return group;

  group.position.set(x0, 0, -y0);
  group.rotation.y = Math.atan2(dy, dx);

  const pts = [new THREE.Vector3(0.05, 0.014, 0), new THREE.Vector3(L - 0.05, 0.014, 0)];
  const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
  const lineMat = new THREE.LineDashedMaterial({
    color: 0x64748b,
    dashSize: 0.16,
    gapSize: 0.12,
    transparent: true,
    opacity: 0.55,
  });
  const line = new THREE.Line(lineGeo, lineMat);
  line.computeLineDistances();
  line.userData = { kind: 'seam', seamId: seam.id };
  group.add(line);

  const ribbonMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const ribbon = new THREE.Mesh(new THREE.PlaneGeometry(Math.max(L - 0.06, 0.08), 0.14), ribbonMat);
  ribbon.rotation.x = -Math.PI / 2;
  ribbon.position.set(0.5 * L, 0.011, 0);
  ribbon.visible = false; // Culled when opacity=0
  ribbon.userData = { kind: 'seam', seamId: seam.id };
  group.add(ribbon);

  const hitStrip = new THREE.Mesh(
    new THREE.BoxGeometry(L, 0.08, 0.28),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitStrip.position.set(0.5 * L, 0.04, 0);
  hitStrip.userData = { kind: 'seam', seamId: seam.id };
  group.add(hitStrip);

  group.userData = {
    kind: 'seam',
    seamId: seam.id,
    spec: seam,
    line,
    ribbon,
    pickTarget: hitStrip,
  };
  return group;
}

/**
 * Build the complete Three.js floorplan group, PBR materials, roof/ceiling, architectural trim,
 * packed `uv1` lightmap atlas layout, and interactive lookup maps from a serialized `ViewerScene`.
 */
export function buildSceneObjects(
  sceneData,
  {
    showLabels = true,
    materialLibrary = null,
    materialMode = 'realistic',
    showRoof = false,
    downlightEmissiveScale = 0.6,
  } = {}
) {
  const matLib = materialLibrary || new MaterialLibrary();
  const atlasLayout = buildAtlasLayoutForScene(sceneData, { atlasSize: 512, texelsPerMeter: 9.0 });
  const bakeableMaterials = [];

  const root = new THREE.Group();
  const wallGroups = new Map();
  const openingGroups = new Map();
  const cornerGroups = new Map();
  const railingGroups = new Map();
  const roomMeshes = new Map();
  const roomLabels = new Map();
  const seamGroups = new Map();
  const wallEdgeLines = [];
  const labelGroup = new THREE.Group();
  labelGroup.visible = showLabels;

  const wallH = sceneData.config?.wall_height_m ?? 2.8;

  // 1. Base structural floor slab under boundary (falls back to roof_polygons[0] for boundary-free plans)
  const baseSlabPts =
    sceneData.boundary_coords && sceneData.boundary_coords.length >= 3
      ? sceneData.boundary_coords
      : sceneData.roof_polygons?.[0];
  if (baseSlabPts && baseSlabPts.length >= 3) {
    const bndShape = new THREE.Shape();
    bndShape.moveTo(baseSlabPts[0][0], baseSlabPts[0][1]);
    for (let i = 1; i < baseSlabPts.length; i++) bndShape.lineTo(baseSlabPts[i][0], baseSlabPts[i][1]);
    bndShape.closePath();

    const slabT = sceneData.config?.slab_thickness_m ?? 0.2;
    const slabGeo = new THREE.ExtrudeGeometry(bndShape, { depth: slabT, bevelEnabled: false });
    slabGeo.rotateX(-Math.PI / 2);
    slabGeo.translate(0, -slabT - 0.002, 0);
    const slabMat = new THREE.MeshStandardMaterial({
      color: 0x3b4252,
      roughness: 0.9,
      metalness: 0.02,
    });
    const slabMesh = new THREE.Mesh(slabGeo, slabMat);
    slabMesh.receiveShadow = true;
    root.add(slabMesh);
  }

  // 2. Room floor pads (metric PBR UV + packed GI UV1) & labels
  for (const room of sceneData.rooms || []) {
    const yPos = room.is_external ? -0.001 : 0.003;
    const chartIdx = atlasLayout.floorChartMap.get(room.id);
    const chart = chartIdx !== undefined ? atlasLayout.charts[chartIdx] : null;
    const floorMesh = buildFloorPolygonMesh(room, yPos, matLib, materialMode, chart);
    if (floorMesh) {
      root.add(floorMesh);
      roomMeshes.set(room.id, floorMesh);
      bakeableMaterials.push(floorMesh.material);
    }

    if (room.is_external && room.coords.length >= 3) {
      const bShape = new THREE.Shape();
      bShape.moveTo(room.coords[0][0], room.coords[0][1]);
      for (let i = 1; i < room.coords.length; i++) bShape.lineTo(room.coords[i][0], room.coords[i][1]);
      bShape.closePath();
      const bGeo = new THREE.ExtrudeGeometry(bShape, { depth: 0.14, bevelEnabled: false });
      bGeo.rotateX(-Math.PI / 2);
      bGeo.translate(0, -0.143, 0);
      const bSlab = new THREE.Mesh(
        bGeo,
        new THREE.MeshStandardMaterial({ color: 0x626b7a, roughness: 0.88 })
      );
      bSlab.receiveShadow = true;
      root.add(bSlab);
    }

    if (room.label_pos) {
      const sprite = makeRoomLabelSprite(room.display_name, room.area_sqm);
      sprite.position.set(room.label_pos[0], 0.18, -room.label_pos[1]);
      labelGroup.add(sprite);
      roomLabels.set(room.id, sprite);
    }
  }
  root.add(labelGroup);

  // 3. Open-plan seams
  for (const seam of sceneData.open_seams || []) {
    const sg = buildOpenSeamGroup(seam);
    root.add(sg);
    seamGroups.set(seam.id, sg);
  }

  // 4. Extruded architectural walls with true rectangular openings, baseboards & GI UV1
  const edgeLineMat = new THREE.LineBasicMaterial({
    color: 0x3a4352,
    transparent: true,
    opacity: 0.32,
  });
  const baseboardMat = matLib.createBaseboardMaterial();

  for (const wall of sceneData.walls || []) {
    const wGroup = new THREE.Group();
    const [x0, y0] = wall.p0;
    const [ux, uy] = wall.tangent;
    wGroup.position.set(x0, 0, -y0);
    wGroup.rotation.y = Math.atan2(uy, ux);

    const wallGeo = buildWallExtrusionGeometry(wall);
    const wCharts = atlasLayout.wallChartMap.get(wall.id);
    if (wCharts) {
      assignWallLightmapUV1(
        wallGeo,
        atlasLayout.charts[wCharts.posIdx],
        atlasLayout.charts[wCharts.negIdx]
      );
    }

    const wallMat = matLib.createWallMaterial(wall);
    bakeableMaterials.push(wallMat);

    const wallMesh = new THREE.Mesh(wallGeo, wallMat);
    wallMesh.castShadow = true;
    wallMesh.receiveShadow = true;
    wallMesh.userData = { kind: 'wall', wallId: wall.id };
    wGroup.add(wallMesh);

    addBaseboardsToWallGroup(wGroup, wall, baseboardMat);

    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(wallGeo, 28), edgeLineMat);
    wGroup.add(edges);
    wallEdgeLines.push(edges);

    wGroup.userData = {
      kind: 'wall',
      wallId: wall.id,
      spec: wall,
      mesh: wallMesh,
      baseColor: wall.is_external ? 0xdedfe3 : 0xf4f2ed,
    };
    root.add(wGroup);
    wallGroups.set(wall.id, wGroup);

    for (const op of wall.openings || []) {
      const opGroup = buildOpeningGroup(op, matLib);
      root.add(opGroup);
      openingGroups.set(op.id, opGroup);
    }
  }

  for (const op of sceneData.unhosted_openings || []) {
    const opGroup = buildOpeningGroup(op, matLib);
    root.add(opGroup);
    openingGroups.set(op.id, opGroup);
  }

  // 5. Interactive 2-axis corner handles
  for (const corner of sceneData.corners || []) {
    const cg = buildCornerGroup(corner, wallH);
    root.add(cg);
    cornerGroups.set(corner.id, cg);
  }

  // 6. Interactive balcony guardrails
  for (const r of sceneData.railings || []) {
    const rg = buildRailingGroup(r, matLib);
    root.add(rg);
    railingGroups.set(r.id, rg);
  }

  // 7. Mode-aware ceiling, watertight roof slab, recessed LED downlights & real-time room PointLights
  const { roofGroup, interiorLightsGroup, ceilingLightDiffusers, interiorPointLights } = buildRoofAndCeilingGroup(
    sceneData,
    wallH,
    matLib,
    atlasLayout,
    bakeableMaterials,
    downlightEmissiveScale
  );
  roofGroup.visible = showRoof;
  root.add(roofGroup);
  root.add(interiorLightsGroup);

  return {
    root,
    wallGroups,
    openingGroups,
    cornerGroups,
    railingGroups,
    roomMeshes,
    roomLabels,
    seamGroups,
    labelGroup,
    roofGroup,
    interiorLightsGroup,
    ceilingLightDiffusers,
    interiorPointLights,
    wallEdgeLines,
    atlasLayout,
    bakeableMaterials,
  };
}

/**
 * Cleanly dispose GPU geometries, per-mesh materials, and non-shared textures when replacing the scene.
 * Preserves cached shared PBR textures from `MaterialLibrary` and the GI atlas owned by `GIBakerController`.
 */
export function disposeObject3D(obj) {
  if (!obj) return;
  const disposedMats = new Set();
  const disposedGeos = new Set();
  obj.traverse((child) => {
    if (child.isInstancedMesh && typeof child.dispose === 'function') {
      child.dispose();
    }
    if (child.geometry && !disposedGeos.has(child.geometry)) {
      disposedGeos.add(child.geometry);
      child.geometry.dispose();
    }
    if (child.material) {
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (!m || disposedMats.has(m)) continue;
        disposedMats.add(m);
        if (m.map && !isSharedLibraryTexture(m.map)) m.map.dispose();
        if (m.normalMap && !isSharedLibraryTexture(m.normalMap)) m.normalMap.dispose();
        if (m.roughnessMap && !isSharedLibraryTexture(m.roughnessMap)) m.roughnessMap.dispose();
        if (m.metalnessMap && !isSharedLibraryTexture(m.metalnessMap)) m.metalnessMap.dispose();
        // Note: m.lightMap is owned & managed by GIBakerController
        m.dispose();
      }
    }
  });
}
