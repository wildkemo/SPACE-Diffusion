import * as THREE from './vendor/three.module.min.js';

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
  return geo;
}

function buildOpeningGroup(op) {
  const group = new THREE.Group();
  const [cx, cy] = op.world_center;
  const [tx, ty] = op.world_tangent;
  group.position.set(cx, 0, -cy);
  group.rotation.y = Math.atan2(ty, tx);

  const W = op.width;
  const H = op.height;
  const sill = op.sill_z;
  const T = Math.max(op.thickness, 0.1);
  const frameDepth = T + 0.035;
  const frameThick = 0.045;

  const isWindow = op.type === 'window';
  const isFront = op.type === 'front_door';

  const frameColor = isWindow ? 0x3b4859 : isFront ? 0x5c341d : 0x7c5434;
  const frameMat = new THREE.MeshStandardMaterial({
    color: frameColor,
    roughness: 0.55,
    metalness: 0.08,
  });

  const parts = [];
  const addBox = (w, h, d, x, y, z, mat) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
    mesh.position.set(x, y, z);
    mesh.castShadow = !isWindow;
    mesh.receiveShadow = true;
    mesh.userData = { kind: 'opening', openingId: op.id };
    group.add(mesh);
    parts.push(mesh);
    return mesh;
  };

  // Left jamb, right jamb, head lintel
  addBox(frameThick, H, frameDepth, -0.5 * W + 0.5 * frameThick, sill + 0.5 * H, 0, frameMat);
  addBox(frameThick, H, frameDepth, +0.5 * W - 0.5 * frameThick, sill + 0.5 * H, 0, frameMat);
  addBox(W, frameThick, frameDepth, 0, sill + H - 0.5 * frameThick, 0, frameMat);

  if (isWindow) {
    // Window sill bar
    addBox(W + 0.04, frameThick, frameDepth + 0.04, 0, sill + 0.5 * frameThick, 0, frameMat);
    // Translucent glass pane
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0x8fd3ff,
      roughness: 0.12,
      metalness: 0.15,
      transparent: true,
      opacity: 0.42,
    });
    addBox(
      Math.max(W - 2 * frameThick, 0.05),
      Math.max(H - 2 * frameThick, 0.05),
      0.025,
      0,
      sill + 0.5 * H,
      0,
      glassMat
    );
  } else {
    // Door leaf pivoted at left jamb, slightly opened in the solved swing direction
    const leafW = Math.max(W - 2 * frameThick, 0.2);
    const leafH = Math.max(H - frameThick - 0.01, 0.5);
    const leafMat = new THREE.MeshStandardMaterial({
      color: isFront ? 0x9c4a25 : 0xc69667,
      roughness: 0.5,
      metalness: 0.05,
    });

    // Local -Z is +wall_normal, so swing_sign (+1 along normal) swings toward -Z
    const swingZSign = -Math.sign(op.swing_sign || 1);
    const pivot = new THREE.Group();
    pivot.position.set(-0.5 * W + frameThick, 0, 0);
    pivot.rotation.y = swingZSign < 0 ? 0.56 : -0.56;

    const leaf = new THREE.Mesh(new THREE.BoxGeometry(leafW, leafH, 0.042), leafMat);
    leaf.position.set(0.5 * leafW, 0.5 * leafH + 0.005, 0);
    leaf.castShadow = true;
    leaf.receiveShadow = true;
    leaf.userData = { kind: 'opening', openingId: op.id };
    pivot.add(leaf);
    group.add(pivot);
    parts.push(leaf);

    // Subtle 90-degree floor swing arc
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
      opacity: 0.55,
    });
    group.add(new THREE.Line(arcGeo, arcMat));

    // Invisible easy-pick hit volume filling the doorway opening
    const hitMat = new THREE.MeshBasicMaterial({ visible: false });
    const hitBox = new THREE.Mesh(new THREE.BoxGeometry(W, H, frameDepth + 0.06), hitMat);
    hitBox.position.set(0, sill + 0.5 * H, 0);
    hitBox.userData = { kind: 'opening', openingId: op.id };
    group.add(hitBox);
  }

  // Left & Right Jamb Resize Handles (shown only when this opening is selected)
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

    // Slightly wider invisible hit box for effortless grabbing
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

  group.userData = {
    kind: 'opening',
    openingId: op.id,
    hostWallId: op.host_wall_id,
    spec: op,
    highlightParts: parts,
    handleContainer,
    resizeHandles,
  };
  return group;
}

function buildFloorPolygonMesh(room, yPos, roughness = 0.85) {
  const coords = room.coords;
  if (!coords || coords.length < 3) return null;
  const shape = new THREE.Shape();
  shape.moveTo(coords[0][0], coords[0][1]);
  for (let i = 1; i < coords.length; i++) {
    shape.lineTo(coords[i][0], coords[i][1]);
  }
  shape.closePath();

  const geo = new THREE.ShapeGeometry(shape);
  const mat = new THREE.MeshStandardMaterial({
    color: room.color,
    roughness,
    metalness: 0.02,
  });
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

function buildRailingGroup(railing) {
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

  const railMat = new THREE.MeshStandardMaterial({
    color: 0x526072,
    roughness: 0.4,
    metalness: 0.45,
  });
  const panelMat = new THREE.MeshStandardMaterial({
    color: 0xa5c4d4,
    roughness: 0.2,
    metalness: 0.1,
    transparent: true,
    opacity: 0.28,
  });

  const parts = [];
  const topBar = new THREE.Mesh(new THREE.BoxGeometry(L, 0.05, 0.06), railMat);
  topBar.position.set(0.5 * L, H - 0.025, 0);
  topBar.castShadow = true;
  topBar.userData = { kind: 'railing', railingId: railing.id };
  group.add(topBar);
  parts.push(topBar);

  const curb = new THREE.Mesh(new THREE.BoxGeometry(L, 0.07, 0.075), railMat);
  curb.position.set(0.5 * L, 0.035, 0);
  curb.userData = { kind: 'railing', railingId: railing.id };
  group.add(curb);
  parts.push(curb);

  const panel = new THREE.Mesh(
    new THREE.BoxGeometry(Math.max(L - 0.04, 0.02), Math.max(H - 0.14, 0.1), 0.018),
    panelMat
  );
  panel.position.set(0.5 * L, 0.07 + 0.5 * Math.max(H - 0.14, 0.1), 0);
  panel.userData = { kind: 'railing', railingId: railing.id };
  group.add(panel);

  const postCount = Math.max(2, Math.round(L / 1.1) + 1);
  const postGeo = new THREE.BoxGeometry(0.035, H, 0.035);
  for (let i = 0; i < postCount; i++) {
    const t = (i / (postCount - 1)) * L;
    const post = new THREE.Mesh(postGeo, railMat);
    post.position.set(t, 0.5 * H, 0);
    post.castShadow = true;
    post.userData = { kind: 'railing', railingId: railing.id };
    group.add(post);
  }

  // Easy-pick invisible volume along the railing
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

  // Top disc + vertical beacon rod (visible subtly when nearby wall is active, bright on hover/select)
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.08, 18), capMat);
  cap.position.set(0, wallHeight + 0.05, 0);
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
  rod.userData = { kind: 'corner', cornerId: corner.id };
  group.add(rod);

  // Compact invisible hit cylinder right on the corner axis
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

  // Subtle dashed floor threshold strip (non-intrusive until hovered or selected)
  const pts = [new THREE.Vector3(0.05, 0.014, 0), new THREE.Vector3(L - 0.05, 0.014, 0)];
  const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
  const lineMat = new THREE.LineDashedMaterial({
    color: 0x64748b,
    dashSize: 0.16,
    gapSize: 0.12,
    transparent: true,
    opacity: 0.65,
  });
  const line = new THREE.Line(lineGeo, lineMat);
  line.computeLineDistances();
  line.userData = { kind: 'seam', seamId: seam.id };
  group.add(line);

  // Subtle glowing floor highlight ribbon (shown on hover/select)
  const ribbonMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
  });
  const ribbon = new THREE.Mesh(new THREE.PlaneGeometry(Math.max(L - 0.06, 0.08), 0.14), ribbonMat);
  ribbon.rotation.x = -Math.PI / 2;
  ribbon.position.set(0.5 * L, 0.011, 0);
  ribbon.userData = { kind: 'seam', seamId: seam.id };
  group.add(ribbon);

  // Easy-pick invisible floor strip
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
  };
  return group;
}

/**
 * Build the complete Three.js floorplan group and lookup maps from a serialized `ViewerScene`.
 */
export function buildSceneObjects(sceneData, { showLabels = true } = {}) {
  const root = new THREE.Group();
  const wallGroups = new Map();
  const openingGroups = new Map();
  const cornerGroups = new Map();
  const railingGroups = new Map();
  const roomMeshes = new Map();
  const roomLabels = new Map();
  const seamGroups = new Map();
  const labelGroup = new THREE.Group();
  labelGroup.visible = showLabels;

  const wallH = sceneData.config?.wall_height_m ?? 2.8;

  // 1. Base structural floor slab under boundary
  if (sceneData.boundary_coords && sceneData.boundary_coords.length >= 3) {
    const bndShape = new THREE.Shape();
    const pts = sceneData.boundary_coords;
    bndShape.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) bndShape.lineTo(pts[i][0], pts[i][1]);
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

  // 2. Room floor pads & labels
  for (const room of sceneData.rooms || []) {
    const yPos = room.is_external ? -0.001 : 0.003;
    const floorMesh = buildFloorPolygonMesh(room, yPos, room.is_external ? 0.92 : 0.8);
    if (floorMesh) {
      root.add(floorMesh);
      roomMeshes.set(room.id, floorMesh);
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

  // 4. Extruded architectural walls with true rectangular openings
  const edgeLineMat = new THREE.LineBasicMaterial({
    color: 0x3a4352,
    transparent: true,
    opacity: 0.45,
  });

  for (const wall of sceneData.walls || []) {
    const wGroup = new THREE.Group();
    const [x0, y0] = wall.p0;
    const [ux, uy] = wall.tangent;
    wGroup.position.set(x0, 0, -y0);
    wGroup.rotation.y = Math.atan2(uy, ux);

    const wallGeo = buildWallExtrusionGeometry(wall);
    const wallMat = new THREE.MeshStandardMaterial({
      color: wall.is_external ? 0xd9dde4 : 0xf1f3f7,
      roughness: 0.78,
      metalness: 0.03,
    });
    const wallMesh = new THREE.Mesh(wallGeo, wallMat);
    wallMesh.castShadow = true;
    wallMesh.receiveShadow = true;
    wallMesh.userData = { kind: 'wall', wallId: wall.id };
    wGroup.add(wallMesh);

    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(wallGeo, 28), edgeLineMat);
    wGroup.add(edges);

    wGroup.userData = {
      kind: 'wall',
      wallId: wall.id,
      spec: wall,
      mesh: wallMesh,
      baseColor: wall.is_external ? 0xd9dde4 : 0xf1f3f7,
    };
    root.add(wGroup);
    wallGroups.set(wall.id, wGroup);

    for (const op of wall.openings || []) {
      const opGroup = buildOpeningGroup(op);
      root.add(opGroup);
      openingGroups.set(op.id, opGroup);
    }
  }

  for (const op of sceneData.unhosted_openings || []) {
    const opGroup = buildOpeningGroup(op);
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
    const rg = buildRailingGroup(r);
    root.add(rg);
    railingGroups.set(r.id, rg);
  }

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
  };
}

/**
 * Cleanly dispose GPU geometries, materials, and textures when replacing the scene.
 */
export function disposeObject3D(obj) {
  if (!obj) return;
  obj.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (m.map) m.map.dispose();
        m.dispose();
      }
    }
  });
}
