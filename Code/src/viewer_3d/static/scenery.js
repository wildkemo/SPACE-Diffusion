import * as THREE from 'three';

/**
 * 100% offline realistic static 5th-floor Urban Parkside District scenery.
 *
 * Places the apartment on the 5th floor (FLOOR_ELEVATION_M = 13.6 m above street level = 4 stories below)
 * overlooking:
 *  - Matching 4-story limestone/concrete host building podium with recessed windows & floor cornices
 *  - Detailed urban boulevard grid: textured asphalt, dashed lanes, zebra crosswalks, granite curbs,
 *    street-level cars (with glowing headlights/taillights at dusk/night), and warm street-lamp light pools
 *  - Lush Central Park: stone-coped lawn beds, pedestrian walkways, rippled reflective pond with stone coping
 *    & fountain, benches, manicured hedges, multi-cluster deciduous trees, and Italian cypresses
 *  - 40+ multi-part 3-to-8 story mid-rise residential buildings with masonry/glass roughness maps,
 *    darker retail ground floors, projecting balconies, raised rooftop parapets, HVAC units, and penthouses
 *  - 2-tier distant downtown glass skyline (with night aviation beacons) & layered rolling mountain ridges
 */

export const FLOOR_ELEVATION_M = 13.6;
export const STREET_Y = -FLOOR_ELEVATION_M;

function makeSeededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Pure deterministic neighborhood building layout with guaranteed safe setback clearance
 * around the host apartment and an open sunset park vista on the west/south-west side.
 */
export function generateNeighborhoodBuildings(bounds) {
  const cx = bounds?.center_x ?? 6;
  const cz = -(bounds?.center_y ?? 5);
  const span = Math.max(bounds?.span ?? 14, 10);
  // Generous open park & boulevard setback (>= 44 m) so the 5th-floor view feels wide and unobstructed
  const minClearR = Math.max(44.0, span * 1.15 + 26.0);
  const rand = makeSeededRand(20261217);

  const buildings = [];
  const ringRadii = [minClearR + 18, minClearR + 58];
  const paletteIdxCount = 5;

  for (let rIdx = 0; rIdx < ringRadii.length; rIdx++) {
    const baseR = ringRadii[rIdx];
    const count = rIdx === 0 ? 10 : 14;
    for (let i = 0; i < count; i++) {
      const baseAngle = (i / count) * Math.PI * 2 + rIdx * 0.34;
      const angle = baseAngle + (rand() - 0.5) * 0.14;

      // Leave a wide, sweeping 180-degree open park & lake vista (south, west, north-west)
      const normAng = ((angle % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
      if (rIdx === 0 && normAng > 1.45 && normAng < 4.55) {
        continue;
      }
      if (rIdx === 1 && normAng > 2.05 && normAng < 4.05) {
        continue;
      }

      const dist = baseR + (rand() - 0.5) * 10.0;
      const bx = cx + Math.cos(angle) * dist;
      const bz = cz + Math.sin(angle) * dist;

      const w = 12.0 + rand() * 8.5;
      const d = 10.5 + rand() * 7.5;
      const footprintR = 0.5 * Math.hypot(w, d);
      if (Math.hypot(bx - cx, bz - cz) - footprintR < minClearR) continue;

      // Keep nearby residences graceful 3-to-5 stories (never towering over our 5th floor!)
      const stories =
        rIdx === 0
          ? 3 + Math.floor(rand() * 3) // 3-5 stories
          : 4 + Math.floor(rand() * 3); // 4-6 stories
      const h = stories * 3.35 + 0.9;

      // Wide landscaped spacing between every building (>= 18m gap)
      let overlaps = false;
      for (const prev of buildings) {
        const minSep = footprintR + 0.5 * Math.hypot(prev.w, prev.d) + 18.0;
        if (Math.hypot(bx - prev.x, bz - prev.z) < minSep) {
          overlaps = true;
          break;
        }
      }
      if (overlaps) continue;

      const rotY = Math.floor(rand() * 4) * (Math.PI / 2);
      buildings.push({
        x: bx,
        z: bz,
        w,
        d,
        h,
        stories,
        rotY,
        ring: rIdx,
        paletteIdx: Math.floor(rand() * paletteIdxCount),
        hasPenthouse: rand() > 0.45,
        hasBalconies: rIdx === 0 && rand() > 0.25,
      });
    }
  }
  return { buildings, minClearR, cx, cz, span };
}

/**
 * Generates realistic architectural PBR facade maps (albedo + roughnessMap + emissiveMap):
 * - Masonry cladding (brick courses / limestone ashlar / fluted concrete) stays matte (roughness ~0.88)
 * - Recessed glass windows stay glossy (roughness ~0.10) to reflect Golden Hour / Sunset skies!
 * - Subtle interior curtain/blind depth by day + cozy randomized warm interior rooms at night
 */
function createArchitecturalFacadeSet(style, seed) {
  const size = 512;
  const cols = 4;
  const rows = 4;
  const cellW = size / cols;
  const cellH = size / rows;
  const rand = makeSeededRand(seed);

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext('2d');

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d');

  const emitCanvas = document.createElement('canvas');
  emitCanvas.width = size;
  emitCanvas.height = size;
  const eCtx = emitCanvas.getContext('2d');

  // Base masonry color & matte roughness
  aCtx.fillStyle = style.wall;
  aCtx.fillRect(0, 0, size, size);
  rCtx.fillStyle = '#e0e0e0'; // ~0.88 matte masonry
  rCtx.fillRect(0, 0, size, size);
  eCtx.fillStyle = '#000000';
  eCtx.fillRect(0, 0, size, size);

  // Architectural cladding texture (brick courses or limestone ashlar blocks)
  if (style.pattern === 'brick') {
    const bh = 8;
    const bw = 24;
    for (let y = 0; y < size; y += bh) {
      const off = ((y / bh) % 2) * (bw * 0.5);
      for (let x = -bw; x < size; x += bw) {
        const shade = (rand() - 0.5) * 18;
        aCtx.fillStyle = shade > 0 ? `rgba(255,240,220,${shade / 240})` : `rgba(25,15,10,${-shade / 200})`;
        aCtx.fillRect(x + off + 1, y + 1, bw - 2, bh - 2);
      }
      aCtx.fillStyle = 'rgba(220,210,198,0.16)';
      aCtx.fillRect(0, y, size, 1);
    }
  } else {
    // Limestone ashlar / architectural precast panels
    const panelH = 32;
    const panelW = 64;
    for (let y = 0; y < size; y += panelH) {
      for (let x = 0; x < size; x += panelW) {
        const delta = (rand() - 0.5) * 14;
        aCtx.fillStyle = delta > 0 ? `rgba(255,252,244,${delta / 220})` : `rgba(20,22,26,${-delta / 220})`;
        aCtx.fillRect(x + 1, y + 1, panelW - 2, panelH - 2);
      }
      aCtx.fillStyle = 'rgba(0,0,0,0.09)';
      aCtx.fillRect(0, y, size, 1.5);
    }
  }

  for (let r = 0; r < rows; r++) {
    const y0 = r * cellH;
    // Story slab spandrel band + subtle shadow line underneath
    aCtx.fillStyle = style.ledge;
    aCtx.fillRect(0, y0, size, 10);
    aCtx.fillStyle = 'rgba(0,0,0,0.22)';
    aCtx.fillRect(0, y0 + 10, size, 4);

    for (let c = 0; c < cols; c++) {
      const x0 = c * cellW;
      const padX = style.wideWindows ? 12 : 18;
      const padTop = 22;
      const padBot = 24;
      const wx = x0 + padX;
      const wy = y0 + padTop;
      const ww = cellW - padX * 2;
      const wh = cellH - padTop - padBot;

      // Deep shadowed architectural window reveal
      aCtx.fillStyle = 'rgba(15,18,24,0.65)';
      aCtx.fillRect(wx - 5, wy - 5, ww + 10, wh + 10);

      // Dark anodized aluminum frame
      aCtx.fillStyle = '#1f252e';
      aCtx.fillRect(wx - 3, wy - 3, ww + 6, wh + 6);

      // Projecting stone sill
      aCtx.fillStyle = style.ledge;
      aCtx.fillRect(wx - 7, wy + wh + 3, ww + 14, 6);

      // Glossy glass roughness on window panes (reflects sunset/golden sky!)
      rCtx.fillStyle = '#1a1a1a'; // ~0.10 glossy glass
      rCtx.fillRect(wx, wy, ww, wh);

      // Subtle interior room depth + curtain/blind variation behind glass
      const grad = aCtx.createLinearGradient(wx, wy, wx, wy + wh);
      grad.addColorStop(0, '#364a62');
      grad.addColorStop(0.45, '#1e2c3c');
      grad.addColorStop(1, '#121a24');
      aCtx.fillStyle = grad;
      aCtx.fillRect(wx, wy, ww, wh);

      // Occasional soft pale interior blinds/curtains in upper half of daytime windows
      if (rand() > 0.55) {
        const blindH = wh * (0.25 + rand() * 0.35);
        aCtx.fillStyle = 'rgba(218, 212, 200, 0.28)';
        aCtx.fillRect(wx + 2, wy + 2, ww - 4, blindH);
      }

      // Mullions (vertical + subtle transom bar)
      aCtx.fillStyle = '#1f252e';
      aCtx.fillRect(wx + ww * 0.5 - 2, wy, 4, wh);
      aCtx.fillRect(wx, wy + wh * 0.28, ww, 3);
      rCtx.fillStyle = '#808080';
      rCtx.fillRect(wx + ww * 0.5 - 2, wy, 4, wh);

      // Warm cozy illuminated interior rooms for Sunset / Blue Hour / Night
      const litRoll = rand();
      if (litRoll > 0.38) {
        const tone = rand();
        const topCol =
          tone < 0.45
            ? 'rgba(255, 194, 112, 0.96)'
            : tone < 0.80
              ? 'rgba(255, 224, 168, 0.90)'
              : 'rgba(255, 164, 82, 0.94)';
        const midCol = tone < 0.45 ? 'rgba(225, 148, 72, 0.72)' : 'rgba(210, 162, 102, 0.65)';
        const eGrad = eCtx.createLinearGradient(wx, wy, wx, wy + wh);
        eGrad.addColorStop(0, topCol);
        eGrad.addColorStop(0.65, midCol);
        eGrad.addColorStop(1, 'rgba(90, 58, 32, 0.38)');
        eCtx.fillStyle = eGrad;
        eCtx.fillRect(wx + 2, wy + 2, ww - 4, wh - 4);
        // Subtle curtain silhouette or shelf shadow in lit rooms for lived-in realism
        if (rand() > 0.5) {
          eCtx.fillStyle = 'rgba(40, 24, 12, 0.42)';
          eCtx.fillRect(wx + 2, wy + 2, ww * 0.22, wh - 4);
        }
        eCtx.fillStyle = '#000000';
        eCtx.fillRect(wx + ww * 0.5 - 2, wy, 4, wh);
        eCtx.fillRect(wx, wy + wh * 0.28, ww, 3);
      }
    }
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.colorSpace = THREE.NoColorSpace;

  const emissiveMap = new THREE.CanvasTexture(emitCanvas);
  emissiveMap.wrapS = THREE.RepeatWrapping;
  emissiveMap.wrapT = THREE.RepeatWrapping;
  emissiveMap.colorSpace = THREE.SRGBColorSpace;

  return { map, roughnessMap, emissiveMap };
}

/**
 * Generates realistic asphalt road texture with fine mineral aggregate and warm dashed centerline.
 */
function createAsphaltTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = makeSeededRand(4411);

  ctx.fillStyle = '#2d3138';
  ctx.fillRect(0, 0, size, size);
  for (let i = 0; i < 4500; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const v = 34 + Math.floor(rand() * 34);
    ctx.fillStyle = `rgb(${v},${v + 2},${v + 5})`;
    ctx.fillRect(x, y, 2, 2);
  }
  // Subtle tire-wear tracks
  ctx.fillStyle = 'rgba(20,22,26,0.22)';
  ctx.fillRect(size * 0.20, 0, size * 0.16, size);
  ctx.fillRect(size * 0.64, 0, size * 0.16, size);

  // Crisp dashed center divider
  ctx.fillStyle = 'rgba(235, 224, 196, 0.72)';
  ctx.fillRect(size * 0.5 - 3, 28, 6, 86);
  ctx.fillRect(size * 0.5 - 3, 156, 6, 86);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/**
 * Generates subtle rippled normal map for the urban park reflective pond.
 */
function createWaterNormalTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    const v = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const dx = Math.cos(u * 4 + v * 2) * 0.16 + Math.cos(u * 9 - v * 5) * 0.08;
      const dy = Math.sin(u * 3 - v * 5) * 0.16 + Math.sin(u * 7 + v * 8) * 0.08;
      const idx = (y * size + x) * 4;
      img.data[idx] = Math.round((dx * 0.5 + 0.5) * 255);
      img.data[idx + 1] = Math.round((dy * 0.5 + 0.5) * 255);
      img.data[idx + 2] = 250;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 5);
  tex.colorSpace = THREE.NoColorSpace;
  return tex;
}

/**
 * Generates a soft warm radial ground glow pool texture for street lamps at Sunset/Blue Hour/Night.
 */
function createLampPoolTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 64);
  g.addColorStop(0, 'rgba(255, 198, 118, 0.85)');
  g.addColorStop(0.35, 'rgba(255, 178, 92, 0.42)');
  g.addColorStop(0.75, 'rgba(255, 152, 68, 0.10)');
  g.addColorStop(1, 'rgba(255, 140, 60, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Generates an organic meadow/urban-park ground texture.
 */
function createGroundTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = makeSeededRand(8123);

  ctx.fillStyle = '#3f5234';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 650; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const r = 8 + rand() * 32;
    ctx.fillStyle = rand() > 0.48 ? 'rgba(92, 116, 62, 0.16)' : 'rgba(42, 58, 34, 0.18)';
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(16, 16);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class UrbanScenery {
  constructor(scene) {
    this.scene = scene;
    this.root = new THREE.Group();
    this.root.visible = false;
    this.scene.add(this.root);

    this.podiumGroup = new THREE.Group();
    this.worldGroup = new THREE.Group();
    this.root.add(this.podiumGroup);
    this.root.add(this.worldGroup);

    this.emissiveBuildingMats = [];
    this.streetLampGlowMat = null;
    this.lampPoolMat = null;
    this.carHeadlightMat = null;
    this.carTaillightMat = null;
    this.beaconMat = null;
    this.waterMat = null;
    this.nearHillsMat = null;
    this.farHillsMat = null;
    this._currentCityGlow = 0.16;
    this._lastBoundsKey = '';

    // 5 rich realistic urban architectural facade palettes (brick, travertine, limestone, slate, warm stucco)
    const styles = [
      { wall: '#b97b5d', ledge: '#d6c8b6', pattern: 'brick', wideWindows: false }, // Warm terracotta brick
      { wall: '#cbbba4', ledge: '#e2dacb', pattern: 'stone', wideWindows: true },  // Warm travertine
      { wall: '#d2ccc2', ledge: '#e4dfd7', pattern: 'stone', wideWindows: false }, // Cream limestone
      { wall: '#8f969e', ledge: '#b6bcc4', pattern: 'stone', wideWindows: true },  // Modern architectural slate
      { wall: '#c3a483', ledge: '#ded2c0', pattern: 'brick', wideWindows: false }, // Sandstone brick
    ];
    this.facadeMats = styles.map((st, i) => {
      const { map, roughnessMap, emissiveMap } = createArchitecturalFacadeSet(st, 3100 + i * 211);
      const mat = new THREE.MeshStandardMaterial({
        map,
        roughnessMap,
        roughness: 1.0,
        metalness: 0.12,
        emissive: new THREE.Color(0xffc77a),
        emissiveMap,
        emissiveIntensity: 0.16,
        envMapIntensity: 0.95,
      });
      this.emissiveBuildingMats.push(mat);
      return mat;
    });

    const hostFacade = createArchitecturalFacadeSet(
      { wall: '#cfc6b8', ledge: '#e5dfd4', pattern: 'stone', wideWindows: true },
      9182
    );
    this.hostPodiumMat = new THREE.MeshStandardMaterial({
      map: hostFacade.map,
      roughnessMap: hostFacade.roughnessMap,
      roughness: 1.0,
      metalness: 0.08,
      emissive: new THREE.Color(0xffc982),
      emissiveMap: hostFacade.emissiveMap,
      emissiveIntensity: 0.16,
      envMapIntensity: 0.85,
    });
    this.emissiveBuildingMats.push(this.hostPodiumMat);

    this.groundTex = createGroundTexture();
    this.asphaltTex = createAsphaltTexture();
    this.asphaltTex.repeat.set(1, 24);
    this.roadMat = new THREE.MeshStandardMaterial({
      map: this.asphaltTex,
      roughness: 0.86,
      metalness: 0.04,
    });
    this.waterNormalTex = createWaterNormalTexture();
    this.lampPoolTex = createLampPoolTexture();
  }

  setVisible(visible) {
    this.root.visible = Boolean(visible);
  }

  updateMood(preset) {
    const glow = preset?.cityGlow ?? 0.16;
    this._currentCityGlow = glow;
    for (const m of this.emissiveBuildingMats) {
      m.emissiveIntensity = glow * 1.25;
    }
    if (this.streetLampGlowMat) {
      this.streetLampGlowMat.emissiveIntensity = 0.25 + glow * 3.0;
    }
    if (this.lampPoolMat) {
      this.lampPoolMat.opacity = Math.min(0.88, glow * 0.72);
    }
    if (this.carHeadlightMat) {
      this.carHeadlightMat.emissiveIntensity = 0.2 + glow * 2.8;
    }
    if (this.carTaillightMat) {
      this.carTaillightMat.emissiveIntensity = 0.2 + glow * 2.4;
    }
    if (this.beaconMat) {
      this.beaconMat.emissiveIntensity = 0.15 + glow * 3.2;
    }
    if (this.nearHillsMat && preset?.fogColor !== undefined) {
      const haze = new THREE.Color(preset.fogColor);
      this.nearHillsMat.color.setHex(0x364a38).lerp(haze, 0.36);
      if (this.farHillsMat) {
        this.farHillsMat.color.setHex(0x2c3c4c).lerp(haze, 0.62);
      }
    }
  }

  rebuildForScene(sceneData) {
    if (!sceneData) return;
    this._rebuildHostPodium(sceneData);

    const b = sceneData.bounds || { center_x: 6, center_y: 5, span: 14 };
    const bKey = `${Math.round(b.center_x)}_${Math.round(b.center_y)}_${Math.round(b.span / 3)}`;
    if (bKey !== this._lastBoundsKey) {
      this._lastBoundsKey = bKey;
      this._rebuildNeighborhood(b);
    }
  }

  _clearGroup(grp) {
    while (grp.children.length > 0) {
      const ch = grp.children.pop();
      ch.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) {
            if (m && !this.facadeMats.includes(m) && m !== this.hostPodiumMat && m !== this.roadMat) {
              m.dispose();
            }
          }
        }
      });
    }
  }

  _rebuildHostPodium(sceneData) {
    this._clearGroup(this.podiumGroup);
    const poly =
      sceneData.boundary_coords && sceneData.boundary_coords.length >= 3
        ? sceneData.boundary_coords
        : sceneData.roof_polygons?.[0];
    if (!poly || poly.length < 3) return;

    const shape = new THREE.Shape();
    shape.moveTo(poly[0][0], poly[0][1]);
    for (let i = 1; i < poly.length; i++) shape.lineTo(poly[i][0], poly[i][1]);
    shape.closePath();

    // 4 full residential stories directly beneath our 5th-floor unit
    const podiumH = FLOOR_ELEVATION_M - 0.2;
    const geo = new THREE.ExtrudeGeometry(shape, { depth: podiumH, bevelEnabled: false });
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, -FLOOR_ELEVATION_M, 0);

    const pos = geo.attributes.position;
    const norm = geo.attributes.normal;
    const uv = new Float32Array(pos.count * 2);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const nx = Math.abs(norm.getX(i));
      const horiz = nx > 0.5 ? z : x;
      uv[i * 2] = horiz / 11.0;
      uv[i * 2 + 1] = (y - STREET_Y) / 13.4;
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));

    const podiumMesh = new THREE.Mesh(geo, this.hostPodiumMat);
    podiumMesh.receiveShadow = true;
    this.podiumGroup.add(podiumMesh);

    // Protruding limestone architectural slab bands for floors 1-4 (strictly below y = -0.22 m so they NEVER clip apartment floors!)
    const bandMat = new THREE.MeshStandardMaterial({ color: 0xddd6c9, roughness: 0.70, metalness: 0.04 });
    for (const sy of [-0.44, -3.68, -7.00, -10.34]) {
      const bandGeo = new THREE.ExtrudeGeometry(shape, {
        depth: 0.20,
        bevelEnabled: true,
        bevelThickness: 0.02,
        bevelSize: 0.16,
        bevelSegments: 1,
      });
      bandGeo.rotateX(-Math.PI / 2);
      bandGeo.translate(0, sy, 0);
      const bandMesh = new THREE.Mesh(bandGeo, bandMat);
      bandMesh.receiveShadow = true;
      this.podiumGroup.add(bandMesh);
    }

    // Raised granite sidewalk plaza & curb around our building base at street level
    const b = sceneData.bounds || { center_x: 6, center_y: 5, span: 14 };
    const plinthW = b.max_x - b.min_x + 8.5;
    const plinthD = b.max_y - b.min_y + 8.5;
    const sidewalkMat = new THREE.MeshStandardMaterial({ color: 0xb7b0a4, roughness: 0.86, metalness: 0.02 });
    const curbMat = new THREE.MeshStandardMaterial({ color: 0x8e8980, roughness: 0.82 });

    const sidewalk = new THREE.Mesh(new THREE.BoxGeometry(plinthW, 0.22, plinthD), sidewalkMat);
    sidewalk.position.set(b.center_x, STREET_Y + 0.11, -b.center_y);
    sidewalk.receiveShadow = true;
    this.podiumGroup.add(sidewalk);

    const curb = new THREE.Mesh(new THREE.BoxGeometry(plinthW + 0.35, 0.16, plinthD + 0.35), curbMat);
    curb.position.set(b.center_x, STREET_Y + 0.08, -b.center_y);
    this.podiumGroup.add(curb);
  }

  _rebuildNeighborhood(bounds) {
    this._clearGroup(this.worldGroup);
    const { buildings, minClearR, cx, cz } = generateNeighborhoodBuildings(bounds);
    const rand = makeSeededRand(515099);
    const dummy = new THREE.Object3D();

    // 1. Expansive open parkland & meadow terrain at street level
    const groundMat = new THREE.MeshStandardMaterial({
      map: this.groundTex,
      roughness: 0.94,
      metalness: 0.0,
      envMapIntensity: 0.32,
    });
    const ground = new THREE.Mesh(new THREE.CircleGeometry(460, 64), groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(cx, STREET_Y, cz);
    ground.receiveShadow = true;
    this.worldGroup.add(ground);

    // 2. Clean Boulevards framing our block with generous landscaped setbacks
    const roadOffset = Math.max(19.0, (bounds?.span ?? 14) * 0.72 + 10.5);
    const roadW = 9.6;
    const roadLen = 360;

    const hRoadGeo = new THREE.PlaneGeometry(roadW, roadLen);
    const vRoadGeo = new THREE.PlaneGeometry(roadW, roadLen);

    for (const dz of [roadOffset, -roadOffset]) {
      const m = new THREE.Mesh(hRoadGeo, this.roadMat);
      m.rotation.set(-Math.PI / 2, 0, Math.PI / 2);
      m.position.set(cx, STREET_Y + 0.035, cz + dz);
      m.receiveShadow = true;
      this.worldGroup.add(m);
    }
    for (const dx of [roadOffset, -roadOffset]) {
      const m = new THREE.Mesh(vRoadGeo, this.roadMat);
      m.rotation.x = -Math.PI / 2;
      m.position.set(cx + dx, STREET_Y + 0.04, cz);
      m.receiveShadow = true;
      this.worldGroup.add(m);
    }

    // Crisp zebra crosswalk stripes at all 4 boulevard intersections
    const stripeMat = new THREE.MeshStandardMaterial({ color: 0xe6e2d8, roughness: 0.82 });
    const stripeGeo = new THREE.PlaneGeometry(0.55, 3.0);
    const crosswalks = [];
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const ix = cx + sx * roadOffset;
        const iz = cz + sz * roadOffset;
        for (let k = -3; k <= 3; k++) {
          crosswalks.push([ix + k * 1.15, iz - sz * 6.8, 0]);
          crosswalks.push([ix - sx * 6.8, iz + k * 1.15, Math.PI / 2]);
        }
      }
    }
    const cwMesh = new THREE.InstancedMesh(stripeGeo, stripeMat, crosswalks.length);
    for (let i = 0; i < crosswalks.length; i++) {
      const [wx, wz, rot] = crosswalks[i];
      dummy.position.set(wx, STREET_Y + 0.055, wz);
      dummy.rotation.set(-Math.PI / 2, 0, rot);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      cwMesh.setMatrixAt(i, dummy.matrix);
    }
    cwMesh.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(cwMesh);

    // 3. Sweeping Open Central Park & Reflective Lake (West/South-West Vista)
    const parkX = cx - roadOffset - 32;
    const parkZ = cz + 10;
    const lawnMat = new THREE.MeshStandardMaterial({ color: 0x4c6b39, roughness: 0.94 });
    const parkBed = new THREE.Mesh(new THREE.CylinderGeometry(48, 49, 0.22, 56), lawnMat);
    parkBed.position.set(parkX, STREET_Y + 0.11, parkZ);
    this.worldGroup.add(parkBed);

    // Warm stone circular promenade & radial park walkways
    const stonePathMat = new THREE.MeshStandardMaterial({ color: 0xc8bca8, roughness: 0.88 });
    const plaza = new THREE.Mesh(new THREE.RingGeometry(15.6, 19.4, 56), stonePathMat);
    plaza.rotation.x = -Math.PI / 2;
    plaza.scale.set(1.38, 0.86, 1);
    plaza.position.set(parkX - 2.0, STREET_Y + 0.23, parkZ + 2.0);
    this.worldGroup.add(plaza);

    for (const ang of [0, Math.PI * 0.5, Math.PI, Math.PI * 1.5]) {
      const walk = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 46), stonePathMat);
      walk.rotation.set(-Math.PI / 2, 0, ang);
      walk.position.set(parkX - 2.0 + Math.cos(ang) * 20, STREET_Y + 0.228, parkZ + 2.0 + Math.sin(ang) * 20);
      this.worldGroup.add(walk);
    }

    // Scenic lake stone coping rim + rippled reflective water catching sunrise/golden/sunset clouds!
    const copingMat = new THREE.MeshStandardMaterial({ color: 0xd2c9ba, roughness: 0.78 });
    const coping = new THREE.Mesh(new THREE.TorusGeometry(15.4, 0.45, 10, 56), copingMat);
    coping.rotation.x = Math.PI / 2;
    coping.scale.set(1.38, 0.86, 0.65);
    coping.position.set(parkX - 2.0, STREET_Y + 0.34, parkZ + 2.0);
    this.worldGroup.add(coping);

    this.waterMat = new THREE.MeshPhysicalMaterial({
      color: 0x1d3b4d,
      normalMap: this.waterNormalTex,
      normalScale: new THREE.Vector2(0.32, 0.32),
      roughness: 0.06,
      metalness: 0.10,
      reflectivity: 0.96,
      ior: 1.33,
      envMapIntensity: 1.55,
    });
    const pond = new THREE.Mesh(new THREE.CircleGeometry(15.2, 48), this.waterMat);
    pond.rotation.x = -Math.PI / 2;
    pond.scale.set(1.38, 0.86, 1);
    pond.position.set(parkX - 2.0, STREET_Y + 0.26, parkZ + 2.0);
    this.worldGroup.add(pond);

    // Architectural stone fountain basin + translucent water plume at lake center
    const fBase = new THREE.Mesh(new THREE.CylinderGeometry(1.9, 2.5, 0.9, 20), copingMat);
    fBase.position.set(parkX - 2.0, STREET_Y + 0.56, parkZ + 2.0);
    this.worldGroup.add(fBase);
    const fJetMat = new THREE.MeshStandardMaterial({
      color: 0xe6f4ff,
      transparent: true,
      opacity: 0.52,
      roughness: 0.2,
    });
    const fJet = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.85, 3.2, 12), fJetMat);
    fJet.position.set(parkX - 2.0, STREET_Y + 2.4, parkZ + 2.0);
    this.worldGroup.add(fJet);

    // 4. Multi-Part 3D Architectural Mid-Rise Buildings (Retail Base + Facade + Parapet Rim + HVAC + Balconies)
    const roofMembraneMat = new THREE.MeshStandardMaterial({ color: 0x454952, roughness: 0.92 });
    const parapetMat = new THREE.MeshStandardMaterial({ color: 0xd4cdc0, roughness: 0.75 });
    const podiumBaseMat = new THREE.MeshStandardMaterial({ color: 0x3a3d44, roughness: 0.72, metalness: 0.15 });
    const hvacMat = new THREE.MeshStandardMaterial({ color: 0x7c838d, roughness: 0.55, metalness: 0.45 });
    const balcSlabMat = new THREE.MeshStandardMaterial({ color: 0xdcd5c9, roughness: 0.72 });
    const balcGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0xaad2ec,
      roughness: 0.08,
      metalness: 0.08,
      transparent: true,
      opacity: 0.42,
      envMapIntensity: 1.25,
    });

    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    const parapetBoxes = [];
    const hvacBoxes = [];
    const balcSlabs = [];
    const balcRails = [];

    for (const b of buildings) {
      // Ground-floor dark stone retail/lobby podium (3.6m)
      const baseH = 3.6;
      const baseMesh = new THREE.Mesh(unitBox, podiumBaseMat);
      baseMesh.scale.set(b.w + 0.25, baseH, b.d + 0.25);
      baseMesh.position.set(b.x, STREET_Y + baseH * 0.5, b.z);
      baseMesh.rotation.y = b.rotY;
      this.worldGroup.add(baseMesh);

      // Upper residential tower with PBR masonry/glass facade
      const upperH = Math.max(4.0, b.h - baseH);
      const fMat = this.facadeMats[b.paletteIdx % this.facadeMats.length];
      const tower = new THREE.Mesh(unitBox, [fMat, fMat, roofMembraneMat, roofMembraneMat, fMat, fMat]);
      tower.scale.set(b.w, upperH, b.d);
      tower.position.set(b.x, STREET_Y + baseH + upperH * 0.5, b.z);
      tower.rotation.y = b.rotY;
      tower.receiveShadow = true;
      this.worldGroup.add(tower);

      const topY = STREET_Y + b.h;
      const cosR = Math.cos(b.rotY);
      const sinR = Math.sin(b.rotY);
      const toWorld = (lx, lz) => [b.x + lx * cosR + lz * sinR, b.z - lx * sinR + lz * cosR];

      // 4-sided raised rooftop parapet rim (authentic recessed flat roof seen from 5th floor!)
      const pT = 0.42;
      const pH = 0.95;
      const [nX, nZ] = toWorld(0, b.d * 0.5 - pT * 0.5);
      const [sX, sZ] = toWorld(0, -b.d * 0.5 + pT * 0.5);
      const [eX, eZ] = toWorld(b.w * 0.5 - pT * 0.5, 0);
      const [wX, wZ] = toWorld(-b.w * 0.5 + pT * 0.5, 0);
      parapetBoxes.push([nX, topY + pH * 0.5, nZ, b.w, pH, pT, b.rotY]);
      parapetBoxes.push([sX, topY + pH * 0.5, sZ, b.w, pH, pT, b.rotY]);
      parapetBoxes.push([eX, topY + pH * 0.5, eZ, pT, pH, b.d, b.rotY]);
      parapetBoxes.push([wX, topY + pH * 0.5, wZ, pT, pH, b.d, b.rotY]);

      // Rooftop elevator bulkhead / penthouse + HVAC chillers
      if (b.hasPenthouse) {
        const [phX, phZ] = toWorld(b.w * 0.14, -b.d * 0.12);
        parapetBoxes.push([phX, topY + 1.45, phZ, b.w * 0.36, 2.9, b.d * 0.34, b.rotY]);
      }
      const [acX, acZ] = toWorld(-b.w * 0.22, b.d * 0.18);
      hvacBoxes.push([acX, topY + 0.65, acZ, 2.2, 1.3, 1.5, b.rotY]);
      hvacBoxes.push([acX + 2.4 * cosR, topY + 0.55, acZ - 2.4 * sinR, 1.5, 1.1, 1.2, b.rotY]);

      // Projecting 3D architectural balconies on inner-ring buildings facing the neighborhood
      if (b.hasBalconies) {
        const numBalcStories = Math.min(b.stories - 1, 5);
        for (let st = 1; st <= numBalcStories; st++) {
          const by = STREET_Y + baseH + (st - 0.5) * 3.35;
          for (const side of [-1, 1]) {
            const [bxW, bzW] = toWorld(0, side * (b.d * 0.5 + 0.55));
            const bw = b.w * 0.52;
            balcSlabs.push([bxW, by - 0.5, bzW, bw, 0.18, 1.15, b.rotY]);
            const [rxW, rzW] = toWorld(0, side * (b.d * 0.5 + 1.06));
            balcRails.push([rxW, by + 0.08, rzW, bw, 1.0, 0.06, b.rotY]);
          }
        }
      }
    }

    const addInstancedBoxes = (arr, mat) => {
      if (!arr.length) return;
      const im = new THREE.InstancedMesh(unitBox, mat, arr.length);
      for (let i = 0; i < arr.length; i++) {
        const [x, y, z, sx, sy, sz, ry] = arr[i];
        dummy.position.set(x, y, z);
        dummy.rotation.set(0, ry, 0);
        dummy.scale.set(sx, sy, sz);
        dummy.updateMatrix();
        im.setMatrixAt(i, dummy.matrix);
      }
      im.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(im);
    };
    addInstancedBoxes(parapetBoxes, parapetMat);
    addInstancedBoxes(hvacBoxes, hvacMat);
    addInstancedBoxes(balcSlabs, balcSlabMat);
    addInstancedBoxes(balcRails, balcGlassMat);

    // 5. Realistic Multi-Cluster Botanical Trees (Broad Deciduous Oaks + Slender Italian Cypresses + Hedges)
    const oakTrees = [];
    const cypressTrees = [];
    // Avenue boulevard trees along all 4 sides of our street
    for (let t = -84; t <= 84; t += 11.5) {
      const jit = (rand() - 0.5) * 1.1;
      oakTrees.push([cx + t + jit, cz + roadOffset - 6.6, 0.95 + rand() * 0.25]);
      oakTrees.push([cx + t + jit, cz - roadOffset + 6.6, 0.95 + rand() * 0.25]);
      oakTrees.push([cx + roadOffset - 6.6, cz + t + jit, 0.95 + rand() * 0.25]);
      oakTrees.push([cx - roadOffset + 6.6, cz + t + jit, 0.95 + rand() * 0.25]);
    }
    // Formal Italian cypresses framing the park lake promenade
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2;
      cypressTrees.push([parkX - 2.0 + Math.cos(a) * 24.5, parkZ + 2.0 + Math.sin(a) * 16.5, 0.95 + rand() * 0.4]);
    }
    // Natural multi-species park & greenbelt tree groves (open sunlit clearings!)
    for (let i = 0; i < 155; i++) {
      const ang = rand() * Math.PI * 2;
      const rad = 24.0 + rand() * 92;
      const tx = parkX + Math.cos(ang) * rad;
      const tz = parkZ + Math.sin(ang) * rad;
      if (Math.hypot(tx - cx, tz - cz) < roadOffset - 4.0) continue;
      if (Math.abs(tx - (cx + roadOffset)) < 6.0 || Math.abs(tx - (cx - roadOffset)) < 6.0) continue;
      if (Math.abs(tz - (cz + roadOffset)) < 6.0 || Math.abs(tz - (cz - roadOffset)) < 6.0) continue;
      let insideBld = false;
      for (const b of buildings) {
        if (Math.abs(tx - b.x) < b.w * 0.65 + 3.2 && Math.abs(tz - b.z) < b.d * 0.65 + 3.2) {
          insideBld = true;
          break;
        }
      }
      if (!insideBld) {
        if (rand() > 0.84) cypressTrees.push([tx, tz, 0.85 + rand() * 0.55]);
        else oakTrees.push([tx, tz, 0.88 + rand() * 0.62]);
      }
    }

    // Build organic multi-cluster deciduous trees (each tree = trunk + 5 overlapping shaded/sunlit crown puffs!)
    const trunkGeo = new THREE.CylinderGeometry(0.14, 0.28, 4.2, 7);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x4b382a, roughness: 0.95 });
    const puffGeo = new THREE.SphereGeometry(1.65, 10, 8);
    const leafMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.86, metalness: 0.0 });

    const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, oakTrees.length);
    const puffsPerTree = 5;
    const crowns = new THREE.InstancedMesh(puffGeo, leafMat, oakTrees.length * puffsPerTree);

    const treePalettes = [
      [0x2f5029, 0x456b35, 0x5c8040], // Deep park oak
      [0x3a5b2c, 0x527739, 0x6f9045], // Sunlit plane tree
      [0x27472a, 0x3b6136, 0x4f7842], // Lush urban linden
      [0x6b5629, 0x8f7133, 0xb28a3d], // Warm autumn-gold accent tree
    ];
    const tmpCol = new THREE.Color();

    let puffIdx = 0;
    for (let i = 0; i < oakTrees.length; i++) {
      const [tx, tz, sc] = oakTrees[i];
      const hSc = sc * (0.92 + rand() * 0.35);
      dummy.position.set(tx, STREET_Y + 2.1 * hSc, tz);
      dummy.scale.set(sc, hSc, sc);
      dummy.rotation.set(0, rand() * Math.PI * 2, 0);
      dummy.updateMatrix();
      trunks.setMatrixAt(i, dummy.matrix);

      const pal = treePalettes[Math.floor(rand() * treePalettes.length)];
      const baseCrownY = STREET_Y + 4.4 * hSc;
      // 1 lower-center dark core + 3 mid-ring puffs + 1 bright sunlit top crown puff
      const offsets = [
        [0, 0.0, 0, 1.25, 0.92, pal[0]],
        [1.15, 0.35, 0.45, 0.92, 0.78, pal[1]],
        [-1.05, 0.45, 0.65, 0.95, 0.80, pal[1]],
        [0.15, 0.40, -1.12, 0.90, 0.76, pal[1]],
        [0.10, 1.35, 0.05, 0.96, 0.82, pal[2]],
      ];
      const rotTree = rand() * Math.PI * 2;
      const cT = Math.cos(rotTree);
      const sT = Math.sin(rotTree);
      for (const [ox, oy, oz, rSc, ySc, hex] of offsets) {
        const wx = tx + (ox * cT - oz * sT) * sc;
        const wz = tz + (ox * sT + oz * cT) * sc;
        dummy.position.set(wx, baseCrownY + oy * hSc, wz);
        dummy.scale.set(sc * rSc, hSc * ySc, sc * rSc);
        dummy.rotation.set(0, rand() * Math.PI, 0);
        dummy.updateMatrix();
        crowns.setMatrixAt(puffIdx, dummy.matrix);
        tmpCol.setHex(hex);
        crowns.setColorAt(puffIdx, tmpCol);
        puffIdx++;
      }
    }
    trunks.instanceMatrix.needsUpdate = true;
    crowns.instanceMatrix.needsUpdate = true;
    if (crowns.instanceColor) crowns.instanceColor.needsUpdate = true;
    this.worldGroup.add(trunks);
    this.worldGroup.add(crowns);

    // Slender Italian Cypresses (layered dark evergreen spires)
    if (cypressTrees.length > 0) {
      const cypGeo = new THREE.ConeGeometry(1.1, 8.8, 9);
      const cypMat = new THREE.MeshStandardMaterial({ color: 0x264228, roughness: 0.9 });
      const cypMesh = new THREE.InstancedMesh(cypGeo, cypMat, cypressTrees.length);
      for (let i = 0; i < cypressTrees.length; i++) {
        const [tx, tz, sc] = cypressTrees[i];
        dummy.position.set(tx, STREET_Y + 4.6 * sc, tz);
        dummy.scale.set(sc * 0.85, sc, sc * 0.85);
        dummy.rotation.set(0, rand() * Math.PI, 0);
        dummy.updateMatrix();
        cypMesh.setMatrixAt(i, dummy.matrix);
      }
      cypMesh.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(cypMesh);
    }

    // 6. Street-Level Sedans along the Boulevards (with glowing headlights & red taillights at night!)
    const cars = [];
    for (let t = -76; t <= 76; t += 19) {
      cars.push([cx + t + (rand() - 0.5) * 6, cz + roadOffset - 2.3, 0]);
      cars.push([cx + t + (rand() - 0.5) * 6, cz - roadOffset + 2.3, Math.PI]);
      cars.push([cx + roadOffset - 2.3, cz + t + (rand() - 0.5) * 6, Math.PI * 0.5]);
      cars.push([cx - roadOffset + 2.3, cz + t + (rand() - 0.5) * 6, -Math.PI * 0.5]);
    }
    const carBodyMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.28, metalness: 0.65, envMapIntensity: 1.2 });
    const carCabMat = new THREE.MeshStandardMaterial({ color: 0x1e2630, roughness: 0.14, metalness: 0.35 });
    this.carHeadlightMat = new THREE.MeshStandardMaterial({
      color: 0xfff8e6,
      emissive: new THREE.Color(0xffe6b0),
      emissiveIntensity: 0.2 + this._currentCityGlow * 2.8,
    });
    this.carTaillightMat = new THREE.MeshStandardMaterial({
      color: 0xcc2222,
      emissive: new THREE.Color(0xff2e2e),
      emissiveIntensity: 0.2 + this._currentCityGlow * 2.4,
    });

    const carColors = [0xd4d7dc, 0x2c323b, 0x5c6878, 0x8e3a32, 0x2f435a, 0xa89f92];
    const carBodyInst = new THREE.InstancedMesh(unitBox, carBodyMat, cars.length);
    const carCabInst = new THREE.InstancedMesh(unitBox, carCabMat, cars.length);
    const carHeadInst = new THREE.InstancedMesh(unitBox, this.carHeadlightMat, cars.length);
    const carTailInst = new THREE.InstancedMesh(unitBox, this.carTaillightMat, cars.length);

    for (let i = 0; i < cars.length; i++) {
      const [kx, kz, ry] = cars[i];
      const cosC = Math.cos(ry);
      const sinC = Math.sin(ry);
      dummy.position.set(kx, STREET_Y + 0.52, kz);
      dummy.rotation.set(0, ry, 0);
      dummy.scale.set(4.3, 0.72, 1.85);
      dummy.updateMatrix();
      carBodyInst.setMatrixAt(i, dummy.matrix);
      tmpCol.setHex(carColors[Math.floor(rand() * carColors.length)]);
      carBodyInst.setColorAt(i, tmpCol);

      dummy.position.set(kx - 0.25 * cosC, STREET_Y + 1.08, kz + 0.25 * sinC);
      dummy.scale.set(2.2, 0.56, 1.62);
      dummy.updateMatrix();
      carCabInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(kx + 2.16 * cosC, STREET_Y + 0.56, kz - 2.16 * sinC);
      dummy.scale.set(0.08, 0.20, 1.48);
      dummy.updateMatrix();
      carHeadInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(kx - 2.16 * cosC, STREET_Y + 0.58, kz + 2.16 * sinC);
      dummy.scale.set(0.08, 0.18, 1.48);
      dummy.updateMatrix();
      carTailInst.setMatrixAt(i, dummy.matrix);
    }
    carBodyInst.instanceMatrix.needsUpdate = true;
    if (carBodyInst.instanceColor) carBodyInst.instanceColor.needsUpdate = true;
    carCabInst.instanceMatrix.needsUpdate = true;
    carHeadInst.instanceMatrix.needsUpdate = true;
    carTailInst.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(carBodyInst, carCabInst, carHeadInst, carTailInst);

    // 7. Boulevard & Park Street Lamps with Warm Ground Light Pools at Sunset / Blue Hour / Night
    const lampCoords = [];
    for (let t = -72; t <= 72; t += 18) {
      lampCoords.push([cx + t, cz + roadOffset - 5.4]);
      lampCoords.push([cx + t, cz - roadOffset + 5.4]);
      lampCoords.push([cx + roadOffset - 5.4, cz + t]);
      lampCoords.push([cx - roadOffset + 5.4, cz + t]);
    }
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + 0.2;
      lampCoords.push([parkX - 1.5 + Math.cos(a) * 16.5, parkZ + 1.5 + Math.sin(a) * 11.8]);
    }
    const postGeo = new THREE.CylinderGeometry(0.07, 0.11, 5.4, 7);
    const postMat = new THREE.MeshStandardMaterial({ color: 0x22262e, roughness: 0.45, metalness: 0.72 });
    const bulbGeo = new THREE.SphereGeometry(0.24, 8, 8);
    this.streetLampGlowMat = new THREE.MeshStandardMaterial({
      color: 0xfff0d4,
      emissive: new THREE.Color(0xffb454),
      emissiveIntensity: 0.25 + this._currentCityGlow * 3.0,
      roughness: 0.2,
    });
    const poolGeo = new THREE.PlaneGeometry(9.5, 9.5);
    this.lampPoolMat = new THREE.MeshBasicMaterial({
      map: this.lampPoolTex,
      transparent: true,
      opacity: Math.min(0.88, this._currentCityGlow * 0.72),
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const lampPosts = new THREE.InstancedMesh(postGeo, postMat, lampCoords.length);
    const lampBulbs = new THREE.InstancedMesh(bulbGeo, this.streetLampGlowMat, lampCoords.length);
    const lampPools = new THREE.InstancedMesh(poolGeo, this.lampPoolMat, lampCoords.length);
    for (let i = 0; i < lampCoords.length; i++) {
      const [lx, lz] = lampCoords[i];
      dummy.position.set(lx, STREET_Y + 2.7, lz);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      lampPosts.setMatrixAt(i, dummy.matrix);

      dummy.position.set(lx, STREET_Y + 5.45, lz);
      dummy.updateMatrix();
      lampBulbs.setMatrixAt(i, dummy.matrix);

      dummy.position.set(lx, STREET_Y + 0.26, lz);
      dummy.rotation.set(-Math.PI / 2, 0, 0);
      dummy.updateMatrix();
      lampPools.setMatrixAt(i, dummy.matrix);
    }
    lampPosts.instanceMatrix.needsUpdate = true;
    lampBulbs.instanceMatrix.needsUpdate = true;
    lampPools.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(lampPosts, lampBulbs, lampPools);

    // 8. Graceful Distant Downtown Skyline (pushed far onto one horizon arc at 175-255m!)
    const skyCount = 22;
    const skyline = new THREE.InstancedMesh(unitBox, this.facadeMats[3], skyCount);
    const beaconPositions = [];
    for (let i = 0; i < skyCount; i++) {
      // Cluster distant skyline gracefully along the north-east / east horizon leaving west park & sunset wide open!
      const ang = -1.15 + (i / skyCount) * 2.5 + (rand() - 0.5) * 0.12;
      const dist = 178 + rand() * 76;
      const sw = 12 + rand() * 14;
      const sd = 12 + rand() * 13;
      const sh = 24 + rand() * 44;
      const sx = cx + Math.cos(ang) * dist;
      const sz = cz + Math.sin(ang) * dist;
      dummy.position.set(sx, STREET_Y + sh * 0.5, sz);
      dummy.scale.set(sw, sh, sd);
      dummy.rotation.set(0, rand() * Math.PI, 0);
      dummy.updateMatrix();
      skyline.setMatrixAt(i, dummy.matrix);
      if (sh > 52) beaconPositions.push([sx, STREET_Y + sh + 0.8, sz]);
    }
    skyline.instanceMatrix.needsUpdate = true;
    this.worldGroup.add(skyline);

    if (beaconPositions.length > 0) {
      this.beaconMat = new THREE.MeshStandardMaterial({
        color: 0xff4444,
        emissive: new THREE.Color(0xff2a2a),
        emissiveIntensity: 0.15 + this._currentCityGlow * 3.2,
      });
      const beacons = new THREE.InstancedMesh(new THREE.SphereGeometry(0.45, 6, 6), this.beaconMat, beaconPositions.length);
      for (let i = 0; i < beaconPositions.length; i++) {
        const [bx, by, bz] = beaconPositions[i];
        dummy.position.set(bx, by, bz);
        dummy.scale.set(1, 1, 1);
        dummy.rotation.set(0, 0, 0);
        dummy.updateMatrix();
        beacons.setMatrixAt(i, dummy.matrix);
      }
      beacons.instanceMatrix.needsUpdate = true;
      this.worldGroup.add(beacons);
    }

    // 9. Two-Layer Rolling Horizon Hills & Distant Mountain Silhouette Ring
    const buildHillRing = (rTop, rBot, baseH, amp1, amp2, phase, colorHex) => {
      const geo = new THREE.CylinderGeometry(rTop, rBot, baseH, 84, 1, true);
      const hp = geo.attributes.position;
      for (let i = 0; i < hp.count; i++) {
        const vx = hp.getX(i);
        const vy = hp.getY(i);
        const vz = hp.getZ(i);
        if (vy > 0) {
          const a = Math.atan2(vz, vx);
          const ridge =
            Math.sin(a * 3 + phase) * amp1 +
            Math.cos(a * 7 - phase * 1.4) * amp2 +
            Math.sin(a * 13 + phase * 2.1) * (amp2 * 0.45);
          hp.setY(i, baseH * 0.45 + ridge);
        } else {
          hp.setY(i, -baseH * 0.5);
        }
      }
      geo.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({
        color: colorHex,
        roughness: 0.96,
        metalness: 0.0,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(cx, STREET_Y + baseH * 0.35, cz);
      this.worldGroup.add(mesh);
      return mat;
    };

    this.nearHillsMat = buildHillRing(290, 365, 26, 8.5, 4.5, 0.4, 0x3b4d3c);
    this.farHillsMat = buildHillRing(385, 470, 52, 18.0, 9.0, 1.9, 0x364454);
  }

  dispose() {
    this._clearGroup(this.podiumGroup);
    this._clearGroup(this.worldGroup);
    for (const m of this.emissiveBuildingMats) {
      if (m.map) m.map.dispose();
      if (m.roughnessMap) m.roughnessMap.dispose();
      if (m.emissiveMap) m.emissiveMap.dispose();
      m.dispose();
    }
    if (this.roadMat) this.roadMat.dispose();
    if (this.groundTex) this.groundTex.dispose();
    if (this.asphaltTex) this.asphaltTex.dispose();
    if (this.waterNormalTex) this.waterNormalTex.dispose();
    if (this.lampPoolTex) this.lampPoolTex.dispose();
  }
}
