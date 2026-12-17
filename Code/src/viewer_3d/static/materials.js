import * as THREE from 'three';
import { generateAllPBRTextureBuffers } from './textureWorker.js';

/**
 * 100% offline realistic procedural PBR material library for architectural visualization.
 *
 * Uses smooth multi-octave tileable 2D value noise (fBM) — zero synthetic sine-wave stripes —
 * at full 1024x1024 resolution for floors, generated off the main thread in `textureWorker.js`
 * (with automatic synchronous fallback) so startup never freezes the UI.
 */

function makeDataTexture(rgba, size, { isColor = true, repeatX = 1, repeatY = 1 } = {}) {
  const tex = new THREE.DataTexture(rgba, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 16;
  tex.flipY = false;
  tex.userData = { sharedLib: true };
  tex.needsUpdate = true;
  return tex;
}

function wrapBufferSet(bufSet) {
  const optsColor = { isColor: true, repeatX: bufSet.repeatX, repeatY: bufSet.repeatY };
  const optsData = { isColor: false, repeatX: bufSet.repeatX, repeatY: bufSet.repeatY };
  return {
    map: bufSet.albedo ? makeDataTexture(bufSet.albedo, bufSet.size, optsColor) : null,
    roughnessMap: bufSet.rough ? makeDataTexture(bufSet.rough, bufSet.size, optsData) : null,
    normalMap: bufSet.normal ? makeDataTexture(bufSet.normal, bufSet.size, optsData) : null,
  };
}

/**
 * Room surface albedo RGB (linearized) used by the GI baker for authentic indirect color bleed.
 */
export function getRoomBounceAlbedo(roomType) {
  switch (roomType) {
    case 'living':
    case 'foyer':
    case 'corridor':
    case 'stair':
      return [0.54, 0.39, 0.24]; // Warm European oak bounce
    case 'bedroom':
      return [0.60, 0.46, 0.32]; // Light natural oak bounce
    case 'bathroom':
      return [0.68, 0.65, 0.59]; // Warm travertine limestone
    case 'kitchen':
      return [0.59, 0.58, 0.55]; // Honed architectural stone
    case 'balcony':
      return [0.56, 0.52, 0.46]; // Exterior stone pavers
    default:
      return [0.58, 0.54, 0.48];
  }
}

export class MaterialLibrary {
  constructor() {
    this._ready = false;
    this._preparePromise = null;
    this.oakWarm = null;
    this.oakSoft = null;
    this.tileKitchen = null;
    this.tileBath = null;
    this.balconyStone = null;
    this.plaster = null;
    this.doorWood = null;
  }

  _installSets(rawSets) {
    this.oakWarm = wrapBufferSet(rawSets.oakWarm);
    this.oakSoft = wrapBufferSet(rawSets.oakSoft);
    this.tileKitchen = wrapBufferSet(rawSets.tileKitchen);
    this.tileBath = wrapBufferSet(rawSets.tileBath);
    this.balconyStone = wrapBufferSet(rawSets.balconyStone);
    this.plaster = wrapBufferSet(rawSets.plaster);
    this.doorWood = wrapBufferSet(rawSets.doorWood);
    this._ready = true;
  }

  /**
   * Synchronously populate texture sets if accessed before `prepareAsync()` finishes.
   */
  ensureReadySync() {
    if (this._ready) return;
    this._installSets(generateAllPBRTextureBuffers());
  }

  /**
   * Generate all PBR texture buffers off-thread in `textureWorker.js` in parallel with renderer init.
   * Falls back cleanly to fast synchronous generation if Web Workers are unavailable.
   */
  prepareAsync() {
    if (this._ready) return Promise.resolve();
    if (this._preparePromise) return this._preparePromise;

    this._preparePromise = new Promise((resolve) => {
      if (typeof Worker === 'undefined') {
        this.ensureReadySync();
        resolve();
        return;
      }
      let worker = null;
      const fallback = () => {
        if (worker) {
          try {
            worker.terminate();
          } catch (_) {}
          worker = null;
        }
        if (!this._ready) this.ensureReadySync();
        resolve();
      };
      try {
        worker = new Worker('/static/textureWorker.js', { type: 'module' });
        worker.onmessage = (ev) => {
          const msg = ev.data;
          try {
            worker.terminate();
          } catch (_) {}
          worker = null;
          if (msg && msg.type === 'ready' && msg.sets) {
            if (!this._ready) this._installSets(msg.sets);
            resolve();
          } else {
            fallback();
          }
        };
        worker.onerror = () => fallback();
        worker.postMessage({ type: 'generate' });
      } catch (_) {
        fallback();
      }
    });
    return this._preparePromise;
  }

  _floorSetForRoom(roomType) {
    this.ensureReadySync();
    if (roomType === 'balcony') return this.balconyStone;
    if (roomType === 'bathroom') return this.tileBath;
    if (roomType === 'kitchen') return this.tileKitchen;
    if (roomType === 'bedroom') return this.oakSoft;
    return this.oakWarm;
  }

  createFloorMaterial(room, materialMode = 'realistic') {
    const isPlan = materialMode === 'plan';
    const set = this._floorSetForRoom(room.type);
    const isTile = room.type === 'bathroom' || room.type === 'kitchen';
    const mat = new THREE.MeshStandardMaterial({
      color: isPlan ? new THREE.Color(room.color || '#dcdcdc') : new THREE.Color(0xffffff),
      map: isPlan ? null : set.map,
      normalMap: set.normalMap,
      normalScale: new THREE.Vector2(isPlan ? 0.12 : isTile ? 0.28 : 0.36, isPlan ? 0.12 : isTile ? 0.28 : 0.36),
      roughnessMap: set.roughnessMap,
      roughness: isPlan ? 0.82 : 1.0,
      metalness: 0.02,
      envMapIntensity: isPlan ? 0.30 : isTile ? 0.88 : 0.72,
    });
    mat.userData = { roomType: room.type, planColor: room.color || '#dcdcdc', isFloorMat: true };
    return mat;
  }

  applyMaterialModeToFloor(mat, room, materialMode) {
    if (!mat) return;
    const isPlan = materialMode === 'plan';
    const set = this._floorSetForRoom(room.type);
    const isTile = room.type === 'bathroom' || room.type === 'kitchen';
    mat.color.set(isPlan ? room.color || '#dcdcdc' : '#ffffff');
    mat.map = isPlan ? null : set.map;
    const ns = isPlan ? 0.12 : isTile ? 0.28 : 0.36;
    mat.normalScale.set(ns, ns);
    mat.roughness = isPlan ? 0.82 : 1.0;
    mat.envMapIntensity = isPlan ? 0.30 : isTile ? 0.88 : 0.72;
    mat.needsUpdate = true;
  }

  createWallMaterial(wall) {
    this.ensureReadySync();
    return new THREE.MeshStandardMaterial({
      color: wall.is_external ? 0xd0cac0 : 0xe9e4db,
      normalMap: this.plaster.normalMap,
      normalScale: new THREE.Vector2(0.18, 0.18),
      roughnessMap: this.plaster.roughnessMap,
      roughness: 1.0,
      metalness: 0.01,
      envMapIntensity: 0.32,
    });
  }

  createCeilingMaterial() {
    this.ensureReadySync();
    return new THREE.MeshStandardMaterial({
      color: 0xf4f2ed,
      normalMap: this.plaster.normalMap,
      normalScale: new THREE.Vector2(0.12, 0.12),
      roughnessMap: this.plaster.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      envMapIntensity: 0.22,
    });
  }

  createRoofTopMaterial() {
    return new THREE.MeshStandardMaterial({
      color: 0x4f555f,
      roughness: 0.88,
      metalness: 0.04,
      envMapIntensity: 0.3,
    });
  }

  createBaseboardMaterial() {
    return new THREE.MeshStandardMaterial({
      color: 0xf6f4ef,
      roughness: 0.38,
      metalness: 0.02,
      envMapIntensity: 0.45,
    });
  }

  createOpeningFrameMaterial(opType) {
    this.ensureReadySync();
    const isWindow = opType === 'window';
    const isFront = opType === 'front_door';
    if (isWindow) {
      return new THREE.MeshStandardMaterial({
        color: 0x262d36,
        roughness: 0.30,
        metalness: 0.62,
        envMapIntensity: 0.95,
      });
    }
    return new THREE.MeshStandardMaterial({
      color: isFront ? 0x522e19 : 0x7c5738,
      normalMap: this.doorWood.normalMap,
      normalScale: new THREE.Vector2(0.24, 0.24),
      roughnessMap: this.doorWood.roughnessMap,
      roughness: 0.92,
      metalness: 0.04,
      envMapIntensity: 0.55,
    });
  }

  createDoorLeafMaterial(isFront) {
    this.ensureReadySync();
    return new THREE.MeshStandardMaterial({
      color: isFront ? 0x734429 : 0xbd8e60,
      map: this.doorWood.map,
      normalMap: this.doorWood.normalMap,
      normalScale: new THREE.Vector2(0.28, 0.28),
      roughnessMap: this.doorWood.roughnessMap,
      roughness: 0.88,
      metalness: 0.04,
      envMapIntensity: 0.58,
    });
  }

  createBrushedMetalMaterial(colorHex = 0xd2c8b4) {
    return new THREE.MeshStandardMaterial({
      color: colorHex,
      roughness: 0.24,
      metalness: 0.86,
      envMapIntensity: 1.15,
    });
  }

  createGlassMaterial(opacity = 0.22) {
    return new THREE.MeshPhysicalMaterial({
      color: 0xcbe4f5,
      roughness: 0.05,
      metalness: 0.04,
      reflectivity: 0.94,
      ior: 1.5,
      transparent: true,
      opacity,
      envMapIntensity: 1.35,
      depthWrite: false,
    });
  }
}

export function isSharedLibraryTexture(tex) {
  return Boolean(tex && tex.userData && tex.userData.sharedLib);
}
