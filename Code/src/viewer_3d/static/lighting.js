import * as THREE from 'three';

/**
 * Physically-based offline HDR cloudscape sky generator (1024x512), PMREM IBL,
 * 6 cinematic lighting moods (Sunrise, Daylight, Golden Hour [default], Sunset, Blue Hour, Night),
 * calibrated AgX exposure, and a single tightly-fitted shadow-casting sun light.
 */

export const LIGHTING_PRESETS = {
  sunrise: {
    label: 'Sunrise',
    elevationDeg: 9.5,
    azimuthDeg: 84,
    sunColor: [1.0, 0.72, 0.50],
    sunIntensity: 1.95,
    skyZenith: [0.16, 0.25, 0.56],
    skyMid: [0.46, 0.45, 0.64],
    skyHorizon: [1.0, 0.62, 0.44],
    cloudLit: [1.0, 0.76, 0.56],
    cloudShadow: [0.36, 0.34, 0.50],
    cloudDensity: 0.46,
    groundColor: [0.22, 0.17, 0.16],
    envIntensity: 0.62,
    hemiIntensity: 0.24,
    downlightScale: 0.0,
    cityGlow: 0.12,
    stars: 0.0,
    exposure: 0.96,
    fogColor: 0xd99b84,
    fogDensity: 0.0042,
    studioBg: 0x1b1922,
  },
  daylight: {
    label: 'Daylight',
    elevationDeg: 42,
    azimuthDeg: 36,
    sunColor: [1.0, 0.96, 0.89],
    sunIntensity: 2.15,
    skyZenith: [0.11, 0.33, 0.78],
    skyMid: [0.30, 0.56, 0.88],
    skyHorizon: [0.74, 0.85, 0.96],
    cloudLit: [1.0, 0.99, 0.96],
    cloudShadow: [0.56, 0.66, 0.80],
    cloudDensity: 0.40,
    groundColor: [0.26, 0.28, 0.24],
    envIntensity: 0.66,
    hemiIntensity: 0.26,
    downlightScale: 0.0,
    cityGlow: 0.0,
    stars: 0.0,
    exposure: 0.92,
    fogColor: 0xbcd3ea,
    fogDensity: 0.0032,
    studioBg: 0x181f29,
  },
  golden: {
    label: 'Golden',
    elevationDeg: 14.5,
    azimuthDeg: -58,
    sunColor: [1.0, 0.68, 0.34],
    sunIntensity: 2.25,
    skyZenith: [0.13, 0.26, 0.58],
    skyMid: [0.46, 0.42, 0.54],
    skyHorizon: [1.0, 0.58, 0.26],
    cloudLit: [1.0, 0.74, 0.38],
    cloudShadow: [0.34, 0.30, 0.44],
    cloudDensity: 0.48,
    groundColor: [0.24, 0.18, 0.13],
    envIntensity: 0.64,
    hemiIntensity: 0.22,
    downlightScale: 0.0,
    cityGlow: 0.08,
    stars: 0.0,
    exposure: 0.96,
    fogColor: 0xd8935c,
    fogDensity: 0.0040,
    studioBg: 0x1d1a1e,
  },
  sunset: {
    label: 'Sunset',
    elevationDeg: 5.5,
    azimuthDeg: -76,
    sunColor: [1.0, 0.44, 0.20],
    sunIntensity: 1.75,
    skyZenith: [0.09, 0.11, 0.32],
    skyMid: [0.42, 0.22, 0.40],
    skyHorizon: [1.0, 0.36, 0.18],
    cloudLit: [1.0, 0.52, 0.26],
    cloudShadow: [0.22, 0.16, 0.32],
    cloudDensity: 0.54,
    groundColor: [0.16, 0.11, 0.12],
    envIntensity: 0.54,
    hemiIntensity: 0.20,
    downlightScale: 0.0,
    cityGlow: 0.52,
    stars: 0.12,
    exposure: 0.98,
    fogColor: 0xb85842,
    fogDensity: 0.0046,
    studioBg: 0x1a141c,
  },
  blue_hour: {
    label: 'Blue Hour',
    elevationDeg: -2.5,
    azimuthDeg: -96,
    sunColor: [0.48, 0.56, 0.92],
    sunIntensity: 0.22,
    skyZenith: [0.025, 0.055, 0.18],
    skyMid: [0.08, 0.15, 0.36],
    skyHorizon: [0.44, 0.24, 0.34],
    cloudLit: [0.56, 0.32, 0.42],
    cloudShadow: [0.07, 0.11, 0.24],
    cloudDensity: 0.44,
    groundColor: [0.05, 0.06, 0.11],
    envIntensity: 0.42,
    hemiIntensity: 0.18,
    downlightScale: 0.0,
    cityGlow: 0.85,
    stars: 0.45,
    exposure: 1.04,
    fogColor: 0x2c3454,
    fogDensity: 0.0048,
    studioBg: 0x101420,
  },
  night: {
    label: 'Night',
    elevationDeg: -18,
    azimuthDeg: -120,
    sunColor: [0.36, 0.48, 0.78],
    sunIntensity: 0.12,
    skyZenith: [0.008, 0.014, 0.048],
    skyMid: [0.018, 0.032, 0.088],
    skyHorizon: [0.075, 0.088, 0.145],
    cloudLit: [0.10, 0.12, 0.19],
    cloudShadow: [0.02, 0.03, 0.06],
    cloudDensity: 0.32,
    groundColor: [0.02, 0.025, 0.04],
    envIntensity: 0.24,
    hemiIntensity: 0.10,
    downlightScale: 2.35,
    cityGlow: 1.25,
    stars: 1.0,
    exposure: 1.08,
    fogColor: 0x131929,
    fogDensity: 0.0052,
    studioBg: 0x0b0e16,
  },
};

// Preset quick-jump clock hours (24h solar clock)
export const PRESET_TIME_HOURS = {
  sunrise: 6.25,
  daylight: 12.5,
  golden: 17.25,
  sunset: 18.6,
  blue_hour: 19.65,
  night: 22.5,
};

// 24-hour atmospheric keyframe curve for smooth continuous Time-of-Day interpolation
const TIME_KEYFRAMES = [
  { h: 0.0, preset: 'night' },
  { h: 4.5, preset: 'night' },
  { h: 5.5, preset: 'blue_hour' },
  { h: 6.3, preset: 'sunrise' },
  { h: 9.2, preset: 'daylight' },
  { h: 14.5, preset: 'daylight' },
  { h: 17.25, preset: 'golden' },
  { h: 18.6, preset: 'sunset' },
  { h: 19.65, preset: 'blue_hour' },
  { h: 21.0, preset: 'night' },
  { h: 24.0, preset: 'night' },
];

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerpVec3(a, b, t) {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function lerpHex(hexA, hexB, t) {
  const rA = (hexA >> 16) & 255, gA = (hexA >> 8) & 255, bA = hexA & 255;
  const rB = (hexB >> 16) & 255, gB = (hexB >> 8) & 255, bB = hexB & 255;
  const r = Math.round(lerp(rA, rB, t));
  const g = Math.round(lerp(gA, gB, t));
  const b = Math.round(lerp(bA, bB, t));
  return (r << 16) | (g << 8) | b;
}

export function formatTimeHours(hours) {
  const hNorm = ((Number(hours) % 24) + 24) % 24;
  const hh = Math.floor(hNorm);
  const mm = Math.round((hNorm - hh) * 60) % 60;
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

export function describeTimeOfDay(hours) {
  const h = ((Number(hours) % 24) + 24) % 24;
  if (h < 5.0 || h >= 20.5) return 'Night';
  if (h < 6.0) return 'Dawn';
  if (h < 7.5) return 'Sunrise';
  if (h < 11.0) return 'Morning';
  if (h < 15.5) return 'Midday';
  if (h < 18.0) return 'Golden Hour';
  if (h < 19.1) return 'Sunset';
  return 'Blue Hour';
}

/**
 * Compute a physically continuous lighting state for any 24-hour clock time `timeHours`
 * and compass offset `azimuthOffsetDeg` (0..360 deg).
 */
export function computeSolarLightingState(timeHours, azimuthOffsetDeg = 0) {
  const h = ((Number(timeHours) % 24) + 24) % 24;
  let k0 = TIME_KEYFRAMES[0];
  let k1 = TIME_KEYFRAMES[TIME_KEYFRAMES.length - 1];
  for (let i = 0; i < TIME_KEYFRAMES.length - 1; i++) {
    if (h >= TIME_KEYFRAMES[i].h && h <= TIME_KEYFRAMES[i + 1].h) {
      k0 = TIME_KEYFRAMES[i];
      k1 = TIME_KEYFRAMES[i + 1];
      break;
    }
  }
  const span = Math.max(1e-4, k1.h - k0.h);
  const rawT = Math.max(0, Math.min(1, (h - k0.h) / span));
  // Smoothstep for natural twilight transitions
  const t = rawT * rawT * (3 - 2 * rawT);

  const p0 = LIGHTING_PRESETS[k0.preset];
  const p1 = LIGHTING_PRESETS[k1.preset];

  // Smooth physical solar arc: peaks at +54 deg at 12:30, crosses 0 deg around 06:00 & 19:00
  const phase = ((h - 6.0) / 13.0) * Math.PI;
  const sinArc = Math.sin(phase);
  const elevationDeg = sinArc >= 0 ? sinArc * 54.0 : Math.max(-24.0, sinArc * 28.0);
  // Natural East (+90) -> South (0) -> West (-90) arc plus user compass rotation
  const baseAzimuth = 96.0 - ((h - 6.0) / 13.0) * 192.0;
  const azimuthDeg = baseAzimuth + Number(azimuthOffsetDeg || 0);

  // Auto interior downlights ramp smoothly from sunset into night
  const autoDownlight =
    elevationDeg >= 8.0
      ? 0.0
      : elevationDeg <= -6.0
        ? 2.35
        : lerp(0.0, 2.35, Math.min(1, Math.max(0, (8.0 - elevationDeg) / 14.0)));

  const autoLampScale =
    elevationDeg >= 10.0
      ? 0.0
      : elevationDeg <= -4.0
        ? 0.85
        : lerp(0.0, 0.85, Math.min(1, Math.max(0, (10.0 - elevationDeg) / 14.0)));

  return {
    label: describeTimeOfDay(h),
    timeHours: h,
    azimuthOffsetDeg: Number(azimuthOffsetDeg || 0),
    elevationDeg,
    azimuthDeg,
    sunColor: lerpVec3(p0.sunColor, p1.sunColor, t),
    sunIntensity: lerp(p0.sunIntensity, p1.sunIntensity, t),
    skyZenith: lerpVec3(p0.skyZenith, p1.skyZenith, t),
    skyMid: lerpVec3(p0.skyMid, p1.skyMid, t),
    skyHorizon: lerpVec3(p0.skyHorizon, p1.skyHorizon, t),
    cloudLit: lerpVec3(p0.cloudLit, p1.cloudLit, t),
    cloudShadow: lerpVec3(p0.cloudShadow, p1.cloudShadow, t),
    cloudDensity: lerp(p0.cloudDensity, p1.cloudDensity, t),
    groundColor: lerpVec3(p0.groundColor, p1.groundColor, t),
    envIntensity: lerp(p0.envIntensity, p1.envIntensity, t),
    hemiIntensity: lerp(p0.hemiIntensity, p1.hemiIntensity, t),
    downlightScale: autoDownlight,
    autoLampScale,
    cityGlow: lerp(p0.cityGlow, p1.cityGlow, t),
    stars: lerp(p0.stars, p1.stars, t),
    exposure: lerp(p0.exposure, p1.exposure, t),
    fogColor: lerpHex(p0.fogColor, p1.fogColor, t),
    fogDensity: lerp(p0.fogDensity, p1.fogDensity, t),
    studioBg: lerpHex(p0.studioBg, p1.studioBg, t),
  };
}

export function sunDirectionFromPreset(preset) {
  const elev = THREE.MathUtils.degToRad(Math.max(preset.elevationDeg, 4.0));
  const azim = THREE.MathUtils.degToRad(preset.azimuthDeg);
  const cosE = Math.cos(elev);
  return new THREE.Vector3(cosE * Math.sin(azim), Math.sin(elev), cosE * Math.cos(azim)).normalize();
}

function sunVisualDirectionFromPreset(preset) {
  const elev = THREE.MathUtils.degToRad(preset.elevationDeg);
  const azim = THREE.MathUtils.degToRad(preset.azimuthDeg);
  const cosE = Math.cos(elev);
  return new THREE.Vector3(cosE * Math.sin(azim), Math.sin(elev), cosE * Math.cos(azim)).normalize();
}

// Fast 2D hash value noise for seamless planar cloud layers projected onto the sky dome
function hash2(ix, iz) {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function noise2(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const n00 = hash2(ix, iz);
  const n10 = hash2(ix + 1, iz);
  const n01 = hash2(ix, iz + 1);
  const n11 = hash2(ix + 1, iz + 1);
  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  return nx0 + (nx1 - nx0) * uz;
}

function fbm2(x, z, octaves = 4) {
  let sum = 0;
  let amp = 0.52;
  let freq = 1.0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise2(x * freq, z * freq);
    freq *= 2.08;
    amp *= 0.48;
  }
  return sum;
}

/**
 * Generates an analytical 512x256 equirectangular HDR Float32 cloudscape sky texture
 * for PMREM IBL reflections and the visible 5th-floor sky dome (~8x faster than 3D fbm3 @ 1024x512).
 */
function generateHDRSkyTexture(preset, sunVisDir) {
  const width = 512;
  const height = 256;
  const data = new Float32Array(width * height * 4);

  const [zr, zg, zb] = preset.skyZenith;
  const [mr, mg, mb] = preset.skyMid;
  const [hr, hg, hb] = preset.skyHorizon;
  const [gr, gg, gb] = preset.groundColor;
  const [sr, sg, sb] = preset.sunColor;
  const [clr, clg, clb] = preset.cloudLit;
  const [csr, csg, csb] = preset.cloudShadow;
  const sunBoost = preset.sunIntensity;
  const cloudDens = preset.cloudDensity ?? 0.45;
  const starsAmt = preset.stars ?? 0.0;

  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    const theta = (1.0 - v) * Math.PI; // 0 = zenith, PI = nadir
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);

    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width;
      const phi = (u - 0.5) * Math.PI * 2;
      const dx = sinT * Math.sin(phi);
      const dy = cosT;
      const dz = sinT * Math.cos(phi);

      let r, g, b;
      if (dy >= 0) {
        // 3-stop atmospheric Rayleigh gradient (Zenith -> Mid -> Horizon)
        const hT = Math.pow(1.0 - dy, 2.35);
        const mT = Math.pow(1.0 - dy, 0.85);
        const baseR = zr + (mr - zr) * mT;
        const baseG = zg + (mg - zg) * mT;
        const baseB = zb + (mb - zb) * mT;
        r = baseR + (hr - baseR) * hT;
        g = baseG + (hg - baseG) * hT;
        b = baseB + (hb - baseB) * hT;

        // Solar glow & HDR sun disk (visible above horizon)
        const cosSun = Math.max(0, dx * sunVisDir.x + dy * sunVisDir.y + dz * sunVisDir.z);
        if (preset.elevationDeg > -4) {
          const wideGlow = Math.pow(cosSun, 6) * 0.34 * Math.max(sunBoost, 0.45);
          const mieHalo = Math.pow(cosSun, 42) * 0.95 * sunBoost;
          const sunDisk = preset.elevationDeg > 0 && cosSun > 0.9993 ? 8.5 * sunBoost : 0.0;
          const sunContrib = wideGlow + mieHalo + sunDisk;
          r += sr * sunContrib;
          g += sg * sunContrib;
          b += sb * sunContrib;
        }

        // Layered procedural 2D planar fBM clouds projected onto sky dome above horizon
        if (dy > 0.025 && cloudDens > 0.05) {
          const invY = 1.0 / (dy + 0.16);
          const cx = dx * invY * 0.72 + 1.3;
          const cz = dz * invY * 0.72 - 0.8;
          const nMain = fbm2(cx * 1.45, cz * 1.45, 4);
          const nDetail = fbm2(cx * 3.1 + 4.2, cz * 3.1 - 2.7, 2);
          const rawCloud = nMain * 0.74 + nDetail * 0.26;
          const thresh = 1.0 - cloudDens;
          if (rawCloud > thresh) {
            const horizFade = Math.min(1.0, (dy - 0.025) / 0.14);
            const cov = Math.min(1.0, ((rawCloud - thresh) / Math.max(cloudDens, 0.15)) * 1.45) * horizFade;
            // Cloud rim-lighting toward the sun + soft shadow underside away from sun
            const silverLining = Math.pow(cosSun, 5) * 0.85 + Math.pow(cosSun, 18) * 0.75;
            const lightFactor = Math.min(1.35, 0.28 + silverLining + (1.0 - cov) * 0.45);
            const cR = csr + (clr - csr) * Math.min(1, lightFactor) + sr * Math.max(0, lightFactor - 1) * 0.85;
            const cG = csg + (clg - csg) * Math.min(1, lightFactor) + sg * Math.max(0, lightFactor - 1) * 0.85;
            const cB = csb + (clb - csb) * Math.min(1, lightFactor) + sb * Math.max(0, lightFactor - 1) * 0.85;
            const alpha = cov * 0.82;
            r = r * (1 - alpha) + cR * alpha;
            g = g * (1 - alpha) + cG * alpha;
            b = b * (1 - alpha) + cB * alpha;
          }
        }

        // Pinpoint stars during Blue Hour & Night
        if (starsAmt > 0.05 && dy > 0.12) {
          const sHash = hash2(x * 3 + 17, y * 3 + 31);
          if (sHash > 0.9962) {
            const tw = ((sHash - 0.9962) / 0.0038) * starsAmt * Math.min(1, (dy - 0.12) * 3.0) * 1.8;
            r += tw * 0.92;
            g += tw * 0.95;
            b += tw * 1.05;
          }
        }
      } else {
        // Smooth atmospheric reflection below horizon matching city/park twilight ground
        const t = Math.min(1.0, Math.pow(-dy, 0.5));
        r = hr * 0.55 * (1 - t) + gr * t;
        g = hg * 0.55 * (1 - t) + gg * t;
        b = hb * 0.55 * (1 - t) + gb * t;
      }

      const idx = (y * width + x) * 4;
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 1.0;
    }
  }

  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.FloatType);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export class LightingRig {
  constructor(renderer, scene) {
    this.renderer = renderer;
    this.scene = scene;
    this.presetKey = 'golden';
    this.timeHours = PRESET_TIME_HOURS.golden;
    this.azimuthOffsetDeg = 0;
    this.ceilingLightsMode = 'auto'; // 'auto' | 'on' | 'off'
    this._activeState = computeSolarLightingState(this.timeHours, this.azimuthOffsetDeg);
    this.quality = 'medium';
    this.mode = '3d';
    this.sceneryVisible = false;
    this.giActive = false;
    this.bounds = { center_x: 5, center_y: 4, span: 14 };

    this.pmrem = new THREE.PMREMGenerator(renderer);
    this._cache = new Map(); // cacheKey -> { rawSkyTex, envRT }
    this._maxSkyCache = 12;

    // 1. Subtle hemisphere ambient fallback (kept low when GI is active for rich shadow contrast)
    this.hemiLight = new THREE.HemisphereLight(0xf6c99b, 0x3b312a, 0.25);
    scene.add(this.hemiLight);

    // 2. Single tightly-fitted shadow-casting sun DirectionalLight
    // Keep shadow.mapSize fixed (2048x2048) after init: resizing ShadowNode's DepthTexture at runtime
    // causes a color/depth attachment size mismatch in Three.js r187 WebGPURenderer.
    this.sunLight = new THREE.DirectionalLight(0xffbe76, 2.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.autoUpdate = false; // Event-driven shadows in Three.js r187 ShadowNode (0 ms during Orbit!)
    this.sunLight.shadow.needsUpdate = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 1;
    this.sunLight.shadow.camera.far = 110;
    this.sunLight.shadow.bias = -0.0004;
    this.sunLight.shadow.normalBias = 0.022;
    this.sunLight.shadow.radius = 2.4;
    scene.add(this.sunLight);
    scene.add(this.sunLight.target);

    // 3. Editor grid (shown ONLY in studio dollhouse Orbit / 2D modes when Scenery is hidden)
    this.gridHelper = null;

    this.applyPreset('golden');
  }

  getPreset() {
    return this._activeState || LIGHTING_PRESETS[this.presetKey] || LIGHTING_PRESETS.golden;
  }

  getEffectiveDownlightScale() {
    const p = this.getPreset();
    if (this.ceilingLightsMode === 'on') return 2.15;
    if (this.ceilingLightsMode === 'off') return 0.0;
    return Number(p.downlightScale || 0.0);
  }

  setCeilingLightsMode(mode) {
    if (mode !== 'auto' && mode !== 'on' && mode !== 'off') mode = 'auto';
    this.ceilingLightsMode = mode;
  }

  getSunDirection() {
    return sunDirectionFromPreset(this.getPreset());
  }

  setQuality(quality) {
    this.quality = quality;
    // Do NOT mutate shadow.mapSize at runtime (Three.js r187 ShadowNode's DepthTexture does not auto-resize
    // with shadowMap.setSize, which breaks framebuffers on High -> Low transitions).
    this.sunLight.shadow.radius = quality === 'high' ? 2.8 : quality === 'medium' ? 2.2 : 1.5;
    this.invalidateShadows();
  }

  invalidateShadows() {
    if (this.sunLight?.shadow) {
      this.sunLight.shadow.needsUpdate = true;
    }
    if (this.renderer?.shadowMap) {
      this.renderer.shadowMap.needsUpdate = true;
    }
  }

  setGIActive(active) {
    this.giActive = Boolean(active);
    this._syncIntensities();
  }

  _syncIntensities() {
    const p = this.getPreset();
    // Keep generic hemisphere fill low once Baked GI arrives so room shadows & warm bounces stay sculpted
    this.hemiLight.intensity = this.giActive ? p.hemiIntensity * 0.42 : p.hemiIntensity * 1.45;
    this.scene.environmentIntensity = this.giActive ? p.envIntensity * 0.82 : p.envIntensity;
    this.renderer.toneMappingExposure = p.exposure;
  }

  _getOrBuildSkyAssets(key, preset) {
    if (this._cache.has(key)) {
      const hit = this._cache.get(key);
      this._cache.delete(key);
      this._cache.set(key, hit);
      return hit;
    }
    const sunVisDir = sunVisualDirectionFromPreset(preset);
    const rawSkyTex = generateHDRSkyTexture(preset, sunVisDir);
    const envRT = this.pmrem.fromEquirectangular(rawSkyTex);
    const entry = { rawSkyTex, envRT };
    this._cache.set(key, entry);
    while (this._cache.size > this._maxSkyCache) {
      const oldestKey = this._cache.keys().next().value;
      const old = this._cache.get(oldestKey);
      this._cache.delete(oldestKey);
      if (old) {
        old.rawSkyTex.dispose();
        old.envRT.dispose();
      }
    }
    return entry;
  }

  _applyState(p, { cacheKey, rebuildSky = true } = {}) {
    this._activeState = p;
    if (rebuildSky) {
      const { rawSkyTex, envRT } = this._getOrBuildSkyAssets(cacheKey, p);
      this._currentSkyTex = rawSkyTex;
      this.scene.environment = envRT.texture;
    }

    this.sunLight.color.setRGB(p.sunColor[0], p.sunColor[1], p.sunColor[2]);
    this.sunLight.intensity = p.sunIntensity;
    this.hemiLight.color.setRGB(p.skyHorizon[0], p.skyHorizon[1], p.skyHorizon[2]);
    this.hemiLight.groundColor.setRGB(p.groundColor[0], p.groundColor[1], p.groundColor[2]);

    this._syncIntensities();
    this.fitBounds(this.bounds);
    this._syncBackdrop();
    this.invalidateShadows();
  }

  applyPreset(key) {
    if (!LIGHTING_PRESETS[key]) key = 'golden';
    this.presetKey = key;
    this.timeHours = PRESET_TIME_HOURS[key] ?? 17.25;
    const base = LIGHTING_PRESETS[key];
    const p = {
      ...base,
      timeHours: this.timeHours,
      azimuthOffsetDeg: this.azimuthOffsetDeg,
      azimuthDeg: base.azimuthDeg + this.azimuthOffsetDeg,
      autoLampScale: key === 'night' ? 0.70 : key === 'blue_hour' ? 0.90 : key === 'sunset' ? 0.45 : 0.0,
    };
    const cKey = `preset:${key}:az${Math.round(this.azimuthOffsetDeg / 5) * 5}`;
    this._applyState(p, { cacheKey: cKey, rebuildSky: true });
  }

  applyTimeOfDay(timeHours, azimuthOffsetDeg = this.azimuthOffsetDeg, { rebuildSky = true } = {}) {
    this.timeHours = ((Number(timeHours) % 24) + 24) % 24;
    this.azimuthOffsetDeg = ((Number(azimuthOffsetDeg) % 360) + 360) % 360;
    const p = computeSolarLightingState(this.timeHours, this.azimuthOffsetDeg);
    this.presetKey = `custom_${Math.round(this.timeHours * 4)}`;
    const cKey = `tod:${Math.round(this.timeHours * 4)}:az${Math.round(this.azimuthOffsetDeg / 10) * 10}`;
    this._applyState(p, { cacheKey: cKey, rebuildSky });
  }

  setCameraAndSceneryMode(mode, sceneryVisible) {
    this.mode = mode;
    this.sceneryVisible = Boolean(sceneryVisible);
    this._syncBackdrop();
  }

  _syncBackdrop() {
    const p = this.getPreset();
    const showSkyDome = this.mode === 'walk' || (this.mode === '3d' && this.sceneryVisible);
    if (showSkyDome && this._currentSkyTex) {
      this.scene.background = this._currentSkyTex;
      this.scene.backgroundBlurriness = 0.0;
      this.scene.fog = new THREE.FogExp2(p.fogColor, p.fogDensity || 0.004);
      if (this.gridHelper) this.gridHelper.visible = false;
    } else {
      this.scene.background = new THREE.Color(p.studioBg);
      this.scene.backgroundBlurriness = 0.0;
      this.scene.fog = null;
      if (this.gridHelper) this.gridHelper.visible = true;
    }
  }

  fitBounds(bounds) {
    if (!bounds) return;
    this.bounds = bounds;
    const cx = bounds.center_x;
    const cz = -bounds.center_y;
    const span = Math.max(bounds.span || 12, 8);

    const halfExt = Math.max(9, span * 0.78);
    const sunDir = this.getSunDirection();
    const dist = Math.max(26, span * 2.2);

    this.sunLight.position.set(
      cx + sunDir.x * dist,
      Math.max(4, sunDir.y * dist),
      cz + sunDir.z * dist
    );
    this.sunLight.target.position.set(cx, 0.5, cz);
    this.sunLight.target.updateMatrixWorld();

    const cam = this.sunLight.shadow.camera;
    cam.left = -halfExt;
    cam.right = halfExt;
    cam.top = halfExt;
    cam.bottom = -halfExt;
    cam.near = 1;
    cam.far = dist * 2.6 + 30;
    cam.updateProjectionMatrix();
    this.invalidateShadows();

    if (this.gridHelper) {
      this.scene.remove(this.gridHelper);
      this.gridHelper.geometry.dispose();
      this.gridHelper.material.dispose();
    }
    const gridSize = Math.max(30, Math.ceil((span + 10) / 5) * 5);
    this.gridHelper = new THREE.GridHelper(gridSize, gridSize, 0x3b4558, 0x262d3a);
    this.gridHelper.position.set(cx, -0.215, cz);
    this.gridHelper.visible = !(this.mode === 'walk' || (this.mode === '3d' && this.sceneryVisible));
    this.scene.add(this.gridHelper);
  }

  getGIBakeParams() {
    const p = this.getPreset();
    const s = this.getSunDirection();
    return {
      presetKey: `${this.presetKey}_az${Math.round(this.azimuthOffsetDeg / 10) * 10}_cl${this.ceilingLightsMode}`,
      sunDir: [s.x, s.y, s.z],
      sunColor: p.sunColor,
      sunIntensity: p.sunIntensity,
      skyZenith: p.skyZenith,
      skyHorizon: p.skyHorizon,
      downlightScale: this.getEffectiveDownlightScale(),
    };
  }

  dispose() {
    for (const { rawSkyTex, envRT } of this._cache.values()) {
      rawSkyTex.dispose();
      envRT.dispose();
    }
    this._cache.clear();
    this.pmrem.dispose();
  }
}
