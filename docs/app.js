import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ============================================================================
// Color Maps (YlOrRd distortion heatmap + inverted triangle magenta highlight)
// ============================================================================

const YLORRD = [
  [0.0, 254, 249, 219],
  [0.18, 254, 227, 145],
  [0.42, 254, 178, 76],
  [0.68, 240, 99, 43],
  [0.88, 203, 24, 29],
  [1.0, 128, 0, 38],
];

function sampleDistortionRGB01(psi, energyType, isFlipped) {
  if (isFlipped) return [233 / 255, 30 / 255, 99 / 255];
  let t;
  if (energyType === 'arap') {
    t = Math.log1p(Math.max(0, psi) * 18.0) / Math.log1p(18.0 * 1.2);
  } else if (energyType === 'untangle') {
    t = Math.log1p(Math.max(0, psi - 1.0) * 1.2) / Math.log1p(1.2 * 10.0);
  } else {
    t = Math.log1p(Math.max(0, psi - 2.0) * 0.9) / Math.log1p(0.9 * 8.0);
  }
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < YLORRD.length - 1; i++) {
    const a = YLORRD[i], b = YLORRD[i + 1];
    if (t <= b[0]) {
      const f = (t - a[0]) / Math.max(b[0] - a[0], 1e-6);
      return [
        (a[1] + f * (b[1] - a[1])) / 255,
        (a[2] + f * (b[2] - a[2])) / 255,
        (a[3] + f * (b[3] - a[3])) / 255,
      ];
    }
  }
  const last = YLORRD[YLORRD.length - 1];
  return [last[1] / 255, last[2] / 255, last[3] / 255];
}

function makeCheckerTexture() {
  const size = 1024;
  const cells = 16;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cell = size / cells;

  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      const even = (x + y) % 2 === 0;
      if (even) {
        ctx.fillStyle = '#f8fafc';
      } else {
        const major = (Math.floor(x / 4) + Math.floor(y / 4)) % 2 === 0;
        ctx.fillStyle = major ? '#3b82f6' : '#60a5fa';
      }
      ctx.fillRect(x * cell, y * cell, cell, cell);
    }
  }
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.16)';
  ctx.lineWidth = 2;
  for (let i = 0; i <= cells; i++) {
    const p = i * cell;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.34)';
  ctx.lineWidth = 3.5;
  for (let i = 0; i <= cells; i += 4) {
    const p = i * cell;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 16;
  tex.needsUpdate = true;
  return tex;
}

const sharedCheckerTex = makeCheckerTexture();

// ============================================================================
// 3D WebGL Surface Viewport
// ============================================================================

class Surface3DView {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
    this.camera.position.set(0, 0.45, 2.3);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 12.0;

    this.hemi = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.05);
    this.scene.add(this.hemi);
    const key = new THREE.DirectionalLight(0xffffff, 1.15);
    key.position.set(2.5, 4.0, 3.0);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xdbeafe, 0.55);
    fill.position.set(-3.0, 1.5, -2.0);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0xfef3c7, 0.35);
    rim.position.set(0.0, -2.5, -3.0);
    this.scene.add(rim);

    this.matChecker = new THREE.MeshStandardMaterial({
      map: sharedCheckerTex,
      roughness: 0.46,
      metalness: 0.04,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    this.matDistortion = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.52,
      metalness: 0.03,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    this.matWire = new THREE.MeshBasicMaterial({
      color: 0x0f172a,
      wireframe: true,
      transparent: true,
      opacity: 0.14,
    });
    this.matSeam = new THREE.LineBasicMaterial({ color: 0xea4335 });

    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.mesh = null;
    this.wire = null;
    this.seam = null;
    this.geom = null;
  }

  setTheme(dark) {
    this.scene.background = new THREE.Color(dark ? 0x1a1c20 : 0xf4f6f9);
    this.matWire.color.setHex(dark ? 0xe2e8f0 : 0x0f172a);
    this.matWire.opacity = dark ? 0.16 : 0.13;
    this.hemi.intensity = dark ? 0.92 : 1.05;
  }

  rebuild(V, F, boundaryLoop, numVertices, numFaces, U, triEnergy, opts, refit = true) {
    this.group.clear();
    if (this.geom) this.geom.dispose();

    const pos = new Float32Array(numFaces * 9);
    const uv = new Float32Array(numFaces * 6);
    const col = new Float32Array(numFaces * 9);

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;

    for (let t = 0; t < numFaces; t++) {
      const verts = [F[3 * t], F[3 * t + 1], F[3 * t + 2]];
      for (let k = 0; k < 3; k++) {
        const v = verts[k];
        const x = V[3 * v], y = V[3 * v + 1], z = V[3 * v + 2];
        const pIdx = 9 * t + 3 * k;
        pos[pIdx] = x; pos[pIdx + 1] = y; pos[pIdx + 2] = z;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }

    this.geom = new THREE.BufferGeometry();
    this.geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    this.geom.setAttribute('color', new THREE.BufferAttribute(col, 3));

    const vNorm = new Float32Array(numVertices * 3);
    for (let t = 0; t < numFaces; t++) {
      const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
      const e1x = V[3 * i1] - V[3 * i0], e1y = V[3 * i1 + 1] - V[3 * i0 + 1], e1z = V[3 * i1 + 2] - V[3 * i0 + 2];
      const e2x = V[3 * i2] - V[3 * i0], e2y = V[3 * i2 + 1] - V[3 * i0 + 1], e2z = V[3 * i2 + 2] - V[3 * i0 + 2];
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      for (const v of [i0, i1, i2]) {
        vNorm[3 * v] += nx; vNorm[3 * v + 1] += ny; vNorm[3 * v + 2] += nz;
      }
    }
    for (let i = 0; i < numVertices; i++) {
      const nx = vNorm[3 * i], ny = vNorm[3 * i + 1], nz = vNorm[3 * i + 2];
      const len = Math.hypot(nx, ny, nz) || 1;
      vNorm[3 * i] = nx / len; vNorm[3 * i + 1] = ny / len; vNorm[3 * i + 2] = nz / len;
    }
    const nArr = new Float32Array(numFaces * 9);
    for (let t = 0; t < numFaces; t++) {
      const verts = [F[3 * t], F[3 * t + 1], F[3 * t + 2]];
      for (let k = 0; k < 3; k++) {
        const v = verts[k];
        nArr[9 * t + 3 * k] = vNorm[3 * v];
        nArr[9 * t + 3 * k + 1] = vNorm[3 * v + 1];
        nArr[9 * t + 3 * k + 2] = vNorm[3 * v + 2];
      }
    }
    this.geom.setAttribute('normal', new THREE.BufferAttribute(nArr, 3));

    this.mesh = new THREE.Mesh(this.geom, opts.shadeMode === 'checker' ? this.matChecker : this.matDistortion);
    this.group.add(this.mesh);

    this.wire = new THREE.Mesh(this.geom, this.matWire);
    this.wire.visible = opts.showWireframe;
    this.group.add(this.wire);

    const B = boundaryLoop.length;
    const seamPos = new Float32Array((B + 1) * 3);
    for (let i = 0; i <= B; i++) {
      const v = boundaryLoop[i % B];
      seamPos[3 * i] = V[3 * v] + vNorm[3 * v] * 0.0012;
      seamPos[3 * i + 1] = V[3 * v + 1] + vNorm[3 * v + 1] * 0.0012;
      seamPos[3 * i + 2] = V[3 * v + 2] + vNorm[3 * v + 2] * 0.0012;
    }
    const seamGeom = new THREE.BufferGeometry();
    seamGeom.setAttribute('position', new THREE.BufferAttribute(seamPos, 3));
    this.seam = new THREE.Line(seamGeom, this.matSeam);
    this.seam.visible = opts.showSeam;
    this.group.add(this.seam);

    this.updateAttributes(F, numFaces, U, triEnergy, opts);

    if (refit) {
      const cx = 0.5 * (minX + maxX);
      const cy = 0.5 * (minY + maxY);
      const cz = 0.5 * (minZ + maxZ);
      const radius = 0.5 * Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) || 0.5;
      this.controls.target.set(cx, cy, cz);
      const dist = radius * 2.45;
      this.camera.position.set(cx + dist * 0.35, cy + dist * 0.28, cz + dist * 0.92);
      this.camera.near = Math.max(0.002, radius * 0.01);
      this.camera.far = radius * 40;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    }
  }

  updateAttributes(F, numFaces, U, triEnergy, opts) {
    if (!this.geom || !U || !triEnergy) return;
    const uvAttr = this.geom.getAttribute('uv');
    const colAttr = this.geom.getAttribute('color');
    const uvArr = uvAttr.array;
    const colArr = colAttr.array;
    const scale = opts.uvScale;

    for (let t = 0; t < numFaces; t++) {
      const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
      const u0x = U[2 * i0], u0y = U[2 * i0 + 1];
      const u1x = U[2 * i1], u1y = U[2 * i1 + 1];
      const u2x = U[2 * i2], u2y = U[2 * i2 + 1];

      const uBase = 6 * t;
      uvArr[uBase] = u0x * scale; uvArr[uBase + 1] = u0y * scale;
      uvArr[uBase + 2] = u1x * scale; uvArr[uBase + 3] = u1y * scale;
      uvArr[uBase + 4] = u2x * scale; uvArr[uBase + 5] = u2y * scale;

      const area2 = (u1x - u0x) * (u2y - u0y) - (u1y - u0y) * (u2x - u0x);
      const [rf, gf, bf] = sampleDistortionRGB01(triEnergy[t], opts.energyType, area2 <= 0);
      const cBase = 9 * t;
      colArr[cBase] = rf; colArr[cBase + 1] = gf; colArr[cBase + 2] = bf;
      colArr[cBase + 3] = rf; colArr[cBase + 4] = gf; colArr[cBase + 5] = bf;
      colArr[cBase + 6] = rf; colArr[cBase + 7] = gf; colArr[cBase + 8] = bf;
    }
    uvAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  }

  syncOptions(opts) {
    if (this.mesh) this.mesh.material = opts.shadeMode === 'checker' ? this.matChecker : this.matDistortion;
    if (this.wire) this.wire.visible = opts.showWireframe;
    if (this.seam) this.seam.visible = opts.showSeam;
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    if (w <= 1 || h <= 1) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, true);
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

// ============================================================================
// High-FPS WebGL 2D UV Viewport (handles 50K+ triangles at 60-120 FPS!)
// ============================================================================

class UV2DWebGLView {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -10, 10);
    this.camera.position.set(0, 0, 5);

    this.grid = new THREE.GridHelper(20, 40, 0x94a3b8, 0x94a3b8);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.z = -1.0;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.08;
    this.scene.add(this.grid);

    this.matFill = new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    this.matWire = new THREE.MeshBasicMaterial({
      color: 0x0f172a,
      wireframe: true,
      transparent: true,
      opacity: 0.2,
    });
    this.matSeam = new THREE.LineBasicMaterial({ color: 0xea4335 });

    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.geom = null;
    this.seamGeom = null;
    this.mesh = null;
    this.wire = null;
    this.seam = null;
    this.numFaces = 0;
  }

  setTheme(dark) {
    this.scene.background = new THREE.Color(dark ? 0x1a1c20 : 0xf8fafc);
    this.grid.material.opacity = dark ? 0.07 : 0.09;
    this.matWire.color.setHex(dark ? 0x0f172a : 0x0f172a);
  }

  rebuild(F, boundaryLoop, numFaces, U, triEnergy, opts) {
    this.group.clear();
    if (this.geom) this.geom.dispose();
    if (this.seamGeom) this.seamGeom.dispose();
    this.numFaces = numFaces;

    const pos = new Float32Array(numFaces * 9);
    const col = new Float32Array(numFaces * 9);
    this.geom = new THREE.BufferGeometry();
    this.geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.geom.setAttribute('color', new THREE.BufferAttribute(col, 3));

    this.mesh = new THREE.Mesh(this.geom, this.matFill);
    this.group.add(this.mesh);

    this.wire = new THREE.Mesh(this.geom, this.matWire);
    this.group.add(this.wire);

    const B = boundaryLoop.length;
    const seamPos = new Float32Array((B + 1) * 3);
    this.seamGeom = new THREE.BufferGeometry();
    this.seamGeom.setAttribute('position', new THREE.BufferAttribute(seamPos, 3));
    this.seam = new THREE.Line(this.seamGeom, this.matSeam);
    this.group.add(this.seam);

    this.syncOptions(opts);
    this.updateUV(F, boundaryLoop, numFaces, U, triEnergy, opts.energyType);
  }

  updateUV(F, boundaryLoop, numFaces, U, triEnergy, energyType) {
    if (!this.geom || !U || !triEnergy) return;
    const posAttr = this.geom.getAttribute('position');
    const colAttr = this.geom.getAttribute('color');
    const pos = posAttr.array;
    const col = colAttr.array;

    for (let t = 0; t < numFaces; t++) {
      const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
      const u0x = U[2 * i0], u0y = U[2 * i0 + 1];
      const u1x = U[2 * i1], u1y = U[2 * i1 + 1];
      const u2x = U[2 * i2], u2y = U[2 * i2 + 1];

      const area2 = (u1x - u0x) * (u2y - u0y) - (u1y - u0y) * (u2x - u0x);
      const isFlip = area2 <= 0;
      // Place flipped triangles slightly above valid triangles so magenta foldovers always stay visible on top!
      const z = isFlip ? 0.04 : 0.0;

      const p = 9 * t;
      pos[p] = u0x; pos[p + 1] = u0y; pos[p + 2] = z;
      pos[p + 3] = u1x; pos[p + 4] = u1y; pos[p + 5] = z;
      pos[p + 6] = u2x; pos[p + 7] = u2y; pos[p + 8] = z;

      const [rf, gf, bf] = sampleDistortionRGB01(triEnergy[t], energyType, isFlip);
      col[p] = rf; col[p + 1] = gf; col[p + 2] = bf;
      col[p + 3] = rf; col[p + 4] = gf; col[p + 5] = bf;
      col[p + 6] = rf; col[p + 7] = gf; col[p + 8] = bf;
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;

    if (this.seamGeom && boundaryLoop) {
      const sAttr = this.seamGeom.getAttribute('position');
      const sArr = sAttr.array;
      const B = boundaryLoop.length;
      for (let i = 0; i <= B; i++) {
        const v = boundaryLoop[i % B];
        sArr[3 * i] = U[2 * v];
        sArr[3 * i + 1] = U[2 * v + 1];
        sArr[3 * i + 2] = 0.08;
      }
      sAttr.needsUpdate = true;
    }
  }

  syncOptions(opts) {
    if (this.wire) {
      this.wire.visible = opts.showWireframe || this.numFaces <= 6500;
      this.matWire.opacity = opts.showWireframe
        ? (this.numFaces > 20000 ? 0.14 : 0.34)
        : (this.numFaces > 3500 ? 0.12 : 0.22);
    }
    if (this.seam) this.seam.visible = opts.showSeam;
  }

  applyCamera(uvCam) {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    const aspect = w / h;
    const halfH = 0.5 / Math.max(uvCam.scale, 1e-4);
    const halfW = halfH * aspect;
    this.camera.left = uvCam.cx - halfW;
    this.camera.right = uvCam.cx + halfW;
    this.camera.top = uvCam.cy + halfH;
    this.camera.bottom = uvCam.cy - halfH;
    this.camera.updateProjectionMatrix();
  }

  resize(uvCam) {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    if (w <= 1 || h <= 1) return;
    this.renderer.setSize(w, h, true);
    this.applyCamera(uvCam);
  }

  render(uvCam) {
    this.applyCamera(uvCam);
    this.renderer.render(this.scene, this.camera);
  }
}

// ============================================================================
// Application State & Solver Metadata
// ============================================================================

const urlParams = new URLSearchParams(window.location.search);
const initialPreset = urlParams.get('preset') || 'spot';
const initialCompare = urlParams.get('compare') === '1' || urlParams.get('compare') === 'true';
const initialOpponent = ['lbfgs', 'slim', 'diag_newton'].includes(urlParams.get('vs'))
  ? urlParams.get('vs')
  : 'lbfgs';

const SOLVER_LABELS = {
  neural: { en: 'Neural Multigrid', zh: '神经多重网格', shortEn: 'Neural', shortZh: '神经' },
  lbfgs: { en: 'L-BFGS (CPU)', zh: 'L-BFGS (CPU)', shortEn: 'L-BFGS', shortZh: 'L-BFGS' },
  slim: { en: 'SLIM (CPU)', zh: 'SLIM (CPU)', shortEn: 'SLIM', shortZh: 'SLIM' },
  diag_newton: { en: 'DiagNewton (CPU)', zh: '对角牛顿 (CPU)', shortEn: 'DiagNewton', shortZh: '对角牛顿' },
};

const state = {
  lang: 'en',
  theme: document.documentElement.getAttribute('data-theme') || 'light',
  backend: 'CPU',
  preset: initialPreset,
  customObj: null,
  compareMode: initialCompare,
  compareView: 'uv',
  opponentMethod: initialOpponent,
  method: 'neural',
  energyType: 'sd',
  useBoundaryRepulsion: false,
  shadeMode: 'checker',
  showWireframe: false,
  showSeam: true,
  uvScale: 1.5,
  runningPrimary: false,
  runningOpponent: false,
  readyPrimary: false,
  readyOpponent: false,
  pendingRaceStart: false,
  meshData: null,
  history: [],     // [{ iter, timeMs, energy }]
  baseHistory: [], // [{ iter, timeMs, energy }]
  lastStats: null,
  lastBaseStats: null,
  uvCam: { cx: 0, cy: 0, scale: 0.72, userMoved: false },
};

// ============================================================================
// Viewports & Synchronized Pan/Zoom/Orbit
// ============================================================================

const left3D = new Surface3DView(document.getElementById('view3dLeft'));
const right3D = new Surface3DView(document.getElementById('view3dRight'));
const leftUV = new UV2DWebGLView(document.getElementById('uvViewLeft'));
const rightUV = new UV2DWebGLView(document.getElementById('uvViewRight'));

let syncing3D = false;
function syncCameras(src, dst) {
  if (syncing3D) return;
  syncing3D = true;
  dst.camera.position.copy(src.camera.position);
  dst.camera.quaternion.copy(src.camera.quaternion);
  dst.controls.target.copy(src.controls.target);
  dst.controls.update();
  syncing3D = false;
}
left3D.controls.addEventListener('change', () => {
  if (state.compareMode && state.compareView === '3d') syncCameras(left3D, right3D);
});
right3D.controls.addEventListener('change', () => {
  if (state.compareMode && state.compareView === '3d') syncCameras(right3D, left3D);
});

function fitUVCamera(U, force = false) {
  if (!force && state.uvCam.userMoved) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < U.length; i += 2) {
    const x = U[i], y = U[i + 1];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const span = Math.max(maxX - minX, maxY - minY, 1e-4);
  state.uvCam.cx = 0.5 * (minX + maxX);
  state.uvCam.cy = 0.5 * (minY + maxY);
  state.uvCam.scale = 0.78 / span;
}

function attachUVInteractions(el) {
  let dragging = false, lx = 0, ly = 0;
  el.addEventListener('pointerdown', (e) => {
    dragging = true; lx = e.clientX; ly = e.clientY;
    el.setPointerCapture(e.pointerId);
  });
  el.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    const h = Math.max(1, el.clientHeight);
    const worldPerPx = (1.0 / state.uvCam.scale) / h;
    state.uvCam.cx -= dx * worldPerPx;
    state.uvCam.cy += dy * worldPerPx;
    state.uvCam.userMoved = true;
  });
  el.addEventListener('pointerup', () => { dragging = false; });
  el.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = Math.exp(-e.deltaY * 0.0014);
    state.uvCam.scale = Math.max(0.05, Math.min(40, state.uvCam.scale * factor));
    state.uvCam.userMoved = true;
  }, { passive: false });
  el.addEventListener('dblclick', () => {
    if (state.meshData) {
      state.uvCam.userMoved = false;
      fitUVCamera(state.meshData.U, true);
    }
  });
}
attachUVInteractions(document.getElementById('uvViewLeft'));
attachUVInteractions(document.getElementById('uvViewRight'));

// ============================================================================
// Live Energy Convergence Chart (Wall-Clock Time in Split Race!)
// ============================================================================

function drawSparkline() {
  const svg = document.getElementById('sparkSvg');
  if (!svg) return;
  const pts = state.history;
  const bPts = state.compareMode ? state.baseHistory : [];
  if (pts.length < 1) { svg.innerHTML = ''; return; }

  const W = 276, H = 70, padL = 6, padR = 6, padT = 8, padB = 14;
  const useTimeAxis = state.compareMode;
  const allPts = [...pts, ...bPts].filter((p) => Number.isFinite(p.energy));
  const maxX = useTimeAxis
    ? Math.max(300, ...allPts.map((p) => p.timeMs))
    : Math.max(10, ...allPts.map((p) => p.iter));

  const floorE = state.energyType === 'sd' ? 1.99 : 0.0;
  const ys = allPts.map((p) => Math.log10(Math.max(p.energy - floorE, 1e-4)));
  const minY = Math.min(...ys, state.energyType === 'sd' ? -2.0 : -3.0);
  const maxY = Math.max(...ys, minY + 0.5);

  const mapX = (p) => padL + ((useTimeAxis ? p.timeMs : p.iter) / maxX) * (W - padL - padR);
  const mapY = (e) => {
    const ly = Math.log10(Math.max(e - floorE, 1e-4));
    const norm = (ly - minY) / Math.max(maxY - minY, 1e-6);
    return H - padB - norm * (H - padT - padB);
  };

  let html = `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="currentColor" stroke-opacity="0.16" stroke-dasharray="3,3" />`;
  if (useTimeAxis) {
    html += `<text x="${padL}" y="${H - 2}" font-size="9" fill="currentColor" opacity="0.45" font-family="Roboto Mono, monospace">0s</text>`;
    html += `<text x="${W - padR}" y="${H - 2}" font-size="9" text-anchor="end" fill="currentColor" opacity="0.45" font-family="Roboto Mono, monospace">${(maxX / 1000).toFixed(1)}s wall time</text>`;
  }

  if (bPts.length > 1) {
    const dBase = bPts.filter((p) => Number.isFinite(p.energy))
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${mapX(p).toFixed(1)},${mapY(p.energy).toFixed(1)}`).join(' ');
    html += `<path d="${dBase}" fill="none" stroke="#f97316" stroke-width="2.0" stroke-dasharray="4,3" stroke-linecap="round" />`;
    const lb = bPts[bPts.length - 1];
    if (Number.isFinite(lb.energy)) {
      html += `<circle cx="${mapX(lb).toFixed(1)}" cy="${mapY(lb.energy).toFixed(1)}" r="3.0" fill="#f97316" />`;
    }
  }

  if (pts.length > 1) {
    const dCur = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${mapX(p).toFixed(1)},${mapY(p.energy).toFixed(1)}`).join(' ');
    html += `<path d="${dCur}" fill="none" stroke="var(--accent)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" />`;
  }
  const last = pts[pts.length - 1];
  html += `<circle cx="${mapX(last).toFixed(1)}" cy="${mapY(last.energy).toFixed(1)}" r="3.4" fill="var(--accent)" />`;
  svg.innerHTML = html;

  const titleEl = document.getElementById('sparkTitle');
  titleEl.textContent = useTimeAxis
    ? (state.lang === 'zh' ? '真实耗时竞速 (log E vs Time)' : 'Wall-Clock Race (log E vs. Time)')
    : (state.lang === 'zh' ? '能量收敛曲线 (对数)' : 'Energy Convergence (log)');

  const legend = document.getElementById('sparkLegend');
  const oppMeta = SOLVER_LABELS[state.opponentMethod] || SOLVER_LABELS.lbfgs;
  if (state.compareMode) {
    const nLbl = state.backend === 'WebGPU' ? 'GPU' : (state.lang === 'zh' ? '神经' : 'Neural');
    const bLbl = state.lang === 'zh' ? oppMeta.shortZh : oppMeta.shortEn;
    legend.innerHTML = `<span class="leg-cur">● ${nLbl}</span> <span class="leg-base">╌ ${bLbl}</span>`;
  } else {
    const curMeta = SOLVER_LABELS[state.method] || SOLVER_LABELS.neural;
    const curName = state.lang === 'zh' ? curMeta.shortZh : curMeta.shortEn;
    legend.innerHTML = `<span class="leg-cur">● ${curName}</span>`;
  }

  // Live Race Advantage Callout
  const advEl = document.getElementById('raceAdvantage');
  if (state.compareMode && state.lastStats && state.lastBaseStats && state.lastStats.iter >= 2) {
    const sn = state.lastStats;
    const sb = state.lastBaseStats;
    const avgN = sn.iter > 0 ? sn.elapsedMs / sn.iter : 0;
    const avgB = sb.iter > 0 ? sb.elapsedMs / sb.iter : 0;
    const speedRatio = avgN > 0 && avgB > 0 ? avgB / avgN : 0;

    let badgeText = '';
    if (state.energyType === 'untangle' && sb.numFlipped > sn.numFlipped) {
      badgeText = state.lang === 'zh'
        ? `神经 ${sn.numFlipped} 翻转 vs ${oppMeta.shortZh} ${sb.numFlipped} 翻转`
        : `${sn.numFlipped} flips vs. ${sb.numFlipped} flips`;
    } else if (state.opponentMethod === 'slim' && speedRatio >= 1.5) {
      const lead = sn.pureEnergy <= sb.pureEnergy
        ? (state.lang === 'zh' ? ' · 领先 SLIM' : ' · ahead in wall time')
        : '';
      badgeText = state.lang === 'zh'
        ? `GPU 单步快 ${speedRatio.toFixed(1)}× (${avgN.toFixed(0)}ms vs ${avgB.toFixed(0)}ms)${lead}`
        : `GPU ${speedRatio.toFixed(1)}× faster/iter (${avgN.toFixed(0)}ms vs ${avgB.toFixed(0)}ms)${lead}`;
    } else if (state.energyType === 'sd') {
      const exN = Math.max(sn.pureEnergy - 2.0, 1e-4);
      const exB = Math.max(sb.pureEnergy - 2.0, 1e-4);
      const ratio = exB / exN;
      if (ratio >= 1.25) {
        badgeText = state.lang === 'zh'
          ? `超额扭曲低 ${ratio.toFixed(1)}×`
          : `${ratio.toFixed(1)}× lower distortion`;
      } else if (state.opponentMethod === 'slim' && sn.pureEnergy <= sb.pureEnergy * 1.08) {
        badgeText = state.lang === 'zh'
          ? `无稀疏求解 · 追平 SLIM`
          : `Matrix-free · matches SLIM`;
      }
    }
    if (badgeText) {
      advEl.textContent = badgeText;
      advEl.classList.add('show');
    } else {
      advEl.classList.remove('show');
    }
  } else {
    advEl.classList.remove('show');
  }
}

// ============================================================================
// Dual Independent Web Workers (WebGPU Primary + Concurrent CPU Opponent)
// ============================================================================

const primaryWorker = new Worker('./solver-worker.js', { type: 'module' });
const opponentWorker = new Worker('./solver-worker.js', { type: 'module' });

function formatEnergy(e) {
  if (!Number.isFinite(e)) return '—';
  if (e >= 10000) return e.toFixed(0).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  if (e >= 100) return e.toFixed(1);
  if (e >= 10) return e.toFixed(2);
  return e.toFixed(4);
}

function updateStatsUI() {
  const sn = state.lastStats;
  const sb = state.lastBaseStats;
  if (sn) {
    document.getElementById('statIter').textContent = `${sn.iter}`;
    document.getElementById('statEnergy').textContent = `${formatEnergy(sn.eInit)} → ${formatEnergy(sn.pureEnergy)}`;
    const flipsEl = document.getElementById('statFlips');
    flipsEl.textContent = `${sn.numFlipped}`;
    flipsEl.className = 'pill-val ' + (sn.numFlipped === 0 ? 'ok' : 'warn');
    const crossEl = document.getElementById('statCross');
    crossEl.textContent = `${sn.numCrossings}`;
    crossEl.className = 'pill-val ' + (sn.numCrossings === 0 ? 'ok' : 'warn');
    const avgMs = sn.iter > 0 ? sn.elapsedMs / sn.iter : sn.dtMs;
    document.getElementById('statSpeed').textContent = avgMs > 0 ? `${avgMs.toFixed(1)} ms/it` : '—';
  }

  if (state.compareMode) {
    const fLbl = state.lang === 'zh' ? '翻转' : 'flips';
    if (sn) {
      const avgN = sn.iter > 0 ? `${(sn.elapsedMs / sn.iter).toFixed(0)}ms` : '—';
      document.getElementById('leftMetricBadge').innerHTML =
        `It <b>${sn.iter}</b> (${avgN}) · E: <b>${formatEnergy(sn.pureEnergy)}</b> · <span class="${sn.numFlipped === 0 ? 'ok' : 'warn'}">${sn.numFlipped} ${fLbl}</span>`;
    }
    if (sb) {
      const avgB = sb.iter > 0 ? `${(sb.elapsedMs / sb.iter).toFixed(0)}ms` : '—';
      document.getElementById('rightMetricBadge').innerHTML =
        `It <b>${sb.iter}</b> (${avgB}) · E: <b>${formatEnergy(sb.pureEnergy)}</b> · <span class="${sb.numFlipped === 0 ? 'ok' : 'warn'}">${sb.numFlipped} ${fLbl}</span>`;
    }
  }
}

function setStatus(msg, isError = false) {
  const el = document.getElementById('statusToast');
  if (!msg) { el.classList.remove('show', 'error'); return; }
  el.textContent = msg;
  el.classList.toggle('error', isError);
  el.classList.add('show');
  clearTimeout(setStatus._t);
  if (!isError) setStatus._t = setTimeout(() => el.classList.remove('show'), 4200);
}

function isRunningAny() {
  return state.runningPrimary || (state.compareMode && state.runningOpponent);
}

function syncPlayButton() {
  const btn = document.getElementById('btnPlay');
  const active = isRunningAny();
  const icon = active
    ? `<svg viewBox="0 0 24 24" fill="currentColor" width="15" height="15"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>`
    : `<svg viewBox="0 0 24 24" fill="currentColor" width="15" height="15"><path d="M8 5.14v14l11-7-11-7z"/></svg>`;
  const label = active
    ? (state.lang === 'zh' ? '暂停' : 'Pause')
    : (state.lang === 'zh' ? '开始优化' : 'Optimize');
  btn.innerHTML = `${icon}<span>${label}</span>`;
  btn.classList.toggle('running', active);
}

function applyPaneVisibility() {
  const isCompare = state.compareMode;
  const show3DLeft = !isCompare || state.compareView === '3d';
  const showUVLeft = isCompare && state.compareView === 'uv';
  const show3DRight = isCompare && state.compareView === '3d';
  const showUVRight = !isCompare || state.compareView === 'uv';

  document.getElementById('view3dLeft').style.display = show3DLeft ? 'block' : 'none';
  document.getElementById('uvViewLeft').style.display = showUVLeft ? 'block' : 'none';
  document.getElementById('view3dRight').style.display = show3DRight ? 'block' : 'none';
  document.getElementById('uvViewRight').style.display = showUVRight ? 'block' : 'none';

  document.getElementById('compareViewWrap').style.display = isCompare ? 'inline-flex' : 'none';
  document.getElementById('opponentWrap').style.display = isCompare ? 'inline-flex' : 'none';
  document.getElementById('singleSolverWrap').style.display = isCompare ? 'none' : 'inline-flex';
  document.getElementById('btnCompare').classList.toggle('active', isCompare);
  document.getElementById('sparkCard').classList.toggle('centered', isCompare);

  const leftTitle = document.getElementById('leftPaneTitle');
  const rightTitle = document.getElementById('rightPaneTitle');
  const leftHint = document.getElementById('leftPaneHint');
  const rightHint = document.getElementById('rightPaneHint');
  const oppMeta = SOLVER_LABELS[state.opponentMethod] || SOLVER_LABELS.lbfgs;

  if (isCompare) {
    const gpuTag = state.backend === 'WebGPU' ? ' · WebGPU' : ' · CPU';
    leftTitle.innerHTML = `<span class="dot dot-neural"></span><span>${(state.lang === 'zh' ? '神经多重网格' : 'Neural Multigrid') + gpuTag}</span>`;
    rightTitle.innerHTML = `<span class="dot dot-base"></span><span>${state.lang === 'zh' ? oppMeta.zh : oppMeta.en}</span>`;
    leftHint.textContent = state.compareView === '3d'
      ? (state.lang === 'zh' ? '双侧同步旋转缩放' : 'Synchronized 3D orbit')
      : (state.lang === 'zh' ? '双侧同步平移缩放 · 双击居中' : 'Synchronized UV pan & zoom · Double-click to fit');
    rightHint.style.display = 'none';
  } else {
    leftTitle.textContent = state.lang === 'zh' ? '3D 曲面' : '3D Surface';
    rightTitle.textContent = state.lang === 'zh' ? '2D UV 参数化' : '2D UV Parameterization';
    leftHint.textContent = state.lang === 'zh' ? '左键旋转 · 滚轮缩放 · 可直接拖入任意 .obj 网格' : 'Drag to orbit · Scroll to zoom · Drop any .obj file here';
    rightHint.style.display = '';
    rightHint.textContent = state.lang === 'zh' ? '拖拽平移 · 滚轮缩放 · 双击自适应居中' : 'Drag to pan · Scroll to zoom · Double-click to fit';
  }

  document.getElementById('leftMetricBadge').style.display = isCompare ? 'inline-flex' : 'none';
  document.getElementById('rightMetricBadge').style.display = isCompare ? 'inline-flex' : 'none';
  document.getElementById('meshInfoBadge').style.display = isCompare ? 'none' : 'inline';

  requestAnimationFrame(() => {
    left3D.resize();
    right3D.resize();
    leftUV.resize(state.uvCam);
    rightUV.resize(state.uvCam);
    if (isCompare && state.compareView === '3d') syncCameras(left3D, right3D);
  });
}

function maybeLaunchSynchronizedRace() {
  if (!state.pendingRaceStart) return;
  if (state.compareMode) {
    if (state.readyPrimary && state.readyOpponent) {
      state.pendingRaceStart = false;
      state.runningPrimary = true;
      state.runningOpponent = true;
      syncPlayButton();
      // Launch BOTH workers at the EXACT same wall-clock instant!
      primaryWorker.postMessage({ type: 'start' });
      opponentWorker.postMessage({ type: 'start' });
    }
  } else if (state.readyPrimary) {
    state.pendingRaceStart = false;
    state.runningPrimary = true;
    syncPlayButton();
    primaryWorker.postMessage({ type: 'start' });
  }
}

function handleWorkerMessage(ev) {
  const msg = ev.data;
  if (msg.type === 'ready') {
    if (msg.role === 'primary') {
      state.backend = msg.backend || 'CPU';
      const tag = document.getElementById('backendBadge');
      tag.textContent = state.backend === 'WebGPU'
        ? (state.lang === 'zh' ? 'WebGPU GPU 实时求解' : 'WebGPU Accelerated')
        : (state.lang === 'zh' ? 'CPU JS 实时求解' : 'CPU JS Fallback');
      tag.classList.toggle('gpu', state.backend === 'WebGPU');
      applyPaneVisibility();
      loadPreset(state.preset, true);
    }
    return;
  }

  if (msg.type === 'mesh_ready') {
    const viewOpts = {
      shadeMode: state.shadeMode,
      showWireframe: state.showWireframe,
      showSeam: state.showSeam,
      uvScale: state.uvScale,
      energyType: state.energyType,
    };
    if (msg.role === 'primary') {
      state.readyPrimary = true;
      if (msg.V && msg.F) {
        state.meshData = {
          name: msg.name,
          V: msg.V,
          F: msg.F,
          U: msg.U,
          baseU: state.meshData?.baseU || new Float32Array(msg.U),
          boundaryLoop: msg.boundaryLoop,
          triEnergy: msg.triEnergy,
          baseTriEnergy: state.meshData?.baseTriEnergy || new Float32Array(msg.triEnergy),
          numVertices: msg.numVertices,
          numFaces: msg.numFaces,
          wasCut: msg.wasCut,
        };
        state.uvCam.userMoved = false;
        fitUVCamera(msg.U, true);
        left3D.rebuild(msg.V, msg.F, msg.boundaryLoop, msg.numVertices, msg.numFaces, msg.U, msg.triEnergy, viewOpts, true);
        leftUV.rebuild(msg.F, msg.boundaryLoop, msg.numFaces, msg.U, msg.triEnergy, viewOpts);
        right3D.rebuild(msg.V, msg.F, msg.boundaryLoop, msg.numVertices, msg.numFaces, msg.U, msg.triEnergy, viewOpts, true);
        rightUV.rebuild(msg.F, msg.boundaryLoop, msg.numFaces, msg.U, msg.triEnergy, viewOpts);
        syncCameras(left3D, right3D);
      } else if (state.meshData) {
        state.meshData.U = msg.U;
        state.meshData.triEnergy = msg.triEnergy;
        fitUVCamera(msg.U, true);
        left3D.updateAttributes(state.meshData.F, state.meshData.numFaces, msg.U, msg.triEnergy, viewOpts);
        leftUV.updateUV(state.meshData.F, state.meshData.boundaryLoop, state.meshData.numFaces, msg.U, msg.triEnergy, state.energyType);
        if (!state.compareMode) {
          rightUV.updateUV(state.meshData.F, state.meshData.boundaryLoop, state.meshData.numFaces, msg.U, msg.triEnergy, state.energyType);
        }
      }
      state.history = [{ iter: 0, timeMs: 0, energy: msg.stats.pureEnergy }];
      state.lastStats = msg.stats;
      const meshBadge = document.getElementById('meshInfoBadge');
      const cutTag = msg.wasCut ? (state.lang === 'zh' ? ' · 自动切缝' : ' · Auto-cut seam') : '';
      meshBadge.textContent = `${msg.numVertices.toLocaleString()} V · ${msg.numFaces.toLocaleString()} F${cutTag}`;
      if (msg.wasCut) {
        setStatus(
          state.lang === 'zh'
            ? `封闭亏格 0 网格已自动沿直径路径切开 (${msg.initMs.toFixed(0)} ms)。`
            : `Closed genus-0 mesh auto-cut along a diameter seam (${msg.initMs.toFixed(0)} ms).`
        );
      } else {
        setStatus('');
      }
    } else {
      // Opponent worker ready
      state.readyOpponent = true;
      state.baseHistory = [{ iter: 0, timeMs: 0, energy: msg.stats.pureEnergy }];
      state.lastBaseStats = msg.stats;
      if (state.meshData) {
        state.meshData.baseU = msg.U;
        state.meshData.baseTriEnergy = msg.triEnergy;
        right3D.updateAttributes(state.meshData.F, state.meshData.numFaces, msg.U, msg.triEnergy, viewOpts);
        rightUV.updateUV(state.meshData.F, state.meshData.boundaryLoop, state.meshData.numFaces, msg.U, msg.triEnergy, state.energyType);
      }
    }
    applyPaneVisibility();
    updateStatsUI();
    drawSparkline();
    maybeLaunchSynchronizedRace();
    return;
  }

  if (msg.type === 'step' || msg.type === 'metric') {
    if (!state.meshData) return;
    const viewOpts = { uvScale: state.uvScale, energyType: state.energyType };
    if (msg.role === 'primary') {
      state.history.push({ iter: msg.stats.iter, timeMs: msg.stats.elapsedMs, energy: msg.stats.pureEnergy });
      state.lastStats = msg.stats;
      if (msg.type === 'step') {
        state.meshData.U = msg.U;
        state.meshData.triEnergy = msg.triEnergy;
        fitUVCamera(msg.U, false);
        left3D.updateAttributes(state.meshData.F, state.meshData.numFaces, msg.U, msg.triEnergy, viewOpts);
        if (state.compareMode) {
          leftUV.updateUV(state.meshData.F, state.meshData.boundaryLoop, state.meshData.numFaces, msg.U, msg.triEnergy, state.energyType);
        } else {
          rightUV.updateUV(state.meshData.F, state.meshData.boundaryLoop, state.meshData.numFaces, msg.U, msg.triEnergy, state.energyType);
        }
      }
    } else {
      state.baseHistory.push({ iter: msg.stats.iter, timeMs: msg.stats.elapsedMs, energy: msg.stats.pureEnergy });
      state.lastBaseStats = msg.stats;
      if (msg.type === 'step' && state.compareMode) {
        state.meshData.baseU = msg.U;
        state.meshData.baseTriEnergy = msg.triEnergy;
        right3D.updateAttributes(state.meshData.F, state.meshData.numFaces, msg.U, msg.triEnergy, viewOpts);
        rightUV.updateUV(state.meshData.F, state.meshData.boundaryLoop, state.meshData.numFaces, msg.U, msg.triEnergy, state.energyType);
      }
    }
    updateStatsUI();
    drawSparkline();
    return;
  }

  if (msg.type === 'done' || msg.type === 'paused') {
    if (msg.role === 'primary') state.runningPrimary = false;
    else state.runningOpponent = false;
    syncPlayButton();
    return;
  }

  if (msg.type === 'export_ready') {
    const blob = new Blob([msg.text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = msg.filename;
    a.click();
    URL.revokeObjectURL(url);
    setStatus(state.lang === 'zh' ? `已导出带 UV 坐标的 ${msg.filename}` : `Exported parameterized mesh ${msg.filename}`);
    return;
  }

  if (msg.type === 'error') {
    state.runningPrimary = false;
    state.runningOpponent = false;
    syncPlayButton();
    setStatus(msg.message, true);
  }
}

primaryWorker.onmessage = handleWorkerMessage;
opponentWorker.onmessage = handleWorkerMessage;

function maxItersFor(method, energyType, is50k) {
  if (energyType === 'untangle') return 100;
  if (method === 'slim') return is50k ? 20 : 35;
  return is50k ? 80 : 120;
}

function dispatchLoad(sourceMsg, autoStart = true) {
  const is50k = sourceMsg.preset === 'dome_50k' || sourceMsg.preset === 'peaks_50k';
  state.readyPrimary = false;
  state.readyOpponent = false;
  state.runningPrimary = false;
  state.runningOpponent = false;
  state.pendingRaceStart = autoStart;
  state.history = [];
  state.baseHistory = [];
  state.lastStats = null;
  state.lastBaseStats = null;
  syncPlayButton();

  const primMethod = state.compareMode ? 'neural' : state.method;
  primaryWorker.postMessage({
    type: 'load',
    ...sourceMsg,
    sendGeometry: true,
    autoStart: false,
    options: {
      method: primMethod,
      energyType: state.energyType,
      useBoundaryRepulsion: state.useBoundaryRepulsion,
      maxIters: maxItersFor(primMethod, state.energyType, is50k),
    },
  });

  if (state.compareMode) {
    opponentWorker.postMessage({
      type: 'load',
      ...sourceMsg,
      sendGeometry: false,
      autoStart: false,
      options: {
        method: state.opponentMethod,
        energyType: state.energyType,
        useBoundaryRepulsion: state.useBoundaryRepulsion,
        maxIters: maxItersFor(state.opponentMethod, state.energyType, is50k),
      },
    });
  } else {
    opponentWorker.postMessage({ type: 'pause' });
  }
}

function dispatchReset(autoStart = true) {
  const is50k = state.preset === 'dome_50k' || state.preset === 'peaks_50k';
  state.readyPrimary = false;
  state.readyOpponent = false;
  state.runningPrimary = false;
  state.runningOpponent = false;
  state.pendingRaceStart = autoStart;
  state.history = [];
  state.baseHistory = [];
  syncPlayButton();

  const primMethod = state.compareMode ? 'neural' : state.method;
  primaryWorker.postMessage({
    type: 'reset',
    autoStart: false,
    options: {
      method: primMethod,
      energyType: state.energyType,
      useBoundaryRepulsion: state.useBoundaryRepulsion,
      maxIters: maxItersFor(primMethod, state.energyType, is50k),
    },
  });

  if (state.compareMode) {
    const src = state.customObj
      ? { objText: state.customObj.text, name: state.customObj.name }
      : { preset: state.preset };
    opponentWorker.postMessage({
      type: 'load',
      ...src,
      sendGeometry: false,
      autoStart: false,
      options: {
        method: state.opponentMethod,
        energyType: state.energyType,
        useBoundaryRepulsion: state.useBoundaryRepulsion,
        maxIters: maxItersFor(state.opponentMethod, state.energyType, is50k),
      },
    });
  } else {
    opponentWorker.postMessage({ type: 'pause' });
  }
}

function loadPreset(preset, autoStart = true) {
  state.preset = preset;
  state.customObj = null;
  if (preset === 'flip_patch') {
    state.energyType = 'untangle';
    state.useBoundaryRepulsion = false;
    state.shadeMode = 'distortion';
    if (state.compareMode) {
      state.compareView = 'uv';
      if (state.opponentMethod === 'slim') state.opponentMethod = 'lbfgs';
    }
  } else if (preset === 'slit_saddle') {
    state.energyType = 'sd';
    state.useBoundaryRepulsion = true;
    state.shadeMode = 'distortion';
    if (state.compareMode) state.compareView = 'uv';
  } else {
    if (state.energyType === 'untangle') state.energyType = 'sd';
    state.useBoundaryRepulsion = false;
    state.shadeMode = (preset === 'dome_50k' || preset === 'peaks_50k') ? 'distortion' : 'checker';
  }
  syncControlInputs();
  setStatus(state.lang === 'zh' ? '正在初始化网格与 Tutte 嵌入...' : 'Preparing mesh & flip-free Tutte initialization...');
  dispatchLoad({ preset }, autoStart);
}

function loadUploadedOBJ(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const text = String(reader.result || '');
    const name = file.name.replace(/\.obj$/i, '');
    state.customObj = { name, text };
    state.preset = '__custom__';
    if (state.energyType === 'untangle') state.energyType = 'sd';
    state.shadeMode = 'checker';
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    syncControlInputs();
    setStatus(state.lang === 'zh' ? `正在解析 ${file.name}...` : `Parsing ${file.name} & computing Tutte initialization...`);
    dispatchLoad({ objText: text, name }, true);
  };
  reader.readAsText(file);
}

function syncControlInputs() {
  document.querySelectorAll('.preset-chip').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === state.preset);
  });
  document.getElementById('selMethod').value = state.method;
  document.getElementById('selOpponent').value = state.opponentMethod;
  document.getElementById('selEnergy').value = state.energyType;
  document.getElementById('chkBijective').checked = state.useBoundaryRepulsion;
  document.getElementById('chkWire').checked = state.showWireframe;
  document.getElementById('chkSeam').checked = state.showSeam;
  document.querySelectorAll('.shade-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.shade === state.shadeMode);
  });
  document.querySelectorAll('.cview-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.cview === state.compareView);
  });
  const viewOpts = { shadeMode: state.shadeMode, showWireframe: state.showWireframe, showSeam: state.showSeam };
  left3D.syncOptions(viewOpts);
  right3D.syncOptions(viewOpts);
  leftUV.syncOptions(viewOpts);
  rightUV.syncOptions(viewOpts);
}

// ============================================================================
// Event Listeners
// ============================================================================

document.querySelectorAll('.preset-chip').forEach((btn) => {
  btn.addEventListener('click', () => loadPreset(btn.dataset.preset, true));
});

document.getElementById('btnCompare').addEventListener('click', () => {
  state.compareMode = !state.compareMode;
  applyPaneVisibility();
  dispatchReset(true);
});

document.querySelectorAll('.cview-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.compareView = btn.dataset.cview;
    syncControlInputs();
    applyPaneVisibility();
  });
});

document.getElementById('btnPlay').addEventListener('click', () => {
  if (isRunningAny()) {
    state.runningPrimary = false;
    state.runningOpponent = false;
    primaryWorker.postMessage({ type: 'pause' });
    opponentWorker.postMessage({ type: 'pause' });
  } else {
    state.runningPrimary = true;
    primaryWorker.postMessage({ type: 'start' });
    if (state.compareMode) {
      state.runningOpponent = true;
      opponentWorker.postMessage({ type: 'start' });
    }
  }
  syncPlayButton();
});

document.getElementById('btnStep').addEventListener('click', () => {
  state.runningPrimary = false;
  state.runningOpponent = false;
  syncPlayButton();
  primaryWorker.postMessage({ type: 'step_once' });
  if (state.compareMode) opponentWorker.postMessage({ type: 'step_once' });
});

document.getElementById('btnReset').addEventListener('click', () => dispatchReset(false));
document.getElementById('btnExport').addEventListener('click', () => primaryWorker.postMessage({ type: 'export_obj' }));

document.getElementById('selMethod').addEventListener('change', (e) => {
  state.method = e.target.value;
  if (state.method === 'slim' && state.energyType === 'untangle') {
    state.energyType = 'sd';
    syncControlInputs();
    setStatus(state.lang === 'zh' ? 'SLIM 需要无翻转初始解，已切回 Symmetric Dirichlet。' : 'SLIM requires flip-free initialization — switched to Symmetric Dirichlet.');
  }
  dispatchReset(true);
});

document.getElementById('selOpponent').addEventListener('change', (e) => {
  state.opponentMethod = e.target.value;
  if (state.opponentMethod === 'slim' && state.energyType === 'untangle') {
    state.opponentMethod = 'lbfgs';
    syncControlInputs();
    setStatus(state.lang === 'zh' ? 'SLIM 不支持带翻转网格解缠绕，保留 L-BFGS 对比。' : 'SLIM requires flip-free meshes; keeping L-BFGS for foldover untangling.');
    return;
  }
  applyPaneVisibility();
  dispatchReset(true);
});

document.getElementById('selEnergy').addEventListener('change', (e) => {
  state.energyType = e.target.value;
  if (state.energyType === 'untangle') {
    if (state.compareMode && state.opponentMethod === 'slim') {
      state.opponentMethod = 'lbfgs';
      syncControlInputs();
      applyPaneVisibility();
    } else if (!state.compareMode && state.method === 'slim') {
      state.method = 'lbfgs';
      syncControlInputs();
    }
  }
  dispatchReset(true);
});

document.getElementById('chkBijective').addEventListener('change', (e) => {
  state.useBoundaryRepulsion = e.target.checked;
  dispatchReset(true);
});

document.querySelectorAll('.shade-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.shadeMode = btn.dataset.shade;
    syncControlInputs();
  });
});

document.getElementById('chkWire').addEventListener('change', (e) => {
  state.showWireframe = e.target.checked;
  syncControlInputs();
});

document.getElementById('chkSeam').addEventListener('change', (e) => {
  state.showSeam = e.target.checked;
  syncControlInputs();
});

document.getElementById('rngUvScale').addEventListener('input', (e) => {
  state.uvScale = parseFloat(e.target.value);
  if (state.meshData) {
    const viewOpts = { uvScale: state.uvScale, energyType: state.energyType };
    left3D.updateAttributes(state.meshData.F, state.meshData.numFaces, state.meshData.U, state.meshData.triEnergy, viewOpts);
    if (state.compareMode && state.meshData.baseU) {
      right3D.updateAttributes(state.meshData.F, state.meshData.numFaces, state.meshData.baseU, state.meshData.baseTriEnergy, viewOpts);
    }
  }
});

// File upload & Drag-and-Drop
const fileInput = document.getElementById('objFileInput');
document.getElementById('btnUpload').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    loadUploadedOBJ(e.target.files[0]);
    e.target.value = '';
  }
});

const dropOverlay = document.getElementById('dropOverlay');
let dragCounter = 0;
window.addEventListener('dragenter', (e) => { e.preventDefault(); dragCounter++; dropOverlay.classList.add('active'); });
window.addEventListener('dragover', (e) => { e.preventDefault(); });
window.addEventListener('dragleave', () => {
  dragCounter = Math.max(0, dragCounter - 1);
  if (dragCounter === 0) dropOverlay.classList.remove('active');
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dragCounter = 0;
  dropOverlay.classList.remove('active');
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    if (!file.name.toLowerCase().endsWith('.obj')) {
      setStatus(state.lang === 'zh' ? '请上传 .obj 格式的三角网格文件。' : 'Please drop an .obj triangle mesh file.', true);
      return;
    }
    loadUploadedOBJ(file);
  }
});

// Theme & Language toggles
function applyTheme(t) {
  state.theme = t;
  document.documentElement.setAttribute('data-theme', t);
  try { localStorage.setItem('theme', t); } catch {}
  const dark = t === 'dark';
  left3D.setTheme(dark);
  right3D.setTheme(dark);
  leftUV.setTheme(dark);
  rightUV.setTheme(dark);
}

document.getElementById('btnTheme').addEventListener('click', () => {
  applyTheme(state.theme === 'dark' ? 'light' : 'dark');
});

function applyLang(lang) {
  state.lang = lang;
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-en]').forEach((el) => {
    el.textContent = lang === 'zh' ? (el.dataset.zh || el.dataset.en) : el.dataset.en;
  });
  document.getElementById('btnLang').textContent = lang === 'zh' ? 'EN' : '中文';
  const tag = document.getElementById('backendBadge');
  tag.textContent = state.backend === 'WebGPU'
    ? (lang === 'zh' ? 'WebGPU GPU 实时求解' : 'WebGPU Accelerated')
    : (lang === 'zh' ? 'CPU JS 实时求解' : 'CPU JS Fallback');
  syncPlayButton();
  applyPaneVisibility();
  updateStatsUI();
  drawSparkline();
}

document.getElementById('btnLang').addEventListener('click', () => {
  applyLang(state.lang === 'en' ? 'zh' : 'en');
});

// Resize & Render Loop
function handleResize() {
  left3D.resize();
  right3D.resize();
  leftUV.resize(state.uvCam);
  rightUV.resize(state.uvCam);
}
window.addEventListener('resize', handleResize);
new ResizeObserver(handleResize).observe(document.querySelector('.stage'));

function animate() {
  requestAnimationFrame(animate);
  if (!state.compareMode || state.compareView === '3d') left3D.render();
  if (state.compareMode && state.compareView === '3d') right3D.render();
  if (state.compareMode && state.compareView === 'uv') leftUV.render(state.uvCam);
  if (!state.compareMode || state.compareView === 'uv') rightUV.render(state.uvCam);
}

// Boot
applyTheme(state.theme);
applyPaneVisibility();
handleResize();
syncPlayButton();
animate();
primaryWorker.postMessage({ type: 'init', role: 'primary' });
opponentWorker.postMessage({ type: 'init', role: 'opponent' });
