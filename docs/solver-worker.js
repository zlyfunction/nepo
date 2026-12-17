// Dedicated Web Worker for Neural Parameterization (WebGPU-accelerated when available,
// with automatic CPU fallback) OR concurrent CPU baseline (SLIM / L-BFGS / Diagonal Newton).
import {
  parseOBJ,
  buildDiskMesh,
  generateProceduralMesh,
  NeuralParamModel,
  ParameterizationSession,
  countBoundaryIntersections,
  exportParameterizedOBJ,
} from './engine.js';
import { WebGPUNeuralEngine } from './webgpu-gnn.js';

const OBJ_PRESETS = {
  spot: 'Spot (5.9K)',
  alligator: 'Alligator (6.0K)',
  elephant: 'Elephant (12.1K)',
  snail: 'Snail (1.7K)',
  bunny: 'Bunny (18.6K)',
};

let role = 'primary'; // 'primary' | 'opponent'
let model = null;
let gpuEngine = null;
let backendName = 'CPU';
let currentMesh = null;
let session = null;
let running = false;
let runEpoch = 0;
let raceStartMs = 0;
let lastFramePostMs = 0;
let totalElapsedMs = 0;

async function ensureModel() {
  if (role === 'opponent') return;
  if (model) return;
  const [mResp, wResp] = await Promise.all([
    fetch('./assets/manifest.json'),
    fetch('./assets/weights.bin'),
  ]);
  if (!mResp.ok || !wResp.ok) {
    throw new Error('Failed to load neural model weights.');
  }
  const manifest = await mResp.json();
  const buffer = await wResp.arrayBuffer();
  model = new NeuralParamModel(manifest, buffer);
  gpuEngine = await WebGPUNeuralEngine.create(manifest, buffer);
  backendName = gpuEngine ? 'WebGPU' : 'CPU';
}

function stopLoop() {
  running = false;
  runEpoch++;
}

async function loadMeshBySource(msg) {
  if (msg.preset) {
    if (OBJ_PRESETS[msg.preset]) {
      const resp = await fetch(`./assets/meshes/${msg.preset}.obj`);
      if (!resp.ok) throw new Error(`Failed to fetch preset mesh ${msg.preset}.`);
      const text = await resp.text();
      const parsed = parseOBJ(text);
      return buildDiskMesh(parsed.V, parsed.F, OBJ_PRESETS[msg.preset]);
    }
    return generateProceduralMesh(msg.preset);
  }
  if (msg.objText) {
    const parsed = parseOBJ(msg.objText);
    return buildDiskMesh(parsed.V, parsed.F, msg.name || 'Uploaded Mesh');
  }
  return currentMesh;
}

function sendMeshInit(mesh, initMs, sendGeometry = true) {
  const U32 = new Float32Array(session.U);
  const triE = new Float32Array(session.ev.triEnergy);
  const numCross = countBoundaryIntersections(session.U, mesh.boundaryEdges);

  const payload = {
    type: 'mesh_ready',
    role,
    backend: session.method === 'neural' ? backendName : 'CPU',
    name: mesh.name,
    numVertices: mesh.numVertices,
    numFaces: mesh.numFaces,
    numLevels: mesh.coarseLevels.length,
    wasCut: mesh.wasCut,
    initMs,
    U: U32,
    triEnergy: triE,
    stats: {
      iter: 0,
      maxIters: session.maxIters,
      energy: session.ev.energy,
      pureEnergy: session.ev.energy,
      eInit: session.eInit,
      numFlipped: session.ev.numFlipped,
      numCrossings: numCross,
      minDet: session.ev.minDet,
      safeguardTriggers: 0,
      dtMs: 0,
      elapsedMs: 0,
    },
  };
  const transfers = [U32.buffer, triE.buffer];
  if (sendGeometry) {
    const V32 = new Float32Array(mesh.V);
    const F32 = new Int32Array(mesh.F);
    const bndLoop = new Int32Array(mesh.boundaryLoop);
    payload.V = V32;
    payload.F = F32;
    payload.boundaryLoop = bndLoop;
    transfers.push(V32.buffer, F32.buffer, bndLoop.buffer);
  }
  self.postMessage(payload, transfers);
}

async function runLoop(epoch) {
  lastFramePostMs = performance.now();
  while (running && epoch === runEpoch && session && session.iter < session.maxIters) {
    try {
      const useGPU = session.method === 'neural' ? gpuEngine : null;
      const stats = await session.stepAsync(useGPU);
      if (!running || epoch !== runEpoch) break;

      totalElapsedMs += stats.dtMs;
      const now = performance.now();
      const isLast = session.iter >= session.maxIters;
      const shouldSendMesh = isLast || (now - lastFramePostMs >= 33) || session.iter <= 2;

      const fullStats = {
        ...stats,
        elapsedMs: totalElapsedMs,
        wallMs: Math.max(0, now - raceStartMs),
        maxIters: session.maxIters,
        eInit: session.eInit,
      };

      if (shouldSendMesh) {
        lastFramePostMs = now;
        const U32 = new Float32Array(session.U);
        const triE = new Float32Array(session.ev.triEnergy);
        self.postMessage(
          { type: 'step', role, U: U32, triEnergy: triE, stats: fullStats },
          [U32.buffer, triE.buffer]
        );
      } else {
        self.postMessage({ type: 'metric', role, stats: fullStats });
      }

      // Yield briefly to event queue so pause/reset/upload messages are processed instantly
      await new Promise((r) => setTimeout(r, 0));
    } catch (err) {
      running = false;
      self.postMessage({ type: 'error', role, message: err.message || String(err) });
      return;
    }
  }
  if (epoch === runEpoch && session && session.iter >= session.maxIters) {
    running = false;
    self.postMessage({ type: 'done', role, iter: session.iter });
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      role = msg.role || 'primary';
      await ensureModel();
      self.postMessage({ type: 'ready', role, backend: backendName });
      return;
    }

    if (msg.type === 'load') {
      stopLoop();
      await ensureModel();
      const t0 = performance.now();
      currentMesh = await loadMeshBySource(msg);
      if (gpuEngine && (msg.options?.method || 'neural') === 'neural') {
        gpuEngine.prepareMesh(currentMesh);
      }
      session = new ParameterizationSession(currentMesh, model, msg.options || {});
      totalElapsedMs = 0;
      sendMeshInit(currentMesh, performance.now() - t0, msg.sendGeometry !== false);
      if (msg.autoStart) {
        running = true;
        raceStartMs = performance.now();
        runLoop(runEpoch);
      }
      return;
    }

    if (msg.type === 'reset') {
      stopLoop();
      if (!currentMesh) return;
      await ensureModel();
      const t0 = performance.now();
      if (gpuEngine && (msg.options?.method || 'neural') === 'neural') {
        gpuEngine.prepareMesh(currentMesh);
      }
      session = new ParameterizationSession(currentMesh, model, msg.options || {});
      totalElapsedMs = 0;
      sendMeshInit(currentMesh, performance.now() - t0, false);
      if (msg.autoStart) {
        running = true;
        raceStartMs = performance.now();
        runLoop(runEpoch);
      }
      return;
    }

    if (msg.type === 'start') {
      if (!session) return;
      if (session.iter >= session.maxIters) {
        session.maxIters = session.iter + 100;
      }
      if (!running) {
        running = true;
        if (session.iter === 0) {
          totalElapsedMs = 0;
          raceStartMs = performance.now();
        }
        runLoop(runEpoch);
      }
      return;
    }

    if (msg.type === 'pause') {
      stopLoop();
      self.postMessage({ type: 'paused', role });
      return;
    }

    if (msg.type === 'step_once') {
      stopLoop();
      if (!session) return;
      if (session.iter >= session.maxIters) session.maxIters = session.iter + 50;
      const useGPU = session.method === 'neural' ? gpuEngine : null;
      const stats = await session.stepAsync(useGPU);
      totalElapsedMs += stats.dtMs;
      const U32 = new Float32Array(session.U);
      const triE = new Float32Array(session.ev.triEnergy);
      self.postMessage(
        {
          type: 'step',
          role,
          U: U32,
          triEnergy: triE,
          stats: { ...stats, elapsedMs: totalElapsedMs, maxIters: session.maxIters, eInit: session.eInit },
        },
        [U32.buffer, triE.buffer]
      );
      return;
    }

    if (msg.type === 'export_obj') {
      if (!currentMesh || !session) return;
      const objText = exportParameterizedOBJ(currentMesh, session.U);
      self.postMessage({
        type: 'export_ready',
        filename: `${currentMesh.name.replace(/[^a-zA-Z0-9_-]+/g, '_').toLowerCase()}_uv.obj`,
        text: objText,
      });
      return;
    }
  } catch (err) {
    stopLoop();
    self.postMessage({ type: 'error', role, message: err.message || String(err) });
  }
};
