// WebGPU Compute Engine for the Matrix-Free Multigrid Neural Parameterization V-Cycle.
// Runs the entire 5-level GNN V-cycle (all MLPs, LayerNorms, CSR neighbor gathers,
// downward pooling, coarse BPX steps, exact piecewise-constant prolongation, fine-whitened
// injection, and final UV step) in ONE batched GPU command submission per iteration!

const WGSL_COMMON = /* wgsl */ `
fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

fn radial_asinh(v: vec2<f32>, inv_scale: f32) -> vec2<f32> {
  let mag = sqrt(dot(v, v) + 1e-24);
  let a = asinh(mag * inv_scale);
  return v * (a / mag);
}

fn radial_tanh_cap(v: vec2<f32>, cap: f32) -> vec2<f32> {
  let mag = sqrt(dot(v, v) + 1e-24);
  let c = cap * tanh(mag / cap);
  return v * (c / mag);
}
`;

// 1. Shared-memory Linear layer: out[n, o] = (add_res ? res[n, o] : 0) + act(x[n, :] . W[o, :] + b[o])
// 1 workgroup (64 threads) per row n. Supports in_dim <= 128, out_dim <= 128.
const WGSL_LINEAR = WGSL_COMMON + /* wgsl */ `
struct LinearParams {
  N: u32,
  in_dim: u32,
  out_dim: u32,
  flags: u32, // bit 0: SiLU, bit 1: add_res
};
@group(0) @binding(0) var<uniform> params: LinearParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> Res: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;

var<workgroup> x_sh: array<f32, 128>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = wg.x + wg.y * 65535u;
  if (n >= params.N) { return; }
  let tid = lid.x;
  let I = params.in_dim;
  let O = params.out_dim;
  let x_base = n * I;

  for (var k = tid; k < I; k += 64u) {
    x_sh[k] = X[x_base + k];
  }
  workgroupBarrier();

  let o_base = n * O;
  let use_silu = (params.flags & 1u) != 0u;
  let use_res = (params.flags & 2u) != 0u;

  for (var o = tid; o < O; o += 64u) {
    var sum = B[o];
    let w_base = o * I;
    for (var k = 0u; k < I; k += 1u) {
      sum += x_sh[k] * W[w_base + k];
    }
    if (use_silu) { sum = silu(sum); }
    if (use_res) { sum += Res[o_base + o]; }
    Out[o_base + o] = sum;
  }
}
`;

// 2. LayerNorm: 1 workgroup (64 threads) per row n, D <= 64 (D = 56).
const WGSL_LAYERNORM = /* wgsl */ `
struct LNParams {
  N: u32,
  D: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: LNParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Gamma: array<f32>;
@group(0) @binding(3) var<storage, read> Beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

var<workgroup> x_sh: array<f32, 64>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = wg.x + wg.y * 65535u;
  if (n >= params.N) { return; }
  let tid = lid.x;
  let D = params.D;
  let base = n * D;

  var val = 0.0;
  if (tid < D) {
    val = X[base + tid];
    x_sh[tid] = val;
  }
  red[tid] = select(0.0, val, tid < D);
  workgroupBarrier();

  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { red[tid] += red[tid + s]; }
    workgroupBarrier();
  }
  let mean = red[0] / f32(D);
  workgroupBarrier();

  let diff = val - mean;
  red[tid] = select(0.0, diff * diff, tid < D);
  workgroupBarrier();

  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { red[tid] += red[tid + s]; }
    workgroupBarrier();
  }
  let inv_std = inverseSqrt(red[0] / f32(D) + 1e-5);

  if (tid < D) {
    Out[base + tid] = (x_sh[tid] - mean) * inv_std * Gamma[tid] + Beta[tid];
  }
}
`;

// 3. CSR neighbor mean gather + concat: cat[n, 0..D-1] = h_norm[n], cat[n, D..2D-1] = mean_nbr(h_norm)
const WGSL_GNN_GATHER = /* wgsl */ `
struct GatherParams {
  N: u32,
  D: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: GatherParams;
@group(0) @binding(1) var<storage, read> Hn: array<f32>;
@group(0) @binding(2) var<storage, read> RowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> ColIdx: array<u32>;
@group(0) @binding(4) var<storage, read> DegInv: array<f32>;
@group(0) @binding(5) var<storage, read_write> Cat: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let n = wg.x + wg.y * 65535u;
  if (n >= params.N) { return; }
  let d = lid.x;
  let D = params.D;
  if (d >= D) { return; }

  let c_base = n * (2u * D);
  Cat[c_base + d] = Hn[n * D + d];

  let start = RowPtr[n];
  let end = RowPtr[n + 1u];
  var acc = 0.0;
  for (var e = start; e < end; e += 1u) {
    let src = ColIdx[e];
    acc += Hn[src * D + d];
  }
  Cat[c_base + D + d] = acc * DegInv[n];
}
`;

// 4. Downward cluster mean pooling + add coarse_in_proj: hC[c, d] = mean(h[members]) + cProj[c, d]
const WGSL_POOL = /* wgsl */ `
struct PoolParams {
  Nc: u32,
  D: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: PoolParams;
@group(0) @binding(1) var<storage, read> Hfine: array<f32>;
@group(0) @binding(2) var<storage, read> CPtr: array<u32>;
@group(0) @binding(3) var<storage, read> CMem: array<u32>;
@group(0) @binding(4) var<storage, read> InvCnt: array<f32>;
@group(0) @binding(5) var<storage, read> CProj: array<f32>;
@group(0) @binding(6) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let c = wg.x + wg.y * 65535u;
  if (c >= params.Nc) { return; }
  let d = lid.x;
  let D = params.D;
  if (d >= D) { return; }

  let start = CPtr[c];
  let end = CPtr[c + 1u];
  var acc = 0.0;
  for (var k = start; k < end; k += 1u) {
    let v = CMem[k];
    acc += Hfine[v * D + d];
  }
  Out[c * D + d] = acc * InvCnt[c] + CProj[c * D + d];
}
`;

// 5. Upward latent prolongation: hNext[i, d] = hSkip[i, d] + pProjC[clusterId[i], d]
const WGSL_PROLONG_H = /* wgsl */ `
struct ProlParams {
  Nprev: u32,
  D: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: ProlParams;
@group(0) @binding(1) var<storage, read> HSkip: array<f32>;
@group(0) @binding(2) var<storage, read> PProjC: array<f32>;
@group(0) @binding(3) var<storage, read> ClusterId: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = wg.x + wg.y * 65535u;
  if (i >= params.Nprev) { return; }
  let d = lid.x;
  let D = params.D;
  if (d >= D) { return; }
  let c = ClusterId[i];
  Out[i * D + d] = HSkip[i * D + d] + PProjC[c * D + d];
}
`;

// 6. Coarse BPX UV step (computed per coarse level)
const WGSL_COARSE_UV = WGSL_COMMON + /* wgsl */ `
struct CoarseUVParams {
  Nc: u32,
  is_active: u32,
  pin_bnd: u32,
  pad0: u32,
  S_c: f32,
  w_coarse: f32,
  pad1: f32,
  pad2: f32,
};
@group(0) @binding(0) var<uniform> params: CoarseUVParams;
@group(0) @binding(1) var<storage, read> DLvl: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> TpC: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> HCinv: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> HasBnd: array<u32>;
@group(0) @binding(5) var<storage, read_write> OutU: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= params.Nc) { return; }
  var du = vec2<f32>(0.0, 0.0);
  if (params.is_active != 0u) {
    if (params.pin_bnd == 0u || HasBnd[c] == 0u) {
      let d_cap = radial_tanh_cap(DLvl[c], 3.0);
      let wv = TpC[c] + params.S_c * d_cap;
      let m = HCinv[c];
      du = vec2<f32>(m.x * wv.x + m.y * wv.y, m.z * wv.x + m.w * wv.y);
    }
  }
  OutU[c] = du;
}
`;

// 7a. Compute mean of RawDU[0..Nc-1] for free-boundary centering
const WGSL_MEAN_UV = /* wgsl */ `
struct ProlUVParams {
  Nc: u32,
  Nprev: u32,
  pin_bnd: u32,
  has_prev: u32,
  w_coarse: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};
@group(0) @binding(0) var<uniform> params: ProlUVParams;
@group(0) @binding(1) var<storage, read> RawDU: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> MeanBuf: array<vec2<f32>>;

var<workgroup> sh_sum: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var s = vec2<f32>(0.0, 0.0);
  if (params.pin_bnd == 0u) {
    for (var c = tid; c < params.Nc; c += 64u) {
      s += RawDU[c];
    }
  }
  sh_sum[tid] = s;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { sh_sum[tid] += sh_sum[tid + stride]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    MeanBuf[0] = sh_sum[0] / f32(max(params.Nc, 1u));
  }
}
`;

// 7b. Center du, scale by w_coarse, add PrevU, and prolong piecewise-constantly!
const WGSL_PROLONG_UV = /* wgsl */ `
struct ProlUVParams {
  Nc: u32,
  Nprev: u32,
  pin_bnd: u32,
  has_prev: u32,
  w_coarse: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};
@group(0) @binding(0) var<uniform> params: ProlUVParams;
@group(0) @binding(1) var<storage, read> RawDU: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> PrevU: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> ClusterId: array<u32>;
@group(0) @binding(4) var<storage, read> MeanBuf: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> OutProl: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.Nprev) { return; }
  let c = ClusterId[i];
  let mean = select(vec2<f32>(0.0, 0.0), MeanBuf[0], params.pin_bnd == 0u);
  var uc = params.w_coarse * (RawDU[c] - mean);
  if (params.has_prev != 0u) {
    uc += PrevU[c];
  }
  OutProl[i] = uc;
}
`;

// 8. Fine-whitened coarse UV injection: uCWhite[i] = radial_asinh(Hsqrt[i] @ uCoarseUV[i], 1/Swhite)
const WGSL_C2F_WHITE = WGSL_COMMON + /* wgsl */ `
struct C2FParams {
  N: u32,
  inv_Swhite: f32,
  pad0: f32,
  pad1: f32,
};
@group(0) @binding(0) var<uniform> params: C2FParams;
@group(0) @binding(1) var<storage, read> Hsqrt: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> UCoarse: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> UCWhite: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.N) { return; }
  let m = Hsqrt[i];
  let u = UCoarse[i];
  let w = vec2<f32>(m.x * u.x + m.y * u.y, m.z * u.x + m.w * u.y);
  UCWhite[i] = radial_asinh(w, params.inv_Swhite);
}
`;

// 9. Mean of latent h[N, D] -> hMean[D] (1 workgroup per feature d = 0..55!)
const WGSL_MEAN_H = /* wgsl */ `
struct MeanParams {
  N: u32,
  D: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: MeanParams;
@group(0) @binding(1) var<storage, read> H: array<f32>;
@group(0) @binding(2) var<storage, read_write> OutMean: array<f32>;

var<workgroup> sh: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let d = wg.x;
  if (d >= params.D) { return; }
  let tid = lid.x;
  let D = params.D;
  var acc = 0.0;
  for (var i = tid; i < params.N; i += 64u) {
    acc += H[i * D + d];
  }
  sh[tid] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { sh[tid] += sh[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    OutMean[d] = sh[0] / f32(max(params.N, 1u));
  }
}
`;

// 10. Final fine + coarse UV combination with scale head output!
const WGSL_FINAL_UV = WGSL_COMMON + /* wgsl */ `
struct FinalParams {
  N: u32,
  pin_bnd: u32,
  has_coarse: u32,
  pad0: u32,
  S_white: f32,
  s_init: f32,
  res_cap: f32,
  pad1: f32,
};
@group(0) @binding(0) var<uniform> params: FinalParams;
@group(0) @binding(1) var<storage, read> DFine: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> Tp0: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> H0inv: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> UCoarse: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> IsBnd: array<u32>;
@group(0) @binding(6) var<storage, read> LPred: array<f32>;
@group(0) @binding(7) var<storage, read_write> OutDU: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.N) { return; }
  if (params.pin_bnd != 0u && IsBnd[i] != 0u) {
    OutDU[i] = vec2<f32>(0.0, 0.0);
    return;
  }
  let l_clamped = clamp(LPred[0], -2.0, 1.4);
  let s_cur = params.s_init * exp(l_clamped);
  let d_cap = radial_tanh_cap(DFine[i], params.res_cap);
  let wv = Tp0[i] + params.S_white * d_cap;
  let m = H0inv[i];
  var uv = vec2<f32>(m.x * wv.x + m.y * wv.y, m.z * wv.x + m.w * wv.y);
  if (params.has_coarse != 0u) {
    uv += UCoarse[i];
  }
  OutDU[i] = s_cur * uv;
}
`;

function dispatch2D(pass, count) {
  if (count <= 65535) {
    pass.dispatchWorkgroups(count, 1, 1);
  } else {
    const y = Math.ceil(count / 65535);
    pass.dispatchWorkgroups(65535, y, 1);
  }
}

export class WebGPUNeuralEngine {
  static async create(manifest, weightsBuffer) {
    if (typeof navigator === 'undefined' || !navigator.gpu) return null;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024),
          maxBufferSize: Math.min(adapter.limits.maxBufferSize, 128 * 1024 * 1024),
        },
      });
      const eng = new WebGPUNeuralEngine(device, manifest, weightsBuffer);
      return eng;
    } catch {
      return null;
    }
  }

  constructor(device, manifest, weightsBuffer) {
    this.device = device;
    device.addEventListener('uncapturederror', (e) => {
      console.error('WebGPU uncaptured error:', e.error?.message || e);
    });
    this.hiddenDim = manifest.config?.hidden_dim ?? 56;
    this.kHis = manifest.config?.k_his ?? 3;
    this.sInit = 0.5;
    this.resCap = 6.0;

    // Upload all 57 weight tensors once into GPU storage buffers
    this.wBufs = {};
    for (const meta of manifest.tensors) {
      const arr = new Float32Array(weightsBuffer, meta.offset, meta.length);
      if (meta.name === 'coarse_weight_logit') {
        this.coarseWeight = 0.05 + 0.95 / (1.0 + Math.exp(-arr[0]));
      }
      this.wBufs[meta.name] = this._createStaticBuffer(arr, GPUBufferUsage.STORAGE);
    }

    // Compile all 10 tiny compute pipelines once
    const mkPipe = (code, entry = 'main') =>
      device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint: entry },
      });

    this.pLinear = mkPipe(WGSL_LINEAR);
    this.pLN = mkPipe(WGSL_LAYERNORM);
    this.pGather = mkPipe(WGSL_GNN_GATHER);
    this.pPool = mkPipe(WGSL_POOL);
    this.pProlongH = mkPipe(WGSL_PROLONG_H);
    this.pCoarseUV = mkPipe(WGSL_COARSE_UV);
    this.pProlUVMean = mkPipe(WGSL_MEAN_UV);
    this.pProlUV = mkPipe(WGSL_PROLONG_UV);
    this.pC2FWhite = mkPipe(WGSL_C2F_WHITE);
    this.pMeanH = mkPipe(WGSL_MEAN_H);
    this.pFinalUV = mkPipe(WGSL_FINAL_UV);

    // Dummy 16-byte buffer for unused bindings
    this.dummyBuf = this._createStaticBuffer(new Float32Array(4), GPUBufferUsage.STORAGE);
    this.meshGPU = null;
  }

  _createStaticBuffer(typedArr, usage) {
    const byteLen = Math.max(16, Math.ceil(typedArr.byteLength / 4) * 4);
    const buf = this.device.createBuffer({
      size: byteLen,
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, typedArr);
    return buf;
  }

  _createStorage(byteLen, extra = 0) {
    return this.device.createBuffer({
      size: Math.max(16, Math.ceil(byteLen / 4) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra,
    });
  }

  _makeUniform(arrBuf) {
    const buf = this.device.createBuffer({
      size: Math.max(16, arrBuf.byteLength),
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, arrBuf);
    return buf;
  }

  _destroyMeshGPU() {
    if (!this.meshGPU) return;
    for (const b of this.meshGPU.allBufs) {
      try { b.destroy(); } catch {}
    }
    this.meshGPU = null;
  }

  prepareMesh(mesh) {
    this._destroyMeshGPU();
    const D = this.hiddenDim;
    const N = mesh.numVertices;
    const inDim = 2 * (this.kHis + 1) + 2 * this.kHis + 6;
    const allBufs = [];
    const track = (b) => { allBufs.push(b); return b; };

    const isBndU32 = new Uint32Array(N);
    for (let i = 0; i < N; i++) isBndU32[i] = mesh.isBoundary[i] ? 1 : 0;

    const fine = {
      N,
      rowPtr: track(this._createStaticBuffer(new Uint32Array(mesh.rowPtr), GPUBufferUsage.STORAGE)),
      colIdx: track(this._createStaticBuffer(new Uint32Array(mesh.colIdx), GPUBufferUsage.STORAGE)),
      degInv: track(this._createStaticBuffer(mesh.degInv, GPUBufferUsage.STORAGE)),
      isBnd: track(this._createStaticBuffer(isBndU32, GPUBufferUsage.STORAGE)),
      // Dynamic per-step inputs
      feat: track(this._createStorage(N * inDim * 4)),
      tp0: track(this._createStorage(N * 2 * 4)),
      H0sqrt: track(this._createStorage(N * 4 * 4)),
      H0inv: track(this._createStorage(N * 4 * 4)),
      // Scratch activations
      hA: track(this._createStorage(N * D * 4)),
      hB: track(this._createStorage(N * D * 4)),
      hSkip0: track(this._createStorage(N * D * 4)),
      hNorm: track(this._createStorage(N * D * 4)),
      cat: track(this._createStorage(N * 2 * D * 4)),
      tmpHid: track(this._createStorage(N * 2 * D * 4)),
      uCoarse0: track(this._createStorage(N * 2 * 4)),
      uCWhite: track(this._createStorage(N * 2 * 4)),
      dFine: track(this._createStorage(N * 2 * 4)),
      hMean: track(this._createStorage(D * 4)),
      scaleTmp: track(this._createStorage(D * 4)),
      lPred: track(this._createStorage(16)),
      outDU: track(this._createStorage(N * 2 * 4)),
      readDU: track(this.device.createBuffer({ size: Math.max(16, N * 2 * 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })),
      readLPred: track(this.device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })),
    };

    // Build per-level static graph & pooling CSR + scratch buffers
    const levels = [];
    for (let li = 0; li < mesh.coarseLevels.length; li++) {
      const lvl = mesh.coarseLevels[li];
      const Nc = lvl.numCoarse;
      const Nprev = lvl.clusterId.length;

      // Build cluster CSR (coarse cluster -> list of fine members) for atomic-free pooling!
      const cnt = new Uint32Array(Nc);
      for (let i = 0; i < Nprev; i++) cnt[lvl.clusterId[i]]++;
      const cPtr = new Uint32Array(Nc + 1);
      for (let c = 0; c < Nc; c++) cPtr[c + 1] = cPtr[c] + cnt[c];
      const cMem = new Uint32Array(Nprev);
      const cur = new Uint32Array(cPtr);
      for (let i = 0; i < Nprev; i++) cMem[cur[lvl.clusterId[i]]++] = i;

      const hasBndU32 = new Uint32Array(Nc);
      for (let c = 0; c < Nc; c++) hasBndU32[c] = lvl.hasBoundary[c] ? 1 : 0;

      levels.push({
        Nc,
        Nprev,
        clusterId: track(this._createStaticBuffer(new Uint32Array(lvl.clusterId), GPUBufferUsage.STORAGE)),
        cPtr: track(this._createStaticBuffer(cPtr, GPUBufferUsage.STORAGE)),
        cMem: track(this._createStaticBuffer(cMem, GPUBufferUsage.STORAGE)),
        invCnt: track(this._createStaticBuffer(lvl.invClusterCounts, GPUBufferUsage.STORAGE)),
        rowPtr: track(this._createStaticBuffer(new Uint32Array(lvl.rowPtr), GPUBufferUsage.STORAGE)),
        colIdx: track(this._createStaticBuffer(new Uint32Array(lvl.colIdx), GPUBufferUsage.STORAGE)),
        degInv: track(this._createStaticBuffer(lvl.degInv, GPUBufferUsage.STORAGE)),
        hasBnd: track(this._createStaticBuffer(hasBndU32, GPUBufferUsage.STORAGE)),
        // Dynamic per-step inputs
        feat: track(this._createStorage(Nc * 6 * 4)),
        tpC: track(this._createStorage(Nc * 2 * 4)),
        HCinv: track(this._createStorage(Nc * 4 * 4)),
        // Scratch buffers
        cProj: track(this._createStorage(Nc * D * 4)),
        hA: track(this._createStorage(Nc * D * 4)),
        hB: track(this._createStorage(Nc * D * 4)),
        hSkip: track(this._createStorage(Nc * D * 4)),
        hNorm: track(this._createStorage(Nc * D * 4)),
        cat: track(this._createStorage(Nc * 2 * D * 4)),
        tmpHid: track(this._createStorage(Nc * 2 * D * 4)),
        dLvl: track(this._createStorage(Nc * 2 * 4)),
        rawDU: track(this._createStorage(Nc * 2 * 4)),
        meanBuf: track(this._createStorage(16)),
        uProl: track(this._createStorage(Nprev * 2 * 4)),
      });
    }

    // Reusable small uniform buffers for fixed params
    const uCache = new Map();
    const getU = (key, u32Arr) => {
      if (!uCache.has(key)) uCache.set(key, track(this._makeUniform(u32Arr)));
      return uCache.get(key);
    };

    // Dynamic uniform buffers written each step
    const dynCoarseU = levels.map(() => track(this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
    const dynProlU = levels.map(() => track(this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
    const dynC2FU = track(this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    const dynFinalU = track(this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));

    this.meshGPU = { fine, levels, allBufs, getU, dynCoarseU, dynProlU, dynC2FU, dynFinalU };
  }

  _encodeLinear(enc, N, I, O, flags, X, W, B, Res, Out) {
    const key = `lin_${N}_${I}_${O}_${flags}`;
    const uBuf = this.meshGPU.getU(key, new Uint32Array([N, I, O, flags]));
    const bg = this.device.createBindGroup({
      layout: this.pLinear.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: X } },
        { binding: 2, resource: { buffer: W } },
        { binding: 3, resource: { buffer: B } },
        { binding: 4, resource: { buffer: Res || this.dummyBuf } },
        { binding: 5, resource: { buffer: Out } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pLinear);
    pass.setBindGroup(0, bg);
    dispatch2D(pass, N);
    pass.end();
  }

  _encodeLN(enc, N, D, X, gBuf, bBuf, Out) {
    const uBuf = this.meshGPU.getU(`ln_${N}_${D}`, new Uint32Array([N, D, 0, 0]));
    const bg = this.device.createBindGroup({
      layout: this.pLN.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: X } },
        { binding: 2, resource: { buffer: gBuf } },
        { binding: 3, resource: { buffer: bBuf } },
        { binding: 4, resource: { buffer: Out } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pLN);
    pass.setBindGroup(0, bg);
    dispatch2D(pass, N);
    pass.end();
  }

  _encodeGNNBlock(enc, N, D, prefix, rowPtr, colIdx, degInv, hIn, hNorm, cat, tmpHid, hOut) {
    const W = this.wBufs;
    this._encodeLN(enc, N, D, hIn, W[`${prefix}.norm.weight`], W[`${prefix}.norm.bias`], hNorm);

    const uG = this.meshGPU.getU(`gth_${N}_${D}`, new Uint32Array([N, D, 0, 0]));
    const bgG = this.device.createBindGroup({
      layout: this.pGather.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uG } },
        { binding: 1, resource: { buffer: hNorm } },
        { binding: 2, resource: { buffer: rowPtr } },
        { binding: 3, resource: { buffer: colIdx } },
        { binding: 4, resource: { buffer: degInv } },
        { binding: 5, resource: { buffer: cat } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pGather);
    pass.setBindGroup(0, bgG);
    dispatch2D(pass, N);
    pass.end();

    const hidD = 2 * D;
    this._encodeLinear(enc, N, 2 * D, hidD, 1, cat, W[`${prefix}.mlp.net.0.weight`], W[`${prefix}.mlp.net.0.bias`], null, tmpHid);
    this._encodeLinear(enc, N, hidD, D, 2, tmpHid, W[`${prefix}.mlp.net.2.weight`], W[`${prefix}.mlp.net.2.bias`], hIn, hOut);
  }

  // Runs the full V-cycle on GPU and returns { dU: Float64Array, sCur: number }
  async forwardVCycle(inputs) {
    const { fine, levels, getU, dynCoarseU, dynProlU, dynC2FU, dynFinalU } = this.meshGPU;
    const W = this.wBufs;
    const D = this.hiddenDim;
    const N = fine.N;
    const inDim = 2 * (this.kHis + 1) + 2 * this.kHis + 6;
    const pinFlag = inputs.pinBoundary ? 1 : 0;

    // Upload per-step fine + coarse inputs
    this.device.queue.writeBuffer(fine.feat, 0, inputs.feat);
    this.device.queue.writeBuffer(fine.tp0, 0, inputs.tp0);
    this.device.queue.writeBuffer(fine.H0sqrt, 0, inputs.H0sqrt);
    this.device.queue.writeBuffer(fine.H0inv, 0, inputs.H0inv);

    for (let li = 0; li < levels.length; li++) {
      const cd = inputs.coarseData[li];
      const lg = levels[li];
      this.device.queue.writeBuffer(lg.feat, 0, cd.feat);
      this.device.queue.writeBuffer(lg.tpC, 0, cd.tpC);
      this.device.queue.writeBuffer(lg.HCinv, 0, cd.HCinv);

      const abC = new ArrayBuffer(32);
      const u32C = new Uint32Array(abC);
      const f32C = new Float32Array(abC);
      u32C[0] = lg.Nc;
      u32C[1] = cd.active ? 1 : 0;
      u32C[2] = pinFlag;
      u32C[3] = li < levels.length - 1 ? 1 : 0;
      f32C[4] = cd.Sc;
      f32C[5] = this.coarseWeight;
      this.device.queue.writeBuffer(dynCoarseU[li], 0, abC);

      const abP = new ArrayBuffer(32);
      const u32P = new Uint32Array(abP);
      const f32P = new Float32Array(abP);
      u32P[0] = lg.Nc;
      u32P[1] = lg.Nprev;
      u32P[2] = pinFlag;
      u32P[3] = li < levels.length - 1 ? 1 : 0;
      f32P[4] = this.coarseWeight;
      this.device.queue.writeBuffer(dynProlU[li], 0, abP);
    }

    const abC2F = new ArrayBuffer(16);
    new Uint32Array(abC2F)[0] = N;
    new Float32Array(abC2F)[1] = 1.0 / inputs.Swhite;
    this.device.queue.writeBuffer(dynC2FU, 0, abC2F);

    const abFin = new ArrayBuffer(32);
    const u32F = new Uint32Array(abFin);
    const f32F = new Float32Array(abFin);
    u32F[0] = N;
    u32F[1] = pinFlag;
    u32F[2] = levels.length > 0 ? 1 : 0;
    f32F[4] = inputs.Swhite;
    f32F[5] = this.sInit;
    f32F[6] = this.resCap;
    this.device.queue.writeBuffer(dynFinalU, 0, abFin);

    // Encode ENTIRE V-cycle into ONE GPU command buffer!
    const enc = this.device.createCommandEncoder();

    // 1. Fine Encoder + FinePre -> fine.hSkip0
    this._encodeLinear(enc, N, inDim, D, 1, fine.feat, W['encoder.net.0.weight'], W['encoder.net.0.bias'], null, fine.hA);
    this._encodeLinear(enc, N, D, D, 0, fine.hA, W['encoder.net.2.weight'], W['encoder.net.2.bias'], null, fine.hB);
    this._encodeGNNBlock(enc, N, D, 'fine_pre', fine.rowPtr, fine.colIdx, fine.degInv, fine.hB, fine.hNorm, fine.cat, fine.tmpHid, fine.hSkip0);

    let hFineFinal = fine.hB;

    if (levels.length === 0) {
      this._encodeGNNBlock(enc, N, D, 'fine_post', fine.rowPtr, fine.colIdx, fine.degInv, fine.hSkip0, fine.hNorm, fine.cat, fine.tmpHid, fine.hB);
      hFineFinal = fine.hB;
    } else {
      // 2. Downward V-cycle
      for (let li = 0; li < levels.length; li++) {
        const lg = levels[li];
        const prevH = li === 0 ? fine.hSkip0 : levels[li - 1].hSkip;

        // cProj = coarse_in_proj(feat)
        this._encodeLinear(enc, lg.Nc, 6, D, 0, lg.feat, W['coarse_in_proj.weight'], W['coarse_in_proj.bias'], null, lg.cProj);

        // hA = pool(prevH) + cProj
        const uPool = getU(`pool_${lg.Nc}_${D}`, new Uint32Array([lg.Nc, D, 0, 0]));
        const bgPool = this.device.createBindGroup({
          layout: this.pPool.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uPool } },
            { binding: 1, resource: { buffer: prevH } },
            { binding: 2, resource: { buffer: lg.cPtr } },
            { binding: 3, resource: { buffer: lg.cMem } },
            { binding: 4, resource: { buffer: lg.invCnt } },
            { binding: 5, resource: { buffer: lg.cProj } },
            { binding: 6, resource: { buffer: lg.hA } },
          ],
        });
        const pP = enc.beginComputePass();
        pP.setPipeline(this.pPool);
        pP.setBindGroup(0, bgPool);
        dispatch2D(pP, lg.Nc);
        pP.end();

        // coarse_down -> lg.hSkip
        this._encodeGNNBlock(enc, lg.Nc, D, 'coarse_down', lg.rowPtr, lg.colIdx, lg.degInv, lg.hA, lg.hNorm, lg.cat, lg.tmpHid, lg.hSkip);
      }

      // 3. 2x Bottleneck at coarsest level
      const top = levels[levels.length - 1];
      this._encodeGNNBlock(enc, top.Nc, D, 'coarse_bottleneck', top.rowPtr, top.colIdx, top.degInv, top.hSkip, top.hNorm, top.cat, top.tmpHid, top.hA);
      this._encodeGNNBlock(enc, top.Nc, D, 'coarse_bottleneck', top.rowPtr, top.colIdx, top.degInv, top.hA, top.hNorm, top.cat, top.tmpHid, top.hB);

      // 4. Upward Exact Piecewise-Constant BPX + Latent V-cycle
      for (let li = levels.length - 1; li >= 0; li--) {
        const lg = levels[li];
        const hCur = lg.hB; // upward latent lives in lg.hB

        // prolong_norm(hCur) -> lg.hNorm
        this._encodeLN(enc, lg.Nc, D, hCur, W['prolong_norm.weight'], W['prolong_norm.bias'], lg.hNorm);

        // coarse_dir_head(lg.hNorm) -> lg.dLvl
        this._encodeLinear(enc, lg.Nc, D, D, 1, lg.hNorm, W['coarse_dir_head.net.0.weight'], W['coarse_dir_head.net.0.bias'], null, lg.tmpHid);
        this._encodeLinear(enc, lg.Nc, D, 2, 0, lg.tmpHid, W['coarse_dir_head.net.2.weight'], W['coarse_dir_head.net.2.bias'], null, lg.dLvl);

        // Coarse UV step -> lg.rawDU
        const prevUVBuf = li < levels.length - 1 ? levels[li + 1].uProl : this.dummyBuf;
        const bgCUV = this.device.createBindGroup({
          layout: this.pCoarseUV.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: dynCoarseU[li] } },
            { binding: 1, resource: { buffer: lg.dLvl } },
            { binding: 2, resource: { buffer: lg.tpC } },
            { binding: 3, resource: { buffer: lg.HCinv } },
            { binding: 4, resource: { buffer: lg.hasBnd } },
            { binding: 5, resource: { buffer: lg.rawDU } },
          ],
        });
        const pCUV = enc.beginComputePass();
        pCUV.setPipeline(this.pCoarseUV);
        pCUV.setBindGroup(0, bgCUV);
        pCUV.dispatchWorkgroups(Math.ceil(lg.Nc / 64));
        pCUV.end();

        // Center + scale + accumulate + piecewise-constant prolong -> lg.uProl (or fine.uCoarse0 at li=0)
        const dstUVBuf = li === 0 ? fine.uCoarse0 : lg.uProl;
        const bgMeanUV = this.device.createBindGroup({
          layout: this.pProlUVMean.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: dynProlU[li] } },
            { binding: 1, resource: { buffer: lg.rawDU } },
            { binding: 2, resource: { buffer: lg.meanBuf } },
          ],
        });
        const bgPUV = this.device.createBindGroup({
          layout: this.pProlUV.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: dynProlU[li] } },
            { binding: 1, resource: { buffer: lg.rawDU } },
            { binding: 2, resource: { buffer: prevUVBuf } },
            { binding: 3, resource: { buffer: lg.clusterId } },
            { binding: 4, resource: { buffer: lg.meanBuf } },
            { binding: 5, resource: { buffer: dstUVBuf } },
          ],
        });
        const pPM = enc.beginComputePass();
        pPM.setPipeline(this.pProlUVMean);
        pPM.setBindGroup(0, bgMeanUV);
        pPM.dispatchWorkgroups(1);
        pPM.setPipeline(this.pProlUV);
        pPM.setBindGroup(0, bgPUV);
        pPM.dispatchWorkgroups(Math.ceil(lg.Nprev / 64));
        pPM.end();

        // prolong_proj(lg.hNorm) -> lg.cProj
        this._encodeLinear(enc, lg.Nc, D, D, 0, lg.hNorm, W['prolong_proj.weight'], W['prolong_proj.bias'], null, lg.cProj);

        // Latent prolongation -> prev.hA
        const skipBuf = li === 0 ? fine.hSkip0 : levels[li - 1].hSkip;
        const dstHBuf = li === 0 ? fine.hA : levels[li - 1].hA;
        const uPH = getU(`ph_${lg.Nprev}_${D}`, new Uint32Array([lg.Nprev, D, 0, 0]));
        const bgPH = this.device.createBindGroup({
          layout: this.pProlongH.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uPH } },
            { binding: 1, resource: { buffer: skipBuf } },
            { binding: 2, resource: { buffer: lg.cProj } },
            { binding: 3, resource: { buffer: lg.clusterId } },
            { binding: 4, resource: { buffer: dstHBuf } },
          ],
        });
        const pPH = enc.beginComputePass();
        pPH.setPipeline(this.pProlongH);
        pPH.setBindGroup(0, bgPH);
        dispatch2D(pPH, lg.Nprev);
        pPH.end();

        if (li > 0) {
          const prev = levels[li - 1];
          this._encodeGNNBlock(enc, prev.Nc, D, 'coarse_up', prev.rowPtr, prev.colIdx, prev.degInv, prev.hA, prev.hNorm, prev.cat, prev.tmpHid, prev.hB);
        } else {
          // Fine-whitened coarse injection + FinePost
          const bgW = this.device.createBindGroup({
            layout: this.pC2FWhite.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: dynC2FU } },
              { binding: 1, resource: { buffer: fine.H0sqrt } },
              { binding: 2, resource: { buffer: fine.uCoarse0 } },
              { binding: 3, resource: { buffer: fine.uCWhite } },
            ],
          });
          const pW = enc.beginComputePass();
          pW.setPipeline(this.pC2FWhite);
          pW.setBindGroup(0, bgW);
          pW.dispatchWorkgroups(Math.ceil(N / 64));
          pW.end();

          // fine.hB = fine.hA + coarse_to_fine_proj(uCWhite)
          this._encodeLinear(enc, N, 2, D, 2, fine.uCWhite, W['coarse_to_fine_proj.weight'], W['coarse_to_fine_proj.bias'], fine.hA, fine.hB);
          // fine_post(fine.hB) -> fine.hA
          this._encodeGNNBlock(enc, N, D, 'fine_post', fine.rowPtr, fine.colIdx, fine.degInv, fine.hB, fine.hNorm, fine.cat, fine.tmpHid, fine.hA);
          hFineFinal = fine.hA;
        }
      }
    }

    // 5. Fine direction head: out_norm -> dir_head -> fine.dFine
    this._encodeLN(enc, N, D, hFineFinal, W['out_norm.weight'], W['out_norm.bias'], fine.hNorm);
    this._encodeLinear(enc, N, D, D, 1, fine.hNorm, W['dir_head.net.0.weight'], W['dir_head.net.0.bias'], null, fine.tmpHid);
    this._encodeLinear(enc, N, D, 2, 0, fine.tmpHid, W['dir_head.net.2.weight'], W['dir_head.net.2.bias'], null, fine.dFine);

    // 6. Global scale head: mean(hFineFinal) -> scale_head -> fine.lPred
    const uMean = getU(`mh_${N}_${D}`, new Uint32Array([N, D, 0, 0]));
    const bgMean = this.device.createBindGroup({
      layout: this.pMeanH.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uMean } },
        { binding: 1, resource: { buffer: hFineFinal } },
        { binding: 2, resource: { buffer: fine.hMean } },
      ],
    });
    const pM = enc.beginComputePass();
    pM.setPipeline(this.pMeanH);
    pM.setBindGroup(0, bgMean);
    pM.dispatchWorkgroups(D);
    pM.end();

    this._encodeLinear(enc, 1, D, D, 1, fine.hMean, W['scale_head.net.0.weight'], W['scale_head.net.0.bias'], null, fine.scaleTmp);
    this._encodeLinear(enc, 1, D, 1, 0, fine.scaleTmp, W['scale_head.net.2.weight'], W['scale_head.net.2.bias'], null, fine.lPred);

    // 7. Combine fine + coarse UV steps -> fine.outDU
    const bgFin = this.device.createBindGroup({
      layout: this.pFinalUV.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dynFinalU } },
        { binding: 1, resource: { buffer: fine.dFine } },
        { binding: 2, resource: { buffer: fine.tp0 } },
        { binding: 3, resource: { buffer: fine.H0inv } },
        { binding: 4, resource: { buffer: fine.uCoarse0 } },
        { binding: 5, resource: { buffer: fine.isBnd } },
        { binding: 6, resource: { buffer: fine.lPred } },
        { binding: 7, resource: { buffer: fine.outDU } },
      ],
    });
    const pF = enc.beginComputePass();
    pF.setPipeline(this.pFinalUV);
    pF.setBindGroup(0, bgFin);
    pF.dispatchWorkgroups(Math.ceil(N / 64));
    pF.end();

    // Copy tiny results (outDU + lPred) to staging buffers
    enc.copyBufferToBuffer(fine.outDU, 0, fine.readDU, 0, N * 2 * 4);
    enc.copyBufferToBuffer(fine.lPred, 0, fine.readLPred, 0, 4);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([
      fine.readDU.mapAsync(GPUMapMode.READ),
      fine.readLPred.mapAsync(GPUMapMode.READ),
    ]);
    const duF32 = new Float32Array(fine.readDU.getMappedRange());
    const lPred = new Float32Array(fine.readLPred.getMappedRange())[0];
    const dU = new Float64Array(N * 2);
    let sx = 0, sy = 0;
    for (let i = 0; i < N; i++) {
      const ux = duF32[2 * i], uy = duF32[2 * i + 1];
      dU[2 * i] = ux; dU[2 * i + 1] = uy;
      sx += ux; sy += uy;
    }
    fine.readDU.unmap();
    fine.readLPred.unmap();

    if (!inputs.pinBoundary) {
      const mx = sx / N, my = sy / N;
      for (let i = 0; i < N; i++) {
        dU[2 * i] -= mx; dU[2 * i + 1] -= my;
      }
    }
    const sCur = this.sInit * Math.exp(Math.max(-2.0, Math.min(1.4, lPred)));
    return { dU, sCur };
  }
}
