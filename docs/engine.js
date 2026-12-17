// Neural Parameterization: Pure JavaScript Neural Matrix-Free Multigrid Parameterization Engine
// Exact port of src/param/{mesh,energies,truncation,model}.py for client-side live execution.

export class Mulberry32 {
  constructor(seed = 0) {
    this.a = (seed >>> 0) || 1;
  }
  next() {
    let t = (this.a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  uniform(lo, hi) {
    return lo + (hi - lo) * this.next();
  }
  randn() {
    let u = 0, v = 0;
    while (u === 0) u = this.next();
    while (v === 0) v = this.next();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }
}

// ============================================================================
// OBJ Parsing & Closed Genus-0 Seam Cutting
// ============================================================================

export function parseOBJ(text) {
  const verts = [];
  const faces = [];
  const lines = text.split(/\r?\n/);
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li].trim();
    if (!line || line[0] === '#') continue;
    if (line[0] === 'v' && (line[1] === ' ' || line[1] === '\t')) {
      const parts = line.split(/\s+/);
      if (parts.length >= 4) {
        const x = parseFloat(parts[1]);
        const y = parseFloat(parts[2]);
        const z = parseFloat(parts[3]);
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          verts.push(x, y, z);
        }
      }
    } else if (line[0] === 'f' && (line[1] === ' ' || line[1] === '\t')) {
      const parts = line.split(/\s+/);
      const nVertsNow = verts.length / 3;
      const poly = [];
      for (let i = 1; i < parts.length; i++) {
        const tok = parts[i];
        if (!tok) continue;
        const slash = tok.indexOf('/');
        const idxStr = slash >= 0 ? tok.slice(0, slash) : tok;
        let idx = parseInt(idxStr, 10);
        if (!Number.isFinite(idx) || idx === 0) continue;
        idx = idx > 0 ? idx - 1 : nVertsNow + idx;
        poly.push(idx);
      }
      // Fan triangulate n-gons
      for (let i = 1; i + 1 < poly.length; i++) {
        const a = poly[0], b = poly[i], c = poly[i + 1];
        if (a !== b && b !== c && a !== c) {
          faces.push(a, b, c);
        }
      }
    }
  }
  if (verts.length === 0 || faces.length === 0) {
    throw new Error('OBJ file contains no valid vertices or triangle faces.');
  }

  // Compact referenced vertices and drop degenerate faces
  const rawN = verts.length / 3;
  const rawM = faces.length / 3;
  const remap = new Int32Array(rawN).fill(-1);
  const compactV = [];
  const compactF = [];
  let nextId = 0;
  for (let t = 0; t < rawM; t++) {
    const a = faces[3 * t], b = faces[3 * t + 1], c = faces[3 * t + 2];
    if (a < 0 || a >= rawN || b < 0 || b >= rawN || c < 0 || c >= rawN) continue;
    // Check non-degenerate 3D area
    const ax = verts[3 * a], ay = verts[3 * a + 1], az = verts[3 * a + 2];
    const e1x = verts[3 * b] - ax, e1y = verts[3 * b + 1] - ay, e1z = verts[3 * b + 2] - az;
    const e2x = verts[3 * c] - ax, e2y = verts[3 * c + 1] - ay, e2z = verts[3 * c + 2] - az;
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    if (cx * cx + cy * cy + cz * cz <= 1e-30) continue;

    const tri = [a, b, c];
    for (let k = 0; k < 3; k++) {
      const v = tri[k];
      if (remap[v] < 0) {
        remap[v] = nextId++;
        compactV.push(verts[3 * v], verts[3 * v + 1], verts[3 * v + 2]);
      }
      compactF.push(remap[v]);
    }
  }
  return {
    V: new Float64Array(compactV),
    F: new Int32Array(compactF),
    numVertices: nextId,
    numFaces: compactF.length / 3,
  };
}

function keepLargestComponent(V, F, numVertices, numFaces) {
  const adj = Array.from({ length: numVertices }, () => []);
  for (let t = 0; t < numFaces; t++) {
    const a = F[3 * t], b = F[3 * t + 1], c = F[3 * t + 2];
    adj[a].push(b, c);
    adj[b].push(c, a);
    adj[c].push(a, b);
  }
  const comp = new Int32Array(numVertices).fill(-1);
  let bestComp = 0;
  let bestSize = 0;
  let cid = 0;
  const q = new Int32Array(numVertices);
  for (let s = 0; s < numVertices; s++) {
    if (comp[s] >= 0) continue;
    let head = 0, tail = 0;
    q[tail++] = s;
    comp[s] = cid;
    while (head < tail) {
      const u = q[head++];
      const nbrs = adj[u];
      for (let i = 0; i < nbrs.length; i++) {
        const v = nbrs[i];
        if (comp[v] < 0) {
          comp[v] = cid;
          q[tail++] = v;
        }
      }
    }
    if (tail > bestSize) {
      bestSize = tail;
      bestComp = cid;
    }
    cid++;
  }
  if (cid === 1) return { V, F, numVertices, numFaces };
  const remap = new Int32Array(numVertices).fill(-1);
  const newV = [];
  const newF = [];
  let nid = 0;
  for (let t = 0; t < numFaces; t++) {
    const a = F[3 * t], b = F[3 * t + 1], c = F[3 * t + 2];
    if (comp[a] !== bestComp) continue;
    for (const v of [a, b, c]) {
      if (remap[v] < 0) {
        remap[v] = nid++;
        newV.push(V[3 * v], V[3 * v + 1], V[3 * v + 2]);
      }
      newF.push(remap[v]);
    }
  }
  return {
    V: new Float64Array(newV),
    F: new Int32Array(newF),
    numVertices: nid,
    numFaces: newF.length / 3,
  };
}

function edgeKey(a, b, stride) {
  return a < b ? a * stride + b : b * stride + a;
}

function extractBoundaryAndEdges(F, numVertices) {
  const M = F.length / 3;
  const stride = numVertices + 1;
  const edgeCounts = new Map();
  const halfEdges = [];
  for (let t = 0; t < M; t++) {
    const a = F[3 * t], b = F[3 * t + 1], c = F[3 * t + 2];
    const pairs = [[a, b], [b, c], [c, a]];
    for (let k = 0; k < 3; k++) {
      const u = pairs[k][0], v = pairs[k][1];
      halfEdges.push(u, v);
      const key = edgeKey(u, v, stride);
      edgeCounts.set(key, (edgeCounts.get(key) || 0) + 1);
    }
  }
  const numUndir = edgeCounts.size;
  const undirA = new Int32Array(numUndir);
  const undirB = new Int32Array(numUndir);
  let ei = 0;
  for (const [key] of edgeCounts) {
    const a = Math.floor(key / stride);
    const b = key - a * stride;
    undirA[ei] = a;
    undirB[ei] = b;
    ei++;
  }

  const bndNext = new Map();
  let bndCount = 0;
  let bndStart = -1;
  for (let i = 0; i < halfEdges.length; i += 2) {
    const u = halfEdges[i], v = halfEdges[i + 1];
    if (edgeCounts.get(edgeKey(u, v, stride)) === 1) {
      if (bndNext.has(u)) {
        throw new Error(`Non-manifold boundary vertex ${u}.`);
      }
      bndNext.set(u, v);
      if (bndStart < 0) bndStart = u;
      bndCount++;
    }
  }
  const chi = numVertices - numUndir + M;
  if (bndCount === 0) {
    const err = new Error(`CLOSED_MESH:${chi}`);
    err.isClosed = true;
    err.chi = chi;
    throw err;
  }
  if (chi !== 1) {
    throw new Error(`Mesh is not a topological disk (Euler characteristic V - E + F = ${chi}, expected 1).`);
  }

  const loop = [bndStart];
  let cur = bndNext.get(bndStart);
  while (cur !== bndStart) {
    loop.push(cur);
    if (!bndNext.has(cur) || loop.length > bndCount + 1) {
      throw new Error('Broken or non-manifold boundary loop.');
    }
    cur = bndNext.get(cur);
  }
  if (loop.length !== bndCount) {
    throw new Error(`Mesh has multiple boundary components (traced ${loop.length} of ${bndCount} boundary edges).`);
  }

  const boundaryLoop = Int32Array.from(loop);
  const boundaryEdges = new Int32Array(bndCount * 2);
  for (let i = 0; i < bndCount; i++) {
    boundaryEdges[2 * i] = boundaryLoop[i];
    boundaryEdges[2 * i + 1] = boundaryLoop[(i + 1) % bndCount];
  }
  return { undirA, undirB, numUndir, boundaryLoop, boundaryEdges };
}

function cutClosedGenus0ToDisk(V, F, numVertices) {
  const M = F.length / 3;
  const stride = numVertices + 1;
  const heMap = new Map();
  const adjSet = Array.from({ length: numVertices }, () => new Set());
  const vertFaces = Array.from({ length: numVertices }, () => []);

  for (let fi = 0; fi < M; fi++) {
    const a = F[3 * fi], b = F[3 * fi + 1], c = F[3 * fi + 2];
    heMap.set(a * stride + b, [fi, c]);
    heMap.set(b * stride + c, [fi, a]);
    heMap.set(c * stride + a, [fi, b]);
    vertFaces[a].push(fi);
    vertFaces[b].push(fi);
    vertFaces[c].push(fi);
    adjSet[a].add(b); adjSet[a].add(c);
    adjSet[b].add(c); adjSet[b].add(a);
    adjSet[c].add(a); adjSet[c].add(b);
  }
  const adj = adjSet.map((s) => Array.from(s));

  function bfs(start) {
    const parent = new Int32Array(numVertices).fill(-1);
    const dist = new Int32Array(numVertices).fill(-1);
    const q = new Int32Array(numVertices);
    let head = 0, tail = 0;
    dist[start] = 0;
    q[tail++] = start;
    let far = start;
    while (head < tail) {
      const u = q[head++];
      far = u;
      const du = dist[u] + 1;
      const nbrs = adj[u];
      for (let i = 0; i < nbrs.length; i++) {
        const v = nbrs[i];
        if (dist[v] < 0) {
          dist[v] = du;
          parent[v] = u;
          q[tail++] = v;
        }
      }
    }
    return { far, parent };
  }

  // Find vertex with minimum Y
  let minYVert = 0;
  let minY = V[1];
  for (let i = 1; i < numVertices; i++) {
    if (V[3 * i + 1] < minY) {
      minY = V[3 * i + 1];
      minYVert = i;
    }
  }
  const { far: v0 } = bfs(minYVert);
  const { far: vEnd, parent } = bfs(v0);

  const path = [];
  let cur = vEnd;
  while (cur !== -1) {
    path.push(cur);
    cur = parent[cur];
  }
  path.reverse();
  if (path.length < 3) {
    throw new Error('Diameter path too short to cut closed mesh.');
  }

  const numNew = path.length - 2;
  const Vnew = new Float64Array((numVertices + numNew) * 3);
  Vnew.set(V);
  const Fnew = new Int32Array(F);
  let nextVid = numVertices;

  for (let m = 1; m < path.length - 1; m++) {
    const uPrev = path[m - 1];
    const u = path[m];
    const uNext = path[m + 1];
    const sideAFaces = new Set();
    let curNbr = uNext;
    const maxSteps = vertFaces[u].length + 2;
    for (let s = 0; s < maxSteps; s++) {
      const entry = heMap.get(u * stride + curNbr);
      if (!entry) break;
      const [fi, opp] = entry;
      sideAFaces.add(fi);
      if (opp === uPrev) break;
      curNbr = opp;
    }
    const newId = nextVid++;
    Vnew[3 * newId] = V[3 * u];
    Vnew[3 * newId + 1] = V[3 * u + 1];
    Vnew[3 * newId + 2] = V[3 * u + 2];
    const vfs = vertFaces[u];
    for (let i = 0; i < vfs.length; i++) {
      const fi = vfs[i];
      if (!sideAFaces.has(fi)) {
        if (Fnew[3 * fi] === u) Fnew[3 * fi] = newId;
        if (Fnew[3 * fi + 1] === u) Fnew[3 * fi + 1] = newId;
        if (Fnew[3 * fi + 2] === u) Fnew[3 * fi + 2] = newId;
      }
    }
  }
  return { V: Vnew, F: Fnew, numVertices: nextVid, seamLength: path.length };
}

// ============================================================================
// Graph Hierarchy & Exact Seam-Triangle Galerkin Construction
// ============================================================================

function directedEdgesFromUndirected(undirA, undirB, numUndir, numNodes) {
  const edgeSrc = new Int32Array(2 * numUndir);
  const edgeDst = new Int32Array(2 * numUndir);
  const deg = new Float32Array(numNodes);
  for (let e = 0; e < numUndir; e++) {
    const a = undirA[e], b = undirB[e];
    edgeSrc[e] = a; edgeDst[e] = b; deg[b] += 1;
    edgeSrc[numUndir + e] = b; edgeDst[numUndir + e] = a; deg[a] += 1;
  }
  const degInv = new Float32Array(numNodes);
  for (let i = 0; i < numNodes; i++) {
    degInv[i] = deg[i] > 0 ? 1.0 / deg[i] : 0.0;
  }
  // Build CSR (dst -> src neighbors) for ultra-fast cache-friendly message passing
  const rowPtr = new Int32Array(numNodes + 1);
  for (let i = 0; i < numNodes; i++) {
    rowPtr[i + 1] = rowPtr[i] + (deg[i] | 0);
  }
  const colIdx = new Int32Array(2 * numUndir);
  const cursor = new Int32Array(rowPtr);
  for (let e = 0; e < 2 * numUndir; e++) {
    const d = edgeDst[e];
    colIdx[cursor[d]++] = edgeSrc[e];
  }
  return { edgeSrc, edgeDst, degInv, rowPtr, colIdx };
}

function coarsenGraphOnce(numNodes, undirA, undirB, numUndir, seed = 0) {
  if (numNodes <= 8 || numUndir === 0) {
    const cid = new Int32Array(numNodes);
    for (let i = 0; i < numNodes; i++) cid[i] = i;
    return { clusterId: cid, numCoarse: numNodes, nextA: undirA, nextB: undirB, nextE: numUndir };
  }
  const rng = new Mulberry32(seed + 1337);
  // Random permutation priorities via Fisher-Yates
  const prio = new Int32Array(numNodes);
  for (let i = 0; i < numNodes; i++) prio[i] = i;
  for (let i = numNodes - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    const tmp = prio[i]; prio[i] = prio[j]; prio[j] = tmp;
  }

  const minNbr = new Int32Array(numNodes).fill(numNodes + 1);
  for (let e = 0; e < numUndir; e++) {
    const a = undirA[e], b = undirB[e];
    if (prio[b] < minNbr[a]) minNbr[a] = prio[b];
    if (prio[a] < minNbr[b]) minNbr[b] = prio[a];
  }

  const cluster = new Int32Array(numNodes).fill(-1);
  let numC = 0;
  for (let i = 0; i < numNodes; i++) {
    if (prio[i] < minNbr[i]) cluster[i] = numC++;
  }

  // Attach non-centers to an adjacent cluster (up to 2 hops)
  const best = new Int32Array(numNodes);
  for (let hop = 0; hop < 2; hop++) {
    best.fill(numNodes + 1);
    let any = false;
    for (let e = 0; e < numUndir; e++) {
      const a = undirA[e], b = undirB[e];
      if (cluster[a] < 0 && cluster[b] >= 0 && cluster[b] < best[a]) {
        best[a] = cluster[b]; any = true;
      }
      if (cluster[b] < 0 && cluster[a] >= 0 && cluster[a] < best[b]) {
        best[b] = cluster[a]; any = true;
      }
    }
    if (!any) break;
    for (let i = 0; i < numNodes; i++) {
      if (best[i] < numNodes + 1) cluster[i] = best[i];
    }
  }
  for (let i = 0; i < numNodes; i++) {
    if (cluster[i] < 0) cluster[i] = numC++;
  }

  // Unique coarse undirected edges
  const stride = numC + 1;
  const ceSet = new Set();
  for (let e = 0; e < numUndir; e++) {
    const ca = cluster[undirA[e]], cb = cluster[undirB[e]];
    if (ca !== cb) {
      ceSet.add(ca < cb ? ca * stride + cb : cb * stride + ca);
    }
  }
  const nextE = ceSet.size;
  const nextA = new Int32Array(nextE);
  const nextB = new Int32Array(nextE);
  let idx = 0;
  for (const key of ceSet) {
    const a = Math.floor(key / stride);
    nextA[idx] = a;
    nextB[idx] = key - a * stride;
    idx++;
  }
  return { clusterId: cluster, numCoarse: numC, nextA, nextB, nextE };
}

function buildGraphHierarchy(numNodes, undirA, undirB, numUndir, F, isBoundary, maxLevels = 5, minNodes = 6) {
  const M = F.length / 3;
  const levels = [];
  let curN = numNodes;
  let curA = undirA, curB = undirB, curE = numUndir;
  let fineToC = new Int32Array(numNodes);
  for (let i = 0; i < numNodes; i++) fineToC[i] = i;

  for (let lvl = 0; lvl < maxLevels; lvl++) {
    if (curN <= minNodes || curE === 0) break;
    const { clusterId, numCoarse, nextA, nextB, nextE } = coarsenGraphOnce(curN, curA, curB, curE, 101 * lvl);
    if (numCoarse >= Math.floor(0.85 * curN)) break;

    const newFineToC = new Int32Array(numNodes);
    for (let i = 0; i < numNodes; i++) newFineToC[i] = clusterId[fineToC[i]];
    fineToC = newFineToC;

    const counts = new Float32Array(numCoarse);
    for (let i = 0; i < curN; i++) counts[clusterId[i]] += 1.0;
    const invCounts = new Float32Array(numCoarse);
    for (let c = 0; c < numCoarse; c++) invCounts[c] = 1.0 / Math.max(counts[c], 1.0);

    const { edgeSrc, edgeDst, degInv, rowPtr, colIdx } = directedEdgesFromUndirected(nextA, nextB, nextE, numCoarse);

    // Exact Seam-Triangle Galerkin Theorem scatter pairs
    const galDst = [];
    const galSrc = [];
    for (let t = 0; t < M; t++) {
      const c0 = fineToC[F[3 * t]];
      const c1 = fineToC[F[3 * t + 1]];
      const c2 = fineToC[F[3 * t + 2]];
      const s01 = c0 === c1, s12 = c1 === c2, s02 = c0 === c2;
      if (s01 && s12) continue; // Interior triangle -> exact zero!
      if (s01) {
        galDst.push(c0, c2);
        galSrc.push(3 * t + 2, 3 * t + 2);
      } else if (s12) {
        galDst.push(c1, c0);
        galSrc.push(3 * t + 0, 3 * t + 0);
      } else if (s02) {
        galDst.push(c0, c1);
        galSrc.push(3 * t + 1, 3 * t + 1);
      } else {
        galDst.push(c0, c1, c2);
        galSrc.push(3 * t + 0, 3 * t + 1, 3 * t + 2);
      }
    }

    const hasBoundary = new Uint8Array(numCoarse);
    for (let i = 0; i < numNodes; i++) {
      if (isBoundary[i]) hasBoundary[fineToC[i]] = 1;
    }

    levels.push({
      clusterId,
      numCoarse,
      clusterCounts: counts,
      invClusterCounts: invCounts,
      edgeSrc,
      edgeDst,
      degInv,
      rowPtr,
      colIdx,
      fineToCluster: fineToC.slice(),
      galDstCluster: Int32Array.from(galDst),
      galSrcFlat: Int32Array.from(galSrc),
      hasBoundary,
    });
    curN = numCoarse;
    curA = nextA; curB = nextB; curE = nextE;
  }
  return levels;
}

// ============================================================================
// DiskMesh Construction (auto-cutting closed genus-0 if needed)
// ============================================================================

export function buildDiskMesh(V_in, F_in, name = 'mesh') {
  let V = new Float64Array(V_in);
  let F = new Int32Array(F_in);
  let numVertices = V.length / 3;
  let numFaces = F.length / 3;
  let wasCut = false;

  // Keep largest connected component if disconnected
  const kept = keepLargestComponent(V, F, numVertices, numFaces);
  V = kept.V; F = kept.F; numVertices = kept.numVertices; numFaces = kept.numFaces;

  let topo;
  try {
    topo = extractBoundaryAndEdges(F, numVertices);
  } catch (err) {
    if (err.isClosed && err.chi === 2) {
      const cut = cutClosedGenus0ToDisk(V, F, numVertices);
      V = cut.V; F = cut.F; numVertices = cut.numVertices;
      wasCut = true;
      topo = extractBoundaryAndEdges(F, numVertices);
    } else if (err.isClosed) {
      throw new Error(
        `Closed higher-genus mesh (Euler characteristic χ = ${err.chi}, genus g = ${(2 - err.chi) / 2}). ` +
        `Neural Parameterization requires a topological disk (χ = 1) or closed genus-0 surface (χ = 2, auto-cut along a seam).`
      );
    } else {
      throw err;
    }
  }

  // Center and normalize total 3D surface area to 1.0
  let mx = 0, my = 0, mz = 0;
  for (let i = 0; i < numVertices; i++) {
    mx += V[3 * i]; my += V[3 * i + 1]; mz += V[3 * i + 2];
  }
  mx /= numVertices; my /= numVertices; mz /= numVertices;
  for (let i = 0; i < numVertices; i++) {
    V[3 * i] -= mx; V[3 * i + 1] -= my; V[3 * i + 2] -= mz;
  }

  let totalArea = 0;
  for (let t = 0; t < numFaces; t++) {
    const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
    const e1x = V[3 * i1] - V[3 * i0], e1y = V[3 * i1 + 1] - V[3 * i0 + 1], e1z = V[3 * i1 + 2] - V[3 * i0 + 2];
    const e2x = V[3 * i2] - V[3 * i0], e2y = V[3 * i2 + 1] - V[3 * i0 + 1], e2z = V[3 * i2 + 2] - V[3 * i0 + 2];
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    totalArea += 0.5 * Math.sqrt(cx * cx + cy * cy + cz * cz);
  }
  if (!Number.isFinite(totalArea) || totalArea <= 0) {
    throw new Error('Mesh has zero or non-finite total surface area.');
  }
  const invSqrtArea = 1.0 / Math.sqrt(totalArea);
  for (let i = 0; i < V.length; i++) V[i] *= invSqrtArea;

  // Local orthonormal rest frame per triangle
  const restArea = new Float64Array(numFaces);
  const restGradW = new Float64Array(numFaces * 6); // [w0x, w0y, w1x, w1y, w2x, w2y]
  for (let t = 0; t < numFaces; t++) {
    const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
    const e1x = V[3 * i1] - V[3 * i0], e1y = V[3 * i1 + 1] - V[3 * i0 + 1], e1z = V[3 * i1 + 2] - V[3 * i0 + 2];
    const e2x = V[3 * i2] - V[3 * i0], e2y = V[3 * i2 + 1] - V[3 * i0 + 1], e2z = V[3 * i2 + 2] - V[3 * i0 + 2];
    const a = Math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
    if (a <= 1e-12) throw new Error('Mesh contains a degenerate zero-length edge.');
    const t1x = e1x / a, t1y = e1y / a, t1z = e1z / a;
    const b = e2x * t1x + e2y * t1y + e2z * t1z;
    const px = e2x - b * t1x, py = e2y - b * t1y, pz = e2z - b * t1z;
    const c = Math.sqrt(px * px + py * py + pz * pz);
    if (c <= 1e-12) throw new Error('Mesh contains a degenerate zero-area triangle.');
    restArea[t] = 0.5 * a * c;
    const invA = 1.0 / a;
    const invC = 1.0 / c;
    const negBac = -b / (a * c);
    const w1x = invA, w1y = negBac;
    const w2x = 0.0, w2y = invC;
    const w0x = -(w1x + w2x), w0y = -(w1y + w2y);
    const base = 6 * t;
    restGradW[base] = w0x; restGradW[base + 1] = w0y;
    restGradW[base + 2] = w1x; restGradW[base + 3] = w1y;
    restGradW[base + 4] = w2x; restGradW[base + 5] = w2y;
  }

  const { undirA, undirB, numUndir, boundaryLoop, boundaryEdges } = topo;
  const { edgeSrc, edgeDst, degInv, rowPtr, colIdx } = directedEdgesFromUndirected(undirA, undirB, numUndir, numVertices);
  const isBoundary = new Uint8Array(numVertices);
  for (let i = 0; i < boundaryLoop.length; i++) isBoundary[boundaryLoop[i]] = 1;

  const coarseLevels = buildGraphHierarchy(numVertices, undirA, undirB, numUndir, F, isBoundary, 5, 6);

  return {
    name,
    V,
    F,
    numVertices,
    numFaces,
    restArea,
    restGradW,
    edgeSrc,
    edgeDst,
    degInv,
    rowPtr,
    colIdx,
    boundaryLoop,
    boundaryEdges,
    isBoundary,
    coarseLevels,
    wasCut,
  };
}

// ============================================================================
// Procedural Preset Meshes
// ============================================================================

function triangulateGrid(nx, ny) {
  const tris = [];
  for (let y = 0; y < ny - 1; y++) {
    for (let x = 0; x < nx - 1; x++) {
      const v00 = y * nx + x;
      const v10 = y * nx + x + 1;
      const v01 = (y + 1) * nx + x;
      const v11 = (y + 1) * nx + x + 1;
      if ((x + y) % 2 === 0) {
        tris.push(v00, v10, v11, v00, v11, v01);
      } else {
        tris.push(v00, v10, v01, v10, v11, v01);
      }
    }
  }
  return Int32Array.from(tris);
}

export function generateProceduralMesh(family, seed = 42) {
  const rng = new Mulberry32(seed);
  if (family === 'slit_saddle') {
    const nr = 12, nt = 48;
    const amp = 1.15;
    const pts = [0, 0, 0];
    for (let i = 1; i <= nr; i++) {
      const rv = i / nr;
      for (let j = 0; j < nt; j++) {
        const tv = -0.985 * Math.PI + (2 * 0.985 * Math.PI * j) / (nt - 1);
        pts.push(rv * Math.cos(tv), rv * Math.sin(tv), amp * Math.pow(rv, 1.2) * Math.sin(3.0 * tv));
      }
    }
    const tris = [];
    for (let j = 0; j < nt - 1; j++) tris.push(0, 1 + j, 1 + j + 1);
    for (let i = 0; i < nr - 1; i++) {
      const base0 = 1 + i * nt;
      const base1 = 1 + (i + 1) * nt;
      for (let j = 0; j < nt - 1; j++) {
        const v00 = base0 + j, v10 = base0 + j + 1;
        const v01 = base1 + j, v11 = base1 + j + 1;
        tris.push(v00, v11, v10, v00, v01, v11);
      }
    }
    return buildDiskMesh(Float64Array.from(pts), Int32Array.from(tris), 'Slit-Saddle (1.1K)');
  }
  if (family === 'deep_dome') {
    const nx = 26, ny = 26;
    const pts = new Float64Array(nx * ny * 3);
    for (let j = 0; j < ny; j++) {
      const y = -1 + (2 * j) / (ny - 1);
      for (let i = 0; i < nx; i++) {
        const x = -1 + (2 * i) / (nx - 1);
        const r2 = x * x + y * y;
        const z = 1.75 * Math.exp(-1.9 * r2);
        const idx = 3 * (j * nx + i);
        pts[idx] = x; pts[idx + 1] = y; pts[idx + 2] = z;
      }
    }
    return buildDiskMesh(pts, triangulateGrid(nx, ny), 'Deep Dome (1.2K)');
  }
  if (family === 'gaussian_peaks') {
    const nx = 26, ny = 26;
    const centers = [
      [-0.45, -0.35, 1.15, 7.5],
      [0.45, 0.35, 1.25, 8.0],
      [-0.35, 0.45, -0.95, 7.0],
      [0.4, -0.4, 0.9, 9.0],
    ];
    const pts = new Float64Array(nx * ny * 3);
    for (let j = 0; j < ny; j++) {
      const y = -1 + (2 * j) / (ny - 1);
      for (let i = 0; i < nx; i++) {
        const x = -1 + (2 * i) / (nx - 1);
        let z = 0;
        for (const [cx, cy, amp, s] of centers) {
          const dx = x - cx, dy = y - cy;
          z += amp * Math.exp(-s * (dx * dx + dy * dy));
        }
        const idx = 3 * (j * nx + i);
        pts[idx] = x; pts[idx + 1] = y; pts[idx + 2] = z;
      }
    }
    return buildDiskMesh(pts, triangulateGrid(nx, ny), 'Gaussian Peaks (1.2K)');
  }
  if (family === 'c_shape') {
    const nr = 9, nt = 52;
    const span = 1.72 * Math.PI;
    const pts = new Float64Array(nr * nt * 3);
    for (let j = 0; j < nr; j++) {
      const r = 0.45 + (0.55 * j) / (nr - 1);
      for (let i = 0; i < nt; i++) {
        const t = -0.5 * span + (span * i) / (nt - 1);
        const idx = 3 * (j * nt + i);
        pts[idx] = r * Math.cos(t);
        pts[idx + 1] = r * Math.sin(t) * (1.0 - 0.15 * Math.cos(t));
        pts[idx + 2] = 0.5 * (Math.cos(1.5 * t) + 0.4 * (r - 0.7));
      }
    }
    const F = triangulateGrid(nt, nr);
    // Ensure positive +Z winding
    let zSum = 0;
    for (let t = 0; t < F.length / 3; t++) {
      const a = F[3 * t], b = F[3 * t + 1], c = F[3 * t + 2];
      const e1x = pts[3 * b] - pts[3 * a], e1y = pts[3 * b + 1] - pts[3 * a + 1];
      const e2x = pts[3 * c] - pts[3 * a], e2y = pts[3 * c + 1] - pts[3 * a + 1];
      zSum += e1x * e2y - e1y * e2x;
    }
    if (zSum < 0) {
      for (let t = 0; t < F.length / 3; t++) {
        const tmp = F[3 * t + 1]; F[3 * t + 1] = F[3 * t + 2]; F[3 * t + 2] = tmp;
      }
    }
    return buildDiskMesh(pts, F, 'C-Shape (0.8K)');
  }
  if (family === 'twisted_ribbon') {
    const nLen = 46, nWid = 13;
    const twist = 1.45 * Math.PI;
    const bend = 0.62;
    const pts = new Float64Array(nLen * nWid * 3);
    for (let j = 0; j < nWid; j++) {
      const w = -0.28 + (0.56 * j) / (nWid - 1);
      for (let i = 0; i < nLen; i++) {
        const u = -1.4 + (2.8 * i) / (nLen - 1);
        const angle = twist * (u / 1.4);
        const idx = 3 * (j * nLen + i);
        pts[idx] = u;
        pts[idx + 1] = w * Math.cos(angle) + bend * Math.sin(1.2 * u);
        pts[idx + 2] = w * Math.sin(angle) + 0.35 * Math.cos(1.8 * u);
      }
    }
    return buildDiskMesh(pts, triangulateGrid(nLen, nWid), 'Twisted Ribbon (1.1K)');
  }
  if (family === 'dome_50k') {
    const nx = 160, ny = 160;
    const pts = new Float64Array(nx * ny * 3);
    for (let j = 0; j < ny; j++) {
      const y = -1 + (2 * j) / (ny - 1);
      for (let i = 0; i < nx; i++) {
        const x = -1 + (2 * i) / (nx - 1);
        const r2 = x * x + y * y;
        const z = 2.35 * Math.exp(-1.9 * r2);
        const idx = 3 * (j * nx + i);
        pts[idx] = x; pts[idx + 1] = y; pts[idx + 2] = z;
      }
    }
    return buildDiskMesh(pts, triangulateGrid(nx, ny), '50K Deep Dome (50.6K)');
  }
  if (family === 'peaks_50k') {
    const nx = 160, ny = 160;
    const centers = [
      [-0.42, -0.36, 2.05, 11.5],
      [0.42, 0.36, 2.15, 12.0],
      [-0.36, 0.42, -1.85, 10.5],
      [0.38, -0.38, 1.75, 12.5],
    ];
    const pts = new Float64Array(nx * ny * 3);
    for (let j = 0; j < ny; j++) {
      const y = -1 + (2 * j) / (ny - 1);
      for (let i = 0; i < nx; i++) {
        const x = -1 + (2 * i) / (nx - 1);
        let z = 0;
        for (const [cx, cy, amp, s] of centers) {
          const dx = x - cx, dy = y - cy;
          z += amp * Math.exp(-s * (dx * dx + dy * dy));
        }
        const idx = 3 * (j * nx + i);
        pts[idx] = x; pts[idx + 1] = y; pts[idx + 2] = z;
      }
    }
    return buildDiskMesh(pts, triangulateGrid(nx, ny), '50K Peaks (50.6K)');
  }
  if (family === 'flip_patch') {
    const nx = 24, ny = 24;
    const pts = new Float64Array(nx * ny * 3);
    for (let j = 0; j < ny; j++) {
      const y = -1 + (2 * j) / (ny - 1);
      for (let i = 0; i < nx; i++) {
        const x = -1 + (2 * i) / (nx - 1);
        const z = 0.35 * Math.sin(2.2 * x) * Math.cos(2.2 * y);
        const idx = 3 * (j * nx + i);
        pts[idx] = x; pts[idx + 1] = y; pts[idx + 2] = z;
      }
    }
    return buildDiskMesh(pts, triangulateGrid(nx, ny), 'Flip Patch Untangle (1.1K)');
  }
  throw new Error(`Unknown procedural family: ${family}`);
}

// ============================================================================
// Flip-Free Tutte Embedding via Float64 Jacobi-PCG
// ============================================================================

export function triangleSignedDoubleArea(U, F) {
  const M = F.length / 3;
  const out = new Float64Array(M);
  for (let t = 0; t < M; t++) {
    const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
    const e1x = U[2 * i1] - U[2 * i0], e1y = U[2 * i1 + 1] - U[2 * i0 + 1];
    const e2x = U[2 * i2] - U[2 * i0], e2y = U[2 * i2 + 1] - U[2 * i0 + 1];
    out[t] = e1x * e2y - e1y * e2x;
  }
  return out;
}

export function countFlippedTriangles(U, F, tol = 0.0) {
  const M = F.length / 3;
  let count = 0;
  for (let t = 0; t < M; t++) {
    const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
    const e1x = U[2 * i1] - U[2 * i0], e1y = U[2 * i1 + 1] - U[2 * i0 + 1];
    const e2x = U[2 * i2] - U[2 * i0], e2y = U[2 * i2 + 1] - U[2 * i0 + 1];
    if (e1x * e2y - e1y * e2x <= tol) count++;
  }
  return count;
}

export function tutteEmbedding(mesh) {
  const { V, F, numVertices: N, numFaces: M, boundaryLoop: bnd, isBoundary } = mesh;
  const B = bnd.length;

  // Arc-length parameterized unit circle boundary
  const segLen = new Float64Array(B);
  let totalLen = 0;
  for (let i = 0; i < B; i++) {
    const a = bnd[i], b = bnd[(i + 1) % B];
    const dx = V[3 * b] - V[3 * a], dy = V[3 * b + 1] - V[3 * a + 1], dz = V[3 * b + 2] - V[3 * a + 2];
    segLen[i] = Math.sqrt(dx * dx + dy * dy + dz * dz);
    totalLen += segLen[i];
  }
  const bndU = new Float64Array(B);
  const bndV = new Float64Array(B);
  let cum = 0;
  const invTot = 1.0 / Math.max(totalLen, 1e-12);
  for (let i = 0; i < B; i++) {
    const theta = 2.0 * Math.PI * (cum * invTot);
    bndU[i] = Math.cos(theta);
    bndV[i] = Math.sin(theta);
    cum += segLen[i];
  }

  // Build weighted uniform Laplacian (matching mesh.py: each triangle adds +1 to its 3 edges -> interior edges weight 2, boundary edges weight 1)
  const intrMap = new Int32Array(N).fill(-1);
  const intrList = [];
  for (let i = 0; i < N; i++) {
    if (!isBoundary[i]) {
      intrMap[i] = intrList.length;
      intrList.push(i);
    }
  }
  const nIntr = intrList.length;

  const U = new Float64Array(2 * N);
  for (let i = 0; i < B; i++) {
    const v = bnd[i];
    U[2 * v] = bndU[i];
    U[2 * v + 1] = bndV[i];
  }

  if (nIntr > 0) {
    // Accumulate off-diagonal adjacency maps for interior vertices
    const adjMaps = Array.from({ length: nIntr }, () => new Map());
    const diag = new Float64Array(nIntr);
    const rhs0 = new Float64Array(nIntr);
    const rhs1 = new Float64Array(nIntr);

    const addEdge = (a, b) => {
      const ia = intrMap[a];
      if (ia >= 0) {
        diag[ia] += 1.0;
        const ib = intrMap[b];
        if (ib >= 0) {
          adjMaps[ia].set(ib, (adjMaps[ia].get(ib) || 0) + 1.0);
        } else {
          rhs0[ia] += U[2 * b];
          rhs1[ia] += U[2 * b + 1];
        }
      }
    };
    for (let t = 0; t < M; t++) {
      const a = F[3 * t], b = F[3 * t + 1], c = F[3 * t + 2];
      addEdge(a, b); addEdge(b, a);
      addEdge(b, c); addEdge(c, b);
      addEdge(c, a); addEdge(a, c);
    }

    // Flatten to CSR for fast Jacobi-PCG
    const rowPtr = new Int32Array(nIntr + 1);
    for (let i = 0; i < nIntr; i++) rowPtr[i + 1] = rowPtr[i] + adjMaps[i].size;
    const nnz = rowPtr[nIntr];
    const colIdx = new Int32Array(nnz);
    const colVal = new Float64Array(nnz);
    for (let i = 0; i < nIntr; i++) {
      let ptr = rowPtr[i];
      for (const [j, w] of adjMaps[i]) {
        colIdx[ptr] = j;
        colVal[ptr] = w;
        ptr++;
      }
    }

    const diagInv = new Float64Array(nIntr);
    for (let i = 0; i < nIntr; i++) diagInv[i] = 1.0 / Math.max(diag[i], 1e-12);

    const solvePCG = (bVec) => {
      const x = new Float64Array(nIntr);
      const r = new Float64Array(bVec);
      const z = new Float64Array(nIntr);
      const p = new Float64Array(nIntr);
      const Ap = new Float64Array(nIntr);
      let rz = 0, bNorm2 = 0;
      for (let i = 0; i < nIntr; i++) {
        z[i] = diagInv[i] * r[i];
        p[i] = z[i];
        rz += r[i] * z[i];
        bNorm2 += bVec[i] * bVec[i];
      }
      const tol2 = 1e-26 * Math.max(bNorm2, 1e-30);
      const maxIters = Math.max(4000, nIntr);
      for (let it = 0; it < maxIters; it++) {
        let pAp = 0;
        for (let i = 0; i < nIntr; i++) {
          let s = diag[i] * p[i];
          const start = rowPtr[i], end = rowPtr[i + 1];
          for (let k = start; k < end; k++) s -= colVal[k] * p[colIdx[k]];
          Ap[i] = s;
          pAp += p[i] * s;
        }
        if (pAp <= 1e-30) break;
        const alpha = rz / pAp;
        let rNorm2 = 0;
        for (let i = 0; i < nIntr; i++) {
          x[i] += alpha * p[i];
          r[i] -= alpha * Ap[i];
          rNorm2 += r[i] * r[i];
        }
        if (rNorm2 <= tol2) break;
        let rzNew = 0;
        for (let i = 0; i < nIntr; i++) {
          z[i] = diagInv[i] * r[i];
          rzNew += r[i] * z[i];
        }
        const beta = rzNew / Math.max(rz, 1e-30);
        for (let i = 0; i < nIntr; i++) p[i] = z[i] + beta * p[i];
        rz = rzNew;
      }
      return x;
    };

    const ux = solvePCG(rhs0);
    const uy = solvePCG(rhs1);
    for (let i = 0; i < nIntr; i++) {
      const v = intrList[i];
      U[2 * v] = ux[i];
      U[2 * v + 1] = uy[i];
    }
  }

  // Ensure positive orientation and unit total UV area
  const dA = triangleSignedDoubleArea(U, F);
  let sumA = 0;
  for (let t = 0; t < M; t++) sumA += 0.5 * dA[t];
  if (sumA < 0) {
    for (let i = 0; i < N; i++) U[2 * i + 1] = -U[2 * i + 1];
    sumA = -sumA;
  }
  if (sumA > 0) {
    const scale = 1.0 / Math.sqrt(sumA);
    for (let i = 0; i < 2 * N; i++) U[i] *= scale;
  }
  return U;
}

export function tangledFlipPatchInit(mesh) {
  const U = tutteEmbedding(mesh);
  const N = mesh.numVertices;
  for (let i = 0; i < N; i++) {
    if (!mesh.isBoundary[i]) {
      const x = U[2 * i], y = U[2 * i + 1];
      if (x * x + y * y < 0.35 * 0.35) {
        U[2 * i] = -x;
      }
    }
  }
  return U;
}

// ============================================================================
// Exact Energies, Signed 2x2 SVD, SPD Corner & Vertex Hessians
// ============================================================================

function solve2x2SpdLocalStep(H, g, N, muAbs = 1e-10, muRel = 1e-6) {
  const out = new Float64Array(2 * N);
  for (let i = 0; i < N; i++) {
    const h00 = H[4 * i];
    const h01 = 0.5 * (H[4 * i + 1] + H[4 * i + 2]);
    const h11 = H[4 * i + 3];
    const scale = Math.max(h00 + h11, muAbs);
    const a00 = h00 / scale + muRel;
    const a01 = h01 / scale;
    const a11 = h11 / scale + muRel;
    const g0 = g[2 * i] / scale;
    const g1 = g[2 * i + 1] / scale;
    const det = Math.max(a00 * a11 - a01 * a01, 1e-12);
    out[2 * i] = -(a11 * g0 - a01 * g1) / det;
    out[2 * i + 1] = -(a00 * g1 - a01 * g0) / det;
  }
  return out;
}

export function spd2x2SqrtAndInvSqrt(H, N, muAbs = 1e-10, muRel = 1e-6) {
  const Hsqrt = new Float64Array(4 * N);
  const Hinv = new Float64Array(4 * N);
  const floorScale = Math.max(muAbs, 1e-30);
  const detFloor = muRel === 0 ? 1e-30 : 1e-12;
  for (let i = 0; i < N; i++) {
    const h00 = H[4 * i];
    const h01 = 0.5 * (H[4 * i + 1] + H[4 * i + 2]);
    const h11 = H[4 * i + 3];
    const scale = Math.max(h00 + h11, floorScale);
    const a00 = h00 / scale + muRel;
    const a01 = h01 / scale;
    const a11 = h11 / scale + muRel;
    const tau = Math.sqrt(Math.max(a00 * a11 - a01 * a01, detFloor));
    const denom = Math.sqrt(Math.max((a00 + a11) + 2.0 * tau, 1e-30));
    const sqrtS = Math.sqrt(scale);
    const invSqrtS = 1.0 / sqrtS;
    const invD = sqrtS / denom;
    Hsqrt[4 * i] = (a00 + tau) * invD;
    Hsqrt[4 * i + 1] = a01 * invD;
    Hsqrt[4 * i + 2] = a01 * invD;
    Hsqrt[4 * i + 3] = (a11 + tau) * invD;
    const invTD = invSqrtS / Math.max(tau * denom, 1e-30);
    Hinv[4 * i] = (a11 + tau) * invTD;
    Hinv[4 * i + 1] = -a01 * invTD;
    Hinv[4 * i + 2] = -a01 * invTD;
    Hinv[4 * i + 3] = (a00 + tau) * invTD;
  }
  return { Hsqrt, Hinv };
}

export function evaluateMeshEnergy(U, mesh, energyType = 'sd', computeHess = true, untangleEps = 0.05) {
  const { F, restArea, restGradW, numVertices: N, numFaces: M } = mesh;
  const grad = new Float64Array(2 * N);
  const diagHess = computeHess ? new Float64Array(4 * N) : null;
  const cornerHess = computeHess ? new Float64Array(12 * M) : null;
  const triEnergy = new Float32Array(M);

  let totalEnergy = 0;
  let minDet = Infinity;
  let numFlipped = 0;
  const spdEps = 1e-8;
  const invSqrt2 = 0.7071067811865475;
  const hessFloor = 1e-7; // matches FP32 training floor

  for (let t = 0; t < M; t++) {
    const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
    const wb = 6 * t;
    const w0x = restGradW[wb], w0y = restGradW[wb + 1];
    const w1x = restGradW[wb + 2], w1y = restGradW[wb + 3];
    const w2x = restGradW[wb + 4], w2y = restGradW[wb + 5];

    const u0x = U[2 * i0], u0y = U[2 * i0 + 1];
    const u1x = U[2 * i1], u1y = U[2 * i1 + 1];
    const u2x = U[2 * i2], u2y = U[2 * i2 + 1];

    // J = sum_k u_k w_k^T
    const j00 = u0x * w0x + u1x * w1x + u2x * w2x;
    const j01 = u0x * w0y + u1x * w1y + u2x * w2y;
    const j10 = u0y * w0x + u1y * w1x + u2y * w2x;
    const j11 = u0y * w0y + u1y * w1y + u2y * w2y;

    const det = j00 * j11 - j01 * j10;
    if (det < minDet) minDet = det;
    if (det <= 0) numFlipped++;

    // Closed-form signed 2x2 SVD
    const e = j00 + j11;
    const f = j10 - j01;
    const ef2 = e * e + f * f;
    let cr = 1.0, sr = 0.0;
    if (ef2 > 1e-24) {
      const h = Math.sqrt(ef2 + 1e-30);
      cr = e / h;
      sr = f / h;
    }
    const s00 = cr * j00 + sr * j10;
    const s01 = 0.5 * ((cr * j01 + sr * j11) + (-sr * j00 + cr * j10));
    const s11 = -sr * j01 + cr * j11;
    const halfTr = 0.5 * (s00 + s11);
    const alpha = 0.5 * (s00 - s11);
    const beta = s01;
    const tauSq = alpha * alpha + beta * beta;
    const tau = Math.sqrt(tauSq + 1e-30);
    const s1 = halfTr + tau;
    const s2 = halfTr - tau;
    let cv = 1.0, sv = 0.0;
    if (tauSq > 1e-24) {
      const tv = 0.5 * Math.atan2(beta, alpha);
      cv = Math.cos(tv);
      sv = Math.sin(tv);
    }
    const cu = cr * cv - sr * sv;
    const su = sr * cv + cr * sv;
    // U_svd = [[cu, -su], [su, cu]], V_svd = [[cv, -sv], [sv, cv]]
    const u1_0 = cu, u1_1 = su;
    const u2_0 = -su, u2_1 = cu;

    let psi = 0, p00 = 0, p01 = 0, p10 = 0, p11 = 0;
    let lam1 = 1, lam2 = 1, lam12 = 0, lamT = 1, lamL = 1;
    let hasCoupled = false;

    if (energyType === 'sd') {
      const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
      const detSafe = det > 1e-30 ? det : 1e-30;
      const invD2 = 1.0 / (detSafe * detSafe);
      psi = 0.5 * frob2 * (1.0 + invD2);
      const c1 = 1.0 + invD2;
      const c2 = frob2 * invD2 / detSafe;
      p00 = c1 * j00 - c2 * j11;
      p01 = c1 * j01 + c2 * j10;
      p10 = c1 * j10 + c2 * j01;
      p11 = c1 * j11 - c2 * j00;

      if (computeHess) {
        const s1h = Math.max(s1, hessFloor);
        const s2h = Math.max(s2, hessFloor);
        const s1_2 = s1h * s1h, s2_2 = s2h * s2h;
        const s12_3 = (s1_2 * s1h) * (s2_2 * s2h);
        lam1 = 1.0 + 3.0 / (s1_2 * s1_2);
        lam2 = 1.0 + 3.0 / (s2_2 * s2_2);
        lamT = 1.0 - (s1_2 - s1h * s2h + s2_2) / s12_3;
        lamL = 1.0 + (s1_2 + s1h * s2h + s2_2) / s12_3;
      }
    } else if (energyType === 'arap') {
      // R = U V^T = [[cr, -sr], [sr, cr]] (polar rotation)
      p00 = j00 - cr; p01 = j01 + sr;
      p10 = j10 - sr; p11 = j11 - cr;
      psi = 0.5 * (p00 * p00 + p01 * p01 + p10 * p10 + p11 * p11);
      if (computeHess) {
        lam1 = 1.0; lam2 = 1.0;
        const sSum = s1 + s2;
        lamT = sSum > 1e-8 ? (1.0 - 2.0 / sSum) : spdEps;
        lamL = 1.0;
      }
    } else {
      // Garanzha untangling
      const theta = 0.5;
      const eps = untangleEps;
      const frob2 = s1 * s1 + s2 * s2;
      const r = Math.sqrt(det * det + eps * eps);
      const chi = 0.5 * (det + r);
      const num = (1.0 - theta) * frob2 + theta * (1.0 + det * det);
      psi = num / (2.0 * chi);
      const chiP = chi / r;
      const chiPP = (eps * eps) / (2.0 * r * r * r);
      const cI2 = (1.0 - theta) / (2.0 * chi);
      const numD = 2.0 * theta * det;
      const cD = (numD * chi - num * chiP) / (2.0 * chi * chi);
      p00 = 2.0 * cI2 * j00 + cD * j11;
      p01 = 2.0 * cI2 * j01 - cD * j10;
      p10 = 2.0 * cI2 * j10 - cD * j01;
      p11 = 2.0 * cI2 * j11 + cD * j00;
      if (computeHess) {
        hasCoupled = true;
        const cDD = (2.0 * theta * chi - num * chiPP) / (2.0 * chi * chi)
          - (chiP / chi) * ((numD * chi - num * chiP) / (chi * chi));
        const cI2D = -(1.0 - theta) * chiP / (2.0 * chi * chi);
        lam1 = 2.0 * cI2 + 4.0 * cI2D * (s1 * s2) + cDD * (s2 * s2);
        lam2 = 2.0 * cI2 + 4.0 * cI2D * (s1 * s2) + cDD * (s1 * s1);
        lam12 = 2.0 * cI2D * (s1 * s1 + s2 * s2) + cD + cDD * (s1 * s2);
        lamT = 2.0 * cI2 + cD;
        lamL = 2.0 * cI2 - cD;
      }
    }

    const area = restArea[t];
    totalEnergy += area * psi;
    triEnergy[t] = psi;

    // Gradient: g_{T,k} = area * P @ w_{T,k}
    grad[2 * i0] += area * (p00 * w0x + p01 * w0y);
    grad[2 * i0 + 1] += area * (p10 * w0x + p11 * w0y);
    grad[2 * i1] += area * (p00 * w1x + p01 * w1y);
    grad[2 * i1 + 1] += area * (p10 * w1x + p11 * w1y);
    grad[2 * i2] += area * (p00 * w2x + p01 * w2y);
    grad[2 * i2 + 1] += area * (p10 * w2x + p11 * w2y);

    if (computeHess) {
      let muA, muB, ca = 1.0, sa = 0.0;
      if (!hasCoupled) {
        muA = Math.max(lam1, spdEps);
        muB = Math.max(lam2, spdEps);
      } else {
        const ht = 0.5 * (lam1 + lam2);
        const al = 0.5 * (lam1 - lam2);
        const be = lam12;
        const tsq = al * al + be * be;
        const rt = Math.sqrt(tsq + 1e-30);
        muA = Math.max(ht + rt, spdEps);
        muB = Math.max(ht - rt, spdEps);
        if (tsq > 1e-24) {
          const ang = 0.5 * Math.atan2(be, al);
          ca = Math.cos(ang);
          sa = Math.sin(ang);
        }
      }
      const lT = Math.max(lamT, spdEps);
      const lL = Math.max(lamL, spdEps);

      const vertsT = [i0, i1, i2];
      const wxT = [w0x, w1x, w2x];
      const wyT = [w0y, w1y, w2y];
      for (let k = 0; k < 3; k++) {
        const wx = wxT[k], wy = wyT[k];
        // wv = w^T V_svd = [wx*cv + wy*sv, -wx*sv + wy*cv]
        const wv0 = wx * cv + wy * sv;
        const wv1 = -wx * sv + wy * cv;

        const q1_0 = u1_0 * wv0, q1_1 = u1_1 * wv0;
        const q2_0 = u2_0 * wv1, q2_1 = u2_1 * wv1;
        let ea0, ea1, eb0, eb1;
        if (!hasCoupled) {
          ea0 = q1_0; ea1 = q1_1; eb0 = q2_0; eb1 = q2_1;
        } else {
          ea0 = ca * q1_0 + sa * q2_0; ea1 = ca * q1_1 + sa * q2_1;
          eb0 = -sa * q1_0 + ca * q2_0; eb1 = -sa * q1_1 + ca * q2_1;
        }
        const qt0 = invSqrt2 * (u2_0 * wv0 - u1_0 * wv1);
        const qt1 = invSqrt2 * (u2_1 * wv0 - u1_1 * wv1);
        const ql0 = invSqrt2 * (u2_0 * wv0 + u1_0 * wv1);
        const ql1 = invSqrt2 * (u2_1 * wv0 + u1_1 * wv1);

        const b00 = area * (muA * ea0 * ea0 + muB * eb0 * eb0 + lT * qt0 * qt0 + lL * ql0 * ql0);
        const b01 = area * (muA * ea0 * ea1 + muB * eb0 * eb1 + lT * qt0 * qt1 + lL * ql0 * ql1);
        const b11 = area * (muA * ea1 * ea1 + muB * eb1 * eb1 + lT * qt1 * qt1 + lL * ql1 * ql1);

        const cb = 4 * (3 * t + k);
        cornerHess[cb] = b00;
        cornerHess[cb + 1] = b01;
        cornerHess[cb + 2] = b01;
        cornerHess[cb + 3] = b11;

        const v = vertsT[k];
        diagHess[4 * v] += b00;
        diagHess[4 * v + 1] += b01;
        diagHess[4 * v + 2] += b01;
        diagHess[4 * v + 3] += b11;
      }
    }
  }

  const localStep = computeHess ? solve2x2SpdLocalStep(diagHess, grad, N) : null;
  return {
    energy: totalEnergy,
    grad,
    diagHess,
    localStep,
    minDet,
    numFlipped,
    cornerHess,
    extraDiagHess: null,
    triEnergy,
  };
}

export function combineWithBoundaryRepulsion(U, mesh, baseEval, rC = 0.045, kC = 150.0) {
  const bndV = mesh.boundaryLoop;
  const bndE = mesh.boundaryEdges;
  const B = bndV.length;
  const N = mesh.numVertices;
  if (B <= 4 || rC <= 0 || kC <= 0) return baseEval;

  const computeHess = baseEval.diagHess !== null;
  const grad = new Float64Array(baseEval.grad);
  const diagHess = computeHess ? new Float64Array(baseEval.diagHess) : null;
  const extraH = computeHess ? new Float64Array(4 * N) : null;
  let repEnergy = 0;

  // Precompute edge AABBs
  const eMinX = new Float64Array(B), eMaxX = new Float64Array(B);
  const eMinY = new Float64Array(B), eMaxY = new Float64Array(B);
  for (let e = 0; e < B; e++) {
    const a = bndE[2 * e], b = bndE[2 * e + 1];
    const ax = U[2 * a], ay = U[2 * a + 1], bx = U[2 * b], by = U[2 * b + 1];
    eMinX[e] = (ax < bx ? ax : bx) - rC;
    eMaxX[e] = (ax > bx ? ax : bx) + rC;
    eMinY[e] = (ay < by ? ay : by) - rC;
    eMaxY[e] = (ay > by ? ay : by) + rC;
  }

  for (let vi = 0; vi < B; vi++) {
    const iv = bndV[vi];
    const px = U[2 * iv], py = U[2 * iv + 1];
    for (let ej = 0; ej < B; ej++) {
      const diff = (vi - ej + B) % B;
      if (diff <= 2 || diff >= B - 1) continue;
      if (px < eMinX[ej] || px > eMaxX[ej] || py < eMinY[ej] || py > eMaxY[ej]) continue;

      const ia = bndE[2 * ej], ib = bndE[2 * ej + 1];
      const ax = U[2 * ia], ay = U[2 * ia + 1];
      const abx = U[2 * ib] - ax, aby = U[2 * ib + 1] - ay;
      const ab2 = abx * abx + aby * aby + 1e-24;
      let t = ((px - ax) * abx + (py - ay) * aby) / ab2;
      if (t < 0) t = 0; else if (t > 1) t = 1;
      const rx = px - (ax + t * abx);
      const ry = py - (ay + t * aby);
      const d = Math.sqrt(rx * rx + ry * ry + 1e-24);
      if (d >= rC) continue;

      const nx = rx / d, ny = ry / d;
      const gap = rC - d;
      repEnergy += kC * gap * gap * gap;

      const coeff = 3.0 * kC * gap * gap;
      grad[2 * iv] += -coeff * nx;
      grad[2 * iv + 1] += -coeff * ny;
      const cA = coeff * (1.0 - t);
      grad[2 * ia] += cA * nx;
      grad[2 * ia + 1] += cA * ny;
      const cB = coeff * t;
      grad[2 * ib] += cB * nx;
      grad[2 * ib + 1] += cB * ny;

      if (computeHess) {
        const wH = 6.0 * kC * gap;
        const n00 = wH * nx * nx, n01 = wH * nx * ny, n11 = wH * ny * ny;
        extraH[4 * iv] += n00; extraH[4 * iv + 1] += n01; extraH[4 * iv + 2] += n01; extraH[4 * iv + 3] += n11;
        const wA = (1.0 - t) * (1.0 - t);
        extraH[4 * ia] += wA * n00; extraH[4 * ia + 1] += wA * n01; extraH[4 * ia + 2] += wA * n01; extraH[4 * ia + 3] += wA * n11;
        const wB = t * t;
        extraH[4 * ib] += wB * n00; extraH[4 * ib + 1] += wB * n01; extraH[4 * ib + 2] += wB * n01; extraH[4 * ib + 3] += wB * n11;
      }
    }
  }

  let localStep = baseEval.localStep;
  if (computeHess) {
    for (let i = 0; i < 4 * N; i++) diagHess[i] += extraH[i];
    localStep = solve2x2SpdLocalStep(diagHess, grad, N);
  }
  return {
    energy: baseEval.energy + repEnergy,
    grad,
    diagHess,
    localStep,
    minDet: baseEval.minDet,
    numFlipped: baseEval.numFlipped,
    cornerHess: baseEval.cornerHess,
    extraDiagHess: extraH,
    triEnergy: baseEval.triEnergy,
  };
}

// ============================================================================
// Local-LIT, 2D Planar-DAT, and Exact 2D Boundary CCD
// ============================================================================

function triangleMaxSafeTime(U, dU, F, minAreaRatio = 1e-5) {
  const M = F.length / 3;
  const out = new Float64Array(M);
  for (let t = 0; t < M; t++) {
    const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
    const e1x = U[2 * i1] - U[2 * i0], e1y = U[2 * i1 + 1] - U[2 * i0 + 1];
    const e2x = U[2 * i2] - U[2 * i0], e2y = U[2 * i2 + 1] - U[2 * i0 + 1];
    const d1x = dU[2 * i1] - dU[2 * i0], d1y = dU[2 * i1 + 1] - dU[2 * i0 + 1];
    const d2x = dU[2 * i2] - dU[2 * i0], d2y = dU[2 * i2 + 1] - dU[2 * i0 + 1];

    const c = e1x * e2y - e1y * e2x;
    if (c <= 0.0) { out[t] = 0.0; continue; }
    const b = (e1x * d2y - e1y * d2x) + (d1x * e2y - d1y * e2x);
    const a = d1x * d2y - d1y * d2x;
    const cTilde = (1.0 - minAreaRatio) * c;

    const scaleAb = Math.max(Math.abs(b), Math.abs(cTilde)) + 1e-30;
    let tStar = 1e6;
    if (Math.abs(a) <= 1e-12 * scaleAb) {
      if (b < -1e-30) tStar = -cTilde / b;
    } else {
      const disc = b * b - 4.0 * a * cTilde;
      if (disc >= 0.0) {
        const sd = Math.sqrt(disc);
        if (b < 0.0) {
          const den = -b + sd;
          tStar = den > 1e-30 ? (2.0 * cTilde) / den : 1e6;
        } else if (a < 0.0) {
          const den = -2.0 * a;
          tStar = den > 1e-30 ? (b + sd) / den : 1e6;
        }
      }
    }
    out[t] = tStar < 0 ? 0 : (tStar > 1e6 ? 1e6 : tStar);
  }
  return out;
}

export function localInjectivityTruncate(U, dU, F, gamma = 0.85, maxIters = 8, minAreaRatio = 1e-5) {
  const N = U.length / 2;
  const M = F.length / 3;
  const alpha = new Float64Array(N).fill(1.0);
  const curDU = new Float64Array(2 * N);
  const Uend = new Float64Array(2 * N);
  const c0 = triangleSignedDoubleArea(U, F);
  const epsArea = new Float64Array(M);
  for (let t = 0; t < M; t++) epsArea[t] = minAreaRatio * Math.max(c0[t], 1e-30);
  const facVert = new Float64Array(N);

  for (let iter = 0; iter < maxIters; iter++) {
    for (let i = 0; i < N; i++) {
      const al = alpha[i];
      curDU[2 * i] = al * dU[2 * i];
      curDU[2 * i + 1] = al * dU[2 * i + 1];
      Uend[2 * i] = U[2 * i] + curDU[2 * i];
      Uend[2 * i + 1] = U[2 * i + 1] + curDU[2 * i + 1];
    }
    const tStar = triangleMaxSafeTime(U, curDU, F, minAreaRatio);
    const endA = triangleSignedDoubleArea(Uend, F);
    let anyUnsafe = false;
    facVert.fill(1.0);
    for (let t = 0; t < M; t++) {
      const unsafe = tStar[t] <= 1.0 || endA[t] <= epsArea[t];
      if (!unsafe) continue;
      anyUnsafe = true;
      const fac = tStar[t] <= 1.0 ? gamma * Math.max(0, Math.min(1, tStar[t])) : 0.5 * gamma;
      const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
      if (fac < facVert[i0]) facVert[i0] = fac;
      if (fac < facVert[i1]) facVert[i1] = fac;
      if (fac < facVert[i2]) facVert[i2] = fac;
    }
    if (!anyUnsafe) return { dU: curDU, alpha };
    for (let i = 0; i < N; i++) alpha[i] *= facVert[i];
  }

  // Provable ray fallback
  for (let iter = 0; iter < 8; iter++) {
    for (let i = 0; i < N; i++) {
      const al = alpha[i];
      curDU[2 * i] = al * dU[2 * i];
      curDU[2 * i + 1] = al * dU[2 * i + 1];
      Uend[2 * i] = U[2 * i] + curDU[2 * i];
      Uend[2 * i + 1] = U[2 * i + 1] + curDU[2 * i + 1];
    }
    const tStar = triangleMaxSafeTime(U, curDU, F, minAreaRatio);
    const endA = triangleSignedDoubleArea(Uend, F);
    let tMin = Infinity;
    let anyUnsafe = false;
    for (let t = 0; t < M; t++) {
      if (tStar[t] <= 1.0 || endA[t] <= epsArea[t]) {
        anyUnsafe = true;
        if (tStar[t] < tMin) tMin = tStar[t];
      }
    }
    if (!anyUnsafe) break;
    const scale = tMin > 0 ? Math.max(0, Math.min(0.5, gamma * tMin)) : 0.5;
    if (scale === 0) {
      curDU.fill(0); alpha.fill(0); break;
    }
    for (let i = 0; i < N; i++) alpha[i] *= scale;
  }
  for (let i = 0; i < N; i++) {
    curDU[2 * i] = alpha[i] * dU[2 * i];
    curDU[2 * i + 1] = alpha[i] * dU[2 * i + 1];
  }
  return { dU: curDU, alpha };
}

function orient2d(px, py, qx, qy, rx, ry) {
  return (qx - px) * (ry - py) - (qy - py) * (rx - px);
}

export function countBoundaryIntersections(U, boundaryEdges, tol = 1e-12) {
  const B = boundaryEdges.length / 2;
  if (B <= 3) return 0;
  let count = 0;
  const minX = new Float64Array(B), maxX = new Float64Array(B);
  const minY = new Float64Array(B), maxY = new Float64Array(B);
  for (let i = 0; i < B; i++) {
    const a = boundaryEdges[2 * i], b = boundaryEdges[2 * i + 1];
    const ax = U[2 * a], ay = U[2 * a + 1], bx = U[2 * b], by = U[2 * b + 1];
    minX[i] = ax < bx ? ax : bx; maxX[i] = ax > bx ? ax : bx;
    minY[i] = ay < by ? ay : by; maxY[i] = ay > by ? ay : by;
  }
  for (let i = 0; i < B; i++) {
    const a1 = boundaryEdges[2 * i], b1 = boundaryEdges[2 * i + 1];
    const p1x = U[2 * a1], p1y = U[2 * a1 + 1], q1x = U[2 * b1], q1y = U[2 * b1 + 1];
    const jEnd = i === 0 ? B - 1 : B;
    for (let j = i + 2; j < jEnd; j++) {
      if (maxX[i] < minX[j] - tol || minX[i] > maxX[j] + tol ||
          maxY[i] < minY[j] - tol || minY[i] > maxY[j] + tol) continue;
      const a2 = boundaryEdges[2 * j], b2 = boundaryEdges[2 * j + 1];
      const p2x = U[2 * a2], p2y = U[2 * a2 + 1], q2x = U[2 * b2], q2y = U[2 * b2 + 1];
      const o1 = orient2d(p1x, p1y, q1x, q1y, p2x, p2y);
      const o2 = orient2d(p1x, p1y, q1x, q1y, q2x, q2y);
      const o3 = orient2d(p2x, p2y, q2x, q2y, p1x, p1y);
      const o4 = orient2d(p2x, p2y, q2x, q2y, q1x, q1y);
      const proper = ((o1 > tol && o2 < -tol) || (o1 < -tol && o2 > tol)) &&
                     ((o3 > tol && o4 < -tol) || (o3 < -tol && o4 > tol));
      if (proper) { count++; continue; }
      const l1 = Math.hypot(q1x - p1x, q1y - p1y);
      const l2 = Math.hypot(q2x - p2x, q2y - p2y);
      const sc = Math.max(l1 * l2, 1e-30);
      if (Math.abs(o1) <= tol * sc && Math.abs(o2) <= tol * sc &&
          Math.abs(o3) <= tol * sc && Math.abs(o4) <= tol * sc) {
        count++; continue;
      }
      if (o1 * o2 <= tol * sc && o3 * o4 <= tol * sc) {
        const d1x = q1x - p1x, d1y = q1y - p1y;
        const d2x = q2x - p2x, d2y = q2y - p2y;
        const rx = p2x - p1x, ry = p2y - p1y;
        const denom = d1x * d2y - d1y * d2x;
        if (Math.abs(denom) > tol * (Math.abs(d1x) + Math.abs(d1y) + 1e-30) * (Math.abs(d2x) + Math.abs(d2y) + 1e-30)) {
          const t = (rx * d2y - ry * d2x) / denom;
          const u = (rx * d1y - ry * d1x) / denom;
          if (t >= -tol && t <= 1 + tol && u >= -tol && u <= 1 + tol) count++;
        }
      }
    }
  }
  return count;
}

function boundaryDatTruncate(U, dU, mesh, rQ, gamma = 0.85) {
  const bndV = mesh.boundaryLoop;
  const bndE = mesh.boundaryEdges;
  const B = bndV.length;
  const N = mesh.numVertices;
  if (B <= 4 || rQ <= 0) return dU;

  const dUOut = new Float64Array(dU);
  const push = new Float64Array(2 * N);
  const cnt = new Float64Array(N);

  for (let pass = 0; pass < 2; pass++) {
    const eMinX = new Float64Array(B), eMaxX = new Float64Array(B);
    const eMinY = new Float64Array(B), eMaxY = new Float64Array(B);
    for (let e = 0; e < B; e++) {
      const ia = bndE[2 * e], ib = bndE[2 * e + 1];
      const ax0 = U[2 * ia], ay0 = U[2 * ia + 1], ax1 = ax0 + dUOut[2 * ia], ay1 = ay0 + dUOut[2 * ia + 1];
      const bx0 = U[2 * ib], by0 = U[2 * ib + 1], bx1 = bx0 + dUOut[2 * ib], by1 = by0 + dUOut[2 * ib + 1];
      eMinX[e] = Math.min(ax0, ax1, bx0, bx1) - rQ;
      eMaxX[e] = Math.max(ax0, ax1, bx0, bx1) + rQ;
      eMinY[e] = Math.min(ay0, ay1, by0, by1) - rQ;
      eMaxY[e] = Math.max(ay0, ay1, by0, by1) + rQ;
    }

    push.fill(0); cnt.fill(0);
    for (let vi = 0; vi < B; vi++) {
      const iv = bndV[vi];
      const px0 = U[2 * iv], py0 = U[2 * iv + 1];
      const dvx = dUOut[2 * iv], dvy = dUOut[2 * iv + 1];
      const vxMin = Math.min(px0, px0 + dvx) - rQ, vxMax = Math.max(px0, px0 + dvx) + rQ;
      const vyMin = Math.min(py0, py0 + dvy) - rQ, vyMax = Math.max(py0, py0 + dvy) + rQ;
      for (let ej = 0; ej < B; ej++) {
        const diff = (vi - ej + B) % B;
        if (diff <= 2 || diff >= B - 1) continue;
        if (vxMax < eMinX[ej] || vxMin > eMaxX[ej] || vyMax < eMinY[ej] || vyMin > eMaxY[ej]) continue;

        const ia = bndE[2 * ej], ib = bndE[2 * ej + 1];
        const ax = U[2 * ia], ay = U[2 * ia + 1];
        const abx = U[2 * ib] - ax, aby = U[2 * ib + 1] - ay;
        const ab2 = abx * abx + aby * aby + 1e-24;
        let t = ((px0 - ax) * abx + (py0 - ay) * aby) / ab2;
        if (t < 0) t = 0; else if (t > 1) t = 1;
        const rx = px0 - (ax + t * abx), ry = py0 - (ay + t * aby);
        const d = Math.sqrt(rx * rx + ry * ry + 1e-24);
        const nx = rx / d, ny = ry / d;
        const allow = 0.5 * gamma * d;

        const vn = dvx * nx + dvy * ny;
        const an = dUOut[2 * ia] * nx + dUOut[2 * ia + 1] * ny;
        const bn = dUOut[2 * ib] * nx + dUOut[2 * ib + 1] * ny;

        const clipV = Math.max(-(vn + allow), 0.0);
        const clipA = Math.max(an - allow, 0.0);
        const clipB = Math.max(bn - allow, 0.0);
        if (clipV > 0) {
          push[2 * iv] += clipV * nx; push[2 * iv + 1] += clipV * ny; cnt[iv] += 1;
        }
        if (clipA > 0) {
          push[2 * ia] -= clipA * nx; push[2 * ia + 1] -= clipA * ny; cnt[ia] += 1;
        }
        if (clipB > 0) {
          push[2 * ib] -= clipB * nx; push[2 * ib + 1] -= clipB * ny; cnt[ib] += 1;
        }
      }
    }
    for (let i = 0; i < N; i++) {
      if (cnt[i] > 0) {
        dUOut[2 * i] += push[2 * i] / cnt[i];
        dUOut[2 * i + 1] += push[2 * i + 1] / cnt[i];
      }
    }
  }
  return dUOut;
}

function boundaryCcdFirstHit(U, dU, bndV, bndE) {
  const B = bndV.length;
  const N = U.length / 2;
  const vertToi = new Float64Array(N).fill(1.0);
  if (B <= 4) return { hit: false, vertToi, minToi: 1.0 };

  const eMinX = new Float64Array(B), eMaxX = new Float64Array(B);
  const eMinY = new Float64Array(B), eMaxY = new Float64Array(B);
  for (let e = 0; e < B; e++) {
    const ia = bndE[2 * e], ib = bndE[2 * e + 1];
    const ax0 = U[2 * ia], ay0 = U[2 * ia + 1], ax1 = ax0 + dU[2 * ia], ay1 = ay0 + dU[2 * ia + 1];
    const bx0 = U[2 * ib], by0 = U[2 * ib + 1], bx1 = bx0 + dU[2 * ib], by1 = by0 + dU[2 * ib + 1];
    eMinX[e] = Math.min(ax0, ax1, bx0, bx1) - 1e-6;
    eMaxX[e] = Math.max(ax0, ax1, bx0, bx1) + 1e-6;
    eMinY[e] = Math.min(ay0, ay1, by0, by1) - 1e-6;
    eMaxY[e] = Math.max(ay0, ay1, by0, by1) + 1e-6;
  }

  let hitAny = false;
  let minToi = 1.0;

  for (let vi = 0; vi < B; vi++) {
    const iv = bndV[vi];
    const px = U[2 * iv], py = U[2 * iv + 1], dpx = dU[2 * iv], dpy = dU[2 * iv + 1];
    const vxMin = Math.min(px, px + dpx) - 1e-6, vxMax = Math.max(px, px + dpx) + 1e-6;
    const vyMin = Math.min(py, py + dpy) - 1e-6, vyMax = Math.max(py, py + dpy) + 1e-6;
    for (let ej = 0; ej < B; ej++) {
      const diff = (vi - ej + B) % B;
      if (diff === 0 || diff === 1) continue;
      if (vxMax < eMinX[ej] || vxMin > eMaxX[ej] || vyMax < eMinY[ej] || vyMin > eMaxY[ej]) continue;

      const ia = bndE[2 * ej], ib = bndE[2 * ej + 1];
      const ax = U[2 * ia], ay = U[2 * ia + 1], dax = dU[2 * ia], day = dU[2 * ia + 1];
      const bx = U[2 * ib], by = U[2 * ib + 1], dbx = dU[2 * ib], dby = dU[2 * ib + 1];
      const r0x = px - ax, r0y = py - ay;
      const drx = dpx - dax, dry = dpy - day;
      const s0x = bx - ax, s0y = by - ay;
      const dsx = dbx - dax, dsy = dby - day;

      const qa = drx * dsy - dry * dsx;
      const qb = (r0x * dsy - r0y * dsx) + (drx * s0y - dry * s0x);
      const qc = r0x * s0y - r0y * s0x;

      const roots = [];
      if (Math.abs(qa) <= 1e-12 * (Math.abs(qb) + Math.abs(qc) + 1e-20)) {
        if (Math.abs(qb) > 1e-20) roots.push(-qc / qb);
      } else {
        const disc = qb * qb - 4.0 * qa * qc;
        if (disc >= 0) {
          const sd = Math.sqrt(disc);
          roots.push((-qb - sd) / (2.0 * qa), (-qb + sd) / (2.0 * qa));
        }
      }
      for (let ri = 0; ri < roots.length; ri++) {
        const tc = roots[ri];
        if (tc < 0 || tc > 1) continue;
        const ptx = px + tc * dpx, pty = py + tc * dpy;
        const atx = ax + tc * dax, aty = ay + tc * day;
        const btx = bx + tc * dbx, bty = by + tc * dby;
        const abx = btx - atx, aby = bty - aty;
        const ab2 = abx * abx + aby * aby + 1e-24;
        const proj = ((ptx - atx) * abx + (pty - aty) * aby) / ab2;
        const perp = (ptx - atx) * aby - (pty - aty) * abx;
        const sc = Math.max(Math.sqrt(ab2) * (Math.hypot(ptx - atx, pty - aty) + 1e-12), 1e-12);
        if (proj >= -1e-4 && proj <= 1 + 1e-4 && Math.abs(perp) <= 1e-4 * sc) {
          hitAny = true;
          if (tc < minToi) minToi = tc;
          const safe = Math.max(0, Math.min(1, 0.8 * tc));
          if (safe < vertToi[iv]) vertToi[iv] = safe;
          if (safe < vertToi[ia]) vertToi[ia] = safe;
          if (safe < vertToi[ib]) vertToi[ib] = safe;
        }
      }
    }
  }
  return { hit: hitAny, vertToi, minToi };
}

export function globalBijectiveTruncate(U, dU, mesh, useBoundaryDat = true, rQ = 0.054, gamma = 0.85) {
  let dUCur = dU;
  if (useBoundaryDat && mesh.boundaryLoop.length > 4) {
    dUCur = boundaryDatTruncate(U, dUCur, mesh, rQ, gamma);
  }
  let { dU: dUSafe, alpha } = localInjectivityTruncate(U, dUCur, mesh.F, gamma);
  const N = mesh.numVertices;
  const Uend = new Float64Array(2 * N);

  if (useBoundaryDat && mesh.boundaryLoop.length > 4) {
    for (let rnd = 0; rnd < 8; rnd++) {
      const { hit, vertToi, minToi } = boundaryCcdFirstHit(U, dUSafe, mesh.boundaryLoop, mesh.boundaryEdges);
      for (let i = 0; i < 2 * N; i++) Uend[i] = U[i] + dUSafe[i];
      const hasCross = countBoundaryIntersections(Uend, mesh.boundaryEdges) > 0;
      if (!hit && !hasCross) break;
      if (rnd < 4 && hit) {
        for (let i = 0; i < N; i++) {
          dUSafe[2 * i] *= vertToi[i];
          dUSafe[2 * i + 1] *= vertToi[i];
        }
      } else if (hit && minToi < 1.0) {
        const s = Math.max(0, 0.75 * minToi);
        for (let i = 0; i < 2 * N; i++) dUSafe[i] *= s;
      }
      for (let i = 0; i < 2 * N; i++) Uend[i] = U[i] + dUSafe[i];
      if (countBoundaryIntersections(Uend, mesh.boundaryEdges) > 0) {
        const s = 0.5 * gamma;
        for (let i = 0; i < 2 * N; i++) dUSafe[i] *= s;
      }
      const res2 = localInjectivityTruncate(U, dUSafe, mesh.F, gamma);
      dUSafe = res2.dU;
      for (let i = 0; i < N; i++) alpha[i] *= res2.alpha[i];
    }
    for (let i = 0; i < 2 * N; i++) Uend[i] = U[i] + dUSafe[i];
    if (countBoundaryIntersections(Uend, mesh.boundaryEdges) > 0) {
      dUSafe.fill(0); alpha.fill(0);
    }
  }
  return { dU: dUSafe, alpha };
}

// ============================================================================
// Fast Float32 Neural Layers (4x-unrolled V8 kernels) & Neural Parameterization Model
// ============================================================================

function medianOfPositive(arr) {
  const vals = [];
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > 1e-12) vals.push(arr[i]);
  }
  if (vals.length === 0) {
    const all = Array.from(arr);
    all.sort((a, b) => a - b);
    return Math.max(all[Math.floor((all.length - 1) / 2)] || 0, 1e-12);
  }
  vals.sort((a, b) => a - b);
  // PyTorch torch.median uses lower median index Math.floor((n-1)/2)
  return Math.max(vals[Math.floor((vals.length - 1) / 2)], 1e-12);
}

function medianOfAll(arr) {
  const vals = Float64Array.from(arr);
  vals.sort();
  return vals[Math.floor((vals.length - 1) / 2)] || 1e-12;
}

function layerNorm(x, N, D, w, b, out) {
  const invD = 1.0 / D;
  for (let i = 0; i < N; i++) {
    const off = i * D;
    let mean = 0;
    for (let j = 0; j < D; j++) mean += x[off + j];
    mean *= invD;
    let varSum = 0;
    for (let j = 0; j < D; j++) {
      const d = x[off + j] - mean;
      varSum += d * d;
    }
    const invStd = 1.0 / Math.sqrt(varSum * invD + 1e-5);
    for (let j = 0; j < D; j++) {
      out[off + j] = (x[off + j] - mean) * invStd * w[j] + b[j];
    }
  }
}

// out[N, O] = x[N, I] @ W[O, I]^T + b[O] (4-row register-blocked + optional SiLU)
function linearForward(x, N, I, W, b, O, out, actSiLU = false) {
  const O4 = O & ~3;
  for (let n = 0; n < N; n++) {
    const xOff = n * I;
    const oOff = n * O;
    let o = 0;
    for (; o < O4; o += 4) {
      const w0 = o * I;
      const w1 = w0 + I;
      const w2 = w1 + I;
      const w3 = w2 + I;
      let s0 = b[o], s1 = b[o + 1], s2 = b[o + 2], s3 = b[o + 3];
      for (let k = 0; k < I; k++) {
        const xk = x[xOff + k];
        s0 += xk * W[w0 + k];
        s1 += xk * W[w1 + k];
        s2 += xk * W[w2 + k];
        s3 += xk * W[w3 + k];
      }
      if (actSiLU) {
        out[oOff + o] = s0 / (1.0 + Math.exp(-s0));
        out[oOff + o + 1] = s1 / (1.0 + Math.exp(-s1));
        out[oOff + o + 2] = s2 / (1.0 + Math.exp(-s2));
        out[oOff + o + 3] = s3 / (1.0 + Math.exp(-s3));
      } else {
        out[oOff + o] = s0;
        out[oOff + o + 1] = s1;
        out[oOff + o + 2] = s2;
        out[oOff + o + 3] = s3;
      }
    }
    for (; o < O; o++) {
      const wOff = o * I;
      let sum = b[o];
      for (let k = 0; k < I; k++) sum += x[xOff + k] * W[wOff + k];
      out[oOff + o] = actSiLU ? sum / (1.0 + Math.exp(-sum)) : sum;
    }
  }
}

function mlp2Forward(x, N, inD, hidD, outD, w0, b0, w2, b2, tmp, out) {
  linearForward(x, N, inD, w0, b0, hidD, tmp, true);
  linearForward(tmp, N, hidD, w2, b2, outD, out, false);
}

// Residual 1-hop GNNBlock using CSR neighbor traversal + fused cat([h_n, msg])
function gnnBlockForward(h, N, D, rowPtr, colIdx, degInv, normW, normB, w0, b0, w2, b2) {
  const H2 = D * 2;
  const hNorm = new Float32Array(N * D);
  layerNorm(h, N, D, normW, normB, hNorm);

  // Build cat = [h_n, msg] directly into (N, 2*D)
  const cat = new Float32Array(N * H2);
  for (let i = 0; i < N; i++) {
    const hOff = i * D;
    const cOff = i * H2;
    for (let d = 0; d < D; d++) cat[cOff + d] = hNorm[hOff + d];
    const start = rowPtr[i], end = rowPtr[i + 1];
    if (start < end) {
      const di = degInv[i];
      for (let e = start; e < end; e++) {
        const sOff = colIdx[e] * D;
        for (let d = 0; d < D; d++) cat[cOff + D + d] += hNorm[sOff + d];
      }
      for (let d = 0; d < D; d++) cat[cOff + D + d] *= di;
    }
  }

  const hidD = b0.length;
  const tmp = new Float32Array(N * hidD);
  const delta = new Float32Array(N * D);
  mlp2Forward(cat, N, H2, hidD, D, w0, b0, w2, b2, tmp, delta);
  const out = new Float32Array(N * D);
  for (let i = 0; i < N * D; i++) out[i] = h[i] + delta[i];
  return out;
}

export class NeuralParamModel {
  constructor(manifest, buffer) {
    this.tensors = {};
    for (const meta of manifest.tensors) {
      this.tensors[meta.name] = new Float32Array(buffer, meta.offset, meta.length);
    }
    this.hiddenDim = manifest.config?.hidden_dim ?? 56;
    this.kHis = manifest.config?.k_his ?? 3;
    this.residualCap = 6.0;
    this.sInit = 0.5;
    const logit = this.tensors['coarse_weight_logit'][0];
    this.coarseWeight = 0.05 + 0.95 / (1.0 + Math.exp(-logit));
  }

  initState(mesh) {
    const N = mesh.numVertices;
    return {
      vecHist: Array.from({ length: this.kHis }, () => new Float64Array(2 * N)),
      duHist: Array.from({ length: this.kHis }, () => new Float64Array(2 * N)),
      s: this.sInit,
      sEff: 1.0,
      lastTruncRatio: 1.0,
    };
  }

  _whitenedNewtonAndUnitGrad(g, Hinv, N, pinMask) {
    const tildeP = new Float64Array(2 * N);
    const tpMag = new Float64Array(N);
    const gUnit = new Float64Array(2 * N);
    for (let i = 0; i < N; i++) {
      const g0 = g[2 * i], g1 = g[2 * i + 1];
      const gn = Math.max(Math.sqrt(g0 * g0 + g1 * g1 + 1e-24), 1e-12);
      gUnit[2 * i] = g0 / gn;
      gUnit[2 * i + 1] = g1 / gn;
      if (pinMask && pinMask[i]) {
        tildeP[2 * i] = 0; tildeP[2 * i + 1] = 0; tpMag[i] = 0;
      } else {
        const p0 = -(Hinv[4 * i] * g0 + Hinv[4 * i + 1] * g1);
        const p1 = -(Hinv[4 * i + 2] * g0 + Hinv[4 * i + 3] * g1);
        tildeP[2 * i] = p0;
        tildeP[2 * i + 1] = p1;
        tpMag[i] = Math.sqrt(p0 * p0 + p1 * p1 + 1e-24);
      }
    }
    const posVals = [];
    for (let i = 0; i < N; i++) {
      if ((!pinMask || !pinMask[i]) && tpMag[i] > 1e-12) posVals.push(tpMag[i]);
    }
    let Swhite;
    if (posVals.length > 0) {
      posVals.sort((a, b) => a - b);
      Swhite = Math.max(posVals[Math.floor((posVals.length - 1) / 2)], 1e-12);
    } else {
      Swhite = Math.max(medianOfAll(tpMag), 1e-12);
    }
    return { tildeP, Swhite, gUnit };
  }

  _stiffnessCondFeatures(H, N) {
    const trH = new Float64Array(N);
    const cond = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const h00 = H[4 * i], h01 = 0.5 * (H[4 * i + 1] + H[4 * i + 2]), h11 = H[4 * i + 3];
      const tr = Math.max(h00 + h11, 1e-12);
      trH[i] = tr;
      const halfTr = 0.5 * tr;
      const diff = 0.5 * (h00 - h11);
      const disc = Math.sqrt(Math.max(diff * diff + h01 * h01, 0));
      const eMax = Math.max(halfTr + disc, 1e-12);
      const eMin = Math.max(halfTr - disc, 1e-12 * eMax);
      const lc = Math.log10(eMax / eMin);
      cond[i] = Math.min(Math.max(lc, 0.0), 6.0) / 6.0;
    }
    const medTr = Math.max(medianOfAll(trH), 1e-12);
    const stiff = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const lt = Math.log10(trH[i] / medTr);
      stiff[i] = Math.min(Math.max(lt, -6.0), 6.0) / 6.0;
    }
    return { stiff, cond };
  }

  prepareGPUInputs(mesh, ev, state, pinBoundary = false) {
    const N = mesh.numVertices;
    const g = ev.grad;
    const H = ev.diagHess;
    const { Hsqrt, Hinv } = spd2x2SqrtAndInvSqrt(H, N);
    const pinMask = pinBoundary ? mesh.isBoundary : null;
    const { tildeP, Swhite, gUnit } = this._whitenedNewtonAndUnitGrad(g, Hinv, N, pinMask);
    const { stiff, cond } = this._stiffnessCondFeatures(H, N);

    const inDim = 2 * (this.kHis + 1) + 2 * this.kHis + 6;
    const feat = new Float32Array(N * inDim);
    const invSw = 1.0 / Swhite;
    const invSeff = 1.0 / Math.max(state.sEff, 1e-12);
    const writeAsinh2 = (vx, vy, invScale, dst, idx) => {
      const mag = Math.sqrt(vx * vx + vy * vy + 1e-24);
      const sc = Math.asinh(mag * invScale) / mag;
      dst[idx] = vx * sc;
      dst[idx + 1] = vy * sc;
    };

    for (let i = 0; i < N; i++) {
      const off = i * inDim;
      writeAsinh2(tildeP[2 * i], tildeP[2 * i + 1], invSw, feat, off);
      for (let k = 0; k < this.kHis; k++) {
        const vh = state.vecHist[k];
        writeAsinh2(vh[2 * i], vh[2 * i + 1], invSw, feat, off + 2 * (k + 1));
      }
      const duBase = 2 * (this.kHis + 1);
      const hs00 = Hsqrt[4 * i], hs01 = Hsqrt[4 * i + 1], hs10 = Hsqrt[4 * i + 2], hs11 = Hsqrt[4 * i + 3];
      for (let k = 0; k < this.kHis; k++) {
        const dh = state.duHist[k];
        const dx = dh[2 * i], dy = dh[2 * i + 1];
        writeAsinh2(hs00 * dx + hs01 * dy, hs10 * dx + hs11 * dy, invSeff, feat, off + duBase + 2 * k);
      }
      const tail = duBase + 2 * this.kHis;
      feat[off + tail] = gUnit[2 * i];
      feat[off + tail + 1] = gUnit[2 * i + 1];
      feat[off + tail + 2] = stiff[i];
      feat[off + tail + 3] = cond[i];
      feat[off + tail + 4] = mesh.isBoundary[i] ? 1.0 : 0.0;
      feat[off + tail + 5] = state.lastTruncRatio;
    }

    const levels = mesh.coarseLevels;
    const coarseData = [];
    if (levels.length > 0) {
      let gCur = new Float64Array(2 * N);
      for (let i = 0; i < N; i++) {
        if (pinBoundary && mesh.isBoundary[i]) continue;
        gCur[2 * i] = g[2 * i]; gCur[2 * i + 1] = g[2 * i + 1];
      }
      const hc = ev.cornerHess;
      const extraH = ev.extraDiagHess;
      for (let li = 0; li < levels.length; li++) {
        const lvl = levels[li];
        const Nc = lvl.numCoarse;
        const gC = new Float64Array(2 * Nc);
        const cid = lvl.clusterId;
        for (let i = 0; i < cid.length; i++) {
          const c = cid[i];
          gC[2 * c] += gCur[2 * i]; gC[2 * c + 1] += gCur[2 * i + 1];
        }
        gCur = gC;

        const HC = new Float64Array(4 * Nc);
        const gDst = lvl.galDstCluster;
        const gSrc = lvl.galSrcFlat;
        for (let e = 0; e < gDst.length; e++) {
          const c = gDst[e] * 4, s = gSrc[e] * 4;
          HC[c] += hc[s]; HC[c + 1] += hc[s + 1]; HC[c + 2] += hc[s + 2]; HC[c + 3] += hc[s + 3];
        }
        if (extraH) {
          const f2c = lvl.fineToCluster;
          for (let i = 0; i < N; i++) {
            const c = f2c[i] * 4, s = i * 4;
            HC[c] += extraH[s]; HC[c + 1] += extraH[s + 1]; HC[c + 2] += extraH[s + 2]; HC[c + 3] += extraH[s + 3];
          }
        }
        if (Nc <= 1) {
          coarseData.push({
            active: false,
            feat: new Float32Array(Nc * 6),
            tpC: new Float32Array(Nc * 2),
            Sc: 1.0,
            HCinv: new Float32Array(Nc * 4),
          });
        } else {
          const { Hinv: HCinv } = spd2x2SqrtAndInvSqrt(HC, Nc, 1e-6, 1e-5);
          const pinC = pinBoundary ? lvl.hasBoundary : null;
          const { tildeP: tpC, Swhite: Sc, gUnit: gUnitC } = this._whitenedNewtonAndUnitGrad(gC, HCinv, Nc, pinC);
          const { stiff: stC, cond: cdC } = this._stiffnessCondFeatures(HC, Nc);
          const featL = new Float32Array(Nc * 6);
          const invSc = 1.0 / Sc;
          for (let c = 0; c < Nc; c++) {
            writeAsinh2(tpC[2 * c], tpC[2 * c + 1], invSc, featL, 6 * c);
            featL[6 * c + 2] = gUnitC[2 * c];
            featL[6 * c + 3] = gUnitC[2 * c + 1];
            featL[6 * c + 4] = stC[c];
            featL[6 * c + 5] = cdC[c];
          }
          coarseData.push({
            active: true,
            feat: featL,
            tpC: Float32Array.from(tpC),
            Sc,
            HCinv: Float32Array.from(HCinv),
          });
        }
      }
    }

    return {
      feat,
      tp0: Float32Array.from(tildeP),
      H0sqrt: Float32Array.from(Hsqrt),
      H0inv: Float32Array.from(Hinv),
      Swhite,
      pinBoundary,
      coarseData,
      tildeP64: tildeP,
    };
  }

  stepProposal(mesh, ev, state, pinBoundary = false) {
    const T = this.tensors;
    const N = mesh.numVertices;
    const D = this.hiddenDim;
    const g = ev.grad;
    const H = ev.diagHess;

    const { Hsqrt, Hinv } = spd2x2SqrtAndInvSqrt(H, N);
    const pinMask = pinBoundary ? mesh.isBoundary : null;
    const { tildeP, Swhite, gUnit } = this._whitenedNewtonAndUnitGrad(g, Hinv, N, pinMask);
    const { stiff, cond } = this._stiffnessCondFeatures(H, N);

    // Build 20-channel fine features
    const inDim = 2 * (this.kHis + 1) + 2 * this.kHis + 6;
    const feat = new Float32Array(N * inDim);
    const invSw = 1.0 / Swhite;
    const invSeff = 1.0 / Math.max(state.sEff, 1e-12);

    const writeAsinh2 = (vx, vy, invScale, dst, idx) => {
      const mag = Math.sqrt(vx * vx + vy * vy + 1e-24);
      const sc = Math.asinh(mag * invScale) / mag;
      dst[idx] = vx * sc;
      dst[idx + 1] = vy * sc;
    };

    for (let i = 0; i < N; i++) {
      const off = i * inDim;
      writeAsinh2(tildeP[2 * i], tildeP[2 * i + 1], invSw, feat, off);
      for (let k = 0; k < this.kHis; k++) {
        const vh = state.vecHist[k];
        writeAsinh2(vh[2 * i], vh[2 * i + 1], invSw, feat, off + 2 * (k + 1));
      }
      const duBase = 2 * (this.kHis + 1);
      const hs00 = Hsqrt[4 * i], hs01 = Hsqrt[4 * i + 1], hs10 = Hsqrt[4 * i + 2], hs11 = Hsqrt[4 * i + 3];
      for (let k = 0; k < this.kHis; k++) {
        const dh = state.duHist[k];
        const dx = dh[2 * i], dy = dh[2 * i + 1];
        writeAsinh2(hs00 * dx + hs01 * dy, hs10 * dx + hs11 * dy, invSeff, feat, off + duBase + 2 * k);
      }
      const tail = duBase + 2 * this.kHis;
      feat[off + tail] = gUnit[2 * i];
      feat[off + tail + 1] = gUnit[2 * i + 1];
      feat[off + tail + 2] = stiff[i];
      feat[off + tail + 3] = cond[i];
      feat[off + tail + 4] = mesh.isBoundary[i] ? 1.0 : 0.0;
      feat[off + tail + 5] = state.lastTruncRatio;
    }

    // Encoder + FinePre
    const tmpEnc = new Float32Array(N * D);
    let h = new Float32Array(N * D);
    mlp2Forward(
      feat, N, inDim, D, D,
      T['encoder.net.0.weight'], T['encoder.net.0.bias'],
      T['encoder.net.2.weight'], T['encoder.net.2.bias'],
      tmpEnc, h
    );
    h = gnnBlockForward(
      h, N, D, mesh.rowPtr, mesh.colIdx, mesh.degInv,
      T['fine_pre.norm.weight'], T['fine_pre.norm.bias'],
      T['fine_pre.mlp.net.0.weight'], T['fine_pre.mlp.net.0.bias'],
      T['fine_pre.mlp.net.2.weight'], T['fine_pre.mlp.net.2.bias']
    );

    const levels = mesh.coarseLevels;
    let uCoarseUV = null;

    if (levels.length === 0) {
      h = gnnBlockForward(
        h, N, D, mesh.rowPtr, mesh.colIdx, mesh.degInv,
        T['fine_post.norm.weight'], T['fine_post.norm.bias'],
        T['fine_post.mlp.net.0.weight'], T['fine_post.mlp.net.0.bias'],
        T['fine_post.mlp.net.2.weight'], T['fine_post.mlp.net.2.bias']
      );
      uCoarseUV = new Float64Array(2 * N);
    } else {
      // Precompute coarse Exact Seam-Triangle Galerkin gradients, Hessians, and features
      let gCur = new Float64Array(2 * N);
      for (let i = 0; i < N; i++) {
        if (pinBoundary && mesh.isBoundary[i]) continue;
        gCur[2 * i] = g[2 * i];
        gCur[2 * i + 1] = g[2 * i + 1];
      }
      const hc = ev.cornerHess;
      const extraH = ev.extraDiagHess;
      const coarseData = [];

      for (let li = 0; li < levels.length; li++) {
        const lvl = levels[li];
        const Nc = lvl.numCoarse;
        const gC = new Float64Array(2 * Nc);
        const cid = lvl.clusterId;
        const nPrev = cid.length;
        for (let i = 0; i < nPrev; i++) {
          const c = cid[i];
          gC[2 * c] += gCur[2 * i];
          gC[2 * c + 1] += gCur[2 * i + 1];
        }
        gCur = gC;

        // Exact Seam-Triangle Galerkin scatter!
        const HC = new Float64Array(4 * Nc);
        const gDst = lvl.galDstCluster;
        const gSrc = lvl.galSrcFlat;
        for (let e = 0; e < gDst.length; e++) {
          const c = gDst[e] * 4;
          const s = gSrc[e] * 4;
          HC[c] += hc[s];
          HC[c + 1] += hc[s + 1];
          HC[c + 2] += hc[s + 2];
          HC[c + 3] += hc[s + 3];
        }
        if (extraH) {
          const f2c = lvl.fineToCluster;
          for (let i = 0; i < N; i++) {
            const c = f2c[i] * 4;
            const s = i * 4;
            HC[c] += extraH[s];
            HC[c + 1] += extraH[s + 1];
            HC[c + 2] += extraH[s + 2];
            HC[c + 3] += extraH[s + 3];
          }
        }

        if (Nc <= 1) {
          coarseData.push({
            active: false,
            feat: new Float32Array(Nc * 6),
            tpC: new Float64Array(2 * Nc),
            Sc: 1.0,
            HCinv: new Float64Array(4 * Nc),
          });
        } else {
          const { Hinv: HCinv } = spd2x2SqrtAndInvSqrt(HC, Nc, 1e-6, 1e-5);
          const pinC = pinBoundary ? lvl.hasBoundary : null;
          const { tildeP: tpC, Swhite: Sc, gUnit: gUnitC } = this._whitenedNewtonAndUnitGrad(gC, HCinv, Nc, pinC);
          const { stiff: stC, cond: cdC } = this._stiffnessCondFeatures(HC, Nc);
          const featL = new Float32Array(Nc * 6);
          const invSc = 1.0 / Sc;
          for (let c = 0; c < Nc; c++) {
            writeAsinh2(tpC[2 * c], tpC[2 * c + 1], invSc, featL, 6 * c);
            featL[6 * c + 2] = gUnitC[2 * c];
            featL[6 * c + 3] = gUnitC[2 * c + 1];
            featL[6 * c + 4] = stC[c];
            featL[6 * c + 5] = cdC[c];
          }
          coarseData.push({ active: true, feat: featL, tpC, Sc, HCinv });
        }
      }

      // Downward V-cycle
      const skips = [];
      for (let li = 0; li < levels.length; li++) {
        const lvl = levels[li];
        const Nc = lvl.numCoarse;
        skips.push({ hSkip: h, li });

        const hC = new Float32Array(Nc * D);
        const cid = lvl.clusterId;
        const nPrev = cid.length;
        for (let i = 0; i < nPrev; i++) {
          const cOff = cid[i] * D;
          const iOff = i * D;
          for (let d = 0; d < D; d++) hC[cOff + d] += h[iOff + d];
        }
        const invCnt = lvl.invClusterCounts;
        for (let c = 0; c < Nc; c++) {
          const ic = invCnt[c];
          const cOff = c * D;
          for (let d = 0; d < D; d++) hC[cOff + d] *= ic;
        }

        const cProj = new Float32Array(Nc * D);
        linearForward(coarseData[li].feat, Nc, 6, T['coarse_in_proj.weight'], T['coarse_in_proj.bias'], D, cProj, false);
        for (let i = 0; i < Nc * D; i++) hC[i] += cProj[i];

        h = gnnBlockForward(
          hC, Nc, D, lvl.rowPtr, lvl.colIdx, lvl.degInv,
          T['coarse_down.norm.weight'], T['coarse_down.norm.bias'],
          T['coarse_down.mlp.net.0.weight'], T['coarse_down.mlp.net.0.bias'],
          T['coarse_down.mlp.net.2.weight'], T['coarse_down.mlp.net.2.bias']
        );
      }

      // 2x Bottleneck
      const coarsest = levels[levels.length - 1];
      for (let b = 0; b < 2; b++) {
        h = gnnBlockForward(
          h, coarsest.numCoarse, D, coarsest.rowPtr, coarsest.colIdx, coarsest.degInv,
          T['coarse_bottleneck.norm.weight'], T['coarse_bottleneck.norm.bias'],
          T['coarse_bottleneck.mlp.net.0.weight'], T['coarse_bottleneck.mlp.net.0.bias'],
          T['coarse_bottleneck.mlp.net.2.weight'], T['coarse_bottleneck.mlp.net.2.bias']
        );
      }

      // Upward Exact Piecewise-Constant Galerkin BPX + Latent GNN V-Cycle
      const wCoarse = this.coarseWeight;
      for (let si = skips.length - 1; si >= 0; si--) {
        const { hSkip, li } = skips[si];
        const lvl = levels[li];
        const Nc = lvl.numCoarse;
        const { active, tpC, Sc, HCinv } = coarseData[li];

        const hNormC = new Float32Array(Nc * D);
        layerNorm(h, Nc, D, T['prolong_norm.weight'], T['prolong_norm.bias'], hNormC);

        const tmpDir = new Float32Array(Nc * D);
        const dLvl = new Float32Array(Nc * 2);
        mlp2Forward(
          hNormC, Nc, D, D, 2,
          T['coarse_dir_head.net.0.weight'], T['coarse_dir_head.net.0.bias'],
          T['coarse_dir_head.net.2.weight'], T['coarse_dir_head.net.2.bias'],
          tmpDir, dLvl
        );

        const duLvlUV = new Float64Array(2 * Nc);
        if (active) {
          let sum0 = 0, sum1 = 0;
          for (let c = 0; c < Nc; c++) {
            const dx = dLvl[2 * c], dy = dLvl[2 * c + 1];
            const mag = Math.sqrt(dx * dx + dy * dy + 1e-24);
            const capSc = (3.0 * Math.tanh(mag / 3.0)) / mag;
            const wx = tpC[2 * c] + Sc * dx * capSc;
            const wy = tpC[2 * c + 1] + Sc * dy * capSc;
            let ux = HCinv[4 * c] * wx + HCinv[4 * c + 1] * wy;
            let uy = HCinv[4 * c + 2] * wx + HCinv[4 * c + 3] * wy;
            if (pinBoundary && lvl.hasBoundary[c]) { ux = 0; uy = 0; }
            duLvlUV[2 * c] = ux;
            duLvlUV[2 * c + 1] = uy;
            sum0 += ux; sum1 += uy;
          }
          if (!pinBoundary) {
            const m0 = sum0 / Nc, m1 = sum1 / Nc;
            for (let c = 0; c < Nc; c++) {
              duLvlUV[2 * c] = wCoarse * (duLvlUV[2 * c] - m0);
              duLvlUV[2 * c + 1] = wCoarse * (duLvlUV[2 * c + 1] - m1);
            }
          } else {
            for (let c = 0; c < 2 * Nc; c++) duLvlUV[c] *= wCoarse;
          }
        }

        if (uCoarseUV === null) {
          uCoarseUV = duLvlUV;
        } else {
          for (let i = 0; i < 2 * Nc; i++) uCoarseUV[i] += duLvlUV[i];
        }

        // Exact piecewise-constant prolongation (zero cluster shear!)
        const cid = lvl.clusterId;
        const nPrev = cid.length;
        const uProl = new Float64Array(2 * nPrev);
        for (let i = 0; i < nPrev; i++) {
          const c = cid[i];
          uProl[2 * i] = uCoarseUV[2 * c];
          uProl[2 * i + 1] = uCoarseUV[2 * c + 1];
        }
        uCoarseUV = uProl;

        // Latent prolongation: h = hSkip + prolong_proj(prolong_norm(h[cid]))
        // Notice prolong_norm(h[cid]) == hNormC[cid] because LayerNorm is per-row!
        const pProjC = new Float32Array(Nc * D);
        linearForward(hNormC, Nc, D, T['prolong_proj.weight'], T['prolong_proj.bias'], D, pProjC, false);
        const hNext = new Float32Array(nPrev * D);
        for (let i = 0; i < nPrev; i++) {
          const iOff = i * D;
          const cOff = cid[i] * D;
          for (let d = 0; d < D; d++) hNext[iOff + d] = hSkip[iOff + d] + pProjC[cOff + d];
        }

        if (li > 0) {
          const prevLvl = levels[li - 1];
          h = gnnBlockForward(
            hNext, prevLvl.numCoarse, D, prevLvl.rowPtr, prevLvl.colIdx, prevLvl.degInv,
            T['coarse_up.norm.weight'], T['coarse_up.norm.bias'],
            T['coarse_up.mlp.net.0.weight'], T['coarse_up.mlp.net.0.bias'],
            T['coarse_up.mlp.net.2.weight'], T['coarse_up.mlp.net.2.bias']
          );
        } else {
          // Fine-whitened coarse injection into FinePost
          const uCWhite = new Float32Array(2 * N);
          for (let i = 0; i < N; i++) {
            const ux = uCoarseUV[2 * i], uy = uCoarseUV[2 * i + 1];
            const wx = Hsqrt[4 * i] * ux + Hsqrt[4 * i + 1] * uy;
            const wy = Hsqrt[4 * i + 2] * ux + Hsqrt[4 * i + 3] * uy;
            writeAsinh2(wx, wy, invSw, uCWhite, 2 * i);
          }
          const c2f = new Float32Array(N * D);
          linearForward(uCWhite, N, 2, T['coarse_to_fine_proj.weight'], T['coarse_to_fine_proj.bias'], D, c2f, false);
          for (let i = 0; i < N * D; i++) hNext[i] += c2f[i];
          h = gnnBlockForward(
            hNext, N, D, mesh.rowPtr, mesh.colIdx, mesh.degInv,
            T['fine_post.norm.weight'], T['fine_post.norm.bias'],
            T['fine_post.mlp.net.0.weight'], T['fine_post.mlp.net.0.bias'],
            T['fine_post.mlp.net.2.weight'], T['fine_post.mlp.net.2.bias']
          );
        }
      }
    }

    // Fine direction head + scale head
    const hOutNorm = new Float32Array(N * D);
    layerNorm(h, N, D, T['out_norm.weight'], T['out_norm.bias'], hOutNorm);
    const tmpDir = new Float32Array(N * D);
    const dFine = new Float32Array(N * 2);
    mlp2Forward(
      hOutNorm, N, D, D, 2,
      T['dir_head.net.0.weight'], T['dir_head.net.0.bias'],
      T['dir_head.net.2.weight'], T['dir_head.net.2.bias'],
      tmpDir, dFine
    );

    // Mean latent for global scale head
    const hMean = new Float32Array(D);
    for (let i = 0; i < N; i++) {
      const off = i * D;
      for (let d = 0; d < D; d++) hMean[d] += h[off + d];
    }
    for (let d = 0; d < D; d++) hMean[d] /= N;
    const tmpSc = new Float32Array(D);
    const lPredArr = new Float32Array(1);
    mlp2Forward(
      hMean, 1, D, D, 1,
      T['scale_head.net.0.weight'], T['scale_head.net.0.bias'],
      T['scale_head.net.2.weight'], T['scale_head.net.2.bias'],
      tmpSc, lPredArr
    );
    const lPred = Math.max(-2.0, Math.min(1.4, lPredArr[0]));
    const sCur = this.sInit * Math.exp(lPred);

    // Combine fine + coarse UV steps
    const dU = new Float64Array(2 * N);
    let sumX = 0, sumY = 0;
    for (let i = 0; i < N; i++) {
      const fx = dFine[2 * i], fy = dFine[2 * i + 1];
      const mag = Math.sqrt(fx * fx + fy * fy + 1e-24);
      const capSc = (this.residualCap * Math.tanh(mag / this.residualCap)) / mag;
      const wx = tildeP[2 * i] + Swhite * fx * capSc;
      const wy = tildeP[2 * i + 1] + Swhite * fy * capSc;
      const fux = Hinv[4 * i] * wx + Hinv[4 * i + 1] * wy;
      const fuy = Hinv[4 * i + 2] * wx + Hinv[4 * i + 3] * wy;
      let ux = sCur * (fux + uCoarseUV[2 * i]);
      let uy = sCur * (fuy + uCoarseUV[2 * i + 1]);
      if (pinBoundary && mesh.isBoundary[i]) { ux = 0; uy = 0; }
      dU[2 * i] = ux;
      dU[2 * i + 1] = uy;
      sumX += ux; sumY += uy;
    }
    if (!pinBoundary) {
      const mx = sumX / N, my = sumY / N;
      for (let i = 0; i < N; i++) {
        dU[2 * i] -= mx;
        dU[2 * i + 1] -= my;
      }
    }

    return {
      dU,
      sCur,
      sEffCur: sCur * Swhite,
      vecCur: tildeP,
    };
  }
}

// ============================================================================
// Iterative Solver Stepper (Neural Parameterization & DiagNewton+LIT baseline)
// ============================================================================

function rms2d(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(x.length, 1) + 1e-24);
}

function untangleEpsAt(it, maxIters, epsStart = 0.15, epsEnd = 1e-3) {
  if (maxIters <= 1) return epsEnd;
  const frac = Math.min(1.0, it / (maxIters - 1));
  return epsStart * Math.pow(epsEnd / epsStart, frac);
}

function globalMaxSafeTime(U, dU, F, gamma = 0.9, minAreaRatio = 1e-8) {
  const tStar = triangleMaxSafeTime(U, dU, F, minAreaRatio);
  let tMin = 1e6;
  for (let i = 0; i < tStar.length; i++) {
    if (tStar[i] < tMin) tMin = tStar[i];
  }
  if (tMin >= 1.0) {
    const N = U.length / 2;
    const Uend = new Float64Array(2 * N);
    for (let i = 0; i < 2 * N; i++) Uend[i] = U[i] + dU[i];
    return countFlippedTriangles(Uend, F, 0.0) === 0 ? 1.0 : gamma;
  }
  return Math.max(0.0, Math.min(1.0, gamma * tMin));
}

function dot2N(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export class ParameterizationSession {
  constructor(mesh, model, options = {}) {
    this.mesh = mesh;
    this.model = model;
    this.method = options.method || 'neural'; // 'neural' | 'lbfgs' | 'slim' | 'diag_newton'
    this.energyType = options.energyType || 'sd'; // 'sd' | 'arap' | 'untangle'
    this.useBoundaryRepulsion = !!options.useBoundaryRepulsion;
    this.pinBoundary = options.energyType === 'untangle' ? true : !!options.pinBoundary;
    this.rC = options.rC ?? 0.045;
    this.kC = options.kC ?? 150.0;
    this.maxIters = options.maxIters ?? 150;
    this.iter = 0;
    this.safeguardTriggers = 0;

    this.U = options.UInit
      ? new Float64Array(options.UInit)
      : (this.energyType === 'untangle' ? tangledFlipPatchInit(mesh) : tutteEmbedding(mesh));

    const eps0 = untangleEpsAt(0, this.maxIters);
    const needHess = this.method === 'neural' || this.method === 'diag_newton';
    this.ev = this._eval(this.U, eps0, needHess);
    this.eBest = this.ev.energy;
    this.eInit = this.ev.energy;
    this.state = (this.method === 'neural' && this.model) ? this.model.initState(mesh) : null;

    // L-BFGS history buffers (m = 10)
    this.lbfgsM = 10;
    this.sHist = [];
    this.yHist = [];
    this.rhoHist = [];
  }

  _eval(Ucur, uEps, computeHess = true) {
    let ev = evaluateMeshEnergy(Ucur, this.mesh, this.energyType, computeHess, uEps);
    if (this.useBoundaryRepulsion) {
      ev = combineWithBoundaryRepulsion(Ucur, this.mesh, ev, this.rC, this.kC);
    }
    if (this.pinBoundary) {
      const bnd = this.mesh.isBoundary;
      for (let i = 0; i < this.mesh.numVertices; i++) {
        if (bnd[i]) {
          ev.grad[2 * i] = 0; ev.grad[2 * i + 1] = 0;
          if (ev.localStep) { ev.localStep[2 * i] = 0; ev.localStep[2 * i + 1] = 0; }
        }
      }
    }
    return ev;
  }

  _truncate(Ucur, dUIn) {
    const N = this.mesh.numVertices;
    let dU = dUIn;
    if (this.pinBoundary) {
      dU = new Float64Array(dUIn);
      const bnd = this.mesh.isBoundary;
      for (let i = 0; i < N; i++) {
        if (bnd[i]) { dU[2 * i] = 0; dU[2 * i + 1] = 0; }
      }
    }
    if (this.energyType !== 'sd' && this.energyType !== 'arap') return dU;
    if (this.useBoundaryRepulsion) {
      return globalBijectiveTruncate(Ucur, dU, this.mesh, true, this.rC * 1.2).dU;
    }
    return localInjectivityTruncate(Ucur, dU, this.mesh.F).dU;
  }

  _stepLBFGS(epsCur) {
    const N = this.mesh.numVertices;
    const g = this.ev.grad;
    const q = new Float64Array(g);
    const kLen = this.sHist.length;
    const alphas = new Float64Array(kLen);

    for (let k = kLen - 1; k >= 0; k--) {
      const a = this.rhoHist[k] * dot2N(this.sHist[k], q);
      alphas[k] = a;
      const yk = this.yHist[k];
      for (let i = 0; i < 2 * N; i++) q[i] -= a * yk[i];
    }

    const r = new Float64Array(2 * N);
    if (kLen > 0) {
      const yLast = this.yHist[kLen - 1];
      const sLast = this.sHist[kLen - 1];
      const yy = dot2N(yLast, yLast);
      const sy = dot2N(sLast, yLast);
      const gammaH = sy / Math.max(yy, 1e-20);
      for (let i = 0; i < 2 * N; i++) r[i] = gammaH * q[i];
    } else {
      const gNorm = Math.max(Math.sqrt(dot2N(g, g)), 1.0);
      const invG = 1.0 / gNorm;
      for (let i = 0; i < 2 * N; i++) r[i] = q[i] * invG;
    }

    for (let k = 0; k < kLen; k++) {
      const b = this.rhoHist[k] * dot2N(this.yHist[k], r);
      const diff = alphas[k] - b;
      const sk = this.sHist[k];
      for (let i = 0; i < 2 * N; i++) r[i] += diff * sk[i];
    }

    const dU = new Float64Array(2 * N);
    for (let i = 0; i < 2 * N; i++) dU[i] = -r[i];
    if (this.pinBoundary) {
      for (let i = 0; i < N; i++) {
        if (this.mesh.isBoundary[i]) { dU[2 * i] = 0; dU[2 * i + 1] = 0; }
      }
    }

    let gDotD = dot2N(g, dU);
    if (!Number.isFinite(gDotD) || gDotD >= 0) {
      this.sHist.length = 0;
      this.yHist.length = 0;
      this.rhoHist.length = 0;
      const gNorm = Math.max(Math.sqrt(dot2N(g, g)), 1.0);
      for (let i = 0; i < 2 * N; i++) dU[i] = -g[i] / gNorm;
      if (this.pinBoundary) {
        for (let i = 0; i < N; i++) {
          if (this.mesh.isBoundary[i]) { dU[2 * i] = 0; dU[2 * i + 1] = 0; }
        }
      }
      gDotD = dot2N(g, dU);
    }

    let t = 1.0;
    const preventFlips = this.energyType === 'sd' || this.energyType === 'arap';
    if (preventFlips) {
      t = Math.min(1.0, globalMaxSafeTime(this.U, dU, this.mesh.F, 0.9));
      if (t === 0.0) t = 1e-4;
    }

    const e0 = this.ev.energy;
    const Ucand = new Float64Array(2 * N);
    let accepted = false;
    for (let ls = 0; ls < 25; ls++) {
      for (let i = 0; i < 2 * N; i++) Ucand[i] = this.U[i] + t * dU[i];
      let valid = true;
      if (preventFlips) valid = countFlippedTriangles(Ucand, this.mesh.F) === 0;
      if (valid && this.useBoundaryRepulsion) {
        valid = countBoundaryIntersections(Ucand, this.mesh.boundaryEdges) === 0;
      }
      if (valid) {
        const evCand = this._eval(Ucand, epsCur, false);
        const eCand = evCand.energy;
        if (Number.isFinite(eCand) && eCand <= e0 + 1e-4 * t * gDotD) {
          const sNew = new Float64Array(2 * N);
          const yNew = new Float64Array(2 * N);
          for (let i = 0; i < 2 * N; i++) {
            sNew[i] = Ucand[i] - this.U[i];
            yNew[i] = evCand.grad[i] - g[i];
          }
          const syNew = dot2N(sNew, yNew);
          if (syNew > 1e-16) {
            if (this.sHist.length >= this.lbfgsM) {
              this.sHist.shift();
              this.yHist.shift();
              this.rhoHist.shift();
            }
            this.sHist.push(sNew);
            this.yHist.push(yNew);
            this.rhoHist.push(1.0 / syNew);
          }
          this.U = Ucand;
          this.iter++;
          const epsNext = untangleEpsAt(this.iter, this.maxIters);
          this.ev = (this.energyType === 'untangle' && epsNext !== epsCur)
            ? this._eval(this.U, epsNext, false)
            : evCand;
          if (eCand < this.eBest) this.eBest = eCand;
          accepted = true;
          break;
        }
      }
      t *= 0.5;
    }
    if (!accepted) {
      this.iter++;
      const epsNext = untangleEpsAt(this.iter, this.maxIters);
      if (this.energyType === 'untangle' && epsNext !== epsCur) {
        this.ev = this._eval(this.U, epsNext, false);
      }
    }
  }

  _stepSLIM(epsCur) {
    // Exact SLIM (Rabinovich et al. 2017) reweighted system solved via 2x2 Block-Jacobi PCG
    // Note: on inverted untangle states SLIM is undefined; fallback cleanly to L-BFGS if untangle
    if (this.energyType === 'untangle') {
      return this._stepLBFGS(epsCur);
    }

    const { F, restArea, restGradW, numVertices: N, numFaces: M, isBoundary } = this.mesh;
    const U = this.U;
    const g = this.ev.grad;

    // 1. Per-triangle SLIM reweighting tensor W_T^2 (for ARAP, W_T^2 = I_2 -> exact Local-Global ARAP!)
    const W2 = new Float64Array(4 * M);
    const diagK = new Float64Array(4 * N);
    const isARAP = this.energyType === 'arap';

    for (let t = 0; t < M; t++) {
      const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
      const wb = 6 * t;
      const w0x = restGradW[wb], w0y = restGradW[wb + 1];
      const w1x = restGradW[wb + 2], w1y = restGradW[wb + 3];
      const w2x = restGradW[wb + 4], w2y = restGradW[wb + 5];
      const area = restArea[t];

      let k00 = 1.0, k01 = 0.0, k11 = 1.0;
      if (!isARAP) {
        const j00 = U[2 * i0] * w0x + U[2 * i1] * w1x + U[2 * i2] * w2x;
        const j01 = U[2 * i0] * w0y + U[2 * i1] * w1y + U[2 * i2] * w2y;
        const j10 = U[2 * i0 + 1] * w0x + U[2 * i1 + 1] * w1x + U[2 * i2 + 1] * w2x;
        const j11 = U[2 * i0 + 1] * w0y + U[2 * i1 + 1] * w1y + U[2 * i2 + 1] * w2y;

        const e = j00 + j11, f = j10 - j01;
        const ef2 = e * e + f * f;
        let cr = 1.0, sr = 0.0;
        if (ef2 > 1e-24) {
          const h = Math.sqrt(ef2 + 1e-30);
          cr = e / h; sr = f / h;
        }
        const s00 = cr * j00 + sr * j10;
        const s01 = 0.5 * ((cr * j01 + sr * j11) + (-sr * j00 + cr * j10));
        const s11 = -sr * j01 + cr * j11;
        const halfTr = 0.5 * (s00 + s11);
        const al = 0.5 * (s00 - s11);
        const tauSq = al * al + s01 * s01;
        const tau = Math.sqrt(tauSq + 1e-30);
        const s1 = Math.max(halfTr + tau, 1e-6);
        const s2 = Math.max(halfTr - tau, 1e-6);
        let cv = 1.0, sv = 0.0;
        if (tauSq > 1e-24) {
          const tv = 0.5 * Math.atan2(s01, al);
          cv = Math.cos(tv); sv = Math.sin(tv);
        }
        const cu = cr * cv - sr * sv;
        const su = sr * cv + cr * sv;
        const w1sq = 1.0 + 1.0 / s1 + 1.0 / (s1 * s1) + 1.0 / (s1 * s1 * s1);
        const w2sq = 1.0 + 1.0 / s2 + 1.0 / (s2 * s2) + 1.0 / (s2 * s2 * s2);
        k00 = w1sq * cu * cu + w2sq * su * su;
        k01 = (w1sq - w2sq) * cu * su;
        k11 = w1sq * su * su + w2sq * cu * cu;
      }

      const tb = 4 * t;
      W2[tb] = area * k00;
      W2[tb + 1] = area * k01;
      W2[tb + 2] = area * k01;
      W2[tb + 3] = area * k11;

      const c0 = w0x * w0x + w0y * w0y;
      const c1 = w1x * w1x + w1y * w1y;
      const c2 = w2x * w2x + w2y * w2y;
      const w00 = W2[tb], w01 = W2[tb + 1], w11 = W2[tb + 3];
      diagK[4 * i0] += c0 * w00; diagK[4 * i0 + 1] += c0 * w01; diagK[4 * i0 + 3] += c0 * w11;
      diagK[4 * i1] += c1 * w00; diagK[4 * i1 + 1] += c1 * w01; diagK[4 * i1 + 3] += c1 * w11;
      diagK[4 * i2] += c2 * w00; diagK[4 * i2 + 1] += c2 * w01; diagK[4 * i2 + 3] += c2 * w11;
    }

    // Add tiny Tikhonov damping and invert 2x2 diagonal blocks for Block-Jacobi PCG
    const invDiag = new Float64Array(4 * N);
    const pinV0 = !this.pinBoundary; // pin vertex 0 for free-boundary translation nullspace
    for (let i = 0; i < N; i++) {
      if ((pinV0 && i === 0) || (this.pinBoundary && isBoundary[i])) continue;
      const a00 = diagK[4 * i] + 1e-10;
      const a01 = diagK[4 * i + 1];
      const a11 = diagK[4 * i + 3] + 1e-10;
      const det = Math.max(a00 * a11 - a01 * a01, 1e-24);
      const id = 1.0 / det;
      invDiag[4 * i] = a11 * id;
      invDiag[4 * i + 1] = -a01 * id;
      invDiag[4 * i + 2] = -a01 * id;
      invDiag[4 * i + 3] = a00 * id;
    }

    // 2. Matrix-free 2x2 Block-Jacobi PCG for K dU = -g
    const rhs = new Float64Array(2 * N);
    for (let i = 0; i < N; i++) {
      if ((pinV0 && i === 0) || (this.pinBoundary && isBoundary[i])) continue;
      rhs[2 * i] = -g[2 * i];
      rhs[2 * i + 1] = -g[2 * i + 1];
    }

    const dU = new Float64Array(2 * N);
    const r = new Float64Array(rhs);
    const z = new Float64Array(2 * N);
    const p = new Float64Array(2 * N);
    const Kp = new Float64Array(2 * N);

    const applyPrecond = (src, dst) => {
      for (let i = 0; i < N; i++) {
        const s0 = src[2 * i], s1 = src[2 * i + 1];
        dst[2 * i] = invDiag[4 * i] * s0 + invDiag[4 * i + 1] * s1;
        dst[2 * i + 1] = invDiag[4 * i + 2] * s0 + invDiag[4 * i + 3] * s1;
      }
    };

    const applyK = (vec, out) => {
      out.fill(0);
      for (let t = 0; t < M; t++) {
        const i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
        const wb = 6 * t;
        const w0x = restGradW[wb], w0y = restGradW[wb + 1];
        const w1x = restGradW[wb + 2], w1y = restGradW[wb + 3];
        const w2x = restGradW[wb + 4], w2y = restGradW[wb + 5];

        const p0x = vec[2 * i0], p0y = vec[2 * i0 + 1];
        const p1x = vec[2 * i1], p1y = vec[2 * i1 + 1];
        const p2x = vec[2 * i2], p2y = vec[2 * i2 + 1];

        // J(p) = sum p_k w_k^T
        const j00 = p0x * w0x + p1x * w1x + p2x * w2x;
        const j01 = p0x * w0y + p1x * w1y + p2x * w2y;
        const j10 = p0y * w0x + p1y * w1x + p2y * w2x;
        const j11 = p0y * w0y + p1y * w1y + p2y * w2y;

        // Q = (area * W^2) @ J(p)
        const tb = 4 * t;
        const a00 = W2[tb], a01 = W2[tb + 1], a11 = W2[tb + 3];
        const q00 = a00 * j00 + a01 * j10;
        const q01 = a00 * j01 + a01 * j11;
        const q10 = a01 * j00 + a11 * j10;
        const q11 = a01 * j01 + a11 * j11;

        out[2 * i0] += q00 * w0x + q01 * w0y;
        out[2 * i0 + 1] += q10 * w0x + q11 * w0y;
        out[2 * i1] += q00 * w1x + q01 * w1y;
        out[2 * i1 + 1] += q10 * w1x + q11 * w1y;
        out[2 * i2] += q00 * w2x + q01 * w2y;
        out[2 * i2 + 1] += q10 * w2x + q11 * w2y;
      }
      for (let i = 0; i < N; i++) {
        if ((pinV0 && i === 0) || (this.pinBoundary && isBoundary[i])) {
          out[2 * i] = 0; out[2 * i + 1] = 0;
        } else {
          out[2 * i] += 1e-10 * vec[2 * i];
          out[2 * i + 1] += 1e-10 * vec[2 * i + 1];
        }
      }
    };

    applyPrecond(r, z);
    p.set(z);
    let rz = dot2N(r, z);
    const rhsNorm2 = dot2N(rhs, rhs);
    const tol2 = 1e-10 * Math.max(rhsNorm2, 1e-30);
    const pcgMax = Math.min(350, Math.max(120, Math.round(Math.sqrt(N) * 4)));

    for (let it = 0; it < pcgMax; it++) {
      applyK(p, Kp);
      const pKp = dot2N(p, Kp);
      if (pKp <= 1e-30 || !Number.isFinite(pKp)) break;
      const alpha = rz / pKp;
      let rNorm2 = 0;
      for (let i = 0; i < 2 * N; i++) {
        dU[i] += alpha * p[i];
        r[i] -= alpha * Kp[i];
        rNorm2 += r[i] * r[i];
      }
      if (rNorm2 <= tol2) break;
      applyPrecond(r, z);
      const rzNew = dot2N(r, z);
      const beta = rzNew / Math.max(rz, 1e-30);
      for (let i = 0; i < 2 * N; i++) p[i] = z[i] + beta * p[i];
      rz = rzNew;
    }

    // Center free-boundary step
    if (!this.pinBoundary) {
      let sx = 0, sy = 0;
      for (let i = 0; i < N; i++) { sx += dU[2 * i]; sy += dU[2 * i + 1]; }
      sx /= N; sy /= N;
      for (let i = 0; i < N; i++) { dU[2 * i] -= sx; dU[2 * i + 1] -= sy; }
    }

    let gDotD = dot2N(g, dU);
    if (!Number.isFinite(gDotD) || gDotD >= 0) {
      const gNorm = Math.max(Math.sqrt(dot2N(g, g)), 1.0);
      for (let i = 0; i < 2 * N; i++) dU[i] = -g[i] / gNorm;
      gDotD = dot2N(g, dU);
    }

    // 3. Exact flip-preventing CCD step cap + Armijo backtracking line search
    let t = globalMaxSafeTime(U, dU, F, 0.9, 1e-10);
    if (this.useBoundaryRepulsion && t > 0) {
      const cap = new Float64Array(2 * N);
      for (let i = 0; i < 2 * N; i++) cap[i] = t * dU[i];
      const safe = globalBijectiveTruncate(U, cap, this.mesh, true, this.rC * 1.2).dU;
      let maxDiff = 0;
      for (let i = 0; i < 2 * N; i++) {
        const df = Math.abs(safe[i] - cap[i]);
        if (df > maxDiff) maxDiff = df;
      }
      if (maxDiff > 1e-12) {
        const ratio = Math.sqrt(dot2N(safe, safe)) / (Math.sqrt(dot2N(dU, dU)) + 1e-30);
        t = Math.min(t, Math.max(1e-6, ratio));
      }
    }

    const e0 = this.ev.energy;
    const Ucand = new Float64Array(2 * N);
    for (let ls = 0; ls < 25; ls++) {
      for (let i = 0; i < 2 * N; i++) Ucand[i] = U[i] + t * dU[i];
      if (countFlippedTriangles(Ucand, F) === 0) {
        if (!this.useBoundaryRepulsion || countBoundaryIntersections(Ucand, this.mesh.boundaryEdges) === 0) {
          const evCand = this._eval(Ucand, epsCur, false);
          if (Number.isFinite(evCand.energy) && evCand.energy <= e0 + 1e-4 * t * gDotD) {
            this.U = Ucand;
            this.ev = evCand;
            if (evCand.energy < this.eBest) this.eBest = evCand.energy;
            break;
          }
        }
      }
      t *= 0.5;
    }
    this.iter++;
  }

  async stepAsync(gpuEngine = null) {
    const t0 = performance.now();
    const N = this.mesh.numVertices;
    const epsCur = untangleEpsAt(this.iter, this.maxIters);

    if (this.method === 'lbfgs') {
      this._stepLBFGS(epsCur);
    } else if (this.method === 'slim') {
      this._stepSLIM(epsCur);
    } else {
      let dUProp, sCur = 1.0, sEffCur = 1.0, vecCur = null;
      if (this.method === 'neural' && this.model) {
        if (gpuEngine && gpuEngine.meshGPU) {
          const inp = this.model.prepareGPUInputs(this.mesh, this.ev, this.state, this.pinBoundary);
          const res = await gpuEngine.forwardVCycle(inp);
          dUProp = res.dU;
          sCur = res.sCur;
          sEffCur = sCur * inp.Swhite;
          vecCur = inp.tildeP64;
        } else {
          const prop = this.model.stepProposal(this.mesh, this.ev, this.state, this.pinBoundary);
          dUProp = prop.dU; sCur = prop.sCur; sEffCur = prop.sEffCur; vecCur = prop.vecCur;
        }
      } else {
        dUProp = new Float64Array(this.ev.localStep);
        if (!this.pinBoundary) {
          let sx = 0, sy = 0;
          for (let i = 0; i < N; i++) { sx += dUProp[2 * i]; sy += dUProp[2 * i + 1]; }
          sx /= N; sy /= N;
          for (let i = 0; i < N; i++) { dUProp[2 * i] -= sx; dUProp[2 * i + 1] -= sy; }
        }
      }

      let dUAct = this._truncate(this.U, dUProp);
      let Ucand = new Float64Array(2 * N);
      for (let i = 0; i < 2 * N; i++) Ucand[i] = this.U[i] + dUAct[i];

      let allFinite = true;
      for (let i = 0; i < 2 * N; i++) { if (!Number.isFinite(Ucand[i])) { allFinite = false; break; } }
      let evCand = allFinite ? this._eval(Ucand, epsCur, true) : null;
      const eCur = this.ev.energy;
      let eCand = evCand ? evCand.energy : Infinity;
      const tolMult = this.energyType === 'untangle' ? 1.5 : 1.05;

      if (!Number.isFinite(eCand) || (eCand > tolMult * eCur && eCand > tolMult * this.eBest)) {
        this.safeguardTriggers++;
        let accepted = false;
        for (let j = 1; j <= 4; j++) {
          const sc = Math.pow(0.5, j);
          const scaled = new Float64Array(2 * N);
          for (let i = 0; i < 2 * N; i++) scaled[i] = sc * dUAct[i];
          const dUTry = this._truncate(this.U, scaled);
          const UTry = new Float64Array(2 * N);
          let ok = true;
          for (let i = 0; i < 2 * N; i++) {
            UTry[i] = this.U[i] + dUTry[i];
            if (!Number.isFinite(UTry[i])) ok = false;
          }
          if (!ok) continue;
          const evTry = this._eval(UTry, epsCur, true);
          if (Number.isFinite(evTry.energy) && evTry.energy <= 1.02 * eCur) {
            dUAct = dUTry; Ucand = UTry; evCand = evTry; eCand = evTry.energy;
            accepted = true;
            break;
          }
        }
        if (!accepted && this.ev.localStep) {
          const fbScale = this.energyType === 'untangle' ? 0.3 : 0.5;
          const fb = new Float64Array(2 * N);
          for (let i = 0; i < 2 * N; i++) fb[i] = fbScale * this.ev.localStep[i];
          if (!this.pinBoundary) {
            let sx = 0, sy = 0;
            for (let i = 0; i < N; i++) { sx += fb[2 * i]; sy += fb[2 * i + 1]; }
            sx /= N; sy /= N;
            for (let i = 0; i < N; i++) { fb[2 * i] -= sx; fb[2 * i + 1] -= sy; }
          }
          const dUFb = this._truncate(this.U, fb);
          const UFb = new Float64Array(2 * N);
          let ok = true;
          for (let i = 0; i < 2 * N; i++) {
            UFb[i] = this.U[i] + dUFb[i];
            if (!Number.isFinite(UFb[i])) ok = false;
          }
          if (ok) {
            const evFb = this._eval(UFb, epsCur, true);
            if (Number.isFinite(evFb.energy) && evFb.energy < eCand) {
              dUAct = dUFb; Ucand = UFb; evCand = evFb; eCand = evFb.energy;
            }
          }
        }
      }

      if (evCand && Number.isFinite(eCand)) {
        this.U = Ucand;
        if (this.state && vecCur) {
          const rmsProp = rms2d(dUProp);
          const rmsAct = rms2d(dUAct);
          const ratio = rmsProp > 1e-12 ? Math.max(0.1, Math.min(1.0, rmsAct / rmsProp)) : 1.0;
          this.state.s = Math.max(0.04, Math.min(20.0, sCur * ratio));
          this.state.sEff = Math.max(1e-12, sEffCur * ratio);
          this.state.lastTruncRatio = ratio;
          if (this.state.vecHist.length > 0) {
            this.state.vecHist.pop();
            this.state.vecHist.unshift(vecCur);
            this.state.duHist.pop();
            this.state.duHist.unshift(dUAct);
          }
        }
        this.iter++;
        const epsNext = untangleEpsAt(this.iter, this.maxIters);
        this.ev = (this.energyType === 'untangle' && epsNext !== epsCur)
          ? this._eval(this.U, epsNext, true)
          : evCand;
        if (eCand < this.eBest) this.eBest = eCand;
      }
    }

    const dtMs = performance.now() - t0;
    const pureSD = this.energyType === 'sd' && this.useBoundaryRepulsion
      ? evaluateMeshEnergy(this.U, this.mesh, 'sd', false).energy
      : this.ev.energy;
    const numCross = countBoundaryIntersections(this.U, this.mesh.boundaryEdges);

    return {
      iter: this.iter,
      energy: this.ev.energy,
      pureEnergy: pureSD,
      numFlipped: this.ev.numFlipped,
      numCrossings: numCross,
      minDet: this.ev.minDet,
      safeguardTriggers: this.safeguardTriggers,
      dtMs,
    };
  }

  step() {
    const t0 = performance.now();
    const N = this.mesh.numVertices;
    const epsCur = untangleEpsAt(this.iter, this.maxIters);

    if (this.method === 'lbfgs') {
      this._stepLBFGS(epsCur);
    } else if (this.method === 'slim') {
      this._stepSLIM(epsCur);
    } else {
      let dUProp, sCur = 1.0, sEffCur = 1.0, vecCur = null;
      if (this.method === 'neural' && this.model) {
        const prop = this.model.stepProposal(this.mesh, this.ev, this.state, this.pinBoundary);
        dUProp = prop.dU; sCur = prop.sCur; sEffCur = prop.sEffCur; vecCur = prop.vecCur;
      } else {
        dUProp = new Float64Array(this.ev.localStep);
        if (!this.pinBoundary) {
          let sx = 0, sy = 0;
          for (let i = 0; i < N; i++) { sx += dUProp[2 * i]; sy += dUProp[2 * i + 1]; }
          sx /= N; sy /= N;
          for (let i = 0; i < N; i++) { dUProp[2 * i] -= sx; dUProp[2 * i + 1] -= sy; }
        }
      }

      let dUAct = this._truncate(this.U, dUProp);
      let Ucand = new Float64Array(2 * N);
      for (let i = 0; i < 2 * N; i++) Ucand[i] = this.U[i] + dUAct[i];

      let allFinite = true;
      for (let i = 0; i < 2 * N; i++) { if (!Number.isFinite(Ucand[i])) { allFinite = false; break; } }
      let evCand = allFinite ? this._eval(Ucand, epsCur, true) : null;
      const eCur = this.ev.energy;
      let eCand = evCand ? evCand.energy : Infinity;
      const tolMult = this.energyType === 'untangle' ? 1.5 : 1.05;

      if (!Number.isFinite(eCand) || (eCand > tolMult * eCur && eCand > tolMult * this.eBest)) {
        this.safeguardTriggers++;
        let accepted = false;
        for (let j = 1; j <= 4; j++) {
          const sc = Math.pow(0.5, j);
          const scaled = new Float64Array(2 * N);
          for (let i = 0; i < 2 * N; i++) scaled[i] = sc * dUAct[i];
          const dUTry = this._truncate(this.U, scaled);
          const UTry = new Float64Array(2 * N);
          let ok = true;
          for (let i = 0; i < 2 * N; i++) {
            UTry[i] = this.U[i] + dUTry[i];
            if (!Number.isFinite(UTry[i])) ok = false;
          }
          if (!ok) continue;
          const evTry = this._eval(UTry, epsCur, true);
          if (Number.isFinite(evTry.energy) && evTry.energy <= 1.02 * eCur) {
            dUAct = dUTry; Ucand = UTry; evCand = evTry; eCand = evTry.energy;
            accepted = true;
            break;
          }
        }
        if (!accepted && this.ev.localStep) {
          const fbScale = this.energyType === 'untangle' ? 0.3 : 0.5;
          const fb = new Float64Array(2 * N);
          for (let i = 0; i < 2 * N; i++) fb[i] = fbScale * this.ev.localStep[i];
          if (!this.pinBoundary) {
            let sx = 0, sy = 0;
            for (let i = 0; i < N; i++) { sx += fb[2 * i]; sy += fb[2 * i + 1]; }
            sx /= N; sy /= N;
            for (let i = 0; i < N; i++) { fb[2 * i] -= sx; fb[2 * i + 1] -= sy; }
          }
          const dUFb = this._truncate(this.U, fb);
          const UFb = new Float64Array(2 * N);
          let ok = true;
          for (let i = 0; i < 2 * N; i++) {
            UFb[i] = this.U[i] + dUFb[i];
            if (!Number.isFinite(UFb[i])) ok = false;
          }
          if (ok) {
            const evFb = this._eval(UFb, epsCur, true);
            if (Number.isFinite(evFb.energy) && evFb.energy < eCand) {
              dUAct = dUFb; Ucand = UFb; evCand = evFb; eCand = evFb.energy;
            }
          }
        }
      }

      if (evCand && Number.isFinite(eCand)) {
        this.U = Ucand;
        if (this.state && vecCur) {
          const rmsProp = rms2d(dUProp);
          const rmsAct = rms2d(dUAct);
          const ratio = rmsProp > 1e-12 ? Math.max(0.1, Math.min(1.0, rmsAct / rmsProp)) : 1.0;
          this.state.s = Math.max(0.04, Math.min(20.0, sCur * ratio));
          this.state.sEff = Math.max(1e-12, sEffCur * ratio);
          this.state.lastTruncRatio = ratio;
          if (this.state.vecHist.length > 0) {
            this.state.vecHist.pop();
            this.state.vecHist.unshift(vecCur);
            this.state.duHist.pop();
            this.state.duHist.unshift(dUAct);
          }
        }
        this.iter++;
        const epsNext = untangleEpsAt(this.iter, this.maxIters);
        this.ev = (this.energyType === 'untangle' && epsNext !== epsCur)
          ? this._eval(this.U, epsNext, true)
          : evCand;
        if (eCand < this.eBest) this.eBest = eCand;
      }
    }

    const dtMs = performance.now() - t0;
    const pureSD = this.energyType === 'sd' && this.useBoundaryRepulsion
      ? evaluateMeshEnergy(this.U, this.mesh, 'sd', false).energy
      : this.ev.energy;
    const numCross = countBoundaryIntersections(this.U, this.mesh.boundaryEdges);

    return {
      iter: this.iter,
      energy: this.ev.energy,
      pureEnergy: pureSD,
      numFlipped: this.ev.numFlipped,
      numCrossings: numCross,
      minDet: this.ev.minDet,
      safeguardTriggers: this.safeguardTriggers,
      dtMs,
    };
  }
}

export function exportParameterizedOBJ(mesh, U) {
  const { V, F, numVertices: N, numFaces: M } = mesh;
  // Normalize UVs into [0, 1]^2 for standard DCC compatibility while preserving aspect ratio
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < N; i++) {
    const u = U[2 * i], v = U[2 * i + 1];
    if (u < minU) minU = u; if (u > maxU) maxU = u;
    if (v < minV) minV = v; if (v > maxV) maxV = v;
  }
  const span = Math.max(maxU - minU, maxV - minV, 1e-12);
  const lines = [`# Parameterized by Neural Parameterization (https://zlyfunction.github.io/param_demo/)\n`];
  for (let i = 0; i < N; i++) {
    lines.push(`v ${V[3 * i].toFixed(6)} ${V[3 * i + 1].toFixed(6)} ${V[3 * i + 2].toFixed(6)}\n`);
  }
  for (let i = 0; i < N; i++) {
    const u = (U[2 * i] - minU) / span;
    const v = (U[2 * i + 1] - minV) / span;
    lines.push(`vt ${u.toFixed(6)} ${v.toFixed(6)}\n`);
  }
  for (let t = 0; t < M; t++) {
    const a = F[3 * t] + 1, b = F[3 * t + 1] + 1, c = F[3 * t + 2] + 1;
    lines.push(`f ${a}/${a} ${b}/${b} ${c}/${c}\n`);
  }
  return lines.join('');
}
