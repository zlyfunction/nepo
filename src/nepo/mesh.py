"""Mesh representation, procedural datasets, Tutte embedding, and topological coarsening."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch


@dataclass
class CoarseLevel:
    """One coarsening transition level from fine graph l to coarse graph l+1."""

    cluster_id: torch.Tensor       # (N_fine,) int64 in [0, num_coarse)
    num_coarse: int
    cluster_counts: torch.Tensor   # (num_coarse, 1) float32
    cum_counts: torch.Tensor       # (num_coarse, 1) total level-0 fine vertices in supernode
    edge_src: torch.Tensor         # (2 * E_coarse,) int64
    edge_dst: torch.Tensor         # (2 * E_coarse,) int64
    deg_inv: torch.Tensor          # (num_coarse, 1) float32
    fine_to_cluster: torch.Tensor  # (N_0,) int64 mapping level-0 vertex -> coarse cluster at this level
    gal_dst_cluster: torch.Tensor  # (E_seam,) int64 seam target cluster ids
    gal_src_flat: torch.Tensor     # (E_seam,) int64 flat corner indices (face * 3 + corner)
    has_boundary: torch.Tensor     # (num_coarse,) bool whether cluster contains any level-0 boundary vertex


@dataclass
class DiskMesh:
    """Topological disk triangle mesh with precomputed rest geometry and graph hierarchy."""

    name: str
    V: torch.Tensor                 # (N, 3) float32/float64
    F: torch.Tensor                 # (M, 3) int64
    rest_area: torch.Tensor         # (M,) total surface area normalized to 1.0
    rest_grad_w: torch.Tensor       # (M, 3, 2) such that J_T = sum_k u_k w_{T,k}^T
    rest_inv: torch.Tensor          # (M, 2, 2) D_m^{-1}
    edge_src: torch.Tensor          # (2 * E,) int64 directed edges for message passing
    edge_dst: torch.Tensor          # (2 * E,) int64
    deg_inv: torch.Tensor           # (N, 1) inverse vertex degree
    boundary_loop: torch.Tensor     # (B,) ordered boundary vertex indices
    boundary_edges: torch.Tensor    # (B, 2) directed boundary edges (a, b)
    is_boundary: torch.Tensor       # (N,) bool mask
    coarse_levels: list[CoarseLevel] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def num_vertices(self) -> int:
        return int(self.V.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.F.shape[0])

    @property
    def device(self) -> torch.device:
        return self.V.device

    @property
    def dtype(self) -> torch.dtype:
        return self.V.dtype

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "DiskMesh":
        """Move tensors to target device (and optionally floating dtype)."""
        dev = torch.device(device)
        flt = dtype if dtype is not None else self.V.dtype
        if dev.type == "mps" and flt == torch.float64:
            flt = torch.float32

        def _mv(t: torch.Tensor) -> torch.Tensor:
            if dev.type == "mps":
                return t.to(dtype=flt).to(device=dev)
            return t.to(device=dev).to(dtype=flt)

        coarse = [
            CoarseLevel(
                cluster_id=lvl.cluster_id.to(dev),
                num_coarse=lvl.num_coarse,
                cluster_counts=_mv(lvl.cluster_counts),
                cum_counts=_mv(lvl.cum_counts),
                edge_src=lvl.edge_src.to(dev),
                edge_dst=lvl.edge_dst.to(dev),
                deg_inv=_mv(lvl.deg_inv),
                fine_to_cluster=lvl.fine_to_cluster.to(dev),
                gal_dst_cluster=lvl.gal_dst_cluster.to(dev),
                gal_src_flat=lvl.gal_src_flat.to(dev),
                has_boundary=lvl.has_boundary.to(dev),
            )
            for lvl in self.coarse_levels
        ]
        return DiskMesh(
            name=self.name,
            V=_mv(self.V),
            F=self.F.to(dev),
            rest_area=_mv(self.rest_area),
            rest_grad_w=_mv(self.rest_grad_w),
            rest_inv=_mv(self.rest_inv),
            edge_src=self.edge_src.to(dev),
            edge_dst=self.edge_dst.to(dev),
            deg_inv=_mv(self.deg_inv),
            boundary_loop=self.boundary_loop.to(dev),
            boundary_edges=self.boundary_edges.to(dev),
            is_boundary=self.is_boundary.to(dev),
            coarse_levels=coarse,
            extra=dict(self.extra),
        )


def _directed_edges_from_undirected(undir_edges: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric directed edge list and inverse node degrees."""
    if undir_edges.shape[0] == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.ones((num_nodes, 1), dtype=np.float64),
        )
    src = np.concatenate([undir_edges[:, 0], undir_edges[:, 1]])
    dst = np.concatenate([undir_edges[:, 1], undir_edges[:, 0]])
    deg = np.bincount(dst, minlength=num_nodes).astype(np.float64)
    deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)[:, None]
    return src.astype(np.int64), dst.astype(np.int64), deg_inv


def _coarsen_graph_once(num_nodes: int, undir_edges: np.ndarray, seed: int = 0) -> tuple[np.ndarray, int, np.ndarray]:
    """Fast vectorized MIS-1 1-ring patch coarsening (~5x-6x reduction on 2D meshes)."""
    if num_nodes <= 8 or undir_edges.shape[0] == 0:
        return np.arange(num_nodes, dtype=np.int64), num_nodes, undir_edges

    rng = np.random.default_rng(seed)
    prio = rng.permutation(num_nodes).astype(np.int64)
    src = np.concatenate([undir_edges[:, 0], undir_edges[:, 1]])
    dst = np.concatenate([undir_edges[:, 1], undir_edges[:, 0]])

    # A node is a cluster center if its priority is strictly smaller than all neighbors
    min_nbr_prio = np.full(num_nodes, num_nodes + 1, dtype=np.int64)
    np.minimum.at(min_nbr_prio, src, prio[dst])
    center_nodes = np.where(prio < min_nbr_prio)[0]

    cluster = np.full(num_nodes, -1, dtype=np.int64)
    cluster[center_nodes] = np.arange(center_nodes.size, dtype=np.int64)

    # Attach non-centers to an adjacent cluster (up to 2 hops)
    for _ in range(2):
        nbr_c = cluster[dst]
        valid = (cluster[src] < 0) & (nbr_c >= 0)
        if not np.any(valid):
            break
        best = np.full(num_nodes, num_nodes + 1, dtype=np.int64)
        np.minimum.at(best, src[valid], nbr_c[valid])
        assign = best < (num_nodes + 1)
        cluster[assign] = best[assign]

    rem = np.where(cluster < 0)[0]
    num_c = int(center_nodes.size)
    if rem.size > 0:
        cluster[rem] = np.arange(num_c, num_c + rem.size, dtype=np.int64)
        num_c += int(rem.size)

    cu = cluster[undir_edges[:, 0]]
    cv = cluster[undir_edges[:, 1]]
    keep = cu != cv
    if not np.any(keep):
        return cluster, num_c, np.zeros((0, 2), dtype=np.int64)
    ce = np.stack([np.minimum(cu[keep], cv[keep]), np.maximum(cu[keep], cv[keep])], axis=1)
    ce = np.unique(ce, axis=0)
    return cluster, num_c, ce


def build_graph_hierarchy(
    num_nodes: int,
    undir_edges: np.ndarray,
    F: np.ndarray | None = None,
    is_boundary: np.ndarray | None = None,
    max_levels: int = 5,
    min_nodes: int = 6,
    seed: int = 0,
) -> list[CoarseLevel]:
    """Construct a multi-level topological cluster hierarchy (~5x-6x reduction per level)."""
    levels: list[CoarseLevel] = []
    cur_n = num_nodes
    cur_edges = undir_edges
    cur_cum = np.ones(num_nodes, dtype=np.float64)
    fine_to_c = np.arange(num_nodes, dtype=np.int64)
    face_idx = np.arange(F.shape[0], dtype=np.int64) if F is not None else np.zeros(0, dtype=np.int64)
    for lvl in range(max_levels):
        if cur_n <= min_nodes or cur_edges.shape[0] == 0:
            break
        cid, next_n, next_edges = _coarsen_graph_once(cur_n, cur_edges, seed=seed + 101 * lvl)
        if next_n >= int(0.85 * cur_n):
            break
        fine_to_c = cid[fine_to_c]
        counts = np.bincount(cid, minlength=next_n).astype(np.float64)[:, None]
        counts = np.maximum(counts, 1.0)
        next_cum = np.bincount(cid, weights=cur_cum, minlength=next_n).astype(np.float64)[:, None]
        next_cum = np.maximum(next_cum, 1.0)
        src, dst, deg_inv = _directed_edges_from_undirected(next_edges, next_n)

        if F is not None and F.shape[0] > 0:
            c0 = fine_to_c[F[:, 0]]
            c1 = fine_to_c[F[:, 1]]
            c2 = fine_to_c[F[:, 2]]
            same01 = c0 == c1
            same12 = c1 == c2
            same02 = c0 == c2
            all_same = same01 & same12
            m01 = same01 & (~all_same)
            m12 = same12 & (~all_same)
            m02 = same02 & (~all_same)
            mall = (~same01) & (~same12) & (~same02)
            gal_dst = np.concatenate(
                [c0[m01], c2[m01], c1[m12], c0[m12], c0[m02], c1[m02], c0[mall], c1[mall], c2[mall]]
            ).astype(np.int64)
            gal_src_flat = np.concatenate(
                [
                    face_idx[m01] * 3 + 2,
                    face_idx[m01] * 3 + 2,
                    face_idx[m12] * 3 + 0,
                    face_idx[m12] * 3 + 0,
                    face_idx[m02] * 3 + 1,
                    face_idx[m02] * 3 + 1,
                    face_idx[mall] * 3 + 0,
                    face_idx[mall] * 3 + 1,
                    face_idx[mall] * 3 + 2,
                ]
            ).astype(np.int64)
        else:
            gal_dst = np.zeros(0, dtype=np.int64)
            gal_src_flat = np.zeros(0, dtype=np.int64)

        if is_boundary is not None:
            has_bnd = np.bincount(fine_to_c, weights=is_boundary.astype(np.int64), minlength=next_n) > 0
        else:
            has_bnd = np.zeros(next_n, dtype=bool)

        levels.append(
            CoarseLevel(
                cluster_id=torch.from_numpy(cid),
                num_coarse=next_n,
                cluster_counts=torch.from_numpy(counts.astype(np.float32)),
                cum_counts=torch.from_numpy(next_cum.astype(np.float32)),
                edge_src=torch.from_numpy(src),
                edge_dst=torch.from_numpy(dst),
                deg_inv=torch.from_numpy(deg_inv.astype(np.float32)),
                fine_to_cluster=torch.from_numpy(fine_to_c.copy()),
                gal_dst_cluster=torch.from_numpy(gal_dst),
                gal_src_flat=torch.from_numpy(gal_src_flat),
                has_boundary=torch.from_numpy(has_bnd),
            )
        )
        cur_n = next_n
        cur_edges = next_edges
        cur_cum = next_cum[:, 0]
    return levels


def extract_boundary_and_edges(F: np.ndarray, num_vertices: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract undirected edges, ordered boundary vertex loop, and boundary edges for a disk mesh."""
    he0 = F[:, [0, 1]]
    he1 = F[:, [1, 2]]
    he2 = F[:, [2, 0]]
    half_edges = np.vstack([he0, he1, he2])

    # Canonical undirected edges
    undir = np.sort(half_edges, axis=1)
    undir_edges, counts = np.unique(undir, axis=0, return_counts=True)

    # Boundary half-edges belong to canonical undirected edges with count == 1
    he_canon = np.sort(half_edges, axis=1)
    # Encode pair as 64-bit key for O(E log E) lookup
    scale = int(num_vertices) + 1
    undir_key = undir_edges[:, 0].astype(np.int64) * scale + undir_edges[:, 1].astype(np.int64)
    bnd_mask_u = counts == 1
    if not np.any(bnd_mask_u):
        raise ValueError("Mesh has no boundary; expected a topological disk.")
    bnd_keys = undir_key[bnd_mask_u]

    he_key = he_canon[:, 0].astype(np.int64) * scale + he_canon[:, 1].astype(np.int64)
    idx = np.searchsorted(bnd_keys, he_key)
    in_bnd = (idx < bnd_keys.shape[0]) & (bnd_keys[np.minimum(idx, max(bnd_keys.shape[0] - 1, 0))] == he_key)
    bnd_he = half_edges[in_bnd]

    if bnd_he.shape[0] == 0:
        raise ValueError("Mesh has no boundary; expected a topological disk.")

    # Verify Euler characteristic chi = V - E + F == 1
    chi = num_vertices - undir_edges.shape[0] + F.shape[0]
    if chi != 1:
        raise ValueError(f"Mesh is not a topological disk: Euler characteristic V-E+F = {chi} (expected 1).")

    # Trace ordered single boundary loop
    nxt: dict[int, int] = {}
    for a, b in bnd_he:
        ia, ib = int(a), int(b)
        if ia in nxt:
            raise ValueError(f"Non-manifold boundary vertex {ia}.")
        nxt[ia] = ib

    start = int(bnd_he[0, 0])
    loop = [start]
    cur = nxt[start]
    while cur != start:
        loop.append(cur)
        if cur not in nxt:
            raise ValueError("Broken boundary loop.")
        cur = nxt[cur]
        if len(loop) > len(nxt) + 1:
            raise ValueError("Invalid boundary topology.")

    if len(loop) != bnd_he.shape[0]:
        raise ValueError(
            f"Mesh has multiple boundary components (traced {len(loop)} of {bnd_he.shape[0]} boundary edges)."
        )

    loop_arr = np.asarray(loop, dtype=np.int64)
    bnd_edges = np.stack([loop_arr, np.roll(loop_arr, -1)], axis=1)
    return undir_edges, loop_arr, bnd_edges


def build_disk_mesh(
    V: np.ndarray,
    F: np.ndarray,
    name: str = "disk",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    coarsen_levels: int = 5,
    extra: dict[str, object] | None = None,
) -> DiskMesh:
    """Construct a DiskMesh with normalized surface area (sum = 1.0) and precomputed rest operators."""
    V64 = np.asarray(V, dtype=np.float64).copy()
    F64 = np.asarray(F, dtype=np.int64).copy()
    if V64.ndim != 2 or V64.shape[1] != 3:
        raise ValueError(f"Expected V shape (N, 3), got {V64.shape}.")
    if F64.ndim != 2 or F64.shape[1] != 3:
        raise ValueError(f"Expected F shape (M, 3), got {F64.shape}.")

    # Center and normalize total 3D surface area to 1.0
    V64 -= V64.mean(axis=0, keepdims=True)
    e1 = V64[F64[:, 1]] - V64[F64[:, 0]]
    e2 = V64[F64[:, 2]] - V64[F64[:, 0]]
    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if not np.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("Mesh has zero or non-finite total surface area.")
    V64 /= np.sqrt(total_area)

    # Recompute exact local orthonormal rest frame per triangle
    e1 = V64[F64[:, 1]] - V64[F64[:, 0]]
    e2 = V64[F64[:, 2]] - V64[F64[:, 0]]
    a = np.linalg.norm(e1, axis=1)
    if np.any(a <= 1e-12):
        raise ValueError("Degenerate rest edge length in mesh.")
    t1 = e1 / a[:, None]
    b = np.sum(e2 * t1, axis=1)
    e2_perp = e2 - b[:, None] * t1
    c = np.linalg.norm(e2_perp, axis=1)
    if np.any(c <= 1e-12):
        raise ValueError("Degenerate triangle area in mesh.")
    rest_area = 0.5 * a * c

    # D_m = [[a, b], [0, c]], D_m^{-1} = [[1/a, -b/(a*c)], [0, 1/c]]
    inv_a = 1.0 / a
    inv_c = 1.0 / c
    neg_b_ac = -b / (a * c)

    rest_inv = np.zeros((F64.shape[0], 2, 2), dtype=np.float64)
    rest_inv[:, 0, 0] = inv_a
    rest_inv[:, 0, 1] = neg_b_ac
    rest_inv[:, 1, 1] = inv_c

    # J_T = u_0 w_0^T + u_1 w_1^T + u_2 w_2^T
    w1 = np.stack([inv_a, neg_b_ac], axis=1)
    w2 = np.stack([np.zeros_like(inv_c), inv_c], axis=1)
    w0 = -(w1 + w2)
    rest_grad_w = np.stack([w0, w1, w2], axis=1)  # (M, 3, 2)

    n_verts = V64.shape[0]
    undir_edges, bnd_loop, bnd_edges = extract_boundary_and_edges(F64, n_verts)
    src, dst, deg_inv = _directed_edges_from_undirected(undir_edges, n_verts)
    is_bnd = np.zeros(n_verts, dtype=bool)
    is_bnd[bnd_loop] = True

    coarse = build_graph_hierarchy(
        n_verts, undir_edges, F=F64, is_boundary=is_bnd, max_levels=coarsen_levels
    )

    mesh = DiskMesh(
        name=name,
        V=torch.from_numpy(V64),
        F=torch.from_numpy(F64),
        rest_area=torch.from_numpy(rest_area),
        rest_grad_w=torch.from_numpy(rest_grad_w),
        rest_inv=torch.from_numpy(rest_inv),
        edge_src=torch.from_numpy(src),
        edge_dst=torch.from_numpy(dst),
        deg_inv=torch.from_numpy(deg_inv),
        boundary_loop=torch.from_numpy(bnd_loop),
        boundary_edges=torch.from_numpy(bnd_edges),
        is_boundary=torch.from_numpy(is_bnd),
        coarse_levels=coarse,
        extra=dict(extra or {}),
    )
    return mesh.to(device=device, dtype=dtype)


def load_obj_disk(
    path: str | Path,
    name: str | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> DiskMesh:
    """Load an OBJ triangle mesh and verify it is a topological disk."""
    import trimesh

    p = Path(path)
    loaded = trimesh.load(p, process=False, maintain_order=True)
    if isinstance(loaded, trimesh.Scene):
        raise ValueError(f"Expected single mesh in {p}, got Scene.")
    V = np.asarray(loaded.vertices, dtype=np.float64)
    F = np.asarray(loaded.faces, dtype=np.int64)
    return build_disk_mesh(V, F, name=name or p.stem, device=device, dtype=dtype)


def _cut_closed_genus0_to_disk(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut a closed oriented genus-0 manifold mesh along a simple diameter edge path into a disk."""
    from collections import deque

    n_verts = int(V.shape[0])
    # Build half-edge -> (face_idx, opp_vert) map and adjacency list
    he_map: dict[tuple[int, int], tuple[int, int]] = {}
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    vert_faces: list[list[int]] = [[] for _ in range(n_verts)]
    for fi, (a, b, c) in enumerate(F):
        ia, ib, ic = int(a), int(b), int(c)
        he_map[(ia, ib)] = (fi, ic)
        he_map[(ib, ic)] = (fi, ia)
        he_map[(ic, ia)] = (fi, ib)
        vert_faces[ia].append(fi)
        vert_faces[ib].append(fi)
        vert_faces[ic].append(fi)
        adj[ia].extend([ib, ic])
        adj[ib].extend([ic, ia])
        adj[ic].extend([ia, ib])
    adj = [list(dict.fromkeys(nbrs)) for nbrs in adj]

    def _bfs(start: int) -> tuple[int, np.ndarray]:
        parent = np.full(n_verts, -1, dtype=np.int64)
        dist = np.full(n_verts, -1, dtype=np.int64)
        dist[start] = 0
        q = deque([start])
        far = start
        while q:
            u = q.popleft()
            far = u
            du = int(dist[u]) + 1
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = du
                    parent[v] = u
                    q.append(v)
        return far, parent

    v0, _ = _bfs(int(np.argmin(V[:, 1])))
    v_end, parent = _bfs(v0)
    path: list[int] = []
    cur = v_end
    while cur != -1:
        path.append(cur)
        cur = int(parent[cur])
    path.reverse()
    if len(path) < 3:
        raise ValueError("Diameter path too short to cut closed mesh.")

    # Duplicate each interior vertex p_m (1 <= m <= K-1) on the right side of p_{m-1}->p_m->p_{m+1}
    V_list = [V]
    F_new = F.copy()
    next_vid = n_verts
    for m in range(1, len(path) - 1):
        u_prev, u, u_next = path[m - 1], path[m], path[m + 1]
        # Walk CCW around u from outgoing edge (u, u_next) to (u, u_prev)
        side_a_faces: set[int] = set()
        cur_nbr = u_next
        for _ in range(len(vert_faces[u]) + 2):
            if (u, cur_nbr) not in he_map:
                break
            fi, opp = he_map[(u, cur_nbr)]
            side_a_faces.add(fi)
            if opp == u_prev:
                break
            cur_nbr = opp

        # Allocate duplicate vertex and assign it to faces NOT in side_a_faces
        new_id = next_vid
        next_vid += 1
        V_list.append(V[u : u + 1])
        for fi in vert_faces[u]:
            if fi not in side_a_faces:
                row = F_new[fi]
                row[row == u] = new_id

    V_new = np.vstack(V_list)
    return V_new, F_new


def load_or_cut_obj_to_disk(
    path: str | Path,
    name: str | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> DiskMesh:
    """Load an OBJ mesh as a topological disk, cutting closed genus-0 surfaces along a seam if needed."""
    import trimesh

    p = Path(path)
    loaded = trimesh.load(p, process=False, maintain_order=True)
    if isinstance(loaded, trimesh.Scene):
        raise ValueError(f"Expected single mesh in {p}, got Scene.")
    V = np.asarray(loaded.vertices, dtype=np.float64)
    F = np.asarray(loaded.faces, dtype=np.int64)
    try:
        return build_disk_mesh(V, F, name=name or p.stem, device=device, dtype=dtype)
    except ValueError:
        V_cut, F_cut = _cut_closed_genus0_to_disk(V, F)
        return build_disk_mesh(V_cut, F_cut, name=name or p.stem, device=device, dtype=dtype)


def tutte_embedding(
    mesh: DiskMesh,
    weight: Literal["uniform", "cotangent"] = "uniform",
    radius: float = 1.0,
) -> torch.Tensor:
    """Compute a provably flip-free Tutte disk embedding on the unit circle.

    Uses uniform weights by default (guaranteed strictly convex / flip-free for any
    3-connected disk mesh). If cotangent weights produce flipped triangles, automatically
    falls back to uniform Tutte.
    """
    V = mesh.V.detach().cpu().numpy().astype(np.float64)
    F = mesh.F.detach().cpu().numpy().astype(np.int64)
    bnd = mesh.boundary_loop.detach().cpu().numpy().astype(np.int64)
    n = V.shape[0]

    # Arc-length parameterized unit circle boundary
    bnd_pts = V[bnd]
    diffs = np.roll(bnd_pts, -1, axis=0) - bnd_pts
    seg_len = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    total = float(seg_len.sum())
    theta = 2.0 * np.pi * (cum / max(total, 1e-12))
    bnd_uv = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)

    def _solve_with_weights(use_cot: bool, sign: float = 1.0) -> np.ndarray:
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        for k in range(3):
            i = F[:, k]
            j = F[:, (k + 1) % 3]
            opp = F[:, (k + 2) % 3]
            if use_cot:
                e_a = V[i] - V[opp]
                e_b = V[j] - V[opp]
                cos_ab = np.sum(e_a * e_b, axis=1)
                sin_ab = np.linalg.norm(np.cross(e_a, e_b), axis=1)
                w = np.maximum(cos_ab / np.maximum(sin_ab, 1e-12), 1e-6)
            else:
                w = np.ones(F.shape[0], dtype=np.float64)
            rows.extend([i, j])
            cols.extend([j, i])
            vals.extend([w, w])

        R = np.concatenate(rows)
        C = np.concatenate(cols)
        W = np.concatenate(vals)
        A_off = sp.csr_matrix((W, (R, C)), shape=(n, n))
        deg = np.asarray(A_off.sum(axis=1)).ravel()
        L = sp.diags(deg) - A_off

        is_b = np.zeros(n, dtype=bool)
        is_b[bnd] = True
        interior = np.where(~is_b)[0]

        cur_bnd_uv = radius * np.stack([np.cos(sign * theta), np.sin(sign * theta)], axis=1)
        U = np.zeros((n, 2), dtype=np.float64)
        U[bnd] = cur_bnd_uv
        if interior.size > 0:
            L_ii = L[interior][:, interior].tocsc()
            L_ib = L[interior][:, bnd]
            rhs = -(L_ib @ cur_bnd_uv)
            U[interior, 0] = spla.spsolve(L_ii, rhs[:, 0])
            U[interior, 1] = spla.spsolve(L_ii, rhs[:, 1])
        return U

    def _signed_areas(U: np.ndarray) -> np.ndarray:
        d1 = U[F[:, 1]] - U[F[:, 0]]
        d2 = U[F[:, 2]] - U[F[:, 0]]
        return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])

    # Determine whether boundary loop orientation aligns with CCW or CW
    U = _solve_with_weights(weight == "cotangent", sign=1.0)
    areas = _signed_areas(U)
    sign = 1.0
    if float(areas.sum()) < 0.0:
        sign = -1.0
        U = _solve_with_weights(weight == "cotangent", sign=sign)
        areas = _signed_areas(U)
    if weight == "cotangent" and float(areas.min()) <= 1e-12:
        U = _solve_with_weights(False, sign=sign)
        areas = _signed_areas(U)
    if float(areas.min()) <= 0.0:
        raise RuntimeError("Tutte embedding produced non-positive triangle area.")

    # Rescale UV to match rest total area (sqrt(total_area) == 1/sqrt(pi) ~ 1.0) so initial det(J) ~ O(1)
    d1 = U[F[:, 1]] - U[F[:, 0]]
    d2 = U[F[:, 2]] - U[F[:, 0]]
    uv_area = float(0.5 * np.sum(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]))
    if uv_area > 0.0:
        U /= np.sqrt(uv_area)

    return torch.tensor(U, device=mesh.device, dtype=mesh.dtype)


def tangled_init(
    mesh: DiskMesh,
    mode: Literal["project", "noise", "flip_patch"] = "noise",
    strength: float = 0.25,
    seed: int = 0,
) -> torch.Tensor:
    """Create an initial UV layout containing inverted triangles for untangling benchmarks."""
    rng = np.random.default_rng(seed)
    if mode == "project":
        V = mesh.V.detach().cpu().numpy().astype(np.float64)
        U = V[:, :2].copy()
        U -= U.mean(axis=0, keepdims=True)
        return torch.tensor(U, device=mesh.device, dtype=mesh.dtype)

    U = tutte_embedding(mesh, weight="uniform").detach().cpu().numpy().astype(np.float64)
    if mode == "noise":
        is_b = mesh.is_boundary.detach().cpu().numpy()
        interior = ~is_b
        edge_len = float(np.mean(np.linalg.norm(U[mesh.F.cpu().numpy()[:, 1]] - U[mesh.F.cpu().numpy()[:, 0]], axis=1)))
        U[interior] += rng.normal(0.0, strength * max(edge_len * 3.0, 0.05), size=(int(interior.sum()), 2))
        return torch.tensor(U, device=mesh.device, dtype=mesh.dtype)
    if mode == "flip_patch":
        # Reflect an interior ball of vertices across x=0 to create a coherent folded region
        is_b = mesh.is_boundary.detach().cpu().numpy()
        mask = (~is_b) & (np.linalg.norm(U, axis=1) < 0.35)
        U[mask, 0] = -U[mask, 0]
        return torch.tensor(U, device=mesh.device, dtype=mesh.dtype)
    raise ValueError(f"Unknown tangled_init mode: {mode}")


def _triangulate_grid(nx: int, ny: int) -> np.ndarray:
    """Triangulate an (nx, ny) structured grid with alternating diagonals for isotropy."""
    idx = np.arange(nx * ny, dtype=np.int64).reshape(ny, nx)
    v00 = idx[:-1, :-1]
    v10 = idx[:-1, 1:]
    v01 = idx[1:, :-1]
    v11 = idx[1:, 1:]

    checker = ((np.arange(ny - 1)[:, None] + np.arange(nx - 1)[None, :]) % 2) == 0
    t1_even = np.stack([v00[checker], v10[checker], v11[checker]], axis=1)
    t2_even = np.stack([v00[checker], v11[checker], v01[checker]], axis=1)
    t1_odd = np.stack([v00[~checker], v10[~checker], v01[~checker]], axis=1)
    t2_odd = np.stack([v10[~checker], v11[~checker], v01[~checker]], axis=1)
    return np.vstack([t1_even, t2_even, t1_odd, t2_odd]).astype(np.int64)


MeshFamily = Literal[
    "gaussian_peaks",
    "deep_dome",
    "saddle_wave",
    "twisted_ribbon",
    "c_shape",
    "anisotropic_grid",
    "cone_spike",
    "steep_tentacle",
    "spiral_strip",
    "slit_saddle",
]


def generate_procedural_disk_mesh(
    family: MeshFamily,
    nx: int = 24,
    ny: int = 24,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> DiskMesh:
    """Generate a challenging curved 3D topological disk mesh from one of 9 families."""
    rng = np.random.default_rng(seed)

    if family == "slit_saddle":
        nr = max(8, nx // 2)
        nt = max(32, ny * 2)
        r_vals = np.linspace(0.0, 1.0, nr + 1)[1:]
        t_vals = np.linspace(-0.985 * np.pi, 0.985 * np.pi, nt)
        amp = rng.uniform(0.95, 1.35)
        pts = [[0.0, 0.0, 0.0]]
        for rv in r_vals:
            for tv in t_vals:
                pts.append([rv * np.cos(tv), rv * np.sin(tv), amp * (rv**1.2) * np.sin(3.0 * tv)])
        V = np.array(pts, dtype=np.float64)
        tris: list[list[int]] = []
        for j in range(nt - 1):
            tris.append([0, 1 + j, 1 + j + 1])
        for i in range(nr - 1):
            base0 = 1 + i * nt
            base1 = 1 + (i + 1) * nt
            for j in range(nt - 1):
                v00, v10 = base0 + j, base0 + j + 1
                v01, v11 = base1 + j, base1 + j + 1
                tris.append([v00, v11, v10])
                tris.append([v00, v01, v11])
        F = np.array(tris, dtype=np.int64)
        return build_disk_mesh(V, F, name=f"{family}_s{seed}", device=device, dtype=dtype, extra={"family": family})

    if family == "spiral_strip":
        nr = max(8, nx // 3)
        nt = max(32, ny * 2)
        r = np.linspace(0.45, 1.0, nr)
        span = rng.uniform(2.10 * np.pi, 2.25 * np.pi)
        t = np.linspace(-0.5 * span, 0.5 * span, nt)
        T, R = np.meshgrid(t, r)
        X = R * np.cos(T)
        Y = R * np.sin(T)
        Z = 0.45 * T / (2.0 * np.pi)
        V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        F = _triangulate_grid(nt, nr)
        e1 = V[F[:, 1]] - V[F[:, 0]]
        e2 = V[F[:, 2]] - V[F[:, 0]]
        if np.sum(np.cross(e1, e2)[:, 2]) < 0:
            F = F[:, [0, 2, 1]]
        return build_disk_mesh(V, F, name=f"{family}_s{seed}", device=device, dtype=dtype, extra={"family": family})

    if family == "c_shape":
        # Curved 3D C-shaped strip whose tips nearly touch in 3D/free-boundary 2D
        nr = max(8, nx // 3)
        nt = max(24, ny * 2)
        r = np.linspace(0.45, 1.0, nr)
        # Span almost full circle so arms are close; bend inward via 3D height
        span = rng.uniform(1.55 * np.pi, 1.82 * np.pi)
        t = np.linspace(-0.5 * span, 0.5 * span, nt)
        T, R = np.meshgrid(t, r)
        # Pull ends even closer together in 3D and lift in Z so flat UV tends to overlap arms
        bend = rng.uniform(0.35, 0.65)
        X = R * np.cos(T)
        Y = R * np.sin(T) * (1.0 - 0.15 * np.cos(T))
        Z = bend * (np.cos(1.5 * T) + 0.4 * (R - 0.7))
        V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        F = _triangulate_grid(nt, nr)
        # Ensure positive winding wrt +Z normal on outer arc
        e1 = V[F[:, 1]] - V[F[:, 0]]
        e2 = V[F[:, 2]] - V[F[:, 0]]
        if np.sum(np.cross(e1, e2)[:, 2]) < 0:
            F = F[:, [0, 2, 1]]
        return build_disk_mesh(V, F, name=f"{family}_s{seed}", device=device, dtype=dtype, extra={"family": family})

    # Structured grid in [-1, 1]^2
    if family == "anisotropic_grid":
        # Graded grid creating 20x-100x triangle area ratios
        s = np.linspace(-1.0, 1.0, nx)
        t = np.linspace(-1.0, 1.0, ny)
        p = rng.uniform(1.8, 2.6)
        u_vec = np.sign(s) * (np.abs(s) ** p)
        v_vec = np.sign(t) * (np.abs(t) ** p)
        X, Y = np.meshgrid(u_vec, v_vec)
        # Add mild interior jitter without flipping
        if nx > 4 and ny > 4:
            dx = np.min(np.diff(u_vec))
            dy = np.min(np.diff(v_vec))
            jx = rng.uniform(-0.15 * dx, 0.15 * dx, size=X.shape)
            jy = rng.uniform(-0.15 * dy, 0.15 * dy, size=Y.shape)
            jx[[0, -1], :] = 0.0
            jx[:, [0, -1]] = 0.0
            jy[[0, -1], :] = 0.0
            jy[:, [0, -1]] = 0.0
            X = X + jx
            Y = Y + jy
        amp = rng.uniform(0.7, 1.3)
        Z = amp * np.exp(-3.0 * (X**2 + Y**2)) + 0.35 * np.sin(2.5 * X) * np.cos(2.5 * Y)
        V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        F = _triangulate_grid(nx, ny)
        return build_disk_mesh(V, F, name=f"{family}_s{seed}", device=device, dtype=dtype, extra={"family": family})

    if family == "twisted_ribbon":
        n_len = max(20, int(nx * 1.8))
        n_wid = max(8, ny // 2)
        u = np.linspace(-1.4, 1.4, n_len)
        v = np.linspace(-0.28, 0.28, n_wid)
        U, W = np.meshgrid(u, v)
        twist = rng.uniform(0.9, 1.6) * np.pi
        angle = twist * (U / 1.4)
        bend = rng.uniform(0.4, 0.8)
        X = U
        Y = W * np.cos(angle) + bend * np.sin(1.2 * U)
        Z = W * np.sin(angle) + 0.35 * np.cos(1.8 * U)
        V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        F = _triangulate_grid(n_len, n_wid)
        return build_disk_mesh(V, F, name=f"{family}_s{seed}", device=device, dtype=dtype, extra={"family": family})

    # Circular / square-like parameter domain for peaks, domes, saddles, cones
    s = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(-1.0, 1.0, ny)
    X, Y = np.meshgrid(s, t)
    # Mild smooth domain warping for geometric variety
    aspect = rng.uniform(0.85, 1.2)
    X = X * aspect

    if family == "gaussian_peaks":
        n_peaks = int(rng.integers(1, 4))
        Z = np.zeros_like(X)
        for _ in range(n_peaks):
            cx = rng.uniform(-0.45, 0.45)
            cy = rng.uniform(-0.45, 0.45)
            amp = rng.uniform(1.1, 2.2) * rng.choice([-1.0, 1.0])
            sig = rng.uniform(0.18, 0.35)
            Z += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (sig**2))
    elif family == "deep_dome":
        r2 = np.clip((X / aspect) ** 2 + Y**2, 0.0, 2.0)
        amp = rng.uniform(1.2, 2.2)
        power = rng.uniform(0.7, 1.4)
        Z = amp * np.maximum(1.0 - 0.48 * r2, 0.0) ** power
    elif family == "saddle_wave":
        a_sad = rng.uniform(0.4, 0.9)
        b_wav = rng.uniform(0.25, 0.55)
        kx = rng.uniform(2.5, 4.5)
        ky = rng.uniform(2.5, 4.5)
        Z = a_sad * (X**2 - Y**2) + b_wav * np.sin(kx * X) * np.cos(ky * Y)
    elif family == "cone_spike":
        cx = rng.uniform(-0.25, 0.25)
        cy = rng.uniform(-0.25, 0.25)
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + 0.015**2)
        amp = rng.uniform(1.4, 2.4)
        Z = amp * np.maximum(1.1 - 0.8 * r, 0.0)
    elif family == "steep_tentacle":
        cx = rng.uniform(-0.25, 0.25)
        cy = rng.uniform(-0.25, 0.25)
        amp = rng.uniform(2.5, 4.0)
        sig = rng.uniform(0.12, 0.20)
        Z = amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (sig**2))
    else:
        raise ValueError(f"Unknown mesh family: {family}")

    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    F = _triangulate_grid(nx, ny)
    return build_disk_mesh(V, F, name=f"{family}_s{seed}", device=device, dtype=dtype, extra={"family": family})


def generate_procedural_dataset(
    num_meshes: int = 32,
    min_grid: int = 14,
    max_grid: int = 38,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> list[DiskMesh]:
    """Generate a balanced pool of diverse procedural 3D disk meshes."""
    families: list[MeshFamily] = [
        "gaussian_peaks",
        "deep_dome",
        "saddle_wave",
        "twisted_ribbon",
        "c_shape",
        "anisotropic_grid",
        "cone_spike",
        "steep_tentacle",
    ]
    rng = np.random.default_rng(seed)
    meshes: list[DiskMesh] = []
    for i in range(num_meshes):
        fam = families[i % len(families)]
        nx = int(rng.integers(min_grid, max_grid + 1))
        ny = int(rng.integers(min_grid, max_grid + 1))
        meshes.append(
            generate_procedural_disk_mesh(
                family=fam, nx=nx, ny=ny, seed=seed * 100 + i, device=device, dtype=dtype
            )
        )
    return meshes
