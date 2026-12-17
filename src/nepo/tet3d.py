"""3D Tetrahedral Volumetric Parameterization & Elasticity Engine (Apples-to-Apples Go/No-Go).

Implements four solvers on the EXACT SAME 3D Projected Newton system H_FEM^+ d = -g:
  1. PN + Accelerate (METIS) : Apple Accelerate multithreaded supernodal Cholesky w/ symbolic reuse
  2. PN-PCG (3D Jacobi)      : Pure GPU MPS 3x3 block-Jacobi preconditioner
  3. PN-PCG (3D Seam-Tet)    : Pure GPU MPS O(|T|) 3D Seam-Tetrahedron Diagonal Galerkin BPX
  4. PN-PCG (3D MAS)         : Pure GPU MPS Multilevel Additive Schwarz (Wu, Wang & Wang 2022),
                               inverting exact dense 3k x 3k (k<=8, 24x24) intra-cluster SPD blocks
                               at every hierarchy level via batched GPU Cholesky.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from nepo.utils import sync_device

_ACCEL_LIB_PATH = Path(__file__).parent / "_native" / "libaccel_chol.dylib"
_ACCEL_LIB: ctypes.CDLL | None = None


def _get_accel_lib() -> ctypes.CDLL:
    global _ACCEL_LIB
    if _ACCEL_LIB is None:
        lib = ctypes.CDLL(str(_ACCEL_LIB_PATH))
        lib.accel_chol_symbolic.argtypes = [
            ctypes.c_int32, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.accel_chol_symbolic.restype = ctypes.c_void_p
        lib.accel_chol_solve.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        lib.accel_chol_solve.restype = ctypes.c_int32
        lib.accel_chol_free.argtypes = [ctypes.c_void_p]
        _ACCEL_LIB = lib
    return _ACCEL_LIB


def _bounded_coarsen_3d(num_nodes: int, undir_edges: np.ndarray, max_cluster_size: int = 8, seed: int = 0) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Greedy capacity-bounded (<= max_cluster_size) aggregation for 3D meshes (compatible with GPU MAS!).

    Returns (cluster_id, num_coarse, local_slot_in_cluster, coarse_undir_edges).
    """
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    if undir_edges.shape[0] > 0:
        for u, v in undir_edges:
            iu, iv = int(u), int(v)
            adj[iu].append(iv)
            adj[iv].append(iu)

    rng = np.random.default_rng(seed)
    order = rng.permutation(num_nodes)
    cid = np.full(num_nodes, -1, dtype=np.int64)
    slot = np.full(num_nodes, -1, dtype=np.int64)
    c_sizes: list[int] = []

    # Pass 1: seed clusters with greedy BFS/star up to max_cluster_size
    for u in order:
        iu = int(u)
        if cid[iu] != -1:
            continue
        c = len(c_sizes)
        cid[iu] = c
        slot[iu] = 0
        cnt = 1
        for nb in adj[iu]:
            if cid[nb] == -1 and cnt < max_cluster_size:
                cid[nb] = c
                slot[nb] = cnt
                cnt += 1
        c_sizes.append(cnt)

    # Pass 2: merge singleton clusters into any neighbor cluster with spare capacity
    for iu in range(num_nodes):
        c = int(cid[iu])
        if c_sizes[c] == 1:
            for nb in adj[iu]:
                cn = int(cid[nb])
                if cn != c and c_sizes[cn] < max_cluster_size:
                    cid[iu] = cn
                    slot[iu] = c_sizes[cn]
                    c_sizes[cn] += 1
                    c_sizes[c] = 0
                    break

    # Compact cluster IDs
    used = np.unique(cid)
    remap = np.full(len(c_sizes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    cid = remap[cid]
    num_c = int(len(used))

    if undir_edges.shape[0] == 0:
        ce = np.zeros((0, 2), dtype=np.int64)
    else:
        cu = cid[undir_edges[:, 0]]
        cv = cid[undir_edges[:, 1]]
        keep = cu != cv
        if np.any(keep):
            ce = np.unique(np.sort(np.stack([cu[keep], cv[keep]], axis=1), axis=1), axis=0)
        else:
            ce = np.zeros((0, 2), dtype=np.int64)

    return cid, num_c, slot, ce


@dataclass
class TetMesh3D:
    """3D tetrahedral mesh with precomputed rest operators, Seam-Tet indices, and MAS Schwarz blocks."""

    name: str
    V_np: np.ndarray            # (N, 3) float64
    T_np: np.ndarray            # (M, 4) int64
    w_np: np.ndarray            # (M, 4, 3) float64
    vols_np: np.ndarray         # (M,) float64 (normalized sum=1)
    pin_np: np.ndarray          # (N,) bool
    device: torch.device

    T: torch.Tensor             # (M, 4)
    w: torch.Tensor             # (M, 4, 3)
    vols: torch.Tensor          # (M,)
    pin_mask: torch.Tensor      # (N,) bool
    free_f: torch.Tensor        # (N, 1) float32

    # Hierarchy (levels 0..L-1 coarsenings; k_max=8 bounded so Seam-Tet and MAS share the exact same tree!)
    levels: list[dict]          # per coarse level: num_coarse, cluster_id, local_slot, coarse_free, seam_tet_idx, seam_dst_c, seam_wc, mas_pair_tet, mas_pair_blk, mas_pair_sa, mas_pair_sb, mas_pair_wa, mas_pair_wb
    k_max: int = 8


def build_tet_mesh_3d(
    V: np.ndarray,
    T: np.ndarray,
    pin_mask: np.ndarray,
    name: str,
    device: torch.device,
    max_levels: int = 6,
    k_max: int = 8,
) -> TetMesh3D:
    """Construct TetMesh3D with exact rest shape gradients and shared k<=8 Seam-Tet + MAS hierarchy."""
    V64 = np.asarray(V, dtype=np.float64).copy()
    T64 = np.asarray(T, dtype=np.int64).copy()
    pin = np.asarray(pin_mask, dtype=bool).copy()
    N, M = V64.shape[0], T64.shape[0]

    # Fix any negatively oriented tets cleanly
    Dm = np.stack([V64[T64[:, 1]] - V64[T64[:, 0]], V64[T64[:, 2]] - V64[T64[:, 0]], V64[T64[:, 3]] - V64[T64[:, 0]]], axis=-1)
    det = np.linalg.det(Dm)
    neg = det < 0
    if np.any(neg):
        T64[neg, 1], T64[neg, 2] = T64[neg, 2].copy(), T64[neg, 1].copy()
        Dm = np.stack([V64[T64[:, 1]] - V64[T64[:, 0]], V64[T64[:, 2]] - V64[T64[:, 0]], V64[T64[:, 3]] - V64[T64[:, 0]]], axis=-1)
        det = np.linalg.det(Dm)
    vols = det / 6.0
    if not np.all(vols > 0):
        raise ValueError(f"Degenerate tet volume min={vols.min()}")
    vols = vols / vols.sum()

    Dm_inv = np.linalg.inv(Dm)  # (M, 3, 3), rows are w_1, w_2, w_3
    w0 = -Dm_inv.sum(axis=1, keepdims=True)
    w = np.concatenate([w0, Dm_inv], axis=1)  # (M, 4, 3)

    # Undirected 3D edges
    pairs6 = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    undir = np.unique(np.sort(np.concatenate([T64[:, [a, b]] for a, b in pairs6], axis=0), axis=1), axis=0)

    # Build bounded k_max=8 hierarchy + BOTH Seam-Tet indices AND exact MAS intra-block pair indices!
    levels: list[dict] = []
    cur_n = N
    cur_edges = undir
    fine_to_prev = np.arange(N, dtype=np.int64)
    cur_pin = pin.astype(np.int64)

    for lvl_idx in range(max_levels):
        if cur_n <= 16 or cur_edges.shape[0] == 0:
            break
        cid, num_c, slot, next_edges = _bounded_coarsen_3d(cur_n, cur_edges, max_cluster_size=k_max, seed=17 + 101 * lvl_idx)
        if num_c >= int(0.85 * cur_n):
            break

        fine_to_c = cid[fine_to_prev]
        # Coarse pin mask
        c_pin = np.bincount(cid, weights=cur_pin, minlength=num_c) > 0
        prev_free = (cur_pin == 0)

        # --- 1) Exact Seam-Tetrahedron weights at coarse level (lvl_idx + 1) ---
        c_tet = fine_to_c[T64]  # (M, 4)
        all_same_c = (c_tet[:, 0] == c_tet[:, 1]) & (c_tet[:, 0] == c_tet[:, 2]) & (c_tet[:, 0] == c_tet[:, 3])
        st_idx = np.where(~all_same_c)[0]
        cs = c_tet[st_idx]
        ws = w[st_idx]
        m0 = np.ones(len(st_idx), dtype=bool)
        m1 = cs[:, 1] != cs[:, 0]
        m2 = (cs[:, 2] != cs[:, 0]) & (cs[:, 2] != cs[:, 1])
        m3 = (cs[:, 3] != cs[:, 0]) & (cs[:, 3] != cs[:, 1]) & (cs[:, 3] != cs[:, 2])
        s_tets, s_dst, s_wc = [], [], []
        for sl, mk in enumerate((m0, m1, m2, m3)):
            ix = np.where(mk)[0]
            if len(ix) == 0:
                continue
            tc = cs[ix, sl]
            match = cs[ix] == tc[:, None]
            wc = np.sum(ws[ix] * match[:, :, None], axis=1)
            s_tets.append(st_idx[ix])
            s_dst.append(tc)
            s_wc.append(wc)

        # --- 2) Exact MAS Schwarz intra-block coupling pairs for level `lvl_idx` (nodes grouped by `cid` into `num_c` blocks of size <= k_max!) ---
        # Nodes of level `lvl_idx` are indexed by `fine_to_prev`. Every tet T contributes exact 3x3 block
        # H_{T}(u, v) = V_T sum_m lam_m (Q_m w_{T,u})(Q_m w_{T,v})^T whenever nodes u, v share the SAME Schwarz block cid[u] == cid[v]!
        p_tet = fine_to_prev[T64]  # (M, 4) node IDs at level `lvl_idx`
        all_same_p = (p_tet[:, 0] == p_tet[:, 1]) & (p_tet[:, 0] == p_tet[:, 2]) & (p_tet[:, 0] == p_tet[:, 3])
        active_tets = np.where(~all_same_p)[0] if lvl_idx > 0 else np.arange(M, dtype=np.int64)
        pt = p_tet[active_tets]  # (Ma, 4)
        wt = w[active_tets]      # (Ma, 4, 3)

        # Deduplicate distinct prev-level nodes per active tet -> up to 4 entries (node, wc)
        mp0 = np.ones(len(active_tets), dtype=bool)
        mp1 = pt[:, 1] != pt[:, 0]
        mp2 = (pt[:, 2] != pt[:, 0]) & (pt[:, 2] != pt[:, 1])
        mp3 = (pt[:, 3] != pt[:, 0]) & (pt[:, 3] != pt[:, 1]) & (pt[:, 3] != pt[:, 2])
        # Build fixed (Ma, 4) arrays of (node_id, blk_id, local_slot, wc, valid)
        n_a = len(active_tets)
        u_node = np.full((n_a, 4), -1, dtype=np.int64)
        u_blk = np.full((n_a, 4), -1, dtype=np.int64)
        u_slot = np.full((n_a, 4), -1, dtype=np.int64)
        u_wc = np.zeros((n_a, 4, 3), dtype=np.float64)
        u_valid = np.zeros((n_a, 4), dtype=bool)
        for sl, mk in enumerate((mp0, mp1, mp2, mp3)):
            ix = np.where(mk)[0]
            if len(ix) == 0:
                continue
            nd = pt[ix, sl]
            match = pt[ix] == nd[:, None]
            wc = np.sum(wt[ix] * match[:, :, None], axis=1)
            u_node[ix, sl] = nd
            u_blk[ix, sl] = cid[nd]
            u_slot[ix, sl] = slot[nd]
            u_wc[ix, sl] = wc
            u_valid[ix, sl] = prev_free[nd]  # exclude pinned DOFs from Schwarz blocks

        # Emit all (a, b) in {0..3}^2 with u_valid[a] & u_valid[b] & (u_blk[a] == u_blk[b])
        mas_tets, mas_blks, mas_sa, mas_sb, mas_wa, mas_wb = [], [], [], [], [], []
        for a in range(4):
            for b in range(4):
                ok = u_valid[:, a] & u_valid[:, b] & (u_blk[:, a] == u_blk[:, b])
                ix = np.where(ok)[0]
                if len(ix) == 0:
                    continue
                mas_tets.append(active_tets[ix])
                mas_blks.append(u_blk[ix, a])
                mas_sa.append(u_slot[ix, a])
                mas_sb.append(u_slot[ix, b])
                mas_wa.append(u_wc[ix, a])
                mas_wb.append(u_wc[ix, b])

        # Build fast gather map (num_c, k_max) for applying dense 24x24 Schwarz inverses on GPU!
        blk_nodes = np.full((num_c, k_max), cur_n, dtype=np.int64)  # cur_n = dummy zero-padded node
        blk_mask = np.zeros((num_c, k_max), dtype=np.float32)
        for iu in range(cur_n):
            if prev_free[iu]:
                blk_nodes[cid[iu], slot[iu]] = iu
                blk_mask[cid[iu], slot[iu]] = 1.0

        levels.append({
            "num_prev": cur_n,
            "num_coarse": num_c,
            "cluster_id": torch.from_numpy(cid).to(device),
            "local_slot": torch.from_numpy(slot).to(device),
            "coarse_free": torch.from_numpy((~c_pin).astype(np.float32)[:, None]).to(device),
            # Seam-Tet arrays (for coarse level lvl_idx + 1)
            "seam_tet_idx": torch.from_numpy(np.concatenate(s_tets).astype(np.int64)).to(device),
            "seam_dst_c": torch.from_numpy(np.concatenate(s_dst).astype(np.int64)).to(device),
            "seam_wc": torch.from_numpy(np.concatenate(s_wc, axis=0).astype(np.float32)).to(device),
            # MAS Schwarz block arrays (for level lvl_idx grouped into num_c blocks of size <= k_max)
            "mas_tet_idx": torch.from_numpy(np.concatenate(mas_tets).astype(np.int64)).to(device) if mas_tets else torch.zeros(0, dtype=torch.long, device=device),
            "mas_blk_idx": torch.from_numpy(np.concatenate(mas_blks).astype(np.int64)).to(device) if mas_blks else torch.zeros(0, dtype=torch.long, device=device),
            "mas_sa": torch.from_numpy(np.concatenate(mas_sa).astype(np.int64)).to(device) if mas_sa else torch.zeros(0, dtype=torch.long, device=device),
            "mas_sb": torch.from_numpy(np.concatenate(mas_sb).astype(np.int64)).to(device) if mas_sb else torch.zeros(0, dtype=torch.long, device=device),
            "mas_wa": torch.from_numpy(np.concatenate(mas_wa, axis=0).astype(np.float32)).to(device) if mas_wa else torch.zeros((0, 3), dtype=torch.float32, device=device),
            "mas_wb": torch.from_numpy(np.concatenate(mas_wb, axis=0).astype(np.float32)).to(device) if mas_wb else torch.zeros((0, 3), dtype=torch.float32, device=device),
            "blk_nodes": torch.from_numpy(blk_nodes).to(device),
            "blk_mask": torch.from_numpy(blk_mask).to(device),
        })

        fine_to_prev = fine_to_c
        cur_n = num_c
        cur_edges = next_edges
        cur_pin = c_pin.astype(np.int64)

    return TetMesh3D(
        name=name,
        V_np=V64,
        T_np=T64,
        w_np=w,
        vols_np=vols,
        pin_np=pin,
        device=device,
        T=torch.from_numpy(T64).to(device),
        w=torch.from_numpy(w.astype(np.float32)).to(device),
        vols=torch.from_numpy(vols.astype(np.float32)).to(device),
        pin_mask=torch.from_numpy(pin).to(device),
        free_f=torch.from_numpy((~pin).astype(np.float32)[:, None]).to(device),
        levels=levels,
        k_max=k_max,
    )


def gpu_signed_svd_3x3(J: torch.Tensor, sweeps: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-GPU batched 3x3 signed SVD via symmetric cyclic Jacobi on J^T J (zero CPU transfer)."""
    a00 = J[:, 0, 0]**2 + J[:, 1, 0]**2 + J[:, 2, 0]**2
    a11 = J[:, 0, 1]**2 + J[:, 1, 1]**2 + J[:, 2, 1]**2
    a22 = J[:, 0, 2]**2 + J[:, 1, 2]**2 + J[:, 2, 2]**2
    a01 = J[:, 0, 0]*J[:, 0, 1] + J[:, 1, 0]*J[:, 1, 1] + J[:, 2, 0]*J[:, 2, 1]
    a02 = J[:, 0, 0]*J[:, 0, 2] + J[:, 1, 0]*J[:, 1, 2] + J[:, 2, 0]*J[:, 2, 2]
    a12 = J[:, 0, 1]*J[:, 0, 2] + J[:, 1, 1]*J[:, 1, 2] + J[:, 2, 1]*J[:, 2, 2]

    M = J.shape[0]; dev = J.device; dt = J.dtype
    V = torch.eye(3, device=dev, dtype=dt).unsqueeze(0).expand(M, 3, 3).clone()
    A = torch.stack([
        torch.stack([a00, a01, a02], dim=-1),
        torch.stack([a01, a11, a12], dim=-1),
        torch.stack([a02, a12, a22], dim=-1),
    ], dim=-2)

    for _ in range(sweeps):
        for p, q in ((0, 1), (1, 2), (0, 2)):
            apq = A[:, p, q]
            app = A[:, p, p]; aqq = A[:, q, q]
            tau = (aqq - app) / torch.where(apq.abs() > 1e-24, 2.0 * apq, torch.ones_like(apq))
            t = torch.where(
                apq.abs() > 1e-24,
                torch.sign(tau + (tau == 0).to(dt)) / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                torch.zeros_like(apq),
            )
            c = torch.rsqrt(1.0 + t * t)
            s = t * c
            ap_row = A[:, p, :].clone(); aq_row = A[:, q, :].clone()
            A[:, p, :] = c[:, None] * ap_row - s[:, None] * aq_row
            A[:, q, :] = s[:, None] * ap_row + c[:, None] * aq_row
            ap_col = A[:, :, p].clone(); aq_col = A[:, :, q].clone()
            A[:, :, p] = c[:, None] * ap_col - s[:, None] * aq_col
            A[:, :, q] = s[:, None] * ap_col + c[:, None] * aq_col
            vp = V[:, :, p].clone(); vq = V[:, :, q].clone()
            V[:, :, p] = c[:, None] * vp - s[:, None] * vq
            V[:, :, q] = s[:, None] * vp + c[:, None] * vq

    B = torch.bmm(J, V)
    s_sq = torch.sum(B * B, dim=1)
    order = torch.argsort(s_sq, dim=-1, descending=True)
    idx3 = order[:, None, :].expand(M, 3, 3)
    V = torch.gather(V, 2, idx3)
    B = torch.gather(B, 2, idx3)

    det_v = (
        V[:, 0, 0]*(V[:, 1, 1]*V[:, 2, 2] - V[:, 1, 2]*V[:, 2, 1])
        - V[:, 0, 1]*(V[:, 1, 0]*V[:, 2, 2] - V[:, 1, 2]*V[:, 2, 0])
        + V[:, 0, 2]*(V[:, 1, 0]*V[:, 2, 1] - V[:, 1, 1]*V[:, 2, 0])
    )
    flip_v = (det_v < 0)[:, None]
    V = torch.cat([V[:, :, :2], torch.where(flip_v, -V[:, :, 2], V[:, :, 2])[:, :, None]], dim=-1)
    B = torch.cat([B[:, :, :2], torch.where(flip_v, -B[:, :, 2], B[:, :, 2])[:, :, None]], dim=-1)

    s0 = torch.clamp(torch.linalg.norm(B[:, :, 0], dim=-1), min=1e-12)
    u0 = B[:, :, 0] / s0[:, None]
    b1 = B[:, :, 1] - torch.sum(B[:, :, 1] * u0, dim=-1, keepdim=True) * u0
    s1 = torch.clamp(torch.linalg.norm(b1, dim=-1), min=1e-12)
    u1 = b1 / s1[:, None]
    u2 = torch.cross(u0, u1, dim=-1)
    s2 = torch.sum(B[:, :, 2] * u2, dim=-1)
    U = torch.stack([u0, u1, u2], dim=-1)
    S = torch.stack([s0, s1, s2], dim=-1)
    return U, S, V


def _invert_3x3_spd(H: torch.Tensor, mu_rel: float = 1e-5, mu_abs: float = 1e-8) -> torch.Tensor:
    h00 = H[:, 0, 0]; h01 = 0.5*(H[:, 0, 1] + H[:, 1, 0]); h02 = 0.5*(H[:, 0, 2] + H[:, 2, 0])
    h11 = H[:, 1, 1]; h12 = 0.5*(H[:, 1, 2] + H[:, 2, 1]); h22 = H[:, 2, 2]
    tr = torch.clamp(h00 + h11 + h22, min=mu_abs)
    s = tr / 3.0
    a00 = h00 / s + mu_rel; a01 = h01 / s; a02 = h02 / s
    a11 = h11 / s + mu_rel; a12 = h12 / s; a22 = h22 / s
    c00 = a11 * a22 - a12 * a12
    c01 = -(a01 * a22 - a12 * a02)
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = -(a00 * a12 - a01 * a02)
    c22 = a00 * a11 - a01 * a01
    det = torch.clamp(a00 * c00 + a01 * c01 + a02 * c02, min=1e-12)
    inv_ds = 1.0 / (det * s)
    return torch.stack([
        torch.stack([c00, c01, c02], dim=-1),
        torch.stack([c01, c11, c12], dim=-1),
        torch.stack([c02, c12, c22], dim=-1),
    ], dim=-2) * inv_ds[:, None, None]


def eval_3d_sd_energy(U: torch.Tensor, mesh: TetMesh3D) -> tuple[float, int]:
    """Exact 3D Symmetric Dirichlet energy: 0.5 * sum V_T (||J||_F^2 + ||J^{-1}||_F^2)."""
    J = torch.bmm(U[mesh.T].transpose(1, 2), mesh.w)
    det = (
        J[:, 0, 0]*(J[:, 1, 1]*J[:, 2, 2] - J[:, 1, 2]*J[:, 2, 1])
        - J[:, 0, 1]*(J[:, 1, 0]*J[:, 2, 2] - J[:, 1, 2]*J[:, 2, 0])
        + J[:, 0, 2]*(J[:, 1, 0]*J[:, 2, 1] - J[:, 1, 1]*J[:, 2, 0])
    )
    flips = int((det <= 0).sum().item())
    if flips > 0:
        return float("inf"), flips
    c00 = J[:, 1, 1]*J[:, 2, 2] - J[:, 1, 2]*J[:, 2, 1]
    c01 = -(J[:, 1, 0]*J[:, 2, 2] - J[:, 1, 2]*J[:, 2, 0])
    c02 = J[:, 1, 0]*J[:, 2, 1] - J[:, 1, 1]*J[:, 2, 0]
    c10 = -(J[:, 0, 1]*J[:, 2, 2] - J[:, 0, 2]*J[:, 2, 1])
    c11 = J[:, 0, 0]*J[:, 2, 2] - J[:, 0, 2]*J[:, 2, 0]
    c12 = -(J[:, 0, 0]*J[:, 2, 1] - J[:, 0, 1]*J[:, 2, 0])
    c20 = J[:, 0, 1]*J[:, 1, 2] - J[:, 0, 2]*J[:, 1, 1]
    c21 = -(J[:, 0, 0]*J[:, 1, 2] - J[:, 0, 2]*J[:, 1, 0])
    c22 = J[:, 0, 0]*J[:, 1, 1] - J[:, 0, 1]*J[:, 1, 0]
    cof2 = c00*c00 + c01*c01 + c02*c02 + c10*c10 + c11*c11 + c12*c12 + c20*c20 + c21*c21 + c22*c22
    frob2 = torch.sum(J * J, dim=(1, 2))
    psi = 0.5 * (frob2 + cof2 / torch.clamp(det * det, min=1e-30))
    return float(torch.sum(mesh.vols * psi).item()), 0


def _compute_3d_eigensystem(U: torch.Tensor, mesh: TetMesh3D):
    """Pure-GPU 3D SD gradient and 9-mode SPD eigensystem (Smith, de Goes & Kim 2019)."""
    J = torch.bmm(U[mesh.T].transpose(1, 2), mesh.w)
    U_svd, S, V_svd = gpu_signed_svd_3x3(J, sweeps=5)
    s0 = torch.clamp(S[:, 0], min=1e-6)
    s1 = torch.clamp(S[:, 1], min=1e-6)
    s2 = torch.clamp(S[:, 2], min=1e-6)

    dpsi = torch.stack([s0 - s0**(-3), s1 - s1**(-3), s2 - s2**(-3)], dim=-1)
    P = torch.bmm(U_svd * dpsi[:, None, :], V_svd.transpose(1, 2))
    g_tet = mesh.vols[:, None, None] * torch.bmm(mesh.w, P.transpose(1, 2))
    N = mesh.V_np.shape[0]
    grad = torch.zeros((N, 3), device=U.device, dtype=U.dtype)
    grad.index_add_(0, mesh.T.reshape(-1), g_tet.reshape(-1, 3))
    grad = grad * mesh.free_f

    l_s = torch.clamp(1.0 + 3.0 * torch.stack([s0, s1, s2], dim=-1) ** (-4), min=1e-8)
    sv = (s0, s1, s2)
    l_T, l_L = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        sa, sb = sv[a], sv[b]
        p3 = torch.clamp((sa**3) * (sb**3), min=1e-24)
        l_T.append(torch.clamp(1.0 - (sa*sa - sa*sb + sb*sb) / p3, min=1e-8))
        l_L.append(torch.clamp(1.0 + (sa*sa + sa*sb + sb*sb) / p3, min=1e-8))
    return grad, U_svd, V_svd, l_s, l_T, l_L


def _pair_block_3x3(
    U_svd: torch.Tensor,
    V_svd: torch.Tensor,
    l_s: torch.Tensor,
    l_T: list[torch.Tensor],
    l_L: list[torch.Tensor],
    vols: torch.Tensor,
    tet_idx: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    chunk_size: int = 1_500_000,
) -> torch.Tensor:
    """Exact 3x3 cross/diagonal SPD Hessian block V_T sum_{m=1}^9 lam_m (Q_m wa)(Q_m wb)^T."""
    K = tet_idx.shape[0]
    if K > chunk_size:
        parts = []
        for s in range(0, K, chunk_size):
            e = min(s + chunk_size, K)
            parts.append(_pair_block_3x3(U_svd, V_svd, l_s, l_T, l_L, vols, tet_idx[s:e], wa[s:e], wb[s:e], chunk_size=chunk_size))
        return torch.cat(parts, dim=0)
    Us = U_svd[tet_idx]; Vs = V_svd[tet_idx]; ls = l_s[tet_idx]; vo = vols[tet_idx]
    wva = torch.bmm(wa[:, None, :], Vs).squeeze(1)  # (K, 3)
    wvb = torch.bmm(wb[:, None, :], Vs).squeeze(1)  # (K, 3)
    xa, ya, za = wva[:, 0], wva[:, 1], wva[:, 2]
    xb, yb, zb = wvb[:, 0], wvb[:, 1], wvb[:, 2]
    lT0, lL0 = l_T[0][tet_idx], l_L[0][tet_idx]
    lT1, lL1 = l_T[1][tet_idx], l_L[1][tet_idx]
    lT2, lL2 = l_T[2][tet_idx], l_L[2][tet_idx]
    s01 = 0.5*(lL0+lT0); d01 = 0.5*(lL0-lT0)
    s12 = 0.5*(lL1+lT1); d12 = 0.5*(lL1-lT1)
    s20 = 0.5*(lL2+lT2); d20 = 0.5*(lL2-lT2)

    # Exact U-frame (i, j) entries for general asymmetric (wa, wb) pair!
    # Mode (a,b) gives 0.5*(lL+lT)*(e_b e_b^T xa xb + e_a e_a^T ya yb) + 0.5*(lL-lT)*(e_a e_b^T ya xb + e_b e_a^T xa yb)
    b00 = ls[:, 0]*xa*xb + s01*ya*yb + s20*za*zb
    b11 = ls[:, 1]*ya*yb + s01*xa*xb + s12*za*zb
    b22 = ls[:, 2]*za*zb + s12*ya*yb + s20*xa*xb
    b01 = d01 * ya * xb; b10 = d01 * xa * yb
    b12 = d12 * za * yb; b21 = d12 * ya * zb
    b02 = d20 * za * xb; b20 = d20 * xa * zb

    B_u = torch.stack([
        torch.stack([b00, b01, b02], dim=-1),
        torch.stack([b10, b11, b12], dim=-1),
        torch.stack([b20, b21, b22], dim=-1),
    ], dim=-2) * vo[:, None, None]
    return torch.bmm(Us, torch.bmm(B_u, Us.transpose(1, 2)))


def run_3d_pn_pcg(
    mesh: TetMesh3D,
    U_init: torch.Tensor,
    preconditioner: str = "seam_tet",
    max_iters: int = 25,
    cg_iters: int = 40,
    cg_tol: float = 1e-2,
    target_e: float | None = None,
    time_budget_s: float = 180.0,
) -> dict:
    """GPU Matrix-Free 3D Projected Newton + PCG (`jacobi`, `seam_tet`, `mas`)."""
    dev = mesh.device
    U = U_init.detach().clone()
    N = mesh.V_np.shape[0]
    T_flat = mesh.T.reshape(-1)
    inv_sqrt2 = 0.7071067811865475
    k_max = mesh.k_max
    blk_dim = 3 * k_max

    def _build_op(U_cur: torch.Tensor):
        grad, U_svd, V_svd, l_s, l_T, l_L = _compute_3d_eigensystem(U_cur, mesh)

        def matvec(v: torch.Tensor) -> torch.Tensor:
            vf = v * mesh.free_f
            dJ = torch.bmm(vf[mesh.T].transpose(1, 2), mesh.w)
            dJs = torch.bmm(U_svd.transpose(1, 2), torch.bmm(dJ, V_svd))
            p00 = l_s[:, 0] * dJs[:, 0, 0]
            p11 = l_s[:, 1] * dJs[:, 1, 1]
            p22 = l_s[:, 2] * dJs[:, 2, 2]
            cT01 = inv_sqrt2*(dJs[:, 1, 0] - dJs[:, 0, 1]); cL01 = inv_sqrt2*(dJs[:, 1, 0] + dJs[:, 0, 1])
            p10 = inv_sqrt2*(l_T[0]*cT01 + l_L[0]*cL01); p01 = inv_sqrt2*(-l_T[0]*cT01 + l_L[0]*cL01)
            cT12 = inv_sqrt2*(dJs[:, 2, 1] - dJs[:, 1, 2]); cL12 = inv_sqrt2*(dJs[:, 2, 1] + dJs[:, 1, 2])
            p21 = inv_sqrt2*(l_T[1]*cT12 + l_L[1]*cL12); p12 = inv_sqrt2*(-l_T[1]*cT12 + l_L[1]*cL12)
            cT20 = inv_sqrt2*(dJs[:, 0, 2] - dJs[:, 2, 0]); cL20 = inv_sqrt2*(dJs[:, 0, 2] + dJs[:, 2, 0])
            p02 = inv_sqrt2*(l_T[2]*cT20 + l_L[2]*cL20); p20 = inv_sqrt2*(-l_T[2]*cT20 + l_L[2]*cL20)
            dPs = torch.stack([
                torch.stack([p00, p01, p02], dim=-1),
                torch.stack([p10, p11, p12], dim=-1),
                torch.stack([p20, p21, p22], dim=-1),
            ], dim=-2)
            dP = torch.bmm(U_svd, torch.bmm(dPs, V_svd.transpose(1, 2)))
            f_tet = mesh.vols[:, None, None] * torch.bmm(mesh.w, dP.transpose(1, 2))
            out = torch.zeros((N, 3), device=dev, dtype=U.dtype)
            out.index_add_(0, T_flat, f_tet.reshape(-1, 3))
            return (out + 1e-6 * vf) * mesh.free_f

        if preconditioner in ("jacobi", "seam_tet"):
            # Fine 3x3 diagonal blocks
            wv = torch.bmm(mesh.w, V_svd)
            x, y, z = wv[:, :, 0], wv[:, :, 1], wv[:, :, 2]
            s01 = 0.5*(l_L[0]+l_T[0])[:, None]; d01 = 0.5*(l_L[0]-l_T[0])[:, None]
            s12 = 0.5*(l_L[1]+l_T[1])[:, None]; d12 = 0.5*(l_L[1]-l_T[1])[:, None]
            s20 = 0.5*(l_L[2]+l_T[2])[:, None]; d20 = 0.5*(l_L[2]-l_T[2])[:, None]
            b00 = l_s[:, 0:1]*x*x + s01*y*y + s20*z*z
            b11 = l_s[:, 1:2]*y*y + s01*x*x + s12*z*z
            b22 = l_s[:, 2:3]*z*z + s12*y*y + s20*x*x
            b01 = d01 * x * y; b12 = d12 * y * z; b02 = d20 * x * z
            B_u = torch.stack([
                torch.stack([b00, b01, b02], dim=-1),
                torch.stack([b01, b11, b12], dim=-1),
                torch.stack([b02, b12, b22], dim=-1),
            ], dim=-2) * mesh.vols[:, None, None, None]
            B_fine = torch.einsum("mij,mkjl,mnl->mkin", U_svd, B_u, U_svd)
            H0 = torch.zeros((N, 3, 3), device=dev, dtype=U.dtype)
            H0.index_add_(0, T_flat, B_fine.reshape(-1, 3, 3))
            H0_inv = _invert_3x3_spd(H0, mu_rel=1e-5, mu_abs=1e-8)

            coarse_invs = []
            if preconditioner == "seam_tet":
                for lvl in mesh.levels:
                    Hc = torch.zeros((lvl["num_coarse"], 3, 3), device=dev, dtype=U.dtype)
                    if lvl["seam_tet_idx"].numel() > 0:
                        Bc = _pair_block_3x3(
                            U_svd, V_svd, l_s, l_T, l_L, mesh.vols,
                            lvl["seam_tet_idx"], lvl["seam_wc"], lvl["seam_wc"],
                        )
                        Hc.index_add_(0, lvl["seam_dst_c"], Bc)
                    coarse_invs.append(_invert_3x3_spd(Hc, mu_rel=1e-4, mu_abs=1e-6))

            def precond(r: torch.Tensor) -> torch.Tensor:
                rf = r * mesh.free_f
                z = torch.bmm(H0_inv, rf[:, :, None]).squeeze(-1) * mesh.free_f
                if preconditioner == "seam_tet" and len(coarse_invs) > 0:
                    r_cur = rf
                    r_lvls = []
                    for lvl in mesh.levels:
                        rc = torch.zeros((lvl["num_coarse"], 3), device=dev, dtype=U.dtype)
                        rc.index_add_(0, lvl["cluster_id"], r_cur)
                        rc = rc * lvl["coarse_free"]
                        r_lvls.append(rc)
                        r_cur = rc
                    u_c = None
                    for idx in reversed(range(len(mesh.levels))):
                        lvl = mesh.levels[idx]
                        du = torch.bmm(coarse_invs[idx], r_lvls[idx][:, :, None]).squeeze(-1) * lvl["coarse_free"]
                        u_c = du if u_c is None else (u_c + du)
                        u_c = u_c[lvl["cluster_id"]]
                    z = z + 0.5 * u_c * mesh.free_f
                return z

            return grad, matvec, precond

        # --- Exact GPU Multilevel Additive Schwarz (MAS, Wu, Wang & Wang, SIGGRAPH 2022) ---
        # Assemble and invert dense (num_c, 24, 24) SPD Schwarz blocks at every level on GPU!
        eye24 = torch.eye(blk_dim, device=dev, dtype=U.dtype)[None, :, :]
        mas_invs: list[torch.Tensor] = []
        for lvl in mesh.levels:
            nc = lvl["num_coarse"]
            M_blk = torch.zeros((nc * k_max * k_max, 3, 3), device=dev, dtype=U.dtype)
            if lvl["mas_tet_idx"].numel() > 0:
                B_ab = _pair_block_3x3(
                    U_svd, V_svd, l_s, l_T, l_L, mesh.vols,
                    lvl["mas_tet_idx"], lvl["mas_wa"], lvl["mas_wb"],
                )
                flat_slot = lvl["mas_blk_idx"] * (k_max * k_max) + lvl["mas_sa"] * k_max + lvl["mas_sb"]
                M_blk.index_add_(0, flat_slot, B_ab)
            # Reshape (nc, k_max, k_max, 3, 3) -> (nc, 3*k_max, 3*k_max)
            A_blk = M_blk.view(nc, k_max, k_max, 3, 3).permute(0, 1, 3, 2, 4).reshape(nc, blk_dim, blk_dim)
            A_blk = 0.5 * (A_blk + A_blk.transpose(-1, -2))
            # Scale-relative + pad-slot identity regularization for exact SPD Cholesky inversion
            diag_blk = torch.diagonal(A_blk, dim1=-2, dim2=-1)
            tr_scale = torch.clamp(diag_blk.mean(dim=-1, keepdim=True), min=1e-6)
            reg = torch.where(diag_blk > 1e-12, 1e-4 * tr_scale, torch.ones_like(diag_blk))
            A_blk = A_blk + torch.diag_embed(reg)
            # Batched GPU Cholesky inverse (31ms for 10,000 x 24x24 on M4 MPS!)
            L_chol = torch.linalg.cholesky(A_blk)
            A_inv = torch.cholesky_inverse(L_chol)
            mas_invs.append(A_inv)

        def precond_mas(r: torch.Tensor) -> torch.Tensor:
            rf = r * mesh.free_f
            # Restrict residuals down the hierarchy
            r_lvls = [rf]
            r_cur = rf
            for lvl in mesh.levels:
                rc = torch.zeros((lvl["num_coarse"], 3), device=dev, dtype=U.dtype)
                rc.index_add_(0, lvl["cluster_id"], r_cur)
                rc = rc * lvl["coarse_free"]
                r_lvls.append(rc)
                r_cur = rc

            # Apply dense 24x24 Schwarz block inverses at every level and prolong additively
            z_lvls: list[torch.Tensor] = []
            for idx, lvl in enumerate(mesh.levels):
                rl = r_lvls[idx]
                rl_pad = torch.cat([rl, torch.zeros((1, 3), device=dev, dtype=U.dtype)], dim=0)
                # Gather into (num_c, k_max, 3) -> (num_c, 24, 1)
                r_blk = (rl_pad[lvl["blk_nodes"]] * lvl["blk_mask"][:, :, None]).reshape(lvl["num_coarse"], blk_dim, 1)
                z_blk = torch.bmm(mas_invs[idx], r_blk).reshape(lvl["num_coarse"], k_max, 3) * lvl["blk_mask"][:, :, None]
                # Scatter back to (num_prev + 1, 3) and strip dummy row
                z_out = torch.zeros((lvl["num_prev"] + 1, 3), device=dev, dtype=U.dtype)
                z_out.index_add_(0, lvl["blk_nodes"].reshape(-1), z_blk.reshape(-1, 3))
                z_lvls.append(z_out[:-1])

            # Prolong coarse Schwarz levels up to fine level 0
            u_c: torch.Tensor | None = None
            for idx in reversed(range(1, len(z_lvls))):
                zl = z_lvls[idx]
                u_c = zl if u_c is None else (u_c + zl)
                u_c = u_c[mesh.levels[idx - 1]["cluster_id"]]
            z = z_lvls[0] if u_c is None else (z_lvls[0] + 0.5 * u_c)
            return z * mesh.free_f

        return grad, matvec, precond_mas

    sync_device(dev)
    t0 = time.perf_counter()
    e_cur, _ = eval_3d_sd_energy(U, mesh)
    t2t_ms = None; i2t = None; total_cg = 0; iters_done = 0
    cg_res_list = []
    history = []

    with torch.no_grad():
        for it in range(1, max_iters + 1):
            grad, matvec, precond = _build_op(U)
            b = -grad
            b_norm = float(torch.linalg.norm(b).item())
            if b_norm < 1e-5:
                break
            x = torch.zeros_like(b)
            r = b.clone()
            z = precond(r)
            p = z.clone()
            rz = float(torch.sum(r * z).item())
            rel = 1.0
            for _k in range(cg_iters):
                total_cg += 1
                Ap = matvec(p)
                pAp = float(torch.sum(p * Ap).item())
                if not np.isfinite(pAp) or pAp <= 1e-24:
                    break
                alpha = rz / pAp
                x = x + alpha * p
                r = r - alpha * Ap
                rel = float(torch.linalg.norm(r).item()) / b_norm
                if rel <= cg_tol:
                    break
                z = precond(r)
                rz_new = float(torch.sum(r * z).item())
                if not np.isfinite(rz_new) or rz_new <= 1e-24:
                    break
                p = z + (rz_new / rz) * p
                rz = rz_new
            cg_res_list.append(rel)

            dU = x * mesh.free_f
            g_dot_d = float(torch.sum(grad * dU).item())
            if not np.isfinite(g_dot_d) or g_dot_d >= 0.0:
                break
            t_step = 1.0
            accepted = False
            for _ls in range(25):
                U_cand = U + t_step * dU
                e_cand, flips = eval_3d_sd_energy(U_cand, mesh)
                if flips == 0 and np.isfinite(e_cand) and e_cand <= e_cur + 1e-4 * t_step * g_dot_d:
                    U = U_cand
                    e_cur = e_cand
                    accepted = True
                    break
                t_step *= 0.5
            if not accepted:
                break
            iters_done = it
            sync_device(dev)
            el_ms = (time.perf_counter() - t0) * 1000.0
            history.append({"it": it, "e": e_cur, "ms": el_ms, "total_cg": total_cg, "cg_res": rel})
            if target_e is not None and t2t_ms is None and e_cur <= target_e:
                t2t_ms = el_ms
                i2t = it
                break
            if el_ms > time_budget_s * 1000.0:
                break

    sync_device(dev)
    return {
        "e_final": e_cur,
        "iters": iters_done,
        "total_ms": (time.perf_counter() - t0) * 1000.0,
        "t2t_ms": t2t_ms,
        "i2t": i2t,
        "total_cg": total_cg,
        "mean_cg": total_cg / max(iters_done, 1),
        "mean_cg_res": float(np.mean(cg_res_list)) if cg_res_list else 0.0,
        "history": history,
    }


def run_3d_pn_accelerate(
    mesh: TetMesh3D,
    U_init: torch.Tensor,
    max_iters: int = 20,
    target_e: float | None = None,
    time_budget_s: float = 180.0,
) -> dict:
    """Exact same 3D Projected Newton solved via Apple Accelerate multithreaded METIS supernodal Cholesky
    with reusable symbolic factorization across all outer Newton iterations."""
    lib = _get_accel_lib()
    dev = mesh.device
    U = U_init.detach().clone()
    T_np = mesh.T_np
    N, M = mesh.V_np.shape[0], T_np.shape[0]
    free_verts = np.where(~mesh.pin_np)[0]
    v_to_free = np.full(N, -1, dtype=np.int64)
    v_to_free[free_verts] = np.arange(len(free_verts), dtype=np.int64)
    n_free = len(free_verts)
    ndof = 3 * n_free

    # Precompute lower-triangular DOF sparsity pattern ONCE (symbolic reuse!)
    f_tets = v_to_free[T_np]  # (M, 4), -1 for pinned
    pairs16_a = np.repeat(np.arange(4), 4)
    pairs16_b = np.tile(np.arange(4), 4)
    va = f_tets[:, pairs16_a]  # (M, 16)
    vb = f_tets[:, pairs16_b]  # (M, 16)
    valid_pair = (va >= 0) & (vb >= 0) & (va >= vb)
    vp_tets, vp_k = np.where(valid_pair)
    vp_a = pairs16_a[vp_k]
    vp_b = pairs16_b[vp_k]
    vp_va = f_tets[vp_tets, vp_a]
    vp_vb = f_tets[vp_tets, vp_b]
    # Keep lower triangle at DOF level (row >= col)
    r_3x3 = 3 * vp_va[:, None, None] + np.arange(3)[None, :, None]
    c_3x3 = 3 * vp_vb[:, None, None] + np.arange(3)[None, None, :]
    r_flat = np.broadcast_to(r_3x3, (len(vp_tets), 3, 3)).ravel()
    c_flat = np.broadcast_to(c_3x3, (len(vp_tets), 3, 3)).ravel()
    low_mask = r_flat >= c_flat
    r_low = r_flat[low_mask]
    c_low = c_flat[low_mask]
    # Add diagonal entries for Tikhonov 1e-6 I
    diag_idx = np.arange(ndof, dtype=np.int64)
    r_all = np.concatenate([r_low, diag_idx])
    c_all = np.concatenate([c_low, diag_idx])

    # Build CSC template once and precompute fast COO->CSC index map (eliminates per-iter CSC sorting!)
    t_start = time.perf_counter()
    K_pat = sp.csc_matrix((np.ones(len(r_all), dtype=np.float64), (r_all, c_all)), shape=(ndof, ndof))
    col_ptr = np.ascontiguousarray(K_pat.indptr, dtype=np.int64)
    row_idx = np.ascontiguousarray(K_pat.indices, dtype=np.int32)
    nnz_csc = len(row_idx)
    csc_cols = np.repeat(np.arange(ndof, dtype=np.int64), np.diff(col_ptr))
    csc_keys = csc_cols * ndof + row_idx.astype(np.int64)
    coo_keys = c_all * ndof + r_all
    coo_to_csc = np.searchsorted(csc_keys, coo_keys)
    t_sym0 = time.perf_counter()
    sym_handle = lib.accel_chol_symbolic(
        ndof, nnz_csc,
        col_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        row_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if not sym_handle:
        raise RuntimeError("Apple Accelerate METIS symbolic Cholesky failed.")
    t_sym_ms = (time.perf_counter() - t_sym0) * 1000.0

    # Precompute GPU gather tensors for fast exact (P, 3, 3) element Hessian assembly
    vp_tets_t = torch.from_numpy(vp_tets.astype(np.int64)).to(dev)
    wa_t = mesh.w[vp_tets_t, torch.from_numpy(vp_a.astype(np.int64)).to(dev)]
    wb_t = mesh.w[vp_tets_t, torch.from_numpy(vp_b.astype(np.int64)).to(dev)]

    e_cur, _ = eval_3d_sd_energy(U, mesh)
    t2t_ms = None; t2t_solve_ms = None; i2t = None; iters_done = 0
    solve_only_ms = 0.0
    history = []

    try:
        with torch.no_grad():
            for it in range(1, max_iters + 1):
                grad, U_svd, V_svd, l_s, l_T, l_L = _compute_3d_eigensystem(U, mesh)
                b_norm = float(torch.linalg.norm(grad).item())
                if b_norm < 1e-5:
                    break

                # Assemble exact SPD element blocks on GPU, fast bincount scatter into CSC data
                B_ab = _pair_block_3x3(U_svd, V_svd, l_s, l_T, l_L, mesh.vols, vp_tets_t, wa_t, wb_t)
                v_low = B_ab.cpu().numpy().astype(np.float64).ravel()[low_mask]
                v_all = np.concatenate([v_low, np.full(ndof, 1e-6, dtype=np.float64)])
                vals_csc = np.ascontiguousarray(np.bincount(coo_to_csc, weights=v_all, minlength=nnz_csc), dtype=np.float64)

                rhs = np.ascontiguousarray((-grad.cpu().numpy().astype(np.float64)[free_verts]).ravel())
                sol = np.zeros(ndof, dtype=np.float64)
                ts = time.perf_counter()
                rc = lib.accel_chol_solve(
                    sym_handle,
                    vals_csc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    sol.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                if rc != 0:
                    # Adaptive Levenberg-Marquardt fallback if FP32 Hessian rounding causes near-zero pivot
                    diag_vals = vals_csc[coo_to_csc[-ndof:]]
                    lm_reg = max(1e-4, 1e-4 * float(np.median(np.abs(diag_vals))))
                    vals_lm = vals_csc.copy()
                    vals_lm[coo_to_csc[-ndof:]] += lm_reg
                    rc = lib.accel_chol_solve(
                        sym_handle,
                        vals_lm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        sol.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                solve_only_ms += (time.perf_counter() - ts) * 1000.0
                if rc != 0:
                    break

                dU_np = np.zeros((N, 3), dtype=np.float32)
                dU_np[free_verts] = sol.reshape(n_free, 3).astype(np.float32)
                dU = torch.from_numpy(dU_np).to(dev)
                g_dot_d = float(torch.sum(grad * dU).item())
                if not np.isfinite(g_dot_d) or g_dot_d >= 0.0:
                    break

                t_step = 1.0
                accepted = False
                for _ls in range(25):
                    U_cand = U + t_step * dU
                    e_cand, flips = eval_3d_sd_energy(U_cand, mesh)
                    if flips == 0 and np.isfinite(e_cand) and e_cand <= e_cur + 1e-4 * t_step * g_dot_d:
                        U = U_cand
                        e_cur = e_cand
                        accepted = True
                        break
                    t_step *= 0.5
                if not accepted:
                    break
                iters_done = it
                el_ms = (time.perf_counter() - t_start) * 1000.0
                history.append({"it": it, "e": e_cur, "ms": el_ms, "sym_plus_solve_ms": t_sym_ms + solve_only_ms})
                if target_e is not None and t2t_ms is None and e_cur <= target_e:
                    t2t_ms = el_ms
                    t2t_solve_ms = t_sym_ms + solve_only_ms
                    i2t = it
                    break
                if el_ms > time_budget_s * 1000.0:
                    break
    finally:
        lib.accel_chol_free(sym_handle)

    return {
        "e_final": e_cur,
        "iters": iters_done,
        "sym_ms": t_sym_ms,
        "solve_only_ms": solve_only_ms,
        "total_ms": (time.perf_counter() - t_start) * 1000.0,
        "t2t_ms": t2t_ms,
        "t2t_sym_plus_solve_ms": t2t_solve_ms,
        "i2t": i2t,
        "history": history,
    }


def run_3d_pcg_curve(
    mesh: TetMesh3D,
    U_init: torch.Tensor,
    max_cg: int = 50,
) -> dict:
    """Measure exact single-system PCG residual decay ||r_k|| / ||b|| and setup/iter timing
    for Jacobi, Seam-Tet, and MAS on the exact same 3D Projected Newton linear system."""
    out = {}
    for pname in ("jacobi", "seam_tet", "mas"):
        # Reuse run_3d_pn_pcg's operator via a 1-outer-iter run with explicit residual tracking
        dev = mesh.device
        U = U_init.detach().clone()
        N = mesh.V_np.shape[0]
        T_flat = mesh.T.reshape(-1)
        inv_sqrt2 = 0.7071067811865475
        k_max = mesh.k_max
        blk_dim = 3 * k_max

        with torch.no_grad():
            sync_device(dev)
            t0 = time.perf_counter()
            grad, U_svd, V_svd, l_s, l_T, l_L = _compute_3d_eigensystem(U, mesh)
            sync_device(dev)
            t_svd_ms = (time.perf_counter() - t0) * 1000.0

            def matvec(v: torch.Tensor) -> torch.Tensor:
                vf = v * mesh.free_f
                dJ = torch.bmm(vf[mesh.T].transpose(1, 2), mesh.w)
                dJs = torch.bmm(U_svd.transpose(1, 2), torch.bmm(dJ, V_svd))
                p00 = l_s[:, 0] * dJs[:, 0, 0]
                p11 = l_s[:, 1] * dJs[:, 1, 1]
                p22 = l_s[:, 2] * dJs[:, 2, 2]
                cT01 = inv_sqrt2*(dJs[:, 1, 0] - dJs[:, 0, 1]); cL01 = inv_sqrt2*(dJs[:, 1, 0] + dJs[:, 0, 1])
                p10 = inv_sqrt2*(l_T[0]*cT01 + l_L[0]*cL01); p01 = inv_sqrt2*(-l_T[0]*cT01 + l_L[0]*cL01)
                cT12 = inv_sqrt2*(dJs[:, 2, 1] - dJs[:, 1, 2]); cL12 = inv_sqrt2*(dJs[:, 2, 1] + dJs[:, 1, 2])
                p21 = inv_sqrt2*(l_T[1]*cT12 + l_L[1]*cL12); p12 = inv_sqrt2*(-l_T[1]*cT12 + l_L[1]*cL12)
                cT20 = inv_sqrt2*(dJs[:, 0, 2] - dJs[:, 2, 0]); cL20 = inv_sqrt2*(dJs[:, 0, 2] + dJs[:, 2, 0])
                p02 = inv_sqrt2*(l_T[2]*cT20 + l_L[2]*cL20); p20 = inv_sqrt2*(-l_T[2]*cT20 + l_L[2]*cL20)
                dPs = torch.stack([
                    torch.stack([p00, p01, p02], dim=-1),
                    torch.stack([p10, p11, p12], dim=-1),
                    torch.stack([p20, p21, p22], dim=-1),
                ], dim=-2)
                dP = torch.bmm(U_svd, torch.bmm(dPs, V_svd.transpose(1, 2)))
                f_tet = mesh.vols[:, None, None] * torch.bmm(mesh.w, dP.transpose(1, 2))
                res = torch.zeros((N, 3), device=dev, dtype=U.dtype)
                res.index_add_(0, T_flat, f_tet.reshape(-1, 3))
                return (res + 1e-6 * vf) * mesh.free_f

            t_pre0 = time.perf_counter()
            if pname in ("jacobi", "seam_tet"):
                wv = torch.bmm(mesh.w, V_svd)
                x, y, z = wv[:, :, 0], wv[:, :, 1], wv[:, :, 2]
                s01 = 0.5*(l_L[0]+l_T[0])[:, None]; d01 = 0.5*(l_L[0]-l_T[0])[:, None]
                s12 = 0.5*(l_L[1]+l_T[1])[:, None]; d12 = 0.5*(l_L[1]-l_T[1])[:, None]
                s20 = 0.5*(l_L[2]+l_T[2])[:, None]; d20 = 0.5*(l_L[2]-l_T[2])[:, None]
                b00 = l_s[:, 0:1]*x*x + s01*y*y + s20*z*z
                b11 = l_s[:, 1:2]*y*y + s01*x*x + s12*z*z
                b22 = l_s[:, 2:3]*z*z + s12*y*y + s20*x*x
                b01 = d01 * x * y; b12 = d12 * y * z; b02 = d20 * x * z
                B_u = torch.stack([
                    torch.stack([b00, b01, b02], dim=-1),
                    torch.stack([b01, b11, b12], dim=-1),
                    torch.stack([b02, b12, b22], dim=-1),
                ], dim=-2) * mesh.vols[:, None, None, None]
                B_fine = torch.einsum("mij,mkjl,mnl->mkin", U_svd, B_u, U_svd)
                H0 = torch.zeros((N, 3, 3), device=dev, dtype=U.dtype)
                H0.index_add_(0, T_flat, B_fine.reshape(-1, 3, 3))
                H0_inv = _invert_3x3_spd(H0, mu_rel=1e-5, mu_abs=1e-8)
                coarse_invs = []
                if pname == "seam_tet":
                    for lvl in mesh.levels:
                        Hc = torch.zeros((lvl["num_coarse"], 3, 3), device=dev, dtype=U.dtype)
                        if lvl["seam_tet_idx"].numel() > 0:
                            Bc = _pair_block_3x3(U_svd, V_svd, l_s, l_T, l_L, mesh.vols, lvl["seam_tet_idx"], lvl["seam_wc"], lvl["seam_wc"])
                            Hc.index_add_(0, lvl["seam_dst_c"], Bc)
                        coarse_invs.append(_invert_3x3_spd(Hc, mu_rel=1e-4, mu_abs=1e-6))

                def precond(r: torch.Tensor) -> torch.Tensor:
                    rf = r * mesh.free_f
                    z_out = torch.bmm(H0_inv, rf[:, :, None]).squeeze(-1) * mesh.free_f
                    if pname == "seam_tet" and len(coarse_invs) > 0:
                        r_cur = rf; r_lvls = []
                        for lvl in mesh.levels:
                            rc = torch.zeros((lvl["num_coarse"], 3), device=dev, dtype=U.dtype)
                            rc.index_add_(0, lvl["cluster_id"], r_cur)
                            rc = rc * lvl["coarse_free"]
                            r_lvls.append(rc); r_cur = rc
                        u_c = None
                        for idx in reversed(range(len(mesh.levels))):
                            lvl = mesh.levels[idx]
                            du = torch.bmm(coarse_invs[idx], r_lvls[idx][:, :, None]).squeeze(-1) * lvl["coarse_free"]
                            u_c = du if u_c is None else (u_c + du)
                            u_c = u_c[lvl["cluster_id"]]
                        z_out = z_out + 0.5 * u_c * mesh.free_f
                    return z_out
            else:
                mas_invs = []
                for lvl in mesh.levels:
                    nc = lvl["num_coarse"]
                    M_blk = torch.zeros((nc * k_max * k_max, 3, 3), device=dev, dtype=U.dtype)
                    if lvl["mas_tet_idx"].numel() > 0:
                        B_ab = _pair_block_3x3(U_svd, V_svd, l_s, l_T, l_L, mesh.vols, lvl["mas_tet_idx"], lvl["mas_wa"], lvl["mas_wb"])
                        flat_slot = lvl["mas_blk_idx"] * (k_max * k_max) + lvl["mas_sa"] * k_max + lvl["mas_sb"]
                        M_blk.index_add_(0, flat_slot, B_ab)
                    A_blk = M_blk.view(nc, k_max, k_max, 3, 3).permute(0, 1, 3, 2, 4).reshape(nc, blk_dim, blk_dim)
                    A_blk = 0.5 * (A_blk + A_blk.transpose(-1, -2))
                    diag_blk = torch.diagonal(A_blk, dim1=-2, dim2=-1)
                    tr_scale = torch.clamp(diag_blk.mean(dim=-1, keepdim=True), min=1e-6)
                    reg = torch.where(diag_blk > 1e-12, 1e-4 * tr_scale, torch.ones_like(diag_blk))
                    A_blk = A_blk + torch.diag_embed(reg)
                    mas_invs.append(torch.cholesky_inverse(torch.linalg.cholesky(A_blk)))

                def precond(r: torch.Tensor) -> torch.Tensor:
                    rf = r * mesh.free_f
                    r_lvls = [rf]; r_cur = rf
                    for lvl in mesh.levels:
                        rc = torch.zeros((lvl["num_coarse"], 3), device=dev, dtype=U.dtype)
                        rc.index_add_(0, lvl["cluster_id"], r_cur)
                        rc = rc * lvl["coarse_free"]
                        r_lvls.append(rc); r_cur = rc
                    z_lvls = []
                    for idx, lvl in enumerate(mesh.levels):
                        rl_pad = torch.cat([r_lvls[idx], torch.zeros((1, 3), device=dev, dtype=U.dtype)], dim=0)
                        r_blk = (rl_pad[lvl["blk_nodes"]] * lvl["blk_mask"][:, :, None]).reshape(lvl["num_coarse"], blk_dim, 1)
                        z_blk = torch.bmm(mas_invs[idx], r_blk).reshape(lvl["num_coarse"], k_max, 3) * lvl["blk_mask"][:, :, None]
                        zo = torch.zeros((lvl["num_prev"] + 1, 3), device=dev, dtype=U.dtype)
                        zo.index_add_(0, lvl["blk_nodes"].reshape(-1), z_blk.reshape(-1, 3))
                        z_lvls.append(zo[:-1])
                    u_c = None
                    for idx in reversed(range(1, len(z_lvls))):
                        u_c = z_lvls[idx] if u_c is None else (u_c + z_lvls[idx])
                        u_c = u_c[mesh.levels[idx - 1]["cluster_id"]]
                    return (z_lvls[0] if u_c is None else (z_lvls[0] + 0.5 * u_c)) * mesh.free_f

            sync_device(dev)
            t_setup_ms = (time.perf_counter() - t_pre0) * 1000.0

            b = -grad
            b_norm = float(torch.linalg.norm(b).item())
            x = torch.zeros_like(b)
            r = b.clone()
            z = precond(r)
            p = z.clone()
            rz = float(torch.sum(r * z).item())
            curve = [1.0]
            t_cg0 = time.perf_counter()
            for _k in range(max_cg):
                Ap = matvec(p)
                pAp = float(torch.sum(p * Ap).item())
                if not np.isfinite(pAp) or pAp <= 1e-24:
                    break
                alpha = rz / pAp
                x = x + alpha * p
                r = r - alpha * Ap
                rel = float(torch.linalg.norm(r).item()) / b_norm
                curve.append(rel)
                z = precond(r)
                rz_new = float(torch.sum(r * z).item())
                if not np.isfinite(rz_new) or rz_new <= 1e-24:
                    break
                p = z + (rz_new / rz) * p
                rz = rz_new
            sync_device(dev)
            t_cg_ms = (time.perf_counter() - t_cg0) * 1000.0
            out[pname] = {
                "svd_ms": t_svd_ms,
                "setup_ms": t_setup_ms,
                "cg_ms": t_cg_ms,
                "ms_per_cg": t_cg_ms / max(len(curve) - 1, 1),
                "res_at_10": curve[min(10, len(curve) - 1)],
                "res_at_25": curve[min(25, len(curve) - 1)],
                "res_at_50": curve[min(50, len(curve) - 1)],
                "curve": curve,
            }
    return out
