"""Provably safe parallel truncation: Local-LIT, 2D Boundary Planar-DAT, and exact 2D CCD."""

from __future__ import annotations

import numpy as np
import torch

from nepo.mesh import DiskMesh


def triangle_signed_double_area(U: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    """Compute twice the signed area (e1 x e2) of each triangle in F."""
    u0 = U[F[:, 0]]
    u1 = U[F[:, 1]]
    u2 = U[F[:, 2]]
    e1 = u1 - u0
    e2 = u2 - u0
    return e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]


def count_flipped_triangles(U: torch.Tensor, F: torch.Tensor, tol: float = 0.0) -> int:
    """Count triangles whose signed double area is <= tol."""
    return int((triangle_signed_double_area(U, F) <= tol).sum().item())


def triangle_max_safe_time(
    U: torch.Tensor,
    dU: torch.Tensor,
    F: torch.Tensor,
    min_area_ratio: float = 1e-6,
) -> torch.Tensor:
    """Exact per-triangle first time t* in (0, +inf) where signed area hits min_area_ratio * A_0.

    Solves a t^2 + b t + c_tilde = 0 via Citardauq's formula without cancellation.
    Returns t* clamped up to a large sentinel (e.g. 1e6 when no positive root exists).
    """
    u0 = U[F[:, 0]]
    u1 = U[F[:, 1]]
    u2 = U[F[:, 2]]
    v0 = dU[F[:, 0]]
    v1 = dU[F[:, 1]]
    v2 = dU[F[:, 2]]

    e1 = u1 - u0
    e2 = u2 - u0
    d1 = v1 - v0
    d2 = v2 - v0

    c = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    b = (e1[:, 0] * d2[:, 1] - e1[:, 1] * d2[:, 0]) + (d1[:, 0] * e2[:, 1] - d1[:, 1] * e2[:, 0])
    a = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]

    c_tilde = (1.0 - min_area_ratio) * c
    inf_val = torch.full_like(c, 1e6)

    # Already invalid at t = 0
    invalid0 = c <= 0.0

    # Linear edge case |a| tiny
    scale_ab = torch.maximum(torch.abs(b), torch.abs(c_tilde)) + 1e-30
    is_linear = torch.abs(a) <= 1e-12 * scale_ab
    t_lin = torch.where(b < -1e-30, -c_tilde / torch.where(b < -1e-30, b, -torch.ones_like(b)), inf_val)

    # Quadratic case
    disc = b * b - 4.0 * a * c_tilde
    has_real = disc >= 0.0
    sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))

    # Branch b < 0: smallest positive root is always 2*c_tilde / (-b + sqrt(disc))
    denom_neg_b = -b + sqrt_disc
    t_neg_b = (2.0 * c_tilde) / torch.where(denom_neg_b > 1e-30, denom_neg_b, torch.ones_like(denom_neg_b))

    # Branch b >= 0: positive root exists only when a < 0, equal to (b + sqrt(disc)) / (-2*a)
    neg_2a = -2.0 * a
    t_pos_b = torch.where(
        a < 0.0,
        (b + sqrt_disc) / torch.where(neg_2a > 1e-30, neg_2a, torch.ones_like(neg_2a)),
        inf_val,
    )

    t_quad = torch.where(has_real, torch.where(b < 0.0, t_neg_b, t_pos_b), inf_val)
    t_star = torch.where(is_linear, t_lin, t_quad)
    t_star = torch.where(invalid0, torch.zeros_like(t_star), t_star)
    return torch.clamp(t_star, min=0.0, max=1e6)


def global_max_safe_time(
    U: torch.Tensor,
    dU: torch.Tensor,
    F: torch.Tensor,
    gamma: float = 0.85,
    min_area_ratio: float = 1e-6,
) -> float:
    """Global conservative maximum safe step size in [0, 1] preventing any triangle flip."""
    t_star = triangle_max_safe_time(U, dU, F, min_area_ratio=min_area_ratio)
    t_min = float(t_star.min().item())
    if t_min >= 1.0:
        # Double-check end state area in case of FP32 rounding right at t=1
        if count_flipped_triangles(U + dU, F, tol=0.0) == 0:
            return 1.0
        return float(gamma)
    return max(0.0, min(1.0, gamma * t_min))


def local_injectivity_truncate(
    U: torch.Tensor,
    dU: torch.Tensor,
    F: torch.Tensor,
    gamma: float = 0.85,
    max_iters: int = 8,
    min_area_ratio: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local-LIT: iterative per-vertex damping preventing triangle inversion without global stalling.

    Returns (truncated_dU, alpha_per_vertex). Guaranteed to yield 0 flipped triangles when U
    starts strictly positive-area. Pure rigid translations keep alpha == 1 everywhere.
    """
    if min_area_ratio is None:
        min_area_ratio = 1e-5 if U.dtype == torch.float32 else 1e-10

    N = U.shape[0]
    alpha = torch.ones((N,), device=U.device, dtype=U.dtype)
    if F.numel() == 0:
        return dU, alpha

    # Quick check at alpha = 1
    c0 = triangle_signed_double_area(U, F)
    eps_area = min_area_ratio * torch.clamp(c0, min=1e-30)

    flat_F = F.reshape(-1)
    for _ in range(max_iters):
        cur_dU = alpha[:, None] * dU
        t_star = triangle_max_safe_time(U, cur_dU, F, min_area_ratio=min_area_ratio)
        end_area = triangle_signed_double_area(U + cur_dU, F)
        unsafe = (t_star <= 1.0) | (end_area <= eps_area)
        if not torch.any(unsafe):
            return cur_dU, alpha

        # Scale only vertices incident to unsafe triangles
        fac_tri = torch.where(
            t_star <= 1.0,
            gamma * torch.clamp(t_star, min=0.0, max=1.0),
            torch.where(unsafe, torch.full_like(t_star, 0.5 * gamma), torch.ones_like(t_star)),
        )
        fac_tri_3 = fac_tri[:, None].expand(-1, 3).reshape(-1)
        fac_vert = torch.ones((N,), device=U.device, dtype=U.dtype)
        fac_vert.scatter_reduce_(0, flat_F, fac_tri_3, reduce="amin", include_self=True)
        alpha = alpha * fac_vert

    # Provable fallback: if corner coupling left any stubborn triangle after max_iters,
    # shrink the already-localized cur_dU uniformly along the single ray U + t * cur_dU.
    cur_dU = alpha[:, None] * dU
    for _ in range(8):
        t_star = triangle_max_safe_time(U, cur_dU, F, min_area_ratio=min_area_ratio)
        end_area = triangle_signed_double_area(U + cur_dU, F)
        unsafe = (t_star <= 1.0) | (end_area <= eps_area)
        if not torch.any(unsafe):
            break
        t_min = float(t_star[unsafe].min().item())
        scale = max(0.0, min(0.5, gamma * t_min)) if t_min > 0.0 else 0.5
        if scale == 0.0:
            cur_dU = torch.zeros_like(cur_dU)
            alpha = torch.zeros_like(alpha)
            break
        alpha = alpha * scale
        cur_dU = alpha[:, None] * dU

    return cur_dU, alpha


def count_boundary_intersections(U: torch.Tensor, boundary_edges: torch.Tensor, tol: float = 1e-12) -> int:
    """Exact 2D boundary self-intersection count across all non-adjacent boundary segment pairs."""
    B = int(boundary_edges.shape[0])
    if B <= 3:
        return 0
    U_np = U.detach().cpu().double().numpy()
    be_np = boundary_edges.detach().cpu().numpy()
    A = U_np[be_np[:, 0]]  # (B, 2)
    C = U_np[be_np[:, 1]]  # (B, 2)

    seg_min = np.minimum(A, C)
    seg_max = np.maximum(A, C)

    def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    count = 0
    for i in range(B):
        # Test j > i not sharing an endpoint with i
        j_start = i + 2
        j_end = B - 1 if i == 0 else B
        if j_start >= j_end:
            continue
        # AABB filter
        overlap = (
            (seg_max[i, 0] >= seg_min[j_start:j_end, 0] - tol)
            & (seg_min[i, 0] <= seg_max[j_start:j_end, 0] + tol)
            & (seg_max[i, 1] >= seg_min[j_start:j_end, 1] - tol)
            & (seg_min[i, 1] <= seg_max[j_start:j_end, 1] + tol)
        )
        js = np.where(overlap)[0] + j_start
        if js.size == 0:
            continue
        p1 = A[i][None, :]
        q1 = C[i][None, :]
        p2 = A[js]
        q2 = C[js]

        o1 = _orient(p1, q1, p2)
        o2 = _orient(p1, q1, q2)
        o3 = _orient(p2, q2, p1)
        o4 = _orient(p2, q2, q1)

        proper = ((o1 > tol) & (o2 < -tol) | (o1 < -tol) & (o2 > tol)) & (
            (o3 > tol) & (o4 < -tol) | (o3 < -tol) & (o4 > tol)
        )
        # Also check near-collinear / touching intersections
        scale = np.maximum(
            np.linalg.norm(q1 - p1, axis=1) * np.linalg.norm(q2 - p2, axis=1), 1e-30
        )
        col = (np.abs(o1) <= tol * scale) & (np.abs(o2) <= tol * scale) & (np.abs(o3) <= tol * scale) & (np.abs(o4) <= tol * scale)
        # Collinear segments whose AABBs overlap (already passed AABB test) intersect
        count += int(np.sum(proper | col))

        # Check vertex-on-segment (non-collinear T-junction)
        non_col_touch = (~proper) & (~col) & (
            ((o1 * o2 <= tol * scale) & (o3 * o4 <= tol * scale))
        )
        # Filter stricter: only count T-junction if strictly inside or touching within tol
        if np.any(non_col_touch):
            for idx in np.where(non_col_touch)[0]:
                # Exact check via segment parameter distance
                if _segments_intersect_exact(p1[0], q1[0], p2[idx], q2[idx], tol):
                    count += 1
    return count


def _segments_intersect_exact(p1, q1, p2, q2, tol: float = 1e-12) -> bool:
    """Exact 2D closed segment intersection test for disjoint-endpoint pairs."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p2 - p1
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    r_x_d2 = float(r[0] * d2[1] - r[1] * d2[0])
    r_x_d1 = float(r[0] * d1[1] - r[1] * d1[0])
    if abs(denom) > tol * (abs(d1[0]) + abs(d1[1]) + 1e-30) * (abs(d2[0]) + abs(d2[1]) + 1e-30):
        t = r_x_d2 / denom
        u = r_x_d1 / denom
        return (-tol <= t <= 1.0 + tol) and (-tol <= u <= 1.0 + tol)
    return False


def _boundary_ccd_first_hit(
    U: torch.Tensor,
    dU: torch.Tensor,
    boundary_loop: torch.Tensor,
    boundary_edges: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[bool, torch.Tensor, float]:
    """Check continuous vertex-edge collisions along t in [0, 1] for non-adjacent boundary pairs.

    Returns (has_collision, vertex_scale_mask_or_factor, min_toi).
    """
    B = int(boundary_loop.shape[0])
    N = U.shape[0]
    if B <= 4:
        return False, torch.ones((N,), device=U.device, dtype=U.dtype), 1.0

    U0 = U
    U1 = U + dU
    pv0, pv1 = U0[boundary_loop], U1[boundary_loop]
    pa0, pa1 = U0[boundary_edges[:, 0]], U1[boundary_edges[:, 0]]
    pb0, pb1 = U0[boundary_edges[:, 1]], U1[boundary_edges[:, 1]]

    v_min = torch.minimum(pv0, pv1) - 1e-6
    v_max = torch.maximum(pv0, pv1) + 1e-6
    e_min = torch.minimum(torch.minimum(pa0, pa1), torch.minimum(pb0, pb1)) - 1e-6
    e_max = torch.maximum(torch.maximum(pa0, pa1), torch.maximum(pb0, pb1)) + 1e-6

    v_idx_all = torch.arange(B, device=U.device)
    dv_all = dU[boundary_loop]
    da_all = dU[boundary_edges[:, 0]]
    db_all = dU[boundary_edges[:, 1]]

    min_toi = 1.0
    hit_any = False
    vert_toi = torch.ones((N,), device=U.device, dtype=U.dtype)

    for start in range(0, B, chunk_size):
        end = min(start + chunk_size, B)
        e_idx = torch.arange(start, end, device=U.device)
        # Exclude endpoint pairs (diff == 0 or diff == 1)
        diff = (v_idx_all[:, None] - e_idx[None, :]) % B
        non_endpoint = (diff != 0) & (diff != 1)

        swept_overlap = (
            (v_max[:, None, 0] >= e_min[None, start:end, 0])
            & (v_min[:, None, 0] <= e_max[None, start:end, 0])
            & (v_max[:, None, 1] >= e_min[None, start:end, 1])
            & (v_min[:, None, 1] <= e_max[None, start:end, 1])
        )
        cand = non_endpoint & swept_overlap
        vi, ej_local = torch.nonzero(cand, as_tuple=True)
        if vi.numel() == 0:
            continue
        ej = ej_local + start

        # Solve (p(t) - a(t)) x (b(t) - a(t)) = 0
        p = pv0[vi]
        dp = dv_all[vi]
        a_pt = pa0[ej]
        da = da_all[ej]
        b_pt = pb0[ej]
        db = db_all[ej]

        r0 = p - a_pt
        dr = dp - da
        s0 = b_pt - a_pt
        ds = db - da

        qa = dr[:, 0] * ds[:, 1] - dr[:, 1] * ds[:, 0]
        qb = (r0[:, 0] * ds[:, 1] - r0[:, 1] * ds[:, 0]) + (dr[:, 0] * s0[:, 1] - dr[:, 1] * s0[:, 0])
        qc = r0[:, 0] * s0[:, 1] - r0[:, 1] * s0[:, 0]

        disc = qb * qb - 4.0 * qa * qc
        # Evaluate candidate t roots in [0, 1]
        is_lin = torch.abs(qa) <= 1e-12 * (torch.abs(qb) + torch.abs(qc) + 1e-20)
        sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))

        # Two candidate roots for quadratic, one for linear
        denom_q = torch.where(torch.abs(qa) > 1e-20, 2.0 * qa, torch.ones_like(qa))
        t1 = torch.where(is_lin, -qc / torch.where(torch.abs(qb) > 1e-20, qb, torch.ones_like(qb)), (-qb - sqrt_d) / denom_q)
        t2 = torch.where(is_lin, torch.full_like(t1, -1.0), (-qb + sqrt_d) / denom_q)

        valid_disc = is_lin | (disc >= 0.0)

        for t_cand in (t1, t2):
            in_t = valid_disc & (t_cand >= 0.0) & (t_cand <= 1.0)
            if not torch.any(in_t):
                continue
            tc = t_cand[in_t]
            pt_t = p[in_t] + tc[:, None] * dp[in_t]
            a_t = a_pt[in_t] + tc[:, None] * da[in_t]
            b_t = b_pt[in_t] + tc[:, None] * db[in_t]
            ab_t = b_t - a_t
            ab2 = torch.sum(ab_t * ab_t, dim=-1) + 1e-24
            proj = torch.sum((pt_t - a_t) * ab_t, dim=-1) / ab2
            # Distance orthogonal check as sanity + segment bounds
            perp = (pt_t - a_t)[:, 0] * ab_t[:, 1] - (pt_t - a_t)[:, 1] * ab_t[:, 0]
            scale = torch.sqrt(ab2) * (torch.linalg.norm(pt_t - a_t, dim=-1) + 1e-12)
            on_seg = (proj >= -1e-4) & (proj <= 1.0 + 1e-4) & (torch.abs(perp) <= 1e-4 * torch.clamp(scale, min=1e-12))
            if torch.any(on_seg):
                hit_any = True
                t_hits = tc[on_seg]
                local_min = float(t_hits.min().item())
                min_toi = min(min_toi, local_min)
                safe_t = torch.clamp(0.8 * t_hits, min=0.0, max=1.0)
                idx_v = boundary_loop[vi[in_t][on_seg]]
                idx_a = boundary_edges[ej[in_t][on_seg], 0]
                idx_b = boundary_edges[ej[in_t][on_seg], 1]
                vert_toi.scatter_reduce_(0, idx_v, safe_t, reduce="amin", include_self=True)
                vert_toi.scatter_reduce_(0, idx_a, safe_t, reduce="amin", include_self=True)
                vert_toi.scatter_reduce_(0, idx_b, safe_t, reduce="amin", include_self=True)

    return hit_any, vert_toi, min_toi


def boundary_dat_truncate(
    U: torch.Tensor,
    dU: torch.Tensor,
    mesh: DiskMesh,
    r_q: float,
    gamma: float = 0.85,
    chunk_size: int = 256,
) -> torch.Tensor:
    """2D Planar-DAT half-plane truncation for non-adjacent boundary vertex-edge pairs.

    Leaves tangential boundary motion unconstrained while capping inward normal approach
    to <= gamma * d / 2 per primitive, plus exact 2D boundary CCD verification.
    """
    B = int(mesh.boundary_loop.shape[0])
    if B <= 4 or r_q <= 0.0:
        return dU

    dU_out = dU.clone()
    bnd_v = mesh.boundary_loop
    bnd_e = mesh.boundary_edges
    P_v = U[bnd_v]
    P_a = U[bnd_e[:, 0]]
    P_b = U[bnd_e[:, 1]]
    v_idx_all = torch.arange(B, device=U.device)

    # Swept AABB query over candidate moving pairs
    for _ in range(2):
        U_end = U + dU_out
        pv_end = U_end[bnd_v]
        pa_end = U_end[bnd_e[:, 0]]
        pb_end = U_end[bnd_e[:, 1]]

        v_min = torch.minimum(P_v, pv_end) - r_q
        v_max = torch.maximum(P_v, pv_end) + r_q
        e_min = torch.minimum(torch.minimum(P_a, pa_end), torch.minimum(P_b, pb_end)) - r_q
        e_max = torch.maximum(torch.maximum(P_a, pa_end), torch.maximum(P_b, pb_end)) + r_q

        for start in range(0, B, chunk_size):
            end = min(start + chunk_size, B)
            e_idx = torch.arange(start, end, device=U.device)
            diff = (v_idx_all[:, None] - e_idx[None, :]) % B
            non_adj = (diff > 2) & (diff < B - 1)
            overlap = (
                (v_max[:, None, 0] >= e_min[None, start:end, 0])
                & (v_min[:, None, 0] <= e_max[None, start:end, 0])
                & (v_max[:, None, 1] >= e_min[None, start:end, 1])
                & (v_min[:, None, 1] <= e_max[None, start:end, 1])
            )
            cand = non_adj & overlap
            vi, ej_local = torch.nonzero(cand, as_tuple=True)
            if vi.numel() == 0:
                continue
            ej = ej_local + start

            pv = P_v[vi]
            pa = P_a[ej]
            pb = P_b[ej]
            ab = pb - pa
            ab_len2 = torch.sum(ab * ab, dim=-1) + 1e-24
            t = torch.clamp(torch.sum((pv - pa) * ab, dim=-1) / ab_len2, 0.0, 1.0)
            q = pa + t[:, None] * ab
            r = pv - q
            d = torch.sqrt(torch.sum(r * r, dim=-1) + 1e-24)

            # Only constrain pairs whose swept displacements could bring them within contact
            idx_v = bnd_v[vi]
            idx_a = bnd_e[ej, 0]
            idx_b = bnd_e[ej, 1]
            dv = dU_out[idx_v]
            da = dU_out[idx_a]
            db = dU_out[idx_b]

            n = r / d[:, None]  # edge -> vertex normal
            allow = 0.5 * gamma * d

            # Planar-DAT: cap motion of v along -n, and motion of a, b along +n
            vn = torch.sum(dv * n, dim=-1)
            an = torch.sum(da * n, dim=-1)
            bn = torch.sum(db * n, dim=-1)

            clip_v = torch.clamp(-(vn + allow), min=0.0)  # positive amount to push back along +n
            clip_a = torch.clamp(an - allow, min=0.0)     # positive amount to push back along -n
            clip_b = torch.clamp(bn - allow, min=0.0)

            active_v = clip_v > 0.0
            active_a = clip_a > 0.0
            active_b = clip_b > 0.0
            if not (torch.any(active_v) or torch.any(active_a) or torch.any(active_b)):
                continue

            # If a vertex faces multiple half-planes, compute max required normal pushback per vertex
            if torch.any(active_v):
                push_v = torch.zeros_like(dU_out)
                # Take worst-case per-pair normal correction weighted or projected iteratively
                # Using max-projection via scatter_add averaged by active count or direct sequential update
                corr_v = (clip_v[active_v])[:, None] * n[active_v]
                cnt_v = torch.zeros((U.shape[0], 1), device=U.device, dtype=U.dtype)
                ones = torch.ones((corr_v.shape[0], 1), device=U.device, dtype=U.dtype)
                push_v.index_add_(0, idx_v[active_v], corr_v)
                cnt_v.index_add_(0, idx_v[active_v], ones)
                mask_cnt = cnt_v[:, 0] > 0
                dU_out[mask_cnt] = dU_out[mask_cnt] + push_v[mask_cnt] / cnt_v[mask_cnt]

            if torch.any(active_a):
                push_a = torch.zeros_like(dU_out)
                cnt_a = torch.zeros((U.shape[0], 1), device=U.device, dtype=U.dtype)
                corr_a = -(clip_a[active_a])[:, None] * n[active_a]
                ones = torch.ones((corr_a.shape[0], 1), device=U.device, dtype=U.dtype)
                push_a.index_add_(0, idx_a[active_a], corr_a)
                cnt_a.index_add_(0, idx_a[active_a], ones)
                mask_cnt = cnt_a[:, 0] > 0
                dU_out[mask_cnt] = dU_out[mask_cnt] + push_a[mask_cnt] / cnt_a[mask_cnt]

            if torch.any(active_b):
                push_b = torch.zeros_like(dU_out)
                cnt_b = torch.zeros((U.shape[0], 1), device=U.device, dtype=U.dtype)
                corr_b = -(clip_b[active_b])[:, None] * n[active_b]
                ones = torch.ones((corr_b.shape[0], 1), device=U.device, dtype=U.dtype)
                push_b.index_add_(0, idx_b[active_b], corr_b)
                cnt_b.index_add_(0, idx_b[active_b], ones)
                mask_cnt = cnt_b[:, 0] > 0
                dU_out[mask_cnt] = dU_out[mask_cnt] + push_b[mask_cnt] / cnt_b[mask_cnt]

    return dU_out


def global_bijective_truncate(
    U: torch.Tensor,
    dU: torch.Tensor,
    mesh: DiskMesh,
    use_boundary_dat: bool = True,
    r_q: float = 0.05,
    gamma: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Guarantee both strict local injectivity (0 flips) and boundary bijectivity (0 self-intersections)."""
    dU_cur = dU
    if use_boundary_dat and mesh.boundary_edges.shape[0] > 4:
        dU_cur = boundary_dat_truncate(U, dU_cur, mesh, r_q=r_q, gamma=gamma)

    dU_safe, alpha = local_injectivity_truncate(U, dU_cur, mesh.F, gamma=gamma)

    if use_boundary_dat and mesh.boundary_edges.shape[0] > 4:
        # Exact continuous + discrete boundary self-intersection verification
        for rnd in range(8):
            hit, vert_toi, min_toi = _boundary_ccd_first_hit(
                U, dU_safe, mesh.boundary_loop, mesh.boundary_edges
            )
            has_end_cross = count_boundary_intersections(U + dU_safe, mesh.boundary_edges) > 0
            if not hit and not has_end_cross:
                break
            if rnd < 4 and hit:
                dU_safe = dU_safe * vert_toi[:, None]
            elif hit and min_toi < 1.0:
                dU_safe = dU_safe * max(0.0, 0.75 * min_toi)
            if count_boundary_intersections(U + dU_safe, mesh.boundary_edges) > 0:
                dU_safe = dU_safe * (0.5 * gamma)
            dU_safe, alpha2 = local_injectivity_truncate(U, dU_safe, mesh.F, gamma=gamma)
            alpha = alpha * alpha2
        if count_boundary_intersections(U + dU_safe, mesh.boundary_edges) > 0:
            dU_safe = torch.zeros_like(dU_safe)
            alpha = torch.zeros_like(alpha)

    return dU_safe, alpha
