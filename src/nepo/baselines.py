"""Classical parameterization baselines: SLIM, L-BFGS, and Diagonal-Newton + Local-LIT."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from nepo.energies import (
    EnergyType,
    combine_with_boundary_repulsion,
    compute_deformation_gradient,
    evaluate_mesh_energy,
    signed_svd_2x2,
    spd_2x2_sqrt_and_inv_sqrt,
    symmetric_dirichlet,
)
from nepo.mesh import DiskMesh
from nepo.truncation import (
    count_boundary_intersections,
    count_flipped_triangles,
    global_bijective_truncate,
    global_max_safe_time,
    local_injectivity_truncate,
)
from nepo.utils import sync_device


@dataclass
class SolverResult:
    """Unified trajectory and summary metrics for any iterative parameterization solver."""

    method: str
    U: torch.Tensor
    energies: list[float]
    times: list[float]
    grad_norms: list[float]
    min_dets: list[float]
    num_flips: int
    num_bnd_cross: int
    converged: bool = False
    safeguard_triggers: int = 0
    extra: dict[str, float] = field(default_factory=dict)


def _untangle_eps_at(it: int, max_iters: int, eps_start: float, eps_end: float | None) -> float:
    if eps_end is None:
        return eps_start
    frac = min(1.0, it / max(max_iters - 1, 1))
    return eps_start * ((eps_end / max(eps_start, 1e-12)) ** frac)


def _eval_total(
    U: torch.Tensor,
    mesh: DiskMesh,
    energy_type: EnergyType,
    compute_hess: bool,
    use_boundary_repulsion: bool,
    r_c: float,
    k_c: float,
    untangle_eps: float = 0.05,
    pin_boundary: bool = False,
):
    ev = evaluate_mesh_energy(
        U, mesh, energy_type=energy_type, compute_hess=compute_hess, untangle_eps=untangle_eps
    )
    if use_boundary_repulsion:
        ev = combine_with_boundary_repulsion(U, mesh, ev, r_c=r_c, k_c=k_c)
    if pin_boundary:
        mask = (~mesh.is_boundary).to(dtype=ev.grad.dtype)[:, None]
        ev.grad = ev.grad * mask
        if ev.local_step is not None:
            ev.local_step = ev.local_step * mask
    return ev


def run_slim(
    mesh: DiskMesh,
    U_init: torch.Tensor,
    max_iters: int = 100,
    tol: float = 1e-6,
    use_boundary_repulsion: bool = False,
    r_c: float = 0.05,
    k_c: float = 100.0,
) -> SolverResult:
    """Run SLIM (Rabinovich et al. 2017) for Symmetric Dirichlet on CPU FP64 with exact sparse solve."""
    mesh64 = mesh.to("cpu", torch.float64)
    U = U_init.detach().to("cpu").to(torch.float64).clone()
    F_np = mesh64.F.numpy()
    w_np = mesh64.rest_grad_w.numpy()   # (M, 3, 2)
    area_np = mesh64.rest_area.numpy()  # (M,)
    N = mesh64.num_vertices
    M = mesh64.num_faces

    # Prebuild sparse DOF pattern (36 entries per triangle for 2x2 blocks across 3x3 corners)
    # Using vectorized COO assembly over corners (k, l) in {0,1,2}^2
    k_idx = np.repeat(np.arange(3), 3)
    l_idx = np.tile(np.arange(3), 3)
    vk = F_np[:, k_idx]  # (M, 9)
    vl = F_np[:, l_idx]  # (M, 9)
    # 2x2 block rows/cols for each (m, 9) pair -> (M, 9, 2, 2)
    rows = np.empty((M, 9, 2, 2), dtype=np.int64)
    cols = np.empty((M, 9, 2, 2), dtype=np.int64)
    for a in range(2):
        for b in range(2):
            rows[:, :, a, b] = 2 * vk + a
            cols[:, :, a, b] = 2 * vl + b
    rows_flat = rows.ravel()
    cols_flat = cols.ravel()
    # Dot products w_{T,k} . w_{T,l} -> (M, 9)
    ww = np.sum(w_np[:, k_idx, :] * w_np[:, l_idx, :], axis=-1) * area_np[:, None]

    # Pin vertex 0 (DOFs 0, 1) to remove free-boundary translation nullspace
    free_mask = np.ones(2 * N, dtype=bool)
    free_mask[:2] = False
    free_dofs = np.where(free_mask)[0]

    ev = _eval_total(U, mesh64, "sd", compute_hess=False, use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c)
    energies = [float(ev.energy.item())]
    times = [0.0]
    grad_norms = [float(torch.linalg.norm(ev.grad).item())]
    min_dets = [float(ev.min_det.item())]

    t_start = time.perf_counter()
    converged = False

    for _ in range(max_iters):
        if grad_norms[-1] < tol:
            converged = True
            break

        # Compute per-triangle SLIM weights W_T^2 = U_svd diag(w1^2, w2^2) U_svd^T
        with torch.no_grad():
            J = compute_deformation_gradient(U, mesh64)
            U_svd, s1, s2, _ = signed_svd_2x2(J)
            s1c = torch.clamp(s1, min=1e-6)
            s2c = torch.clamp(s2, min=1e-6)
            w1_sq = 1.0 + 1.0 / s1c + 1.0 / (s1c**2) + 1.0 / (s1c**3)
            w2_sq = 1.0 + 1.0 / s2c + 1.0 / (s2c**2) + 1.0 / (s2c**3)
            # W2 = U diag(w1_sq, w2_sq) U^T -> (M, 2, 2)
            W2 = torch.bmm(U_svd * torch.stack([w1_sq, w2_sq], dim=-1)[:, None, :], U_svd.transpose(1, 2))
            W2_np = W2.numpy()

        vals = (ww[:, :, None, None] * W2_np[:, None, :, :]).ravel()
        K = sp.csc_matrix((vals, (rows_flat, cols_flat)), shape=(2 * N, 2 * N))
        K_ff = K[free_dofs][:, free_dofs].tocsc()

        g_np = ev.grad.numpy().ravel()
        rhs = -g_np[free_dofs]
        # Small Tikhonov regularization for extreme conditioning safety
        K_ff = K_ff + 1e-12 * sp.eye(free_dofs.shape[0], format="csc")
        dx_free = spla.spsolve(K_ff, rhs)
        dU_np = np.zeros((N, 2), dtype=np.float64)
        dU_np.ravel()[free_dofs] = dx_free
        dU = torch.from_numpy(dU_np)

        # Ensure descent
        g_dot_d = float(torch.sum(ev.grad * dU).item())
        if not np.isfinite(g_dot_d) or g_dot_d >= 0.0:
            dU = -ev.grad
            g_dot_d = float(torch.sum(ev.grad * dU).item())

        # Exact flip-preventing step cap + Armijo line search
        t = global_max_safe_time(U, dU, mesh64.F, gamma=0.9, min_area_ratio=1e-10)
        if use_boundary_repulsion and t > 0.0:
            # Also ensure boundary doesn't self-intersect along the line
            dU_cap = t * dU
            dU_safe, _ = global_bijective_truncate(U, dU_cap, mesh64, use_boundary_dat=True, r_q=r_c * 1.2)
            # Simple global scaling if boundary hit occurred
            if torch.max(torch.abs(dU_safe - dU_cap)).item() > 1e-12:
                ratio = float((torch.linalg.norm(dU_safe) / (torch.linalg.norm(dU) + 1e-30)).item())
                t = min(t, max(1e-6, ratio))

        e0 = energies[-1]
        accepted = False
        for _ls in range(25):
            U_cand = U + t * dU
            if count_flipped_triangles(U_cand, mesh64.F) == 0:
                if not use_boundary_repulsion or count_boundary_intersections(U_cand, mesh64.boundary_edges) == 0:
                    ev_cand = _eval_total(
                        U_cand, mesh64, "sd", compute_hess=False,
                        use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c
                    )
                    if float(ev_cand.energy.item()) <= e0 + 1e-4 * t * g_dot_d:
                        U = U_cand
                        ev = ev_cand
                        accepted = True
                        break
            t *= 0.5
        if not accepted:
            break

        energies.append(float(ev.energy.item()))
        times.append(time.perf_counter() - t_start)
        grad_norms.append(float(torch.linalg.norm(ev.grad).item()))
        min_dets.append(float(ev.min_det.item()))

    return SolverResult(
        method="SLIM",
        U=U.to(dtype=mesh.dtype).to(device=mesh.device),
        energies=energies,
        times=times,
        grad_norms=grad_norms,
        min_dets=min_dets,
        num_flips=count_flipped_triangles(U, mesh64.F),
        num_bnd_cross=count_boundary_intersections(U, mesh64.boundary_edges),
        converged=converged,
    )


def run_lbfgs(
    mesh: DiskMesh,
    U_init: torch.Tensor,
    energy_type: EnergyType = "sd",
    max_iters: int = 200,
    history_size: int = 10,
    tol: float = 1e-6,
    use_boundary_repulsion: bool = False,
    r_c: float = 0.05,
    k_c: float = 100.0,
    prevent_flips: bool = True,
    pin_boundary: bool = False,
    untangle_eps_start: float = 0.05,
    untangle_eps_end: float | None = None,
) -> SolverResult:
    """Matrix-free L-BFGS with flip-preventing global CCD + Armijo backtracking line search."""
    U = U_init.detach().clone()
    dev = mesh.device
    eps0 = _untangle_eps_at(0, max_iters, untangle_eps_start, untangle_eps_end)
    ev = _eval_total(
        U, mesh, energy_type, compute_hess=False,
        use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c,
        untangle_eps=eps0, pin_boundary=pin_boundary,
    )

    energies = [float(ev.energy.item())]
    times = [0.0]
    grad_norms = [float(torch.linalg.norm(ev.grad).item())]
    min_dets = [float(ev.min_det.item())]

    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    rho_hist: list[float] = []

    sync_device(dev)
    t_start = time.perf_counter()
    converged = False
    bnd_mask = (~mesh.is_boundary).to(dtype=U.dtype)[:, None] if pin_boundary else None

    for it in range(max_iters):
        eps_cur = _untangle_eps_at(it, max_iters, untangle_eps_start, untangle_eps_end)
        g = ev.grad
        if grad_norms[-1] < tol and energy_type != "untangle":
            converged = True
            break

        # Two-loop L-BFGS recursion
        q = g.clone()
        alphas: list[float] = []
        for s_vec, y_vec, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho * float(torch.sum(s_vec * q).item())
            alphas.append(a)
            q = q - a * y_vec
        if len(y_hist) > 0:
            y_last = y_hist[-1]
            s_last = s_hist[-1]
            yy = float(torch.sum(y_last * y_last).item())
            sy = float(torch.sum(s_last * y_last).item())
            gamma_h = sy / max(yy, 1e-20)
            r = gamma_h * q
        else:
            r = q / max(float(torch.linalg.norm(g).item()), 1.0)

        for s_vec, y_vec, rho, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b = rho * float(torch.sum(y_vec * r).item())
            r = r + (a - b) * s_vec
        dU = -r
        if bnd_mask is not None:
            dU = dU * bnd_mask

        g_dot_d = float(torch.sum(g * dU).item())
        if not np.isfinite(g_dot_d) or g_dot_d >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            dU = -g / max(float(torch.linalg.norm(g).item()), 1.0)
            g_dot_d = float(torch.sum(g * dU).item())

        t = 1.0
        if prevent_flips and energy_type in ("sd", "arap"):
            t = min(1.0, global_max_safe_time(U, dU, mesh.F, gamma=0.9))
            if t == 0.0:
                t = 1e-4

        e0 = float(ev.energy.item())
        accepted = False
        for _ls in range(25):
            U_cand = U + t * dU
            valid = True
            if prevent_flips and energy_type in ("sd", "arap"):
                valid = count_flipped_triangles(U_cand, mesh.F) == 0
            if valid and use_boundary_repulsion:
                valid = count_boundary_intersections(U_cand, mesh.boundary_edges) == 0
            if valid:
                ev_cand = _eval_total(
                    U_cand, mesh, energy_type, compute_hess=False,
                    use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c,
                    untangle_eps=eps_cur, pin_boundary=pin_boundary,
                )
                e_cand = float(ev_cand.energy.item())
                if np.isfinite(e_cand) and e_cand <= e0 + 1e-4 * t * g_dot_d:
                    s_new = U_cand - U
                    y_new = ev_cand.grad - g
                    sy_new = float(torch.sum(s_new * y_new).item())
                    if sy_new > 1e-16:
                        if len(s_hist) >= history_size:
                            s_hist.pop(0)
                            y_hist.pop(0)
                            rho_hist.pop(0)
                        s_hist.append(s_new)
                        y_hist.append(y_new)
                        rho_hist.append(1.0 / sy_new)
                    U = U_cand
                    eps_next = _untangle_eps_at(it + 1, max_iters, untangle_eps_start, untangle_eps_end)
                    if eps_next != eps_cur:
                        ev = _eval_total(
                            U, mesh, energy_type, compute_hess=False,
                            use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c,
                            untangle_eps=eps_next, pin_boundary=pin_boundary,
                        )
                    else:
                        ev = ev_cand
                    accepted = True
                    break
            t *= 0.5
        if not accepted:
            break

        sync_device(dev)
        energies.append(float(ev.energy.item()))
        times.append(time.perf_counter() - t_start)
        grad_norms.append(float(torch.linalg.norm(ev.grad).item()))
        min_dets.append(float(ev.min_det.item()))

    return SolverResult(
        method="L-BFGS",
        U=U,
        energies=energies,
        times=times,
        grad_norms=grad_norms,
        min_dets=min_dets,
        num_flips=count_flipped_triangles(U, mesh.F),
        num_bnd_cross=count_boundary_intersections(U, mesh.boundary_edges),
        converged=converged,
    )


def _galerkin_bpx_direction(
    mesh: DiskMesh,
    ev,
    w_coarse: float,
    pin_boundary: bool,
) -> torch.Tensor:
    """Compute exact seam-triangle Galerkin BPX preconditioned direction on UV coordinates."""
    lvls = mesh.coarse_levels
    hc_flat = ev.corner_hess.reshape(-1, 2, 2) if ev.corner_hess is not None else None
    if len(lvls) == 0 or hc_flat is None:
        return ev.local_step

    g_cur = ev.grad
    g_lvls: list[torch.Tensor] = []
    dev = ev.grad.device
    dtype = ev.grad.dtype
    for lvl in lvls:
        g_c = torch.zeros((lvl.num_coarse, 2), device=dev, dtype=dtype)
        g_c.index_add_(0, lvl.cluster_id, g_cur)
        if pin_boundary:
            g_c = g_c * (~lvl.has_boundary).to(dtype=dtype)[:, None]
        g_lvls.append(g_c)
        g_cur = g_c

    u_c: torch.Tensor | None = None
    for idx in reversed(range(len(lvls))):
        lvl = lvls[idx]
        if lvl.num_coarse <= 1:
            du_c = torch.zeros_like(g_lvls[idx])
        else:
            H_l = torch.zeros((lvl.num_coarse, 2, 2), device=dev, dtype=dtype)
            if lvl.gal_dst_cluster.numel() > 0:
                H_l.index_add_(0, lvl.gal_dst_cluster, hc_flat[lvl.gal_src_flat])
            if ev.extra_diag_hess is not None:
                H_l.index_add_(0, lvl.fine_to_cluster, ev.extra_diag_hess)
            _, H_is = spd_2x2_sqrt_and_inv_sqrt(H_l, mu_abs=1e-6, mu_rel=1e-5)
            du_c = -torch.bmm(H_is, torch.bmm(H_is, g_lvls[idx][:, :, None])).squeeze(-1)
            if pin_boundary:
                du_c = du_c * (~lvl.has_boundary).to(dtype=dtype)[:, None]
            else:
                du_c = du_c - du_c.mean(dim=0, keepdim=True)
        u_c = du_c if u_c is None else (u_c + du_c)
        u_c = u_c[lvl.cluster_id]

    assert u_c is not None
    return ev.local_step + w_coarse * u_c


def _run_preconditioned_lit(
    method_name: str,
    mesh: DiskMesh,
    U_init: torch.Tensor,
    energy_type: EnergyType = "sd",
    max_iters: int = 200,
    step_scale: float = 0.5,
    w_coarse: float = 0.0,
    tol: float = 1e-6,
    use_boundary_repulsion: bool = False,
    r_c: float = 0.05,
    k_c: float = 100.0,
    pin_boundary: bool = False,
    untangle_eps_start: float = 0.05,
    untangle_eps_end: float | None = None,
) -> SolverResult:
    """Shared solver loop for Diagonal-Newton+LIT and Exact Seam-Triangle Galerkin BPX+LIT."""
    U = U_init.detach().clone()
    dev = mesh.device
    eps0 = _untangle_eps_at(0, max_iters, untangle_eps_start, untangle_eps_end)
    ev = _eval_total(
        U, mesh, energy_type, compute_hess=True,
        use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c,
        untangle_eps=eps0, pin_boundary=pin_boundary,
    )

    energies = [float(ev.energy.item())]
    times = [0.0]
    grad_norms = [float(torch.linalg.norm(ev.grad).item())]
    min_dets = [float(ev.min_det.item())]

    sync_device(dev)
    t_start = time.perf_counter()
    converged = False

    for it in range(max_iters):
        if grad_norms[-1] < tol and energy_type != "untangle":
            converged = True
            break
        raw_dir = (
            _galerkin_bpx_direction(mesh, ev, w_coarse=w_coarse, pin_boundary=pin_boundary)
            if w_coarse > 0.0
            else ev.local_step
        )
        dU = step_scale * raw_dir
        if pin_boundary:
            dU = dU * (~mesh.is_boundary).to(dtype=dU.dtype)[:, None]
        else:
            dU = dU - dU.mean(dim=0, keepdim=True)
        if energy_type in ("sd", "arap"):
            if use_boundary_repulsion:
                dU_safe, _ = global_bijective_truncate(U, dU, mesh, use_boundary_dat=True, r_q=r_c * 1.2)
            else:
                dU_safe, _ = local_injectivity_truncate(U, dU, mesh.F)
        else:
            dU_safe = dU
        U = U + dU_safe
        eps_next = _untangle_eps_at(it + 1, max_iters, untangle_eps_start, untangle_eps_end)
        ev = _eval_total(
            U, mesh, energy_type, compute_hess=True,
            use_boundary_repulsion=use_boundary_repulsion, r_c=r_c, k_c=k_c,
            untangle_eps=eps_next, pin_boundary=pin_boundary,
        )

        sync_device(dev)
        energies.append(float(ev.energy.item()))
        times.append(time.perf_counter() - t_start)
        grad_norms.append(float(torch.linalg.norm(ev.grad).item()))
        min_dets.append(float(ev.min_det.item()))

    return SolverResult(
        method=method_name,
        U=U,
        energies=energies,
        times=times,
        grad_norms=grad_norms,
        min_dets=min_dets,
        num_flips=count_flipped_triangles(U, mesh.F),
        num_bnd_cross=count_boundary_intersections(U, mesh.boundary_edges),
        converged=converged,
    )


def run_diagonal_newton_lit(
    mesh: DiskMesh,
    U_init: torch.Tensor,
    energy_type: EnergyType = "sd",
    max_iters: int = 200,
    step_scale: float = 0.5,
    tol: float = 1e-6,
    use_boundary_repulsion: bool = False,
    r_c: float = 0.05,
    k_c: float = 100.0,
    pin_boundary: bool = False,
    untangle_eps_start: float = 0.05,
    untangle_eps_end: float | None = None,
) -> SolverResult:
    """Ablation baseline: pure local 2x2 SPD Diagonal-Newton (-H_{ii}^{-1} g_i) + Local-LIT (no GNN)."""
    return _run_preconditioned_lit(
        method_name="DiagNewton+LIT",
        mesh=mesh,
        U_init=U_init,
        energy_type=energy_type,
        max_iters=max_iters,
        step_scale=step_scale,
        w_coarse=0.0,
        tol=tol,
        use_boundary_repulsion=use_boundary_repulsion,
        r_c=r_c,
        k_c=k_c,
        pin_boundary=pin_boundary,
        untangle_eps_start=untangle_eps_start,
        untangle_eps_end=untangle_eps_end,
    )


def run_galerkin_bpx_lit(
    mesh: DiskMesh,
    U_init: torch.Tensor,
    energy_type: EnergyType = "sd",
    max_iters: int = 200,
    omega: float = 0.5,
    w_coarse: float = 0.5,
    tol: float = 1e-6,
    use_boundary_repulsion: bool = False,
    r_c: float = 0.05,
    k_c: float = 100.0,
    pin_boundary: bool = False,
    untangle_eps_start: float = 0.05,
    untangle_eps_end: float | None = None,
) -> SolverResult:
    """Ablation baseline: unlearned Seam-Triangle Diagonal Galerkin BPX + Local-LIT (no GNN)."""
    return _run_preconditioned_lit(
        method_name="ExactGalBPX+LIT",
        mesh=mesh,
        U_init=U_init,
        energy_type=energy_type,
        max_iters=max_iters,
        step_scale=omega,
        w_coarse=w_coarse,
        tol=tol,
        use_boundary_repulsion=use_boundary_repulsion,
        r_c=r_c,
        k_c=k_c,
        pin_boundary=pin_boundary,
        untangle_eps_start=untangle_eps_start,
        untangle_eps_end=untangle_eps_end,
    )


def run_libigl_slim(
    mesh: DiskMesh,
    U_init: torch.Tensor,
    max_iters: int = 30,
    tol: float = 1e-6,
) -> SolverResult:
    """Run C++ libigl SLIM (Eigen SimplicialLDLT Cholesky with symbolic factorization reuse)."""
    import igl

    mesh64 = mesh.to("cpu", torch.float64)
    U0 = U_init.detach().to("cpu").to(torch.float64).clone()
    V_np = mesh64.V.numpy().astype(np.float64)
    F_np = mesh64.F.numpy().astype(np.int32)
    U_np = U0.numpy().astype(np.float64)
    b = np.array([], dtype=np.int32)
    bc = np.zeros((0, 2), dtype=np.float64)

    ev0 = symmetric_dirichlet(U0, mesh64, compute_hess=False)
    energies = [float(ev0.energy.item())]
    times = [0.0]
    grad_norms = [float(torch.linalg.norm(ev0.grad).item())]
    min_dets = [float(ev0.min_det.item())]

    t_start = time.perf_counter()
    sd = igl.slim_precompute(V_np, F_np, U_np, igl.SYMMETRIC_DIRICHLET, b, bc, 0.0)
    t_solve_only = 0.0
    t_pre_end = time.perf_counter()
    t_pre = t_pre_end - t_start

    U_cur = U0
    converged = False
    for _ in range(max_iters):
        if grad_norms[-1] < tol:
            converged = True
            break
        ts = time.perf_counter()
        U_out = igl.slim_solve(sd, 1)
        t_solve_only += time.perf_counter() - ts
        U_cur = torch.from_numpy(np.asarray(U_out, dtype=np.float64))
        ev = symmetric_dirichlet(U_cur, mesh64, compute_hess=False)
        energies.append(float(ev.energy.item()))
        times.append(t_pre + t_solve_only)
        grad_norms.append(float(torch.linalg.norm(ev.grad).item()))
        min_dets.append(float(ev.min_det.item()))

    return SolverResult(
        method="SLIM (C++ libigl)",
        U=U_cur.to(device=mesh.device, dtype=mesh.V.dtype),
        energies=energies,
        times=times,
        grad_norms=grad_norms,
        min_dets=min_dets,
        num_flips=count_flipped_triangles(U_cur, mesh64.F),
        num_bnd_cross=count_boundary_intersections(U_cur, mesh64.boundary_edges),
        converged=converged,
    )


def run_gpu_pn_pcg(
    mesh: DiskMesh,
    U_init: torch.Tensor,
    max_iters: int = 30,
    cg_iters: int = 40,
    cg_tol: float = 1e-2,
    preconditioner: Literal["jacobi", "seam_bpx", "sa_bpx", "nepo_precond"] = "jacobi",
    precond_model: Any | None = None,
    step_mode: Literal["line_search", "local_lit"] = "line_search",
    tol: float = 1e-6,
) -> SolverResult:
    """Matrix-free GPU Projected Newton + Preconditioned Conjugate Gradient (Symmetric Dirichlet).

    Supports four strictly SPD matrix-free preconditioners:
      - jacobi       : 2x2 block-Jacobi H_0^{-1}
      - seam_bpx     : Unlearned Seam-Triangle Diagonal Galerkin BPX (Lemma 4.1)
      - sa_bpx       : Matrix-free Vanek Smoothed-Aggregation BPX (P_tilde = (I - w D^{-1} A) P)
      - nepo_precond : Amortized learned SPD multilevel GNN preconditioner (NePO-Precond)
    and two step acceptance modes:
      - line_search  : Global CCD Armijo backtracking line search
      - local_lit    : Per-vertex Local-LIT truncation + non-monotone energy safeguard
    """
    U = U_init.detach().clone()
    dev = mesh.device
    dtype = U.dtype
    N = mesh.num_vertices
    F_flat = mesh.F.reshape(-1)
    area = mesh.rest_area  # (M,)
    w = mesh.rest_grad_w   # (M, 3, 2)
    inv_sqrt2 = 0.7071067811865475

    def _build_hess_op(U_cur: torch.Tensor):
        ev = symmetric_dirichlet(U_cur, mesh, compute_hess=True)
        J = compute_deformation_gradient(U_cur, mesh)
        U_svd, s1, s2, V_svd = signed_svd_2x2(J)
        hess_floor = 1e-7 if dtype == torch.float32 else 1e-12
        s1c = torch.clamp(s1, min=hess_floor)
        s2c = torch.clamp(s2, min=hess_floor)
        lam1 = torch.clamp(1.0 + 3.0 / (s1c**4), min=1e-8)
        lam2 = torch.clamp(1.0 + 3.0 / (s2c**4), min=1e-8)
        prod3 = torch.clamp((s1c**3) * (s2c**3), min=1e-30)
        s1_2 = s1c * s1c
        s2_2 = s2c * s2c
        prod = s1c * s2c
        # Exact Symmetric Dirichlet eigen-values (Smith, de Goes & Kim 2019)
        lamT = torch.clamp(1.0 - (s1_2 - prod + s2_2) / prod3, min=1e-8)
        lamL = torch.clamp(1.0 + (s1_2 + prod + s2_2) / prod3, min=1e-8)

        # Matrix-free H_FEM^+ @ v
        def matvec(v: torch.Tensor) -> torch.Tensor:
            v_tri = v[mesh.F]  # (M, 3, 2)
            dJ = torch.bmm(v_tri.transpose(1, 2), w)
            dJ_s = torch.bmm(U_svd.transpose(1, 2), torch.bmm(dJ, V_svd))
            c1 = dJ_s[:, 0, 0]
            c2 = dJ_s[:, 1, 1]
            cT = inv_sqrt2 * (dJ_s[:, 1, 0] - dJ_s[:, 0, 1])
            cL = inv_sqrt2 * (dJ_s[:, 1, 0] + dJ_s[:, 0, 1])

            p00 = lam1 * c1
            p11 = lam2 * c2
            p10 = inv_sqrt2 * (lamT * cT + lamL * cL)
            p01 = inv_sqrt2 * (-lamT * cT + lamL * cL)
            dP_s = torch.stack(
                [torch.stack([p00, p01], dim=-1), torch.stack([p10, p11], dim=-1)],
                dim=-2,
            )
            dP = torch.bmm(U_svd, torch.bmm(dP_s, V_svd.transpose(1, 2)))
            f_tri = area[:, None, None] * torch.bmm(w, dP.transpose(1, 2))
            out = torch.zeros((N, 2), device=dev, dtype=dtype)
            out.index_add_(0, F_flat, f_tri.reshape(-1, 2))
            return out + 1e-6 * v

        # Precompute fine & coarse preconditioner ONCE per outer Newton step
        if preconditioner == "nepo_precond":
            assert precond_model is not None and ev.corner_hess is not None
            am_op = precond_model.build_operator(mesh, ev.diag_hess, ev.corner_hess)
            return ev, matvec, am_op.apply

        _, H0_is = spd_2x2_sqrt_and_inv_sqrt(ev.diag_hess, mu_abs=1e-10, mu_rel=1e-6)
        H0_inv = torch.bmm(H0_is, H0_is)

        coarse_invs: list[torch.Tensor] = []
        if preconditioner in ("seam_bpx", "sa_bpx") and len(mesh.coarse_levels) > 0 and ev.corner_hess is not None:
            hc_flat = ev.corner_hess.reshape(-1, 2, 2)
            for lvl in mesh.coarse_levels:
                H_l = torch.zeros((lvl.num_coarse, 2, 2), device=dev, dtype=dtype)
                if lvl.gal_dst_cluster.numel() > 0:
                    H_l.index_add_(0, lvl.gal_dst_cluster, hc_flat[lvl.gal_src_flat])
                _, H_is = spd_2x2_sqrt_and_inv_sqrt(H_l, mu_abs=1e-6, mu_rel=1e-5)
                coarse_invs.append(torch.bmm(H_is, H_is))

        def _apply_coarse_bpx(r_in: torch.Tensor) -> torch.Tensor:
            r_cur = r_in
            r_lvls = []
            for lvl in mesh.coarse_levels:
                r_c = torch.zeros((lvl.num_coarse, 2), device=dev, dtype=dtype)
                r_c.index_add_(0, lvl.cluster_id, r_cur)
                r_lvls.append(r_c)
                r_cur = r_c
            u_c = None
            for idx in reversed(range(len(mesh.coarse_levels))):
                lvl = mesh.coarse_levels[idx]
                du_c = torch.bmm(coarse_invs[idx], r_lvls[idx][:, :, None]).squeeze(-1)
                du_c = du_c - du_c.mean(dim=0, keepdim=True)
                u_c = du_c if u_c is None else (u_c + du_c)
                u_c = u_c[lvl.cluster_id]
            assert u_c is not None
            return u_c

        def precond(r: torch.Tensor) -> torch.Tensor:
            z = torch.bmm(H0_inv, r[:, :, None]).squeeze(-1)
            if preconditioner == "seam_bpx" and len(coarse_invs) > 0:
                z = z + 0.5 * _apply_coarse_bpx(r)
            elif preconditioner == "sa_bpx" and len(coarse_invs) > 0:
                # Exact matrix-free symmetric Vanek Smoothed Aggregation:
                # P_tilde = (I - omega H_0^{-1} A) P  =>  P_tilde^T r = P^T (r - omega A H_0^{-1} r)
                omega_sa = 0.5
                r_sm = r - omega_sa * matvec(z)
                u_c = _apply_coarse_bpx(r_sm)
                u_sm = u_c - omega_sa * torch.bmm(H0_inv, matvec(u_c)[:, :, None]).squeeze(-1)
                z = z + 0.5 * u_sm
            return z - z.mean(dim=0, keepdim=True)

        return ev, matvec, precond

    total_cg = 0
    outer_steps = 0
    cg_rel_res_list: list[float] = []
    safeguard_triggers = 0

    with torch.no_grad():
        ev, matvec, precond = _build_hess_op(U)
        energies = [float(ev.energy.item())]
        times = [0.0]
        grad_norms = [float(torch.linalg.norm(ev.grad).item())]
        min_dets = [float(ev.min_det.item())]

        sync_device(dev)
        t_start = time.perf_counter()
        converged = False

        for _ in range(max_iters):
            if grad_norms[-1] < tol:
                converged = True
                break

            b = -ev.grad
            b = b - b.mean(dim=0, keepdim=True)
            x = torch.zeros_like(b)
            r = b.clone()
            z = precond(r)
            p = z.clone()
            rz = float(torch.sum(r * z).item())
            r0_norm = float(torch.linalg.norm(b).item())

            it_cg = 0
            rel_res = 1.0
            if np.isfinite(rz) and rz > 0.0 and r0_norm > 0.0:
                for _cg in range(cg_iters):
                    it_cg += 1
                    Ap = matvec(p)
                    pAp = float(torch.sum(p * Ap).item())
                    if not np.isfinite(pAp) or pAp <= 1e-24:
                        break
                    alpha = rz / pAp
                    x = x + alpha * p
                    r = r - alpha * Ap
                    rel_res = float(torch.linalg.norm(r).item()) / r0_norm
                    if rel_res <= cg_tol:
                        break
                    z = precond(r)
                    rz_new = float(torch.sum(r * z).item())
                    if not np.isfinite(rz_new) or rz_new <= 1e-24:
                        break
                    p = z + (rz_new / rz) * p
                    rz = rz_new

            total_cg += it_cg
            outer_steps += 1
            cg_rel_res_list.append(rel_res)

            dU = x - x.mean(dim=0, keepdim=True)
            g_dot_d = float(torch.sum(ev.grad * dU).item())
            if not np.isfinite(g_dot_d) or g_dot_d >= 0.0:
                dU = ev.local_step - ev.local_step.mean(dim=0, keepdim=True)
                g_dot_d = float(torch.sum(ev.grad * dU).item())

            e0 = float(ev.energy.item())
            if step_mode == "local_lit":
                dU_safe, _ = local_injectivity_truncate(U, dU, mesh.F)
                U_cand = U + dU_safe
                ev_cand = symmetric_dirichlet(U_cand, mesh, compute_hess=False)
                e_cand = float(ev_cand.energy.item())
                if not np.isfinite(e_cand) or e_cand > 1.05 * e0:
                    safeguard_triggers += 1
                    accepted_sg = False
                    for j in range(1, 6):
                        dU_try, _ = local_injectivity_truncate(U, (0.5**j) * dU_safe, mesh.F)
                        U_try = U + dU_try
                        ev_try = symmetric_dirichlet(U_try, mesh, compute_hess=False)
                        e_try = float(ev_try.energy.item())
                        if np.isfinite(e_try) and e_try <= 1.02 * e0:
                            U_cand = U_try
                            accepted_sg = True
                            break
                    if not accepted_sg:
                        # Fall back to safe CCD line search along dU
                        t_step = min(1.0, global_max_safe_time(U, dU, mesh.F, gamma=0.9))
                        for _ls in range(20):
                            U_try = U + t_step * dU
                            if count_flipped_triangles(U_try, mesh.F) == 0:
                                e_try = float(symmetric_dirichlet(U_try, mesh, compute_hess=False).energy.item())
                                if np.isfinite(e_try) and e_try <= e0:
                                    U_cand = U_try
                                    break
                            t_step *= 0.5
                U = U_cand
            else:
                t_step = min(1.0, global_max_safe_time(U, dU, mesh.F, gamma=0.9))
                if t_step == 0.0:
                    t_step = 1e-4
                accepted = False
                for _ls in range(25):
                    U_cand = U + t_step * dU
                    if count_flipped_triangles(U_cand, mesh.F) == 0:
                        ev_cand = symmetric_dirichlet(U_cand, mesh, compute_hess=False)
                        e_cand = float(ev_cand.energy.item())
                        if np.isfinite(e_cand) and e_cand <= e0 + 1e-4 * t_step * g_dot_d:
                            U = U_cand
                            accepted = True
                            break
                    t_step *= 0.5
                if not accepted:
                    break

            ev, matvec, precond = _build_hess_op(U)
            sync_device(dev)
            energies.append(float(ev.energy.item()))
            times.append(time.perf_counter() - t_start)
            grad_norms.append(float(torch.linalg.norm(ev.grad).item()))
            min_dets.append(float(ev.min_det.item()))

    name_map = {
        "jacobi": "PN-PCG (Jacobi)",
        "seam_bpx": "PN-PCG (Seam-BPX)",
        "sa_bpx": "PN-PCG (SA-BPX)",
        "nepo_precond": "PN-PCG (NePO-Precond)",
    }
    method_label = name_map[preconditioner] + ("+LIT" if step_mode == "local_lit" else "")
    return SolverResult(
        method=method_label,
        U=U,
        energies=energies,
        times=times,
        grad_norms=grad_norms,
        min_dets=min_dets,
        num_flips=count_flipped_triangles(U, mesh.F),
        num_bnd_cross=count_boundary_intersections(U, mesh.boundary_edges),
        converged=converged,
        safeguard_triggers=safeguard_triggers,
        extra={
            "total_cg_iters": float(total_cg),
            "mean_cg_iters": float(total_cg / max(outer_steps, 1)),
            "mean_cg_rel_res": float(np.mean(cg_rel_res_list)) if cg_rel_res_list else 0.0,
        },
    )
