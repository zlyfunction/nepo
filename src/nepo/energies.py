"""Exact 2D distortion energies, gradients, closed-form SPD diagonal Hessians, and boundary repulsion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from nepo.mesh import DiskMesh

EnergyType = Literal["sd", "arap", "untangle"]


@dataclass
class EnergyEval:
    """Result of evaluating a mesh energy, per-vertex gradient, and optional SPD diagonal Hessian."""

    energy: torch.Tensor                  # scalar tensor
    grad: torch.Tensor                    # (N, 2)
    diag_hess: torch.Tensor | None        # (N, 2, 2) SPD diagonal Hessian blocks
    local_step: torch.Tensor | None       # (N, 2) -H_{ii}^{-1} g_i
    min_det: torch.Tensor                 # scalar min det(J_T)
    num_flipped: int                      # count of triangles with det(J_T) <= 0
    corner_hess: torch.Tensor | None = None      # (M, 3, 2, 2) exact per-triangle-corner SPD Hessian blocks
    extra_diag_hess: torch.Tensor | None = None  # (N, 2, 2) non-FEM vertex Hessian blocks (e.g. boundary repulsion)


def compute_deformation_gradient(U: torch.Tensor, mesh: DiskMesh) -> torch.Tensor:
    """Compute per-triangle 2x2 deformation gradient J_T = sum_k u_k w_{T,k}^T."""
    U_tri = U[mesh.F]  # (M, 3, 2)
    # (M, 2, 3) @ (M, 3, 2) -> (M, 2, 2)
    return torch.bmm(U_tri.transpose(1, 2), mesh.rest_grad_w)


def signed_svd_2x2(J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form signed 2x2 SVD: J = U diag(s1, s2) V^T with U, V in SO(2) and s1 >= |s2|.

    Returns (U, s1, s2, V) where U and V have shape (M, 2, 2) and s1, s2 have shape (M,).
    """
    j00 = J[:, 0, 0]
    j01 = J[:, 0, 1]
    j10 = J[:, 1, 0]
    j11 = J[:, 1, 1]

    # Polar rotation R in SO(2) minimizing ||J - R||_F
    e = j00 + j11
    f = j10 - j01
    h = torch.sqrt(e * e + f * f + 1e-30)
    mask_h = (e * e + f * f) > 1e-24
    cr = torch.where(mask_h, e / h, torch.ones_like(e))
    sr = torch.where(mask_h, f / h, torch.zeros_like(f))

    # S = R^T J (symmetric 2x2)
    s00 = cr * j00 + sr * j10
    s01 = 0.5 * ((cr * j01 + sr * j11) + (-sr * j00 + cr * j10))
    s11 = -sr * j01 + cr * j11

    half_tr = 0.5 * (s00 + s11)
    alpha = 0.5 * (s00 - s11)
    beta = s01
    tau_sq = alpha * alpha + beta * beta
    tau = torch.sqrt(tau_sq + 1e-30)

    s1 = half_tr + tau
    s2 = half_tr - tau

    # Eigenvector angle for S = V diag(s1, s2) V^T (guard atan2(0, 0) for autograd safety)
    mask_tau = tau_sq > 1e-24
    alpha_safe = torch.where(mask_tau, alpha, torch.ones_like(alpha))
    beta_safe = torch.where(mask_tau, beta, torch.zeros_like(beta))
    theta_v = torch.where(mask_tau, 0.5 * torch.atan2(beta_safe, alpha_safe), torch.zeros_like(alpha))
    cv = torch.cos(theta_v)
    sv = torch.sin(theta_v)

    # R = [[cr, -sr], [sr, cr]], V = [[cv, -sv], [sv, cv]], U = R @ V (angle = theta_r + theta_v)
    cu = cr * cv - sr * sv
    su = sr * cv + cr * sv

    U = torch.stack(
        [
            torch.stack([cu, -su], dim=-1),
            torch.stack([su, cu], dim=-1),
        ],
        dim=-2,
    )
    V = torch.stack(
        [
            torch.stack([cv, -sv], dim=-1),
            torch.stack([sv, cv], dim=-1),
        ],
        dim=-2,
    )
    return U, s1, s2, V


def _solve_2x2_spd_local_step(
    H: torch.Tensor,
    g: torch.Tensor,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> torch.Tensor:
    """Analytically solve -H_{ii}^{-1} g_i with trace-normalized damping to avoid FP32 overflow."""
    h00 = H[:, 0, 0]
    h01 = 0.5 * (H[:, 0, 1] + H[:, 1, 0])
    h11 = H[:, 1, 1]

    trace = h00 + h11
    scale = torch.clamp(trace, min=mu_abs)
    a00 = h00 / scale + mu_rel
    a01 = h01 / scale
    a11 = h11 / scale + mu_rel

    g0 = g[:, 0] / scale
    g1 = g[:, 1] / scale

    det = a00 * a11 - a01 * a01
    det_safe = torch.clamp(det, min=1e-12)
    p0 = -(a11 * g0 - a01 * g1) / det_safe
    p1 = -(a00 * g1 - a01 * g0) / det_safe
    return torch.stack([p0, p1], dim=-1)


def spd_2x2_sqrt_and_inv_sqrt(
    H: torch.Tensor,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Cayley-Hamilton H^{1/2} and H^{-1/2} for batched 2x2 SPD matrices.

    Trace-normalizes H before taking determinants so extreme stiffness (up to 1e30)
    remains free of FP32 overflow/underflow.
    """
    h00 = H[:, 0, 0]
    h01 = 0.5 * (H[:, 0, 1] + H[:, 1, 0])
    h11 = H[:, 1, 1]

    trace = h00 + h11
    scale = torch.clamp(trace, min=max(mu_abs, 1e-30))
    a00 = h00 / scale + mu_rel
    a01 = h01 / scale
    a11 = h11 / scale + mu_rel

    det_floor = 1e-30 if mu_rel == 0.0 else 1e-12
    tau = torch.sqrt(torch.clamp(a00 * a11 - a01 * a01, min=det_floor))
    denom = torch.sqrt(torch.clamp((a00 + a11) + 2.0 * tau, min=1e-30))

    sqrt_s = torch.sqrt(scale)[:, None, None]
    inv_sqrt_s = (1.0 / torch.sqrt(scale))[:, None, None]

    inv_d = 1.0 / denom
    b00 = (a00 + tau) * inv_d
    b01 = a01 * inv_d
    b11 = (a11 + tau) * inv_d
    H_sqrt = torch.stack(
        [torch.stack([b00, b01], dim=-1), torch.stack([b01, b11], dim=-1)],
        dim=-2,
    ) * sqrt_s

    inv_td = 1.0 / torch.clamp(tau * denom, min=1e-30)
    c00 = (a11 + tau) * inv_td
    c01 = -a01 * inv_td
    c11 = (a00 + tau) * inv_td
    H_inv_sqrt = torch.stack(
        [torch.stack([c00, c01], dim=-1), torch.stack([c01, c11], dim=-1)],
        dim=-2,
    ) * inv_sqrt_s

    return H_sqrt, H_inv_sqrt


def _assemble_grad_and_diag_hess(
    mesh: DiskMesh,
    P: torch.Tensor,
    U_svd: torch.Tensor,
    V_svd: torch.Tensor,
    lam1: torch.Tensor,
    lam2: torch.Tensor,
    lam12: torch.Tensor | None,
    lamT: torch.Tensor,
    lamL: torch.Tensor,
    compute_hess: bool,
    spd_eps: float = 1e-8,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Assemble per-vertex gradient and (optionally) SPD-projected 2x2 diagonal Hessian."""
    M = mesh.num_faces
    N = mesh.num_vertices
    area = mesh.rest_area  # (M,)
    w = mesh.rest_grad_w   # (M, 3, 2)

    # Per-triangle vertex gradients: g_{T,k} = A_T^0 * P_T @ w_{T,k} -> (M, 3, 2)
    g_tri = area[:, None, None] * torch.bmm(w, P.transpose(1, 2))
    grad = torch.zeros((N, 2), device=P.device, dtype=P.dtype)
    grad.index_add_(0, mesh.F.reshape(-1), g_tri.reshape(-1, 2))

    if not compute_hess:
        return grad, None, None, None

    # Eigen-matrices in SVD frame: Q_m = U @ Q_tilde_m @ V^T
    # To compute Q_m @ w_{T,k} without building 4x (M,2,2), transform w to V-frame: wv = w @ V
    wv = torch.bmm(w, V_svd)  # (M, 3, 2): wv[:,:,0] = v1^T w, wv[:,:,1] = v2^T w
    u1 = U_svd[:, :, 0]       # (M, 2)
    u2 = U_svd[:, :, 1]       # (M, 2)
    wv0 = wv[:, :, 0]         # (M, 3)
    wv1 = wv[:, :, 1]         # (M, 3)

    # Handle diagonal 2x2 block of (sigma_1, sigma_2) modes (coupled if lam12 is provided)
    if lam12 is None:
        l_a = torch.clamp(lam1, min=spd_eps)
        l_b = torch.clamp(lam2, min=spd_eps)
        # Mode 1: Q1 = u1 v1^T -> Q1 w = u1 * wv0
        # Mode 2: Q2 = u2 v2^T -> Q2 w = u2 * wv1
        q1_w = u1[:, None, :] * wv0[:, :, None]
        q2_w = u2[:, None, :] * wv1[:, :, None]
        h_s = (
            l_a[:, None, None, None] * (q1_w[:, :, :, None] * q1_w[:, :, None, :])
            + l_b[:, None, None, None] * (q2_w[:, :, :, None] * q2_w[:, :, None, :])
        )
    else:
        # Exact 2x2 symmetric eigendecomposition of [[lam1, lam12], [lam12, lam2]]
        ht = 0.5 * (lam1 + lam2)
        al = 0.5 * (lam1 - lam2)
        be = lam12
        tsq = al * al + be * be
        tau = torch.sqrt(tsq + 1e-30)
        mu_a = torch.clamp(ht + tau, min=spd_eps)
        mu_b = torch.clamp(ht - tau, min=spd_eps)
        mask_t = tsq > 1e-24
        al_s = torch.where(mask_t, al, torch.ones_like(al))
        be_s = torch.where(mask_t, be, torch.zeros_like(be))
        ang = torch.where(mask_t, 0.5 * torch.atan2(be_s, al_s), torch.zeros_like(al))
        ca = torch.cos(ang)[:, None, None]
        sa = torch.sin(ang)[:, None, None]
        q1_w = u1[:, None, :] * wv0[:, :, None]
        q2_w = u2[:, None, :] * wv1[:, :, None]
        ea_w = ca * q1_w + sa * q2_w
        eb_w = -sa * q1_w + ca * q2_w
        h_s = (
            mu_a[:, None, None, None] * (ea_w[:, :, :, None] * ea_w[:, :, None, :])
            + mu_b[:, None, None, None] * (eb_w[:, :, :, None] * eb_w[:, :, None, :])
        )

    # Twist & flip modes:
    # Q_T = (1/sqrt(2)) * (u2 v1^T - u1 v2^T) -> Q_T w = (1/sqrt(2)) * (u2 * wv0 - u1 * wv1)
    # Q_L = (1/sqrt(2)) * (u2 v1^T + u1 v2^T) -> Q_L w = (1/sqrt(2)) * (u2 * wv0 + u1 * wv1)
    inv_sqrt2 = 0.7071067811865475
    qt_w = inv_sqrt2 * (u2[:, None, :] * wv0[:, :, None] - u1[:, None, :] * wv1[:, :, None])
    ql_w = inv_sqrt2 * (u2[:, None, :] * wv0[:, :, None] + u1[:, None, :] * wv1[:, :, None])

    lT = torch.clamp(lamT, min=spd_eps)
    lL = torch.clamp(lamL, min=spd_eps)
    h_tri = area[:, None, None, None] * (
        h_s
        + lT[:, None, None, None] * (qt_w[:, :, :, None] * qt_w[:, :, None, :])
        + lL[:, None, None, None] * (ql_w[:, :, :, None] * ql_w[:, :, None, :])
    )  # (M, 3, 2, 2)

    diag_hess = torch.zeros((N, 2, 2), device=P.device, dtype=P.dtype)
    diag_hess.index_add_(0, mesh.F.reshape(-1), h_tri.reshape(-1, 2, 2))
    local_step = _solve_2x2_spd_local_step(diag_hess, grad, mu_abs=mu_abs, mu_rel=mu_rel)
    return grad, diag_hess, local_step, h_tri


def symmetric_dirichlet(
    U: torch.Tensor,
    mesh: DiskMesh,
    compute_hess: bool = True,
    reg_eps: float = 0.0,
    spd_eps: float = 1e-8,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> EnergyEval:
    """Evaluate Symmetric Dirichlet energy, gradient, and exact 2x2 SPD diagonal Hessian.

    If reg_eps > 0 (for differentiable training rollouts on potentially risky states),
    replaces raw inverse singular values via smooth positive floor sqrt(s^2 + reg_eps^2)
    on inverted/near-zero triangles. For exact valid evaluation, keep reg_eps = 0.0.
    """
    J = compute_deformation_gradient(U, mesh)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    min_det = det.min()
    num_flipped = int((det <= 0).sum().item())

    U_svd, s1, s2, V_svd = signed_svd_2x2(J)

    if reg_eps > 0.0:
        # Smooth Garanzha-like positive regularization of s2 for NaN-free differentiability
        chi1 = torch.sqrt(s1 * s1 + reg_eps * reg_eps)
        chi2 = 0.5 * (s2 + torch.sqrt(s2 * s2 + reg_eps * reg_eps))
        psi = 0.5 * (s1 * s1 + s2 * s2 + 1.0 / (chi1 * chi1) + 1.0 / (chi2 * chi2))
        energy = torch.sum(mesh.rest_area * psi)

        dchi2_ds2 = 0.5 * (1.0 + s2 / torch.sqrt(s2 * s2 + reg_eps * reg_eps))
        dpsi_ds1 = s1 - s1 / (chi1**4)
        dpsi_ds2 = s2 - dchi2_ds2 / (chi2**3)
        P = torch.bmm(U_svd * torch.stack([dpsi_ds1, dpsi_ds2], dim=-1)[:, None, :], V_svd.transpose(1, 2))
        # Use safe effective singular values for Hessian preconditioner
        s1_h = torch.clamp(chi1, min=1e-6)
        s2_h = torch.clamp(chi2, min=1e-6)
        lam1 = 1.0 + 3.0 / (s1_h**4)
        lam2 = 1.0 + 3.0 / (s2_h**4)
        lamT = 1.0 - (s1_h**2 - s1_h * s2_h + s2_h**2) / ((s1_h**3) * (s2_h**3))
        lamL = 1.0 + (s1_h**2 + s1_h * s2_h + s2_h**2) / ((s1_h**3) * (s2_h**3))
    else:
        # Exact Symmetric Dirichlet: 0.5 * (||J||_F^2 + ||J^{-1}||_F^2)
        frob2 = J[:, 0, 0] ** 2 + J[:, 0, 1] ** 2 + J[:, 1, 0] ** 2 + J[:, 1, 1] ** 2
        det_safe = torch.where(det > 1e-30, det, torch.full_like(det, 1e-30))
        psi = 0.5 * frob2 * (1.0 + 1.0 / (det_safe * det_safe))
        energy = torch.sum(mesh.rest_area * psi)

        # Exact Piola-Kirchhoff P_T = (1 + 1/d^2) J - (||J||_F^2 / d^3) cof(J)
        cof = torch.stack(
            [
                torch.stack([J[:, 1, 1], -J[:, 1, 0]], dim=-1),
                torch.stack([-J[:, 0, 1], J[:, 0, 0]], dim=-1),
            ],
            dim=-2,
        )
        c1 = (1.0 + 1.0 / (det_safe * det_safe))[:, None, None]
        c2 = (frob2 / (det_safe * det_safe * det_safe))[:, None, None]
        P = c1 * J - c2 * cof

        # Clamp singular values inside Hessian preconditioner only at 1e-7 to avoid FP32 inf (>3.4e38)
        hess_floor = 1e-7 if P.dtype == torch.float32 else 1e-12
        s1_h = torch.clamp(s1, min=hess_floor)
        s2_h = torch.clamp(s2, min=hess_floor)
        lam1 = 1.0 + 3.0 / (s1_h**4)
        lam2 = 1.0 + 3.0 / (s2_h**4)
        lamT = 1.0 - (s1_h**2 - s1_h * s2_h + s2_h**2) / ((s1_h**3) * (s2_h**3))
        lamL = 1.0 + (s1_h**2 + s1_h * s2_h + s2_h**2) / ((s1_h**3) * (s2_h**3))

    grad, diag_hess, local_step, corner_hess = _assemble_grad_and_diag_hess(
        mesh=mesh,
        P=P,
        U_svd=U_svd,
        V_svd=V_svd,
        lam1=lam1,
        lam2=lam2,
        lam12=None,
        lamT=lamT,
        lamL=lamL,
        compute_hess=compute_hess,
        spd_eps=spd_eps,
        mu_abs=mu_abs,
        mu_rel=mu_rel,
    )
    return EnergyEval(
        energy=energy,
        grad=grad,
        diag_hess=diag_hess,
        local_step=local_step,
        min_det=min_det,
        num_flipped=num_flipped,
        corner_hess=corner_hess,
    )


def arap_energy(
    U: torch.Tensor,
    mesh: DiskMesh,
    compute_hess: bool = True,
    spd_eps: float = 1e-8,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> EnergyEval:
    """Evaluate 2D ARAP energy, gradient, and exact SPD-projected diagonal Hessian."""
    J = compute_deformation_gradient(U, mesh)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    min_det = det.min()
    num_flipped = int((det <= 0).sum().item())

    U_svd, s1, s2, V_svd = signed_svd_2x2(J)
    R = torch.bmm(U_svd, V_svd.transpose(1, 2))
    diff = J - R
    psi = 0.5 * torch.sum(diff * diff, dim=(1, 2))
    energy = torch.sum(mesh.rest_area * psi)
    P = diff

    lam1 = torch.ones_like(s1)
    lam2 = torch.ones_like(s2)
    s_sum = s1 + s2
    lamT = torch.where(s_sum > 1e-8, 1.0 - 2.0 / torch.clamp(s_sum, min=1e-8), torch.full_like(s1, spd_eps))
    lamL = torch.ones_like(s1)

    grad, diag_hess, local_step, corner_hess = _assemble_grad_and_diag_hess(
        mesh=mesh,
        P=P,
        U_svd=U_svd,
        V_svd=V_svd,
        lam1=lam1,
        lam2=lam2,
        lam12=None,
        lamT=lamT,
        lamL=lamL,
        compute_hess=compute_hess,
        spd_eps=spd_eps,
        mu_abs=mu_abs,
        mu_rel=mu_rel,
    )
    return EnergyEval(
        energy=energy,
        grad=grad,
        diag_hess=diag_hess,
        local_step=local_step,
        min_det=min_det,
        num_flipped=num_flipped,
        corner_hess=corner_hess,
    )


def untangle_energy(
    U: torch.Tensor,
    mesh: DiskMesh,
    eps: float = 0.05,
    theta: float = 0.5,
    compute_hess: bool = True,
    spd_eps: float = 1e-8,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> EnergyEval:
    """Garanzha et al. (2021) regularized foldover-free untangling energy and SPD diagonal Hessian.

    psi(J; eps, theta) = ((1 - theta) * ||J||_F^2 + theta * (1 + d^2)) / (2 * chi_eps(d))
    where chi_eps(d) = 0.5 * (d + sqrt(d^2 + eps^2)).
    """
    J = compute_deformation_gradient(U, mesh)
    d = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    min_det = d.min()
    num_flipped = int((d <= 0).sum().item())

    U_svd, s1, s2, V_svd = signed_svd_2x2(J)
    frob2 = s1 * s1 + s2 * s2
    r = torch.sqrt(d * d + eps * eps)
    chi = 0.5 * (d + r)
    num = (1.0 - theta) * frob2 + theta * (1.0 + d * d)
    psi = num / (2.0 * chi)
    energy = torch.sum(mesh.rest_area * psi)

    # Exact derivatives wrt I2 = ||J||_F^2 and d = det(J)
    # chi' = chi / r, chi'' = eps^2 / (2 * r^3)
    chi_p = chi / r
    chi_pp = (eps * eps) / (2.0 * (r**3))
    c_i2 = (1.0 - theta) / (2.0 * chi)
    num_d = 2.0 * theta * d
    # dpsi/dd = (num_d * chi - num * chi') / (2 * chi^2)
    c_d = (num_d * chi - num * chi_p) / (2.0 * chi * chi)

    cof = torch.stack(
        [
            torch.stack([J[:, 1, 1], -J[:, 1, 0]], dim=-1),
            torch.stack([-J[:, 0, 1], J[:, 0, 0]], dim=-1),
        ],
        dim=-2,
    )
    P = (2.0 * c_i2)[:, None, None] * J + c_d[:, None, None] * cof

    # Derivatives wrt (s1, s2) for exact analytic SPD Hessian
    # psi_i = 2 * c_i2 * s_i + c_d * s_j
    psi1 = 2.0 * c_i2 * s1 + c_d * s2
    psi2 = 2.0 * c_i2 * s2 + c_d * s1

    # Second derivative of psi w.r.t. d:
    # d/dd [ (num_d * chi - num * chi') / (2 * chi^2) ]
    # = (2*theta*chi - num*chi'') / (2*chi^2) - 2*chi'*(num_d*chi - num*chi') / (2*chi^3)
    c_dd = (2.0 * theta * chi - num * chi_pp) / (2.0 * chi * chi) - (chi_p / chi) * (
        (num_d * chi - num * chi_p) / (chi * chi)
    )
    # Cross derivative d^2 psi / (d I2 dd) = -(1-theta)*chi' / (2*chi^2)
    c_i2_d = -(1.0 - theta) * chi_p / (2.0 * chi * chi)

    lam1 = 2.0 * c_i2 + 4.0 * c_i2_d * (s1 * s2) + c_dd * (s2 * s2)
    lam2 = 2.0 * c_i2 + 4.0 * c_i2_d * (s1 * s2) + c_dd * (s1 * s1)
    lam12 = 2.0 * c_i2_d * (s1 * s1 + s2 * s2) + c_d + c_dd * (s1 * s2)

    # Exact twist & flip eigenvalues using smooth algebraic cancellations
    # psi1 + psi2 = (2*c_i2 + c_d) * (s1 + s2) -> lamT = 2*c_i2 + c_d!
    # psi1 - psi2 = (2*c_i2 - c_d) * (s1 - s2) -> lamL = 2*c_i2 - c_d!
    lamT = 2.0 * c_i2 + c_d
    lamL = 2.0 * c_i2 - c_d

    grad, diag_hess, local_step, corner_hess = _assemble_grad_and_diag_hess(
        mesh=mesh,
        P=P,
        U_svd=U_svd,
        V_svd=V_svd,
        lam1=lam1,
        lam2=lam2,
        lam12=lam12,
        lamT=lamT,
        lamL=lamL,
        compute_hess=compute_hess,
        spd_eps=spd_eps,
        mu_abs=mu_abs,
        mu_rel=mu_rel,
    )
    return EnergyEval(
        energy=energy,
        grad=grad,
        diag_hess=diag_hess,
        local_step=local_step,
        min_det=min_det,
        num_flipped=num_flipped,
        corner_hess=corner_hess,
    )


def evaluate_mesh_energy(
    U: torch.Tensor,
    mesh: DiskMesh,
    energy_type: EnergyType = "sd",
    compute_hess: bool = True,
    reg_eps: float = 0.0,
    untangle_eps: float = 0.05,
    spd_eps: float = 1e-8,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> EnergyEval:
    """Dispatch helper for supported surface parameterization energies."""
    if energy_type == "sd":
        return symmetric_dirichlet(
            U, mesh, compute_hess=compute_hess, reg_eps=reg_eps, spd_eps=spd_eps, mu_abs=mu_abs, mu_rel=mu_rel
        )
    if energy_type == "arap":
        return arap_energy(U, mesh, compute_hess=compute_hess, spd_eps=spd_eps, mu_abs=mu_abs, mu_rel=mu_rel)
    if energy_type == "untangle":
        return untangle_energy(
            U, mesh, eps=untangle_eps, compute_hess=compute_hess, spd_eps=spd_eps, mu_abs=mu_abs, mu_rel=mu_rel
        )
    raise ValueError(f"Unknown energy_type: {energy_type}")


def boundary_cubic_repulsion(
    U: torch.Tensor,
    mesh: DiskMesh,
    r_c: float,
    k_c: float,
    compute_hess: bool = True,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """2D cubic contact repulsion energy, gradient, and SPD diagonal Hessian over boundary polyline.

    Evaluates sum_{(v, e)} k_c * max(r_c - d(v, e), 0)^3 over non-adjacent boundary
    vertex-edge pairs (excluding endpoints and immediate 1-hop boundary neighbors).
    """
    B = int(mesh.boundary_loop.shape[0])
    N = mesh.num_vertices
    zero_e = torch.zeros((), device=U.device, dtype=U.dtype)
    zero_g = torch.zeros((N, 2), device=U.device, dtype=U.dtype)
    zero_h = torch.zeros((N, 2, 2), device=U.device, dtype=U.dtype) if compute_hess else None

    if B <= 4 or r_c <= 0.0 or k_c <= 0.0:
        return zero_e, zero_g, zero_h

    bnd_v = mesh.boundary_loop        # (B,)
    bnd_e = mesh.boundary_edges       # (B, 2)
    P_v = U[bnd_v]                    # (B, 2)
    P_a = U[bnd_e[:, 0]]              # (B, 2)
    P_b = U[bnd_e[:, 1]]              # (B, 2)

    e_min = torch.minimum(P_a, P_b) - r_c  # (B, 2)
    e_max = torch.maximum(P_a, P_b) + r_c  # (B, 2)

    v_idx_all = torch.arange(B, device=U.device)
    total_e = zero_e.clone()
    grad = zero_g
    diag_hess = zero_h

    for start in range(0, B, chunk_size):
        end = min(start + chunk_size, B)
        e_idx = torch.arange(start, end, device=U.device)  # (C,)
        # Exclude endpoints and immediate 1-hop boundary neighbors: (v - e) mod B in {0, 1, 2, B-1}
        diff = (v_idx_all[:, None] - e_idx[None, :]) % B
        non_adj = (diff > 2) & (diff < B - 1)

        # Fast AABB cull
        in_box = (
            (P_v[:, None, 0] >= e_min[None, start:end, 0])
            & (P_v[:, None, 0] <= e_max[None, start:end, 0])
            & (P_v[:, None, 1] >= e_min[None, start:end, 1])
            & (P_v[:, None, 1] <= e_max[None, start:end, 1])
        )
        cand = non_adj & in_box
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

        active = d < r_c
        if not torch.any(active):
            continue

        vi = vi[active]
        ej = ej[active]
        d = d[active]
        t = t[active]
        n = r[active] / d[:, None]
        gap = r_c - d

        total_e = total_e + k_c * torch.sum(gap * gap * gap)

        # Gradient: dE/dd = -3 * k_c * (r_c - d)^2
        coeff = 3.0 * k_c * (gap * gap)
        gv = -coeff[:, None] * n
        ga = coeff[:, None] * (1.0 - t)[:, None] * n
        gb = coeff[:, None] * t[:, None] * n

        idx_v = bnd_v[vi]
        idx_a = bnd_e[ej, 0]
        idx_b = bnd_e[ej, 1]

        grad.index_add_(0, idx_v, gv)
        grad.index_add_(0, idx_a, ga)
        grad.index_add_(0, idx_b, gb)

        if compute_hess and diag_hess is not None:
            w_h = 6.0 * k_c * gap
            nn = n[:, :, None] * n[:, None, :]  # (K, 2, 2)
            diag_hess.index_add_(0, idx_v, w_h[:, None, None] * nn)
            diag_hess.index_add_(0, idx_a, (w_h * (1.0 - t) ** 2)[:, None, None] * nn)
            diag_hess.index_add_(0, idx_b, (w_h * (t ** 2))[:, None, None] * nn)

    return total_e, grad, diag_hess


def combine_with_boundary_repulsion(
    U: torch.Tensor,
    mesh: DiskMesh,
    base_eval: EnergyEval,
    r_c: float,
    k_c: float,
    mu_abs: float = 1e-10,
    mu_rel: float = 1e-6,
) -> EnergyEval:
    """Combine base distortion EnergyEval with 2D boundary cubic repulsion."""
    e_b, g_b, h_b = boundary_cubic_repulsion(
        U, mesh, r_c=r_c, k_c=k_c, compute_hess=(base_eval.diag_hess is not None)
    )
    grad = base_eval.grad + g_b
    if base_eval.diag_hess is not None and h_b is not None:
        diag_hess = base_eval.diag_hess + h_b
        local_step = _solve_2x2_spd_local_step(diag_hess, grad, mu_abs=mu_abs, mu_rel=mu_rel)
        extra_diag_hess = (
            h_b if base_eval.extra_diag_hess is None else (base_eval.extra_diag_hess + h_b)
        )
    else:
        diag_hess = base_eval.diag_hess
        local_step = base_eval.local_step
        extra_diag_hess = base_eval.extra_diag_hess
    return EnergyEval(
        energy=base_eval.energy + e_b,
        grad=grad,
        diag_hess=diag_hess,
        local_step=local_step,
        min_det=base_eval.min_det,
        num_flipped=base_eval.num_flipped,
        corner_hess=base_eval.corner_hess,
        extra_diag_hess=extra_diag_hess,
    )
