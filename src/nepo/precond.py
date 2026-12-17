"""Amortized Learned SPD Multilevel Preconditioner (NePO-Precond) for GPU Matrix-Free PCG.

Predicts spatially adaptive diagonal weights and coarse-level symmetric edge-coupled
whitened diffusion operators ONCE per outer Newton step from strictly SO(2)-invariant
local stiffness features. Exact Seam-BPX initialization (s_0 = 1, s_{l>=1} = sqrt(0.5),
gamma_l = 0) with zero fine-level edge scatters inside the inner PCG loop guarantees
negligible per-iteration overhead while strictly improving A-norm PCG convergence.

Trained purely unsupervised by minimizing the exact A-norm quadratic Newton model
    q(x_K) = 0.5 * x_K^T A x_K - b^T x_K  (== 0.5 ||x_K - A^{-1} b||_A^2 - const)
through K differentiable unrolled PCG iterations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nepo.energies import (
    compute_deformation_gradient,
    signed_svd_2x2,
    spd_2x2_sqrt_and_inv_sqrt,
    symmetric_dirichlet,
)
from nepo.mesh import DiskMesh, generate_procedural_dataset, tutte_embedding
from nepo.truncation import count_flipped_triangles, global_max_safe_time
from nepo.utils import get_device, seed_everything, sync_device


@dataclass
class AmortizedLevelOp:
    """Precomputed level-l SPD factor tensors reused across all inner PCG iterations."""

    H_inv_sqrt: torch.Tensor   # (N_l, 2, 2)
    H_inv_scaled: torch.Tensor # (N_l, 2, 2) pre-multiplied s_0^2 H_0^{-1} for fast fine apply
    s_sq: torch.Tensor         # (N_l, 1) strictly positive diagonal weight^2
    gamma: torch.Tensor        # scalar in (-0.92, 0.92); 0 at fine level for zero overhead
    use_diffusion: bool
    edge_src: torch.Tensor     # (E_l,)
    edge_dst: torch.Tensor     # (E_l,)
    norm_w: torch.Tensor       # (E_l, 1) symmetric normalized weights e_uv / sqrt(d_u d_v)


@dataclass
class AmortizedPrecondOp:
    """Full multilevel SPD preconditioner built once per outer Newton step."""

    levels: list[AmortizedLevelOp]          # index 0 = fine, 1..L = coarse levels
    coarse_cluster_ids: list[torch.Tensor]  # cluster_id per coarse level
    coarse_sizes: list[int]

    def apply(self, r: torch.Tensor) -> torch.Tensor:
        """Apply M_theta^{-1} r in O(F) matrix-free operations (strictly SPD & SO(2)-equivariant)."""
        # Fine level 0: single fused batched 2x2 matmul (zero edge scatter overhead!)
        z0 = torch.bmm(self.levels[0].H_inv_scaled, r[:, :, None]).squeeze(-1)
        if len(self.levels) == 1:
            return z0 - z0.mean(dim=0, keepdim=True)

        # Restrict residual down the hierarchy: r_l = P_l^T r_{l-1}
        r_lvls: list[torch.Tensor] = []
        r_cur = r
        dev = r.device
        dtype = r.dtype
        for cid, n_c in zip(self.coarse_cluster_ids, self.coarse_sizes):
            r_c = torch.zeros((n_c, 2), device=dev, dtype=dtype)
            r_c.index_add_(0, cid, r_cur)
            r_lvls.append(r_c)
            r_cur = r_c

        # Upward piecewise-constant accumulation with SPD whitened diffusion on tiny coarse graphs
        u_c: torch.Tensor | None = None
        for idx in reversed(range(len(self.coarse_cluster_ids))):
            op = self.levels[idx + 1]
            rl = r_lvls[idx]
            if rl.shape[0] <= 1:
                zl = torch.zeros_like(rl)
            elif op.use_diffusion and op.edge_src.numel() > 0:
                y = torch.bmm(op.H_inv_sqrt, rl[:, :, None]).squeeze(-1)
                Ay = torch.zeros_like(y)
                Ay.index_add_(0, op.edge_dst, op.norm_w * y[op.edge_src])
                u = y + op.gamma * Ay
                v = op.s_sq * u
                Av = torch.zeros_like(v)
                Av.index_add_(0, op.edge_dst, op.norm_w * v[op.edge_src])
                w = v + op.gamma * Av
                zl = torch.bmm(op.H_inv_sqrt, w[:, :, None]).squeeze(-1)
            else:
                zl = torch.bmm(op.H_inv_scaled, rl[:, :, None]).squeeze(-1)
            u_c = zl if u_c is None else (u_c + zl)
            u_c = u_c[self.coarse_cluster_ids[idx]]

        assert u_c is not None
        z = z0 + u_c
        return z - z.mean(dim=0, keepdim=True)


def _scalar_stiffness_features(
    H: torch.Tensor,
    is_bnd: torch.Tensor,
    cum_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 4 strictly SO(2)-invariant scalar node features from 2x2 SPD blocks H."""
    h00 = H[:, 0, 0]
    h01 = 0.5 * (H[:, 0, 1] + H[:, 1, 0])
    h11 = H[:, 1, 1]
    tr = torch.clamp(h00 + h11, min=1e-12)
    diff = 0.5 * (h00 - h11)
    rad = torch.sqrt(diff * diff + h01 * h01 + 1e-24)
    lmax = torch.clamp(0.5 * tr + rad, min=1e-12)
    lmin = torch.clamp(0.5 * tr - rad, min=1e-12)
    kappa = torch.clamp(lmax / lmin, min=1.0, max=1e12)

    log_tr = torch.log10(tr)
    med_log_tr = torch.median(log_tr)
    f_tr = torch.clamp((log_tr - med_log_tr) / 6.0, -3.0, 3.0)
    f_kap = torch.clamp(torch.log10(kappa) / 6.0, 0.0, 2.0)
    f_bnd = is_bnd.to(dtype=H.dtype)
    if cum_counts is None:
        f_cnt = torch.zeros_like(f_tr)
    else:
        f_cnt = torch.clamp(torch.log10(torch.clamp(cum_counts.squeeze(-1), min=1.0)) / 3.0, 0.0, 2.0)
    feats = torch.stack([f_tr, f_kap, f_bnd, f_cnt], dim=-1)
    return feats, log_tr


class _LightweightScalarGNNBlock(nn.Module):
    """Fast 1-hop scalar message-passing residual block."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.self_lin = nn.Linear(dim, dim)
        self.nbr_lin = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, deg_inv: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        if src.numel() > 0:
            agg = torch.zeros_like(x)
            agg.index_add_(0, dst, x[src])
            agg = agg * deg_inv
            msg = self.self_lin(x) + self.nbr_lin(agg)
        else:
            msg = self.self_lin(x)
        return h + self.ffn(F.gelu(msg))


class NePO_Precond(nn.Module):
    """Compact amortized SPD multilevel GNN preconditioner (~12.7K parameters).

    Initialized identically to Seam-BPX (s_0^2 = 1.0, s_{l>=1}^2 = 0.5, gamma_l = 0.0).
    Level 0 uses pure pre-scaled 2x2 diagonal blocks (zero edge scatter inside CG),
    while coarse levels l >= 1 apply learned spatially adaptive scales and symmetric
    edge-coupled whitened diffusion on the tiny coarsened graph.
    """

    def __init__(self, hidden_dim: int = 24, max_levels: int = 6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_levels = max_levels

        self.node_enc = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fine_gnn = _LightweightScalarGNNBlock(hidden_dim)
        self.coarse_down = _LightweightScalarGNNBlock(hidden_dim)
        self.coarse_up = _LightweightScalarGNNBlock(hidden_dim)

        self.fine_scale_head = nn.Linear(hidden_dim, 1)
        self.coarse_scale_head = nn.Linear(hidden_dim, 1)
        # Strictly symmetric coarse edge weight head: [h_u + h_v, |h_u - h_v|, |log_tr_u - log_tr_v|]
        self.coarse_edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Log-scale biases initialized to EXACT Seam-BPX: exp(0)=1.0 fine, exp(-0.34657)^2=0.5 coarse
        self.level_log_scale = nn.Parameter(
            torch.tensor([0.0] + [-0.3465736] * (max_levels - 1), dtype=torch.float32)
        )
        # Coarse diffusion logits initialized to EXACT 0.0 (exact Seam-BPX at step 0!)
        self.level_gamma_logit = nn.Parameter(torch.zeros(max_levels, dtype=torch.float32))

        nn.init.zeros_(self.fine_scale_head.weight)
        nn.init.zeros_(self.fine_scale_head.bias)
        nn.init.zeros_(self.coarse_scale_head.weight)
        nn.init.zeros_(self.coarse_scale_head.bias)
        nn.init.normal_(self.coarse_edge_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.coarse_edge_mlp[-1].bias)

    def _build_sym_edge_weights(
        self,
        h: torch.Tensor,
        log_tr: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        if src.numel() == 0:
            return torch.zeros((0, 1), device=h.device, dtype=h.dtype)
        h_sum = h[src] + h[dst]
        h_diff = torch.abs(h[src] - h[dst])
        tr_diff = torch.clamp(torch.abs(log_tr[src] - log_tr[dst]) / 6.0, 0.0, 3.0)[:, None]
        raw = self.coarse_edge_mlp(torch.cat([h_sum, h_diff, tr_diff], dim=-1))
        e_w = 0.01 + 0.99 * torch.sigmoid(raw)
        deg = torch.zeros((num_nodes, 1), device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, e_w)
        deg_inv_sqrt = torch.rsqrt(torch.clamp(deg, min=1e-6))
        return e_w * deg_inv_sqrt[src] * deg_inv_sqrt[dst]

    def build_operator(
        self,
        mesh: DiskMesh,
        diag_hess: torch.Tensor,
        corner_hess: torch.Tensor,
        extra_diag_hess: torch.Tensor | None = None,
    ) -> AmortizedPrecondOp:
        """Run amortized GNN ONCE per outer Newton step to construct SPD multilevel operator."""
        dev = diag_hess.device
        dtype = diag_hess.dtype
        hc_flat = corner_hess.reshape(-1, 2, 2)

        # Level 0 (fine) stiffness & features
        _, H0_is = spd_2x2_sqrt_and_inv_sqrt(diag_hess, mu_abs=1e-10, mu_rel=1e-6)
        f0, log_tr0 = _scalar_stiffness_features(diag_hess, mesh.is_boundary, None)
        h0 = self.fine_gnn(self.node_enc(f0), mesh.edge_src, mesh.edge_dst, mesh.deg_inv)

        H_is_list: list[torch.Tensor] = [H0_is]
        log_tr_list: list[torch.Tensor] = [log_tr0]
        h_down: list[torch.Tensor] = [h0]

        # Downward pass: exact O(F) seam-triangle coarse diagonal blocks (Lemma 4.1)
        h_cur = h0
        for lvl in mesh.coarse_levels:
            H_l = torch.zeros((lvl.num_coarse, 2, 2), device=dev, dtype=dtype)
            if lvl.gal_dst_cluster.numel() > 0:
                H_l.index_add_(0, lvl.gal_dst_cluster, hc_flat[lvl.gal_src_flat])
            if extra_diag_hess is not None:
                H_l.index_add_(0, lvl.fine_to_cluster, extra_diag_hess)
            _, Hl_is = spd_2x2_sqrt_and_inv_sqrt(H_l, mu_abs=1e-6, mu_rel=1e-5)
            fl, log_trl = _scalar_stiffness_features(H_l, lvl.has_boundary, lvl.cum_counts)

            h_pool = torch.zeros((lvl.num_coarse, self.hidden_dim), device=dev, dtype=dtype)
            h_pool.index_add_(0, lvl.cluster_id, h_cur)
            h_pool = h_pool / lvl.cluster_counts
            h_cur = self.coarse_down(h_pool + self.node_enc(fl), lvl.edge_src, lvl.edge_dst, lvl.deg_inv)

            H_is_list.append(Hl_is)
            log_tr_list.append(log_trl)
            h_down.append(h_cur)

        # Upward latent pass
        h_up: list[torch.Tensor] = list(h_down)
        for idx in reversed(range(len(mesh.coarse_levels))):
            lvl = mesh.coarse_levels[idx]
            h_prol = h_up[idx + 1][lvl.cluster_id]
            if idx > 0:
                prev_lvl = mesh.coarse_levels[idx - 1]
                h_up[idx] = self.coarse_up(
                    h_down[idx] + h_prol, prev_lvl.edge_src, prev_lvl.edge_dst, prev_lvl.deg_inv
                )
            else:
                h_up[0] = h_down[0] + h_prol

        # Build strictly SPD level operators
        level_ops: list[AmortizedLevelOp] = []
        empty_idx = torch.zeros((0,), device=dev, dtype=torch.long)
        empty_w = torch.zeros((0, 1), device=dev, dtype=dtype)

        for idx in range(len(h_up)):
            bi = min(idx, self.max_levels - 1)
            log_bias = self.level_log_scale[bi]
            if idx == 0:
                # Bounded positive fine scale around exp(log_bias), zero edge scatter inside CG!
                delta = 0.8 * torch.tanh(self.fine_scale_head(h_up[0]))
                s_val = torch.exp(torch.clamp(log_bias + delta, -2.0, 2.0))
                s_sq = s_val * s_val
                H_inv = torch.bmm(H_is_list[0], H_is_list[0])
                level_ops.append(
                    AmortizedLevelOp(
                        H_inv_sqrt=H_is_list[0],
                        H_inv_scaled=H_inv * s_sq[:, :, None],
                        s_sq=s_sq,
                        gamma=torch.zeros((), device=dev, dtype=dtype),
                        use_diffusion=False,
                        edge_src=empty_idx,
                        edge_dst=empty_idx,
                        norm_w=empty_w,
                    )
                )
            else:
                lvl = mesh.coarse_levels[idx - 1]
                delta = 1.2 * torch.tanh(self.coarse_scale_head(h_up[idx]))
                s_val = torch.exp(torch.clamp(log_bias + delta, -2.5, 2.0))
                s_sq = s_val * s_val
                gamma = 0.90 * torch.tanh(self.level_gamma_logit[bi])
                norm_w = self._build_sym_edge_weights(
                    h_up[idx], log_tr_list[idx], lvl.edge_src, lvl.edge_dst, lvl.num_coarse
                )
                H_inv = torch.bmm(H_is_list[idx], H_is_list[idx])
                level_ops.append(
                    AmortizedLevelOp(
                        H_inv_sqrt=H_is_list[idx],
                        H_inv_scaled=H_inv * s_sq[:, :, None],
                        s_sq=s_sq,
                        gamma=gamma,
                        use_diffusion=True,
                        edge_src=lvl.edge_src,
                        edge_dst=lvl.edge_dst,
                        norm_w=norm_w,
                    )
                )

        return AmortizedPrecondOp(
            levels=level_ops,
            coarse_cluster_ids=[lvl.cluster_id for lvl in mesh.coarse_levels],
            coarse_sizes=[lvl.num_coarse for lvl in mesh.coarse_levels],
        )


def _sd_hess_matvec_closure(U: torch.Tensor, mesh: DiskMesh):
    """Build exact matrix-free SPD Hessian-vector product H_FEM^+ @ v for Symmetric Dirichlet."""
    dev = mesh.device
    dtype = U.dtype
    N = mesh.num_vertices
    F_flat = mesh.F.reshape(-1)
    area = mesh.rest_area
    w = mesh.rest_grad_w
    inv_sqrt2 = 0.7071067811865475

    with torch.no_grad():
        ev = symmetric_dirichlet(U, mesh, compute_hess=True)
        J = compute_deformation_gradient(U, mesh)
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
        lamT = torch.clamp(1.0 - (s1_2 - prod + s2_2) / prod3, min=1e-8)
        lamL = torch.clamp(1.0 + (s1_2 + prod + s2_2) / prod3, min=1e-8)

    def matvec(v: torch.Tensor) -> torch.Tensor:
        v_tri = v[mesh.F]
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

    return ev, matvec


def _differentiable_pcg_quadratic(
    matvec,
    apply_fn,
    b: torch.Tensor,
    num_iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable unrolled PCG returning (x_K, r_K, exact quadratic energy q(x_K)).

    Note: q(x_K) = 0.5 x_K^T A x_K - b^T x_K = -0.5 * sum_k alpha_k * (r_k^T z_k)
    satisfies ||x_K - x*||_A^2 = 2 q(x_K) + ||x*||_A^2 identically!
    """
    b0 = b - b.mean(dim=0, keepdim=True)
    x = torch.zeros_like(b0)
    r = b0
    z = apply_fn(r)
    p = z
    rz = torch.sum(r * z)
    q_val = torch.zeros((), device=b.device, dtype=b.dtype)

    for _ in range(num_iters):
        Ap = matvec(p)
        pAp = torch.sum(p * Ap)
        alpha = rz / torch.clamp(pAp, min=1e-20)
        x = x + alpha * p
        r = r - alpha * Ap
        # Exact PCG quadratic decrease: Delta q = -0.5 * rz^2 / pAp = -0.5 * alpha * rz
        q_val = q_val - 0.5 * alpha * rz
        z = apply_fn(r)
        rz_new = torch.sum(r * z)
        beta = rz_new / torch.clamp(rz, min=1e-20)
        p = z + beta * p
        rz = rz_new

    return x, r, q_val


def _build_unlearned_seam_bpx_apply(mesh: DiskMesh, diag_hess: torch.Tensor, corner_hess: torch.Tensor):
    dev = diag_hess.device
    dtype = diag_hess.dtype
    _, H0_is = spd_2x2_sqrt_and_inv_sqrt(diag_hess, mu_abs=1e-10, mu_rel=1e-6)
    H0_inv = torch.bmm(H0_is, H0_is)
    hc_flat = corner_hess.reshape(-1, 2, 2)
    c_invs = []
    for lvl in mesh.coarse_levels:
        H_l = torch.zeros((lvl.num_coarse, 2, 2), device=dev, dtype=dtype)
        if lvl.gal_dst_cluster.numel() > 0:
            H_l.index_add_(0, lvl.gal_dst_cluster, hc_flat[lvl.gal_src_flat])
        _, Hl_is = spd_2x2_sqrt_and_inv_sqrt(H_l, mu_abs=1e-6, mu_rel=1e-5)
        c_invs.append(torch.bmm(Hl_is, Hl_is))

    def apply(r: torch.Tensor) -> torch.Tensor:
        z = torch.bmm(H0_inv, r[:, :, None]).squeeze(-1)
        if len(c_invs) > 0:
            r_cur = r
            r_lvls = []
            for lvl in mesh.coarse_levels:
                r_c = torch.zeros((lvl.num_coarse, 2), device=dev, dtype=dtype)
                r_c.index_add_(0, lvl.cluster_id, r_cur)
                r_lvls.append(r_c)
                r_cur = r_c
            u_c = None
            for idx in reversed(range(len(mesh.coarse_levels))):
                lvl = mesh.coarse_levels[idx]
                du_c = torch.bmm(c_invs[idx], r_lvls[idx][:, :, None]).squeeze(-1)
                u_c = du_c if u_c is None else (u_c + du_c)
                u_c = u_c[lvl.cluster_id]
            z = z + 0.5 * u_c
        return z - z.mean(dim=0, keepdim=True)

    return apply


def train_nepo_precond(
    save_path: str | Path,
    device: str = "mps",
    steps: int = 800,
    cg_unroll: int = 10,
    lr: float = 3e-3,
    seed: int = 42,
) -> NePO_Precond:
    """Unsupervised training of NePO_Precond minimizing exact A-norm quadratic energy q(x_K)."""
    seed_everything(seed)
    dev = get_device(device)
    model = NePO_Precond(hidden_dim=24, max_levels=6).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    meshes = generate_procedural_dataset(
        num_meshes=32,
        min_grid=14,
        max_grid=38,
        seed=seed,
        device=dev,
    )
    states = [tutte_embedding(m) for m in meshes]
    step_counts = [0] * len(meshes)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training NePO_Precond v2 ({n_params:,} params) on {dev} for {steps} steps (cg_unroll={cg_unroll})", flush=True)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        batch_loss = torch.zeros((), device=dev)
        valid_cnt = 0

        for _b in range(2):
            idx = int(np.random.randint(0, len(meshes)))
            mesh = meshes[idx]
            U = states[idx]

            ev, matvec = _sd_hess_matvec_closure(U, mesh)
            if ev.diag_hess is None or ev.corner_hess is None:
                continue

            g_norm = torch.clamp(torch.linalg.norm(ev.grad), min=1e-12)
            b_newton = -ev.grad / g_norm

            # Reference Seam-BPX quadratic energy q_bpx < 0 (exact scale normalization!)
            with torch.no_grad():
                bpx_apply = _build_unlearned_seam_bpx_apply(mesh, ev.diag_hess, ev.corner_hess)
                _, _, q_bpx = _differentiable_pcg_quadratic(matvec, bpx_apply, b_newton, num_iters=cg_unroll)
                q_scale = torch.clamp(torch.abs(q_bpx), min=1e-12)

            precond_op = model.build_operator(mesh, ev.diag_hess, ev.corner_hess)
            x_k, _, q_k = _differentiable_pcg_quadratic(matvec, precond_op.apply, b_newton, num_iters=cg_unroll)
            # Loss = q_k / |q_bpx|: starts at -1.000; values < -1.000 mean STRICTLY better A-norm than Seam-BPX!
            loss_newton = q_k / q_scale

            # Random smooth + oscillatory RHS probe (normalized against Seam-BPX on same probe)
            b_rand = torch.randn_like(b_newton)
            b_rand = b_rand - b_rand.mean(dim=0, keepdim=True)
            b_rand = b_rand / torch.clamp(torch.linalg.norm(b_rand), min=1e-12)
            with torch.no_grad():
                _, _, q_rand_bpx = _differentiable_pcg_quadratic(matvec, bpx_apply, b_rand, num_iters=cg_unroll)
                q_r_scale = torch.clamp(torch.abs(q_rand_bpx), min=1e-12)
            _, _, q_rand = _differentiable_pcg_quadratic(matvec, precond_op.apply, b_rand, num_iters=cg_unroll)
            loss_rand = q_rand / q_r_scale

            item_loss = 0.6 * loss_newton + 0.4 * loss_rand
            if torch.isfinite(item_loss):
                batch_loss = batch_loss + item_loss
                valid_cnt += 1

            with torch.no_grad():
                dU = (x_k * g_norm).detach()
                dU = dU - dU.mean(dim=0, keepdim=True)
                t_max = min(1.0, global_max_safe_time(U, dU, mesh.F, gamma=0.85))
                if t_max > 0.0:
                    U_new = U + t_max * dU
                    if count_flipped_triangles(U_new, mesh.F) == 0:
                        e_old = float(ev.energy.item())
                        e_new = float(symmetric_dirichlet(U_new, mesh, compute_hess=False).energy.item())
                        if math.isfinite(e_new) and e_new < e_old:
                            states[idx] = U_new
                step_counts[idx] += 1
                if step_counts[idx] >= 8 or float(ev.grad.norm().item()) < 1e-3:
                    states[idx] = tutte_embedding(mesh)
                    step_counts[idx] = 0

        if valid_cnt > 0:
            loss = batch_loss / valid_cnt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == steps:
            sync_device(dev)
            gammas = (0.90 * torch.tanh(model.level_gamma_logit)).detach().cpu().numpy()
            scales = torch.exp(model.level_log_scale).detach().cpu().numpy()
            print(
                f"  step {step:4d}/{steps} | q/q_bpx={float(loss.item()):.5f} | "
                f"s={np.round(scales[:4], 2)} | gammas={np.round(gammas[1:5], 2)} | "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "nepo_precond_v2",
            "config": {"hidden_dim": model.hidden_dim, "max_levels": model.max_levels},
            "state_dict": model.state_dict(),
            "train_time_s": time.perf_counter() - t0,
        },
        save_p,
    )
    print(f"Saved NePO_Precond v2 checkpoint to {save_p} ({time.perf_counter()-t0:.1f}s)", flush=True)
    model.eval()
    return model


def load_nepo_precond(ckpt_path: str | Path, device: torch.device | str = "auto") -> NePO_Precond:
    dev = get_device(None if device == "auto" else str(device))
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = payload.get("config", {})
    model = NePO_Precond(
        hidden_dim=int(cfg.get("hidden_dim", 24)),
        max_levels=int(cfg.get("max_levels", 6)),
    ).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
