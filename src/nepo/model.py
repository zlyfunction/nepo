"""NeDO2D and NePO v3 (median-scale H^{-1/2} whitening + Exact Seam Galerkin GNN V-cycle)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from nepo.baselines import SolverResult, _untangle_eps_at
from nepo.energies import (
    EnergyEval,
    EnergyType,
    combine_with_boundary_repulsion,
    evaluate_mesh_energy,
    spd_2x2_sqrt_and_inv_sqrt,
)
from nepo.mesh import DiskMesh
from nepo.truncation import (
    count_boundary_intersections,
    count_flipped_triangles,
    global_bijective_truncate,
    local_injectivity_truncate,
)
from nepo.utils import make_2d_rotation_matrix, sync_device


class MLP(nn.Module):
    """Simple multi-layer perceptron with SiLU activations."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, num_layers: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(d, hidden_dim))
            layers.append(nn.SiLU())
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GNNBlock(nn.Module):
    """Residual 1-hop graph message-passing block with LayerNorm and mean neighbor aggregation."""

    def __init__(self, hidden_dim: int, expansion: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim * 2, hidden_dim, hidden_dim * expansion, num_layers=2)

    def forward(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        deg_inv: torch.Tensor,
    ) -> torch.Tensor:
        h_n = self.norm(h)
        if edge_src.numel() > 0:
            msg = torch.zeros_like(h_n)
            msg.index_add_(0, edge_dst, h_n[edge_src])
            msg = msg * deg_inv
        else:
            msg = torch.zeros_like(h_n)
        return h + self.mlp(torch.cat([h_n, msg], dim=-1))


@dataclass
class OptimizerState:
    """Rolling optimization history carried across iterations."""

    vec_hist: list[torch.Tensor]   # past g for NeDO2D; past whitened tilde_p for NePO
    du_hist: list[torch.Tensor]    # past actual applied UV displacements
    s: float
    s_eff: float                   # effective normalization denominator (median whitened scale for NePO)
    last_trunc_ratio: float = 1.0

    @classmethod
    def zeros(
        cls,
        num_vertices: int,
        k_his: int,
        s_init: float,
        s_eff_init: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "OptimizerState":
        return cls(
            vec_hist=[torch.zeros((num_vertices, 2), device=device, dtype=dtype) for _ in range(k_his)],
            du_hist=[torch.zeros((num_vertices, 2), device=device, dtype=dtype) for _ in range(k_his)],
            s=s_init,
            s_eff=s_eff_init,
            last_trunc_ratio=1.0,
        )

    def detach_(self) -> "OptimizerState":
        return OptimizerState(
            vec_hist=[v.detach() for v in self.vec_hist],
            du_hist=[d.detach() for d in self.du_hist],
            s=float(self.s),
            s_eff=float(self.s_eff),
            last_trunc_ratio=float(self.last_trunc_ratio),
        )


def _rms_2d(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x) + 1e-24)


def _rotate_2d_channels(x: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Rotate (N, 2) tensor by 2x2 SO(2) matrix rot."""
    return x @ rot.transpose(-1, -2)


def _radial_asinh(v: torch.Tensor, scale: torch.Tensor | float) -> torch.Tensor:
    """Smooth SO(2)-equivariant radial asinh compression protecting against outlier spikes."""
    mag_sq = torch.sum(v * v, dim=-1, keepdim=True)
    mag = torch.sqrt(mag_sq + 1e-24)
    return (v / mag) * torch.asinh(mag / scale)


def _radial_tanh_cap(v: torch.Tensor, cap: float) -> torch.Tensor:
    """Smooth SO(2)-equivariant radial tanh saturation bounding magnitude by cap."""
    mag = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-24)
    return (v / mag) * (cap * torch.tanh(mag / cap))


def _stiffness_cond_features(H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract scale-invariant 2x2 log-trace and log-condition features."""
    h00 = H[:, 0, 0]
    h01 = 0.5 * (H[:, 0, 1] + H[:, 1, 0])
    h11 = H[:, 1, 1]
    tr_H = torch.clamp(h00 + h11, min=1e-12)
    med_tr = torch.median(tr_H)
    stiff_feat = (
        torch.clamp(torch.log10(tr_H / torch.clamp(med_tr, min=1e-12)), -6.0, 6.0) / 6.0
    )[:, None]

    half_tr = 0.5 * tr_H
    diff_h = 0.5 * (h00 - h11)
    disc = torch.sqrt(torch.clamp(diff_h * diff_h + h01 * h01, min=0.0))
    eig_max = torch.clamp(half_tr + disc, min=1e-12)
    eig_min = torch.clamp(half_tr - disc, min=1e-12 * eig_max)
    cond_feat = (torch.clamp(torch.log10(eig_max / eig_min), 0.0, 6.0) / 6.0)[:, None]
    return stiff_feat, cond_feat


def _whitened_newton_and_unit_grad(
    g: torch.Tensor,
    H_inv_sqrt: torch.Tensor,
    pin_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute whitened Newton step -H^{-1/2} g, its median scale, and unit gradient."""
    tilde_p = -torch.bmm(H_inv_sqrt, g[:, :, None]).squeeze(-1)
    if pin_mask is not None:
        tilde_p = tilde_p * (~pin_mask).to(dtype=g.dtype)[:, None]

    tp_mag = torch.sqrt(torch.sum(tilde_p * tilde_p, dim=-1) + 1e-24)
    pos_mask = ((~pin_mask) & (tp_mag > 1e-12)) if pin_mask is not None else (tp_mag > 1e-12)
    med_tp = torch.median(tp_mag[pos_mask]) if torch.any(pos_mask) else torch.median(tp_mag)
    S_white = torch.clamp(med_tp, min=1e-12)

    g_norm = torch.sqrt(torch.sum(g * g, dim=-1, keepdim=True) + 1e-24)
    g_unit = g / torch.clamp(g_norm, min=1e-12)
    return tilde_p, S_white, g_unit


class NeDO2D(nn.Module):
    """Faithful 2D adaptation of Neural Deformable Optimizer (raw gradients + RMS norm + 1-hop GNN)."""

    name = "NeDO2D"

    def __init__(self, hidden_dim: int = 84, k_his: int = 3, expansion: int = 4) -> None:
        super().__init__()
        self.k_his = k_his
        in_dim = 2 * (k_his + 1) + 2 * k_his
        self.encoder = MLP(in_dim, hidden_dim, hidden_dim, num_layers=2)
        self.gnn = GNNBlock(hidden_dim, expansion=expansion)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dir_head = MLP(hidden_dim, 2, hidden_dim, num_layers=2)
        self.scale_head = MLP(hidden_dim, 1, hidden_dim, num_layers=2)
        self.s_init = 1e-3

        nn.init.normal_(self.dir_head.net[-1].weight, std=0.01)
        nn.init.zeros_(self.dir_head.net[-1].bias)
        nn.init.normal_(self.scale_head.net[-1].weight, std=0.01)
        nn.init.zeros_(self.scale_head.net[-1].bias)

    def init_state(self, mesh: DiskMesh) -> OptimizerState:
        return OptimizerState.zeros(
            mesh.num_vertices, self.k_his, self.s_init, self.s_init, mesh.device, mesh.dtype
        )

    def step_proposal(
        self,
        mesh: DiskMesh,
        ev: EnergyEval,
        state: OptimizerState,
        rot_angle: float | None = None,
        pin_boundary: bool = False,
    ) -> tuple[torch.Tensor, float, float, torch.Tensor]:
        """Predict raw displacement dU, scale, effective scale, and vector to record in vec_hist."""
        g = ev.grad
        rms_g = _rms_2d(g)

        vecs = [g / rms_g] + [v / rms_g for v in state.vec_hist]
        dus = [d / max(state.s_eff, 1e-12) for d in state.du_hist]

        if rot_angle is not None:
            R = make_2d_rotation_matrix(rot_angle, g.device, g.dtype)
            vecs = [_rotate_2d_channels(v, R) for v in vecs]
            dus = [_rotate_2d_channels(d, R) for d in dus]

        feat = torch.cat(vecs + dus, dim=-1)
        h = self.encoder(feat)
        h = self.gnn(h, mesh.edge_src, mesh.edge_dst, mesh.deg_inv)

        dir_pred = self.dir_head(self.out_norm(h))
        if rot_angle is not None:
            R_inv = make_2d_rotation_matrix(-rot_angle, g.device, g.dtype)
            dir_pred = _rotate_2d_channels(dir_pred, R_inv)

        l_pred = self.scale_head(h.mean(dim=0, keepdim=True)).squeeze()
        s_tensor = torch.clamp(
            torch.tensor(state.s, device=g.device, dtype=g.dtype) * torch.exp(torch.clamp(l_pred, -1.5, 1.5)),
            min=1e-7,
            max=0.2,
        )
        s_cur = float(s_tensor.item())
        dU = s_tensor * dir_pred
        if pin_boundary:
            dU = dU * (~mesh.is_boundary).to(dtype=dU.dtype)[:, None]
        else:
            dU = dU - dU.mean(dim=0, keepdim=True)
        return dU, s_cur, s_cur, g.detach()


class _NePOBase(nn.Module):
    """NePO v3 base class with median-scale H^{-1/2} whitening and radial asinh compression."""

    def __init__(self, hidden_dim: int, k_his: int = 3, residual_cap: float = 6.0) -> None:
        super().__init__()
        self.k_his = k_his
        self.residual_cap = residual_cap
        in_dim = 2 * (k_his + 1) + 2 * k_his + 6
        self.encoder = MLP(in_dim, hidden_dim, hidden_dim, num_layers=2)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dir_head = MLP(hidden_dim, 2, hidden_dim, num_layers=2)
        self.scale_head = MLP(hidden_dim, 1, hidden_dim, num_layers=2)
        self.s_init = 0.55

        nn.init.normal_(self.dir_head.net[-1].weight, std=0.01)
        nn.init.zeros_(self.dir_head.net[-1].bias)
        nn.init.normal_(self.scale_head.net[-1].weight, std=0.01)
        nn.init.zeros_(self.scale_head.net[-1].bias)

    def init_state(self, mesh: DiskMesh) -> OptimizerState:
        return OptimizerState.zeros(
            mesh.num_vertices, self.k_his, self.s_init, 1.0, mesh.device, mesh.dtype
        )

    def _build_features(
        self,
        mesh: DiskMesh,
        ev: EnergyEval,
        state: OptimizerState,
        rot_angle: float | None = None,
        pin_boundary: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert ev.diag_hess is not None
        g = ev.grad
        H = ev.diag_hess

        H_sqrt, H_inv_sqrt = spd_2x2_sqrt_and_inv_sqrt(H)
        pin_mask = mesh.is_boundary if pin_boundary else None
        tilde_p, S_white, g_unit = _whitened_newton_and_unit_grad(g, H_inv_sqrt, pin_mask=pin_mask)

        vecs = [_radial_asinh(tilde_p, S_white)] + [_radial_asinh(v, S_white) for v in state.vec_hist]

        s_eff_safe = max(state.s_eff, 1e-12)
        dus = [
            _radial_asinh(torch.bmm(H_sqrt, d[:, :, None]).squeeze(-1), s_eff_safe)
            for d in state.du_hist
        ]

        if rot_angle is not None:
            R = make_2d_rotation_matrix(rot_angle, g.device, g.dtype)
            vecs = [_rotate_2d_channels(v, R) for v in vecs]
            dus = [_rotate_2d_channels(d, R) for d in dus]
            g_unit = _rotate_2d_channels(g_unit, R)

        stiff_feat, cond_feat = _stiffness_cond_features(H)
        bnd_feat = mesh.is_boundary.to(dtype=g.dtype)[:, None]
        trunc_feat = torch.full_like(bnd_feat, float(state.last_trunc_ratio))

        feat = torch.cat(vecs + dus + [g_unit, stiff_feat, cond_feat, bnd_feat, trunc_feat], dim=-1)
        return feat, tilde_p, S_white, H_sqrt, H_inv_sqrt

    def _fine_whitened_to_uv(
        self,
        d_fine: torch.Tensor,
        tilde_p: torch.Tensor,
        S_white: torch.Tensor,
        H_inv_sqrt: torch.Tensor,
        rot_angle: float | None = None,
    ) -> torch.Tensor:
        if rot_angle is not None:
            R_inv = make_2d_rotation_matrix(-rot_angle, d_fine.device, d_fine.dtype)
            d_fine = _rotate_2d_channels(d_fine, R_inv)
        d_capped = _radial_tanh_cap(d_fine, self.residual_cap)
        dU_white = tilde_p + S_white * d_capped
        return torch.bmm(H_inv_sqrt, dU_white[:, :, None]).squeeze(-1)

    def _compute_unscaled_uv_step_and_latent(
        self,
        feat: torch.Tensor,
        mesh: DiskMesh,
        ev: EnergyEval,
        tilde_p: torch.Tensor,
        S_white: torch.Tensor,
        H_sqrt: torch.Tensor,
        H_inv_sqrt: torch.Tensor,
        rot_angle: float | None = None,
        pin_boundary: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def step_proposal(
        self,
        mesh: DiskMesh,
        ev: EnergyEval,
        state: OptimizerState,
        rot_angle: float | None = None,
        pin_boundary: bool = False,
    ) -> tuple[torch.Tensor, float, float, torch.Tensor]:
        feat, tilde_p, S_white, H_sqrt, H_inv_sqrt = self._build_features(
            mesh, ev, state, rot_angle=rot_angle, pin_boundary=pin_boundary
        )
        dU_unscaled, h_fine = self._compute_unscaled_uv_step_and_latent(
            feat,
            mesh,
            ev,
            tilde_p,
            S_white,
            H_sqrt,
            H_inv_sqrt,
            rot_angle=rot_angle,
            pin_boundary=pin_boundary,
        )

        l_pred = self.scale_head(h_fine.mean(dim=0, keepdim=True)).squeeze()
        s_tensor = self.s_init * torch.exp(torch.clamp(l_pred, -2.0, 1.4))

        # Global step scale commutes with fine/coarse H^{-1/2} and exact piecewise prolongation
        dU = s_tensor * dU_unscaled

        if pin_boundary:
            dU = dU * (~mesh.is_boundary).to(dtype=dU.dtype)[:, None]
        else:
            dU = dU - dU.mean(dim=0, keepdim=True)

        s_cur = float(s_tensor.item())
        s_eff_cur = float((s_tensor * S_white).item())
        return dU, s_cur, s_eff_cur, tilde_p.detach()


class NePO_Single(_NePOBase):
    """Single-scale 1-hop GNN with median-scale H^{-1/2} Hessian whitening."""

    name = "NePO-Single"

    def __init__(self, hidden_dim: int = 70, k_his: int = 3, expansion: int = 3) -> None:
        super().__init__(hidden_dim=hidden_dim, k_his=k_his)
        self.block1 = GNNBlock(hidden_dim, expansion=expansion)
        self.block2 = GNNBlock(hidden_dim, expansion=expansion)

    def _compute_unscaled_uv_step_and_latent(
        self,
        feat: torch.Tensor,
        mesh: DiskMesh,
        ev: EnergyEval,
        tilde_p: torch.Tensor,
        S_white: torch.Tensor,
        H_sqrt: torch.Tensor,
        H_inv_sqrt: torch.Tensor,
        rot_angle: float | None = None,
        pin_boundary: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(feat)
        h = self.block1(h, mesh.edge_src, mesh.edge_dst, mesh.deg_inv)
        h = self.block2(h, mesh.edge_src, mesh.edge_dst, mesh.deg_inv)
        d_fine = self.dir_head(self.out_norm(h))
        dU_fine = self._fine_whitened_to_uv(
            d_fine, tilde_p, S_white, H_inv_sqrt, rot_angle=rot_angle
        )
        return dU_fine, h


class NePO_Multi(_NePOBase):
    """Exact Seam-Triangle Galerkin BPX + Learned GNN V-Cycle NePO v3."""

    name = "NePO-Multi"

    def __init__(
        self,
        hidden_dim: int = 56,
        k_his: int = 3,
        expansion: int = 2,
        use_galerkin_scale: bool = True,
    ) -> None:
        super().__init__(hidden_dim=hidden_dim, k_his=k_his)
        self.use_galerkin_scale = use_galerkin_scale
        self.s_init = 0.5
        self.fine_pre = GNNBlock(hidden_dim, expansion=expansion)
        self.coarse_in_proj = nn.Linear(6, hidden_dim)
        self.coarse_down = GNNBlock(hidden_dim, expansion=expansion)
        self.coarse_bottleneck = GNNBlock(hidden_dim, expansion=expansion)
        self.coarse_up = GNNBlock(hidden_dim, expansion=expansion)
        self.prolong_norm = nn.LayerNorm(hidden_dim)
        self.prolong_proj = nn.Linear(hidden_dim, hidden_dim)
        self.coarse_dir_head = MLP(hidden_dim, 2, hidden_dim, num_layers=2)
        self.coarse_to_fine_proj = nn.Linear(2, hidden_dim)
        self.fine_post = GNNBlock(hidden_dim, expansion=expansion)

        nn.init.normal_(self.prolong_proj.weight, std=0.2 / math.sqrt(hidden_dim))
        nn.init.zeros_(self.prolong_proj.bias)
        nn.init.normal_(self.coarse_dir_head.net[-1].weight, std=0.01)
        nn.init.zeros_(self.coarse_dir_head.net[-1].bias)
        nn.init.normal_(self.coarse_to_fine_proj.weight, std=0.1 / math.sqrt(hidden_dim))
        nn.init.zeros_(self.coarse_to_fine_proj.bias)

        # Initializes coarse_weight() to 0.500 in (0.05, 1.0)
        self.coarse_weight_logit = nn.Parameter(torch.tensor(-0.10536, dtype=torch.float32))

    def coarse_weight(self) -> torch.Tensor:
        """Bounded coarse mixing weight in (0.05, 1.0)."""
        return 0.05 + 0.95 * torch.sigmoid(self.coarse_weight_logit)

    def _compute_unscaled_uv_step_and_latent(
        self,
        feat: torch.Tensor,
        mesh: DiskMesh,
        ev: EnergyEval,
        tilde_p: torch.Tensor,
        S_white: torch.Tensor,
        H_sqrt: torch.Tensor,
        H_inv_sqrt: torch.Tensor,
        rot_angle: float | None = None,
        pin_boundary: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert ev.diag_hess is not None
        h = self.encoder(feat)
        h = self.fine_pre(h, mesh.edge_src, mesh.edge_dst, mesh.deg_inv)

        if len(mesh.coarse_levels) == 0:
            h = self.fine_post(h, mesh.edge_src, mesh.edge_dst, mesh.deg_inv)
            d_fine = self.dir_head(self.out_norm(h))
            return (
                self._fine_whitened_to_uv(
                    d_fine, tilde_p, S_white, H_inv_sqrt, rot_angle=rot_angle
                ),
                h,
            )

        dev = feat.device
        dtype = feat.dtype
        R = make_2d_rotation_matrix(rot_angle, dev, dtype) if rot_angle is not None else None
        R_inv = make_2d_rotation_matrix(-rot_angle, dev, dtype) if rot_angle is not None else None

        # Precompute coarse Galerkin gradients, Hessians, whitened coarse Newton steps, and features
        g_cur = ev.grad * (~mesh.is_boundary).to(dtype=dtype)[:, None] if pin_boundary else ev.grad
        H_cur = ev.diag_hess
        hc_flat = ev.corner_hess.reshape(-1, 2, 2) if ev.corner_hess is not None else None
        coarse_data: list[tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for lvl in mesh.coarse_levels:
            g_c = torch.zeros((lvl.num_coarse, 2), device=dev, dtype=dtype)
            g_c.index_add_(0, lvl.cluster_id, g_cur)
            g_cur = g_c

            H_c = torch.zeros((lvl.num_coarse, 2, 2), device=dev, dtype=dtype)
            if self.use_galerkin_scale and hc_flat is not None:
                if lvl.gal_dst_cluster.numel() > 0:
                    H_c.index_add_(0, lvl.gal_dst_cluster, hc_flat[lvl.gal_src_flat])
                if ev.extra_diag_hess is not None:
                    H_c.index_add_(0, lvl.fine_to_cluster, ev.extra_diag_hess)
            else:
                H_c.index_add_(0, lvl.cluster_id, H_cur)
                H_cur = H_c

            if lvl.num_coarse <= 1:
                zero_uv = torch.zeros((lvl.num_coarse, 2), device=dev, dtype=dtype)
                zero_mat = torch.zeros((lvl.num_coarse, 2, 2), device=dev, dtype=dtype)
                zero_s = torch.ones((), device=dev, dtype=dtype)
                zero_feat = torch.zeros((lvl.num_coarse, 6), device=dev, dtype=dtype)
                coarse_data.append((False, zero_feat, zero_uv, zero_s, zero_mat))
            else:
                _, H_c_inv_sqrt = spd_2x2_sqrt_and_inv_sqrt(H_c, mu_abs=1e-6, mu_rel=1e-5)
                pin_c = lvl.has_boundary if pin_boundary else None
                tp_c, S_c, g_unit_c = _whitened_newton_and_unit_grad(g_c, H_c_inv_sqrt, pin_mask=pin_c)
                tp_in = _radial_asinh(tp_c, S_c)
                if R is not None:
                    tp_in = _rotate_2d_channels(tp_in, R)
                    g_unit_c = _rotate_2d_channels(g_unit_c, R)
                stiff_c, cond_c = _stiffness_cond_features(H_c)
                feat_l = torch.cat([tp_in, g_unit_c, stiff_c, cond_c], dim=-1)
                coarse_data.append((True, feat_l, tp_c, S_c, H_c_inv_sqrt))

        # Downward V-cycle restriction across arbitrary depth
        skips: list[tuple[torch.Tensor, int]] = []
        for idx, lvl in enumerate(mesh.coarse_levels):
            skips.append((h, idx))
            h_c = torch.zeros((lvl.num_coarse, h.shape[1]), device=dev, dtype=dtype)
            h_c.index_add_(0, lvl.cluster_id, h)
            h_c = h_c / lvl.cluster_counts
            h_c = h_c + self.coarse_in_proj(coarse_data[idx][1])
            h = self.coarse_down(h_c, lvl.edge_src, lvl.edge_dst, lvl.deg_inv)

        coarsest = mesh.coarse_levels[-1]
        h = self.coarse_bottleneck(h, coarsest.edge_src, coarsest.edge_dst, coarsest.deg_inv)
        h = self.coarse_bottleneck(h, coarsest.edge_src, coarsest.edge_dst, coarsest.deg_inv)

        # Upward Exact Piecewise-Constant Galerkin BPX + Latent GNN V-Cycle
        w_coarse = self.coarse_weight()
        u_coarse_uv: torch.Tensor | None = None

        for h_skip, idx in reversed(skips):
            lvl = mesh.coarse_levels[idx]
            active, _, tp_c, S_c, H_c_inv_sqrt = coarse_data[idx]

            d_lvl = self.coarse_dir_head(self.prolong_norm(h))
            if R_inv is not None:
                d_lvl = _rotate_2d_channels(d_lvl, R_inv)
            d_lvl = _radial_tanh_cap(d_lvl, 3.0)

            if active:
                du_lvl_uv = torch.bmm(H_c_inv_sqrt, (tp_c + S_c * d_lvl)[:, :, None]).squeeze(-1)
                if pin_boundary:
                    du_lvl_uv = du_lvl_uv * (~lvl.has_boundary).to(dtype=dtype)[:, None]
                else:
                    du_lvl_uv = du_lvl_uv - du_lvl_uv.mean(dim=0, keepdim=True)
                du_lvl_uv = w_coarse * du_lvl_uv
            else:
                du_lvl_uv = torch.zeros((lvl.num_coarse, 2), device=dev, dtype=dtype)

            u_coarse_uv = du_lvl_uv if u_coarse_uv is None else (u_coarse_uv + du_lvl_uv)
            # Exact piecewise-constant prolongation preserves zero-shear cluster rigidity
            u_coarse_uv = u_coarse_uv[lvl.cluster_id]

            h = h_skip + self.prolong_proj(self.prolong_norm(h[lvl.cluster_id]))
            if idx > 0:
                prev_lvl = mesh.coarse_levels[idx - 1]
                h = self.coarse_up(h, prev_lvl.edge_src, prev_lvl.edge_dst, prev_lvl.deg_inv)
            else:
                u_c_white = _radial_asinh(
                    torch.bmm(H_sqrt, u_coarse_uv[:, :, None]).squeeze(-1), S_white
                )
                if R is not None:
                    u_c_white = _rotate_2d_channels(u_c_white, R)
                h = h + self.coarse_to_fine_proj(u_c_white)
                h = self.fine_post(h, mesh.edge_src, mesh.edge_dst, mesh.deg_inv)

        d_fine = self.dir_head(self.out_norm(h))
        dU_fine = self._fine_whitened_to_uv(
            d_fine, tilde_p, S_white, H_inv_sqrt, rot_angle=rot_angle
        )
        assert u_coarse_uv is not None
        return dU_fine + u_coarse_uv, h


def update_optimizer_state(
    model: NeDO2D | _NePOBase,
    vec_cur: torch.Tensor,
    state: OptimizerState,
    dU_proposed: torch.Tensor,
    dU_actual: torch.Tensor,
    s_cur: float,
    s_eff_cur: float,
) -> OptimizerState:
    """Update rolling history buffers and synchronize scale after truncation/safeguard."""
    rms_prop = float(_rms_2d(dU_proposed).item())
    rms_act = float(_rms_2d(dU_actual).item())
    ratio = max(0.1, min(1.0, rms_act / max(rms_prop, 1e-12))) if rms_prop > 1e-12 else 1.0

    s_min = 1e-7 if isinstance(model, NeDO2D) else 0.04
    s_max = 0.2 if isinstance(model, NeDO2D) else 20.0
    s_next = max(s_min, min(s_max, s_cur * ratio))
    s_eff_next = max(1e-12, s_eff_cur * ratio)

    new_vecs = (
        [vec_cur.detach()] + [v.detach() for v in state.vec_hist[:-1]]
        if len(state.vec_hist) > 0
        else []
    )
    new_dus = (
        [dU_actual.detach()] + [d.detach() for d in state.du_hist[:-1]]
        if len(state.du_hist) > 0
        else []
    )
    return OptimizerState(
        vec_hist=new_vecs, du_hist=new_dus, s=s_next, s_eff=s_eff_next, last_trunc_ratio=ratio
    )


def run_neural_solver(
    model: NeDO2D | _NePOBase,
    mesh: DiskMesh,
    U_init: torch.Tensor,
    energy_type: EnergyType = "sd",
    max_iters: int = 100,
    tol: float = 1e-6,
    use_truncation: bool = True,
    use_boundary_repulsion: bool = False,
    r_c: float = 0.05,
    k_c: float = 100.0,
    pin_boundary: bool = False,
    safeguard: bool = True,
    untangle_eps_start: float = 0.15,
    untangle_eps_end: float | None = 1e-3,
) -> SolverResult:
    """Run an iterative neural optimizer with optional Local-LIT, Planar-DAT, and non-monotone safeguard."""
    model.eval()
    U = U_init.detach().clone()
    dev = mesh.device
    need_hess = not isinstance(model, NeDO2D)
    bnd_mask = (~mesh.is_boundary).to(dtype=U.dtype)[:, None] if pin_boundary else None

    def _eval(U_cur: torch.Tensor, u_eps: float) -> EnergyEval:
        ev = evaluate_mesh_energy(
            U_cur, mesh, energy_type=energy_type, compute_hess=need_hess, untangle_eps=u_eps
        )
        if use_boundary_repulsion:
            ev = combine_with_boundary_repulsion(U_cur, mesh, ev, r_c=r_c, k_c=k_c)
        if bnd_mask is not None:
            ev.grad = ev.grad * bnd_mask
            if ev.local_step is not None:
                ev.local_step = ev.local_step * bnd_mask
        return ev

    def _truncate(U_cur: torch.Tensor, dU_in: torch.Tensor) -> torch.Tensor:
        if bnd_mask is not None:
            dU_in = dU_in * bnd_mask
        if not use_truncation or energy_type not in ("sd", "arap"):
            return dU_in
        if use_boundary_repulsion:
            dU_out, _ = global_bijective_truncate(
                U_cur, dU_in, mesh, use_boundary_dat=True, r_q=r_c * 1.2
            )
            return dU_out
        dU_out, _ = local_injectivity_truncate(U_cur, dU_in, mesh.F)
        return dU_out

    safeguard_triggers = 0
    with torch.no_grad():
        eps0 = _untangle_eps_at(0, max_iters, untangle_eps_start, untangle_eps_end)
        ev = _eval(U, eps0)
        state = model.init_state(mesh)

        e_best = float(ev.energy.item())
        energies = [e_best]
        times = [0.0]
        grad_norms = [float(torch.linalg.norm(ev.grad).item())]
        min_dets = [float(ev.min_det.item())]

        sync_device(dev)
        t_start = time.perf_counter()
        converged = False

        for it in range(max_iters):
            eps_cur = _untangle_eps_at(it, max_iters, untangle_eps_start, untangle_eps_end)
            if grad_norms[-1] < tol and energy_type != "untangle":
                converged = True
                break

            dU_prop, s_cur, s_eff_cur, vec_cur = model.step_proposal(
                mesh, ev, state, pin_boundary=pin_boundary
            )
            dU_act = _truncate(U, dU_prop)

            U_cand = U + dU_act
            ev_cand = _eval(U_cand, eps_cur) if torch.all(torch.isfinite(U_cand)) else None

            e_cur = float(ev.energy.item())
            e_cand = float(ev_cand.energy.item()) if ev_cand is not None else float("inf")
            tol_mult = 1.5 if energy_type == "untangle" else 1.05

            if safeguard and (
                not np.isfinite(e_cand) or (e_cand > tol_mult * e_cur and e_cand > tol_mult * e_best)
            ):
                safeguard_triggers += 1
                accepted_sg = False
                for j in range(1, 5):
                    scale_try = 0.5 ** j
                    dU_try = _truncate(U, scale_try * dU_act)
                    U_try = U + dU_try
                    if not torch.all(torch.isfinite(U_try)):
                        continue
                    ev_try = _eval(U_try, eps_cur)
                    e_try = float(ev_try.energy.item())
                    if np.isfinite(e_try) and e_try <= 1.02 * e_cur:
                        dU_act = dU_try
                        U_cand = U_try
                        ev_cand = ev_try
                        e_cand = e_try
                        accepted_sg = True
                        break
                if not accepted_sg and ev.local_step is not None:
                    fb_scale = 0.3 if energy_type == "untangle" else 0.5
                    dU_fb = fb_scale * ev.local_step
                    if not pin_boundary:
                        dU_fb = dU_fb - dU_fb.mean(dim=0, keepdim=True)
                    dU_fb = _truncate(U, dU_fb)
                    U_fb = U + dU_fb
                    if torch.all(torch.isfinite(U_fb)):
                        ev_fb = _eval(U_fb, eps_cur)
                        e_fb = float(ev_fb.energy.item())
                        if np.isfinite(e_fb) and e_fb < e_cand:
                            dU_act = dU_fb
                            U_cand = U_fb
                            ev_cand = ev_fb
                            e_cand = e_fb

            if ev_cand is None or not np.isfinite(e_cand) or not torch.all(torch.isfinite(U_cand)):
                break

            U = U_cand
            state = update_optimizer_state(model, vec_cur, state, dU_prop, dU_act, s_cur, s_eff_cur)

            eps_next = _untangle_eps_at(it + 1, max_iters, untangle_eps_start, untangle_eps_end)
            if eps_next != eps_cur and energy_type == "untangle":
                ev = _eval(U, eps_next)
            else:
                ev = ev_cand

            e_best = min(e_best, e_cand)
            sync_device(dev)
            energies.append(float(ev.energy.item()))
            times.append(time.perf_counter() - t_start)
            grad_norms.append(float(torch.linalg.norm(ev.grad).item()))
            min_dets.append(float(ev.min_det.item()))

    return SolverResult(
        method=model.name,
        U=U,
        energies=energies,
        times=times,
        grad_norms=grad_norms,
        min_dets=min_dets,
        num_flips=count_flipped_triangles(U, mesh.F),
        num_bnd_cross=count_boundary_intersections(U, mesh.boundary_edges),
        converged=converged,
        safeguard_triggers=safeguard_triggers,
    )
