"""Unsupervised pool-based training for NeDO2D and NePO v2 (with contact coupling & curriculum unrolling)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from nepo.energies import (
    EnergyEval,
    boundary_cubic_repulsion,
    combine_with_boundary_repulsion,
    symmetric_dirichlet,
)
from nepo.mesh import DiskMesh, generate_procedural_dataset, tutte_embedding
from nepo.model import (
    NeDO2D,
    NePO_Multi,
    NePO_Single,
    OptimizerState,
    _NePOBase,
    update_optimizer_state,
)
from nepo.truncation import global_bijective_truncate, local_injectivity_truncate
from nepo.utils import get_device, seed_everything, sync_device

ModelKind = Literal["nedo2d", "nepo_single", "nepo_multi"]


@dataclass
class PoolInstance:
    """Single active parameterization trajectory inside the training pool."""

    mesh: DiskMesh
    U0: torch.Tensor
    U: torch.Tensor
    ev: EnergyEval
    state: OptimizerState
    e_init: float
    step_idx: int
    budget: int
    use_bnd_rep: bool = False


def build_model(
    kind: ModelKind,
    device: torch.device | str,
    k_his: int = 3,
    use_galerkin_scale: bool = True,
) -> NeDO2D | _NePOBase:
    """Instantiate one of the optimizer architectures with explicit config."""
    if kind == "nedo2d":
        return NeDO2D(hidden_dim=84, k_his=k_his, expansion=4).to(device)
    if kind == "nepo_single":
        return NePO_Single(hidden_dim=70, k_his=k_his, expansion=3).to(device)
    if kind == "nepo_multi":
        return NePO_Multi(
            hidden_dim=56, k_his=k_his, expansion=2, use_galerkin_scale=use_galerkin_scale
        ).to(device)
    raise ValueError(f"Unknown model kind: {kind}")


def load_checkpoint(ckpt_path: str | Path, device: torch.device | str = "auto") -> NeDO2D | _NePOBase:
    """Load a saved model checkpoint using its stored config."""
    dev = get_device(None if device == "auto" else str(device))
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = payload.get("config", {})
    kind = cfg.get("kind", payload["kind"])
    k_his = int(cfg.get("k_his", 3))
    use_gal = bool(cfg.get("use_galerkin_scale", True))
    net = build_model(kind, dev, k_his=k_his, use_galerkin_scale=use_gal)
    net.load_state_dict(payload["state_dict"])
    net.eval()
    return net


def _eval_pool_state(
    U: torch.Tensor,
    mesh: DiskMesh,
    compute_hess: bool,
    use_bnd_rep: bool,
    r_c: float = 0.045,
    k_c: float = 150.0,
) -> EnergyEval:
    ev = symmetric_dirichlet(U, mesh, compute_hess=compute_hess)
    if use_bnd_rep:
        ev = combine_with_boundary_repulsion(U, mesh, ev, r_c=r_c, k_c=k_c)
    return ev


def _eval_pool_loss(
    U: torch.Tensor,
    mesh: DiskMesh,
    use_bnd_rep: bool,
    r_c: float = 0.045,
    k_c: float = 150.0,
) -> torch.Tensor:
    loss = symmetric_dirichlet(U, mesh, compute_hess=False, reg_eps=0.0).energy
    if use_bnd_rep:
        eb, _, _ = boundary_cubic_repulsion(U, mesh, r_c=r_c, k_c=k_c, compute_hess=False)
        loss = loss + eb
    return loss


def _make_pool_instance(
    mesh: DiskMesh,
    U0: torch.Tensor,
    model: NeDO2D | _NePOBase,
    budget: int,
) -> PoolInstance:
    need_hess = not isinstance(model, NeDO2D)
    use_bnd_rep = mesh.extra.get("family") == "c_shape"
    with torch.no_grad():
        ev = _eval_pool_state(U0, mesh, compute_hess=need_hess, use_bnd_rep=use_bnd_rep)
        state = model.init_state(mesh)
    return PoolInstance(
        mesh=mesh,
        U0=U0.detach().clone(),
        U=U0.detach().clone(),
        ev=ev,
        state=state,
        e_init=float(ev.energy.item()),
        step_idx=0,
        budget=budget,
        use_bnd_rep=use_bnd_rep,
    )


def _truncate_step(
    U: torch.Tensor,
    dU_det: torch.Tensor,
    mesh: DiskMesh,
    use_bnd_rep: bool,
    r_c: float = 0.045,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_bnd_rep:
        return global_bijective_truncate(U, dU_det, mesh, use_boundary_dat=True, r_q=r_c * 1.2)
    return local_injectivity_truncate(U, dU_det, mesh.F)


def train_optimizer(
    kind: ModelKind,
    save_dir: str | Path,
    device: torch.device | str = "auto",
    steps: int = 3000,
    pool_size: int = 32,
    batch_size: int = 4,
    lr: float = 3e-4,
    seed: int = 42,
    k_his: int = 3,
    use_so2_aug: bool = True,
    use_galerkin_scale: bool = True,
    enable_unroll2: bool = True,
    log_every: int = 250,
    ckpt_name: str | None = None,
) -> tuple[NeDO2D | _NePOBase, list[dict[str, float]]]:
    """Train a learned optimizer purely unsupervised by minimizing Symmetric Dirichlet (+ boundary repulsion)."""
    dev = get_device(None if device == "auto" else str(device))
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    tag = ckpt_name or kind

    meshes = generate_procedural_dataset(
        num_meshes=pool_size, min_grid=14, max_grid=38, seed=seed + 1000, device=dev, dtype=torch.float32
    )
    tuttes = [tutte_embedding(m, weight="uniform") for m in meshes]

    model = build_model(kind, dev, k_his=k_his, use_galerkin_scale=use_galerkin_scale)
    need_hess = not isinstance(model, NeDO2D)
    params = [p for p in model.parameters() if p.requires_grad]

    def _sample_budget(step_cur: int) -> int:
        frac = step_cur / max(steps - 1, 1)
        if frac < 0.2:
            choices = [10, 15, 20]
        elif frac < 0.5:
            choices = [15, 25, 40]
        else:
            choices = [15, 30, 50, 75]
        return int(rng.choice(choices))

    pool = [
        _make_pool_instance(meshes[i], tuttes[i], model, _sample_budget(0))
        for i in range(pool_size)
    ]

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)

    history_log: list[dict[str, float]] = []
    running_ratio: list[float] = []
    t_start = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        unroll2 = enable_unroll2 and (frac >= 0.30)

        batch_indices = rng.choice(pool_size, size=min(batch_size, pool_size), replace=False)
        accum_grads = [torch.zeros_like(p) for p in params]
        valid_count = 0

        for idx in batch_indices:
            inst = pool[int(idx)]
            rot_angle = float(rng.uniform(0.0, 2.0 * math.pi)) if use_so2_aug else None

            # --- Step 1 ---
            dU1_prop, s1, s1_eff, vec1 = model.step_proposal(
                inst.mesh, inst.ev, inst.state, rot_angle=rot_angle
            )
            with torch.no_grad():
                dU1_act_det, alpha1 = _truncate_step(inst.U, dU1_prop.detach(), inst.mesh, inst.use_bnd_rep)

            dU1_safe = dU1_act_det + alpha1.detach()[:, None] * (dU1_prop - dU1_prop.detach())
            U1 = inst.U + dU1_safe
            loss1 = _eval_pool_loss(U1, inst.mesh, inst.use_bnd_rep)

            if not torch.isfinite(loss1) or float(loss1.item()) > 10.0 * max(inst.e_init, 1.0):
                mesh_idx = int(rng.integers(0, len(meshes)))
                pool[int(idx)] = _make_pool_instance(
                    meshes[mesh_idx], tuttes[mesh_idx], model, _sample_budget(step)
                )
                continue

            with torch.no_grad():
                U1_det = U1.detach()
                ev1 = _eval_pool_state(U1_det, inst.mesh, compute_hess=need_hess, use_bnd_rep=inst.use_bnd_rep)
                e0_val = max(float(inst.ev.energy.item()), 1e-8)
                e1_val = float(ev1.energy.item()) if torch.isfinite(ev1.energy) else float("inf")
                step1_ok = (
                    torch.all(torch.isfinite(U1_det))
                    and np.isfinite(e1_val)
                    and ev1.num_flipped == 0
                    and e1_val <= 3.0 * inst.e_init
                    and e1_val <= 2.5 * e0_val
                )

            loss = loss1
            final_U = U1.detach()
            final_ev = ev1
            final_state = None
            steps_adv = 1

            if step1_ok:
                state1 = update_optimizer_state(
                    model, vec1, inst.state, dU1_prop.detach(), dU1_act_det, s1, s1_eff
                )
                final_state = state1
                if unroll2:
                    dU2_prop, s2, s2_eff, vec2 = model.step_proposal(
                        inst.mesh, ev1, state1, rot_angle=rot_angle
                    )
                    with torch.no_grad():
                        dU2_act_det, alpha2 = _truncate_step(
                            U1_det, dU2_prop.detach(), inst.mesh, inst.use_bnd_rep
                        )
                    dU2_safe = dU2_act_det + alpha2.detach()[:, None] * (dU2_prop - dU2_prop.detach())
                    U2 = U1 + dU2_safe
                    loss2 = _eval_pool_loss(U2, inst.mesh, inst.use_bnd_rep)
                    if torch.isfinite(loss2) and float(loss2.item()) <= 10.0 * max(inst.e_init, 1.0):
                        loss = 0.3 * loss1 + 0.7 * loss2
                        with torch.no_grad():
                            U2_det = U2.detach()
                            ev2 = _eval_pool_state(
                                U2_det, inst.mesh, compute_hess=need_hess, use_bnd_rep=inst.use_bnd_rep
                            )
                            e2_val = float(ev2.energy.item()) if torch.isfinite(ev2.energy) else float("inf")
                            if (
                                torch.all(torch.isfinite(U2_det))
                                and np.isfinite(e2_val)
                                and ev2.num_flipped == 0
                                and e2_val <= 3.0 * inst.e_init
                                and e2_val <= 2.5 * max(e1_val, 1e-8)
                            ):
                                final_U = U2_det
                                final_ev = ev2
                                final_state = update_optimizer_state(
                                    model, vec2, state1, dU2_prop.detach(), dU2_act_det, s2, s2_eff
                                )
                                steps_adv = 2

            grads = torch.autograd.grad(loss, params, allow_unused=True)
            sq_norm = torch.zeros((), device=dev, dtype=torch.float32)
            for g in grads:
                if g is not None:
                    sq_norm = sq_norm + torch.sum(g * g)
            gnorm = torch.sqrt(sq_norm + 1e-16)
            if torch.isfinite(gnorm) and gnorm.item() > 0.0:
                inv_n = 1.0 / torch.clamp(gnorm, min=1e-8)
                for a, g in zip(accum_grads, grads):
                    if g is not None:
                        a.add_(g * inv_n)
                valid_count += 1

            # Advance or reset pool instance
            if not step1_ok or final_state is None:
                mesh_idx = int(rng.integers(0, len(meshes)))
                pool[int(idx)] = _make_pool_instance(
                    meshes[mesh_idx], tuttes[mesh_idx], model, _sample_budget(step)
                )
            else:
                e_fin = float(final_ev.energy.item())
                running_ratio.append((e_fin / e0_val) ** (1.0 / steps_adv))
                inst.U = final_U
                inst.state = final_state
                inst.ev = final_ev
                inst.step_idx += steps_adv
                if inst.step_idx >= inst.budget:
                    mesh_idx = int(rng.integers(0, len(meshes)))
                    pool[int(idx)] = _make_pool_instance(
                        meshes[mesh_idx], tuttes[mesh_idx], model, _sample_budget(step)
                    )

        if valid_count > 0:
            optimizer.zero_grad(set_to_none=True)
            for p, a in zip(params, accum_grads):
                p.grad = a / float(valid_count)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if step % log_every == 0 or step == 1 or step == steps:
            sync_device(dev)
            elapsed = time.perf_counter() - t_start
            mean_e = float(np.mean([float(p.ev.energy.item()) for p in pool]))
            mean_ratio = float(np.mean(running_ratio[-200:])) if running_ratio else 1.0
            coarse_w = float(model.coarse_weight().item()) if hasattr(model, "coarse_weight") else 0.0
            rec = {
                "step": float(step),
                "elapsed_s": elapsed,
                "pool_mean_energy": mean_e,
                "step_energy_ratio": mean_ratio,
                "lr": float(scheduler.get_last_lr()[0]),
                "coarse_w": coarse_w,
            }
            history_log.append(rec)
            print(
                f"[{tag}] step {step:5d}/{steps} | time={elapsed:6.1f}s | "
                f"pool_E={mean_e:7.3f} | step_ratio={mean_ratio:.4f} | w_c={coarse_w:.3f} | lr={rec['lr']:.2e}",
                flush=True,
            )

    ckpt_path = save_path / f"{tag}.pt"
    config = {
        "kind": kind,
        "k_his": k_his,
        "use_galerkin_scale": use_galerkin_scale,
        "use_so2_aug": use_so2_aug,
    }
    torch.save({"kind": kind, "config": config, "state_dict": model.state_dict(), "log": history_log}, ckpt_path)
    with open(save_path / f"{tag}_log.json", "w") as f:
        json.dump(history_log, f, indent=2)
    return model, history_log
