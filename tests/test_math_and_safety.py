"""Comprehensive mathematical, safety, baseline, and model tests for NePO."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nepo.baselines import run_diagonal_newton_lit, run_galerkin_bpx_lit, run_lbfgs, run_slim
from nepo.energies import (
    _solve_2x2_spd_local_step,
    arap_energy,
    boundary_cubic_repulsion,
    spd_2x2_sqrt_and_inv_sqrt,
    symmetric_dirichlet,
    untangle_energy,
)
from nepo.mesh import (
    _cut_closed_genus0_to_disk,
    build_disk_mesh,
    generate_procedural_disk_mesh,
    tangled_init,
    tutte_embedding,
)
from nepo.model import NeDO2D, NePO_Multi, NePO_Single, run_neural_solver, update_optimizer_state
from nepo.train import load_checkpoint, train_optimizer
from nepo.truncation import (
    count_boundary_intersections,
    count_flipped_triangles,
    global_bijective_truncate,
    local_injectivity_truncate,
)
from nepo.utils import get_device, make_2d_rotation_matrix, seed_everything


def _finite_diff_grad(fn, U: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    grad = torch.zeros_like(U)
    for i in range(U.shape[0]):
        for c in range(2):
            U_p = U.clone()
            U_m = U.clone()
            U_p[i, c] += eps
            U_m[i, c] -= eps
            grad[i, c] = (fn(U_p) - fn(U_m)) / (2.0 * eps)
    return grad


@pytest.mark.parametrize("energy_name", ["sd", "arap", "untangle"])
def test_energy_gradients_and_fd(energy_name: str) -> None:
    mesh = generate_procedural_disk_mesh("gaussian_peaks", nx=7, ny=7, seed=11, dtype=torch.float64)
    U = tutte_embedding(mesh).double()
    # Perturb slightly for general non-symmetric J
    rng = np.random.default_rng(1)
    U = U + 0.01 * torch.from_numpy(rng.normal(size=U.shape))
    U = U.clone().detach().requires_grad_(True)

    if energy_name == "sd":
        ev = symmetric_dirichlet(U, mesh, compute_hess=True, spd_eps=-1e9, mu_abs=0.0, mu_rel=0.0)
        fn = lambda x: float(symmetric_dirichlet(x, mesh, compute_hess=False).energy.item())
    elif energy_name == "arap":
        ev = arap_energy(U, mesh, compute_hess=True, spd_eps=-1e9, mu_abs=0.0, mu_rel=0.0)
        fn = lambda x: float(arap_energy(x, mesh, compute_hess=False).energy.item())
    else:
        # Also verify untangle on a mesh that HAS flipped triangles!
        U = tangled_init(mesh, mode="noise", strength=0.35, seed=2).double().clone().detach().requires_grad_(True)
        ev = untangle_energy(U, mesh, eps=0.08, compute_hess=True, spd_eps=-1e9, mu_abs=0.0, mu_rel=0.0)
        fn = lambda x: float(untangle_energy(x, mesh, eps=0.08, compute_hess=False).energy.item())

    # 1. Exact autograd gradient check
    ag_g = torch.autograd.grad(ev.energy, U, create_graph=True)[0]
    rel_err_ag = (ev.grad - ag_g).abs().max().item() / max(ag_g.abs().max().item(), 1e-12)
    assert rel_err_ag < 1e-12, f"Autograd gradient mismatch: {rel_err_ag}"

    # 2. Finite difference gradient check
    fd_g = _finite_diff_grad(fn, U.detach(), eps=1e-6)
    rel_err_fd = (ev.grad.detach() - fd_g).abs().max().item() / max(fd_g.abs().max().item(), 1e-12)
    assert rel_err_fd < 1e-5, f"Finite-difference gradient mismatch: {rel_err_fd}"

    # 3. Exact per-vertex 2x2 diagonal Hessian check on interior vertices
    interior_vs = torch.where(~mesh.is_boundary)[0][:4]
    for v_t in interior_vs:
        v = int(v_t.item())
        h_ag = torch.stack(
            [
                torch.autograd.grad(ag_g[v, 0], U, retain_graph=True)[0][v],
                torch.autograd.grad(ag_g[v, 1], U, retain_graph=True)[0][v],
            ]
        )
        h_an = ev.diag_hess[v]
        rel_h = (h_an - h_ag).abs().max().item() / max(h_ag.abs().max().item(), 1e-12)
        assert rel_h < 1e-5, f"Diagonal Hessian mismatch on vertex {v}: {rel_h}"


def test_spd_hessian_projection_under_compression() -> None:
    """Verify SPD projection clamps negative twist eigenvalues on heavily compressed triangles."""
    mesh = generate_procedural_disk_mesh("deep_dome", nx=8, ny=8, seed=4, dtype=torch.float64)
    U = tutte_embedding(mesh).double() * 0.1  # s1+s2 < 2 triggers negative ARAP twist eigenvalue
    for fn in (symmetric_dirichlet, arap_energy, untangle_energy):
        ev = fn(U, mesh, compute_hess=True, spd_eps=1e-8)
        eigs = torch.linalg.eigvalsh(ev.diag_hess)
        assert torch.all(eigs > 0.0), f"Non-SPD diagonal Hessian block in {fn.__name__}"
        assert torch.all(torch.isfinite(ev.local_step))


def test_boundary_repulsion_fd_and_hessian() -> None:
    mesh = generate_procedural_disk_mesh("c_shape", nx=12, ny=12, seed=2, dtype=torch.float64)
    U = (mesh.V[:, :2] * 0.82).clone().detach().requires_grad_(True)
    e, g, h = boundary_cubic_repulsion(U, mesh, r_c=0.35, k_c=50.0, compute_hess=True)
    assert e.item() > 0.0
    ag_g = torch.autograd.grad(e, U)[0]
    rel_ag = (g - ag_g).abs().max().item() / max(ag_g.abs().max().item(), 1e-12)
    assert rel_ag < 1e-12
    fd_g = _finite_diff_grad(
        lambda x: float(boundary_cubic_repulsion(x, mesh, r_c=0.35, k_c=50.0, compute_hess=False)[0].item()),
        U.detach(),
        eps=1e-6,
    )
    rel_fd = (g.detach() - fd_g).abs().max().item() / max(fd_g.abs().max().item(), 1e-12)
    assert rel_fd < 1e-5
    assert h is not None
    eigs = torch.linalg.eigvalsh(h)
    assert torch.all(eigs >= -1e-12)


def test_local_lit_stress_and_translation_invariance() -> None:
    dev = get_device("auto")
    mesh = generate_procedural_disk_mesh("gaussian_peaks", nx=16, ny=16, seed=9, device=dev)
    U = tutte_embedding(mesh)
    assert count_flipped_triangles(U, mesh.F) == 0

    # 1. Rigid translation invariance on an ultra-tiny 1e-6-area mesh (zero locking!)
    V_tiny = mesh.V.cpu().numpy()
    F_tiny = mesh.F.cpu().numpy()
    m_cpu = build_disk_mesh(V_tiny, F_tiny, device=dev)
    U_tiny = tutte_embedding(m_cpu) * 1e-3  # triangle areas ~ 1e-6 * Tutte
    assert count_flipped_triangles(U_tiny, m_cpu.F) == 0
    dU_trans = torch.tensor([[5.0, -3.2]], device=dev, dtype=U_tiny.dtype).expand_as(U_tiny)
    dU_out, alpha = local_injectivity_truncate(U_tiny, dU_trans, m_cpu.F)
    assert torch.allclose(alpha, torch.ones_like(alpha), atol=1e-6)
    assert torch.allclose(dU_out, dU_trans, atol=1e-5)

    # 2. 100 violent random perturbations -> strictly 0 flips every step
    gen = torch.Generator(device="cpu").manual_seed(123)
    U_cur = U.clone()
    for _ in range(100):
        dU = 0.25 * torch.randn(U_cur.shape, generator=gen).to(dev)
        dU_safe, _ = local_injectivity_truncate(U_cur, dU, mesh.F)
        U_cur = U_cur + dU_safe
        assert count_flipped_triangles(U_cur, mesh.F) == 0


def test_global_bijective_truncate_stress() -> None:
    dev = get_device("auto")
    for fam in ("c_shape", "slit_saddle"):
        mesh = generate_procedural_disk_mesh(fam, nx=18, ny=18, seed=3, device=dev)
        U = tutte_embedding(mesh)
        assert count_flipped_triangles(U, mesh.F) == 0
        assert count_boundary_intersections(U, mesh.boundary_edges) == 0

        gen = torch.Generator(device="cpu").manual_seed(77)
        U_cur = U.clone()
        for _ in range(30):
            # Violent inward compression + tangential shear + noise
            dU = -0.35 * U_cur + 0.08 * torch.randn(U_cur.shape, generator=gen).to(dev)
            dU_safe, _ = global_bijective_truncate(U_cur, dU, mesh, use_boundary_dat=True, r_q=0.08)
            U_cur = U_cur + dU_safe
            assert count_flipped_triangles(U_cur, mesh.F) == 0
            assert count_boundary_intersections(U_cur, mesh.boundary_edges) == 0


def test_baselines_monotonic_and_valid() -> None:
    dev = get_device("auto")
    mesh = generate_procedural_disk_mesh("deep_dome", nx=14, ny=14, seed=5, device=dev)
    U0 = tutte_embedding(mesh)

    r_slim = run_slim(mesh, U0, max_iters=15)
    assert r_slim.num_flips == 0
    assert r_slim.energies[-1] < r_slim.energies[0]
    assert all(r_slim.energies[i + 1] <= r_slim.energies[i] + 1e-8 for i in range(len(r_slim.energies) - 1))

    r_lbfgs = run_lbfgs(mesh, U0, max_iters=30)
    assert r_lbfgs.num_flips == 0
    assert r_lbfgs.energies[-1] < r_lbfgs.energies[0]
    assert all(r_lbfgs.energies[i + 1] <= r_lbfgs.energies[i] + 1e-5 for i in range(len(r_lbfgs.energies) - 1))

    r_dn = run_diagonal_newton_lit(mesh, U0, max_iters=20)
    assert r_dn.num_flips == 0
    assert r_dn.energies[-1] < r_dn.energies[0]


def test_spd_2x2_sqrt_and_inv_sqrt_exact_and_mps() -> None:
    """Verify Cayley-Hamilton 2x2 H^{1/2} and H^{-1/2} exactness in FP64 and MPS stability."""
    H = torch.tensor(
        [
            [[10.0, 3.0], [3.0, 5.0]],
            [[1e8, -2e3], [-2e3, 4.0]],
            [[0.02, -0.005], [-0.005, 0.01]],
        ],
        dtype=torch.float64,
    )
    g = torch.tensor([[1.5, -2.0], [4e4, 1.0], [-0.1, 0.05]], dtype=torch.float64)
    Hs, His = spd_2x2_sqrt_and_inv_sqrt(H, mu_abs=0.0, mu_rel=0.0)

    rel_sq = torch.max(torch.abs(torch.bmm(Hs, Hs) - H) / torch.clamp(torch.abs(H), min=1.0)).item()
    assert rel_sq < 1e-12
    eye = torch.eye(2, dtype=torch.float64).unsqueeze(0).expand_as(H)
    assert torch.max(torch.abs(torch.bmm(His, Hs) - eye)).item() < 1e-12

    p_via_his = -torch.bmm(His, torch.bmm(His, g[:, :, None])).squeeze(-1)
    p_direct = _solve_2x2_spd_local_step(H, g, mu_abs=0.0, mu_rel=0.0)
    assert torch.max(torch.abs(p_via_his - p_direct)).item() < 1e-12

    dev = get_device("auto")
    H_ext = torch.tensor(
        [[[1e16, 1e8], [1e8, 1.0]], [[1e24, 1e12], [1e12, 1.0]]],
        device=dev,
        dtype=torch.float32,
    )
    Hs32, His32 = spd_2x2_sqrt_and_inv_sqrt(H_ext)
    assert torch.all(torch.isfinite(Hs32))
    assert torch.all(torch.isfinite(His32))


@pytest.mark.parametrize("cls", [NeDO2D, NePO_Single, NePO_Multi])
def test_neural_models_forward_backward_and_rollout(cls) -> None:
    dev = get_device("auto")
    mesh = generate_procedural_disk_mesh("gaussian_peaks", nx=14, ny=14, seed=2, device=dev)
    U0 = tutte_embedding(mesh)
    net = cls().to(dev)
    ev = symmetric_dirichlet(U0, mesh, compute_hess=(cls is not NeDO2D))
    st = net.init_state(mesh)
    dU, _, _, _ = net.step_proposal(mesh, ev, st, rot_angle=1.2)
    loss = symmetric_dirichlet(U0 + dU, mesh, compute_hess=False, reg_eps=1e-2).energy
    loss.backward()
    for p in net.parameters():
        assert p.grad is not None
        assert torch.all(torch.isfinite(p.grad))

    res = run_neural_solver(net, mesh, U0, max_iters=10)
    assert res.num_flips == 0
    assert all(np.isfinite(res.energies))

    if cls is not NeDO2D:
        m_aniso = generate_procedural_disk_mesh("anisotropic_grid", nx=16, ny=16, seed=8, device=dev)
        U_a0 = tutte_embedding(m_aniso)
        res_a = run_neural_solver(net, m_aniso, U_a0, max_iters=20, safeguard=True)
        assert res_a.num_flips == 0
        assert all(np.isfinite(res_a.energies))
        assert res_a.energies[-1] < res_a.energies[0] * 1.1


def test_cum_counts_steep_tentacle_and_closed_cut() -> None:
    import trimesh

    dev = get_device("auto")
    mt = generate_procedural_disk_mesh("steep_tentacle", nx=24, ny=24, seed=4, device=dev)
    for lvl in mt.coarse_levels:
        assert int(round(lvl.cum_counts.sum().item())) == mt.num_vertices
    Ut = tutte_embedding(mt)
    assert count_flipped_triangles(Ut, mt.F) == 0

    # Cut a closed genus-0 subdivided icosphere cleanly into a Euler chi=1 disk
    sph = trimesh.creation.icosphere(subdivisions=2)
    V_cut, F_cut = _cut_closed_genus0_to_disk(np.asarray(sph.vertices), np.asarray(sph.faces))
    disk = build_disk_mesh(V_cut, F_cut, name="icosphere_cut", device=dev)
    U_sph = tutte_embedding(disk)
    assert count_flipped_triangles(U_sph, disk.F) == 0


def test_nepo_v2_variants_and_unroll2_training(tmp_path) -> None:
    dev = get_device("auto")
    mesh = generate_procedural_disk_mesh("gaussian_peaks", nx=14, ny=14, seed=1, device=dev)
    U0 = tutte_embedding(mesh)

    for kw in ({"k_his": 0, "use_galerkin_scale": True}, {"k_his": 3, "use_galerkin_scale": False}):
        net = NePO_Multi(**kw).to(dev)
        ev = symmetric_dirichlet(U0, mesh, compute_hess=True)
        st = net.init_state(mesh)
        dU, _, _, _ = net.step_proposal(mesh, ev, st)
        loss = symmetric_dirichlet(U0 + dU, mesh, compute_hess=False).energy
        loss.backward()
        assert all(p.grad is not None and torch.all(torch.isfinite(p.grad)) for p in net.parameters() if p.requires_grad)
        res = run_neural_solver(net, mesh, U0, max_iters=5)
        assert res.num_flips == 0

    # Run a short 2-step unrolled training + checkpoint reload roundtrip
    net, log = train_optimizer(
        kind="nepo_multi",
        save_dir=tmp_path,
        device=dev,
        steps=16,
        pool_size=8,
        batch_size=2,
        enable_unroll2=True,
        log_every=8,
        ckpt_name="test_multi",
    )
    assert len(log) >= 2
    reloaded = load_checkpoint(tmp_path / "test_multi.pt", device=dev)
    assert isinstance(reloaded, NePO_Multi)
    res_r = run_neural_solver(reloaded, mesh, U0, max_iters=5)
    assert res_r.num_flips == 0


def test_exact_seam_galerkin_hessian_identity_and_so2() -> None:
    # 1. Exact identity in CPU FP64: H_seam == diag_2x2(P_l^T H_full P_l) to < 1e-12
    mesh64 = generate_procedural_disk_mesh(
        "gaussian_peaks", nx=10, ny=10, seed=123, device="cpu", dtype=torch.float64
    )
    U_exp = 4.0 * tutte_embedding(mesh64).to(torch.float64)
    U_req = U_exp.detach().clone().requires_grad_(True)
    e_auto = symmetric_dirichlet(U_req, mesh64, compute_hess=False).energy
    g_auto = torch.autograd.grad(e_auto, U_req, create_graph=True)[0].reshape(-1)
    N = mesh64.num_vertices
    H_full = torch.zeros((2 * N, 2 * N), dtype=torch.float64)
    for i in range(2 * N):
        H_full[i] = torch.autograd.grad(g_auto[i], U_req, retain_graph=(i < 2 * N - 1))[0].reshape(-1)

    ev64 = symmetric_dirichlet(U_exp, mesh64, compute_hess=True)
    assert ev64.corner_hess is not None and len(mesh64.coarse_levels) >= 1
    hc_flat = ev64.corner_hess.reshape(-1, 2, 2)
    for lvl in mesh64.coarse_levels:
        P = torch.zeros((2 * N, 2 * lvl.num_coarse), dtype=torch.float64)
        for v in range(N):
            c = int(lvl.fine_to_cluster[v].item())
            P[2 * v, 2 * c] = 1.0
            P[2 * v + 1, 2 * c + 1] = 1.0
        H_gal_exact = P.T @ H_full @ P
        H_diag_exact = torch.stack(
            [H_gal_exact[2 * c : 2 * c + 2, 2 * c : 2 * c + 2] for c in range(lvl.num_coarse)],
            dim=0,
        )
        H_seam = torch.zeros((lvl.num_coarse, 2, 2), dtype=torch.float64)
        if lvl.gal_dst_cluster.numel() > 0:
            H_seam.index_add_(0, lvl.gal_dst_cluster, hc_flat[lvl.gal_src_flat])
        rel_err = torch.linalg.norm(H_seam - H_diag_exact) / torch.clamp(
            torch.linalg.norm(H_diag_exact), min=1e-12
        )
        assert rel_err.item() < 1e-12

    # 2. Unlearned ExactGalBPX+LIT lowers Symmetric Dirichlet monotonically with 0 flips
    dev = get_device("auto")
    mesh = generate_procedural_disk_mesh("gaussian_peaks", nx=14, ny=14, seed=7, device=dev)
    U0 = tutte_embedding(mesh)
    res_bpx = run_galerkin_bpx_lit(mesh, U0, max_iters=30)
    assert res_bpx.num_flips == 0
    assert res_bpx.energies[-1] < res_bpx.energies[0]
    assert all(
        res_bpx.energies[i + 1] <= res_bpx.energies[i] + 1e-5
        for i in range(len(res_bpx.energies) - 1)
    )

    # 3. Exact SO(2) equivariance of NePO_Multi (canonical input vs rotated input with -theta)
    seed_everything(9)
    net = NePO_Multi(hidden_dim=32, k_his=2, expansion=2).to(dev)
    net.eval()
    theta = 0.73
    R = make_2d_rotation_matrix(theta, dev, U0.dtype)
    U_rot = U0 @ R.T
    with torch.no_grad():
        ev_c = symmetric_dirichlet(U0, mesh, compute_hess=True)
        ev_r = symmetric_dirichlet(U_rot, mesh, compute_hess=True)
        st_c = net.init_state(mesh)
        st_r = net.init_state(mesh)
        dU_c, s_c, se_c, v_c = net.step_proposal(mesh, ev_c, st_c)
        dU_r, s_r, se_r, v_r = net.step_proposal(mesh, ev_r, st_r, rot_angle=-theta)
        rel_so2_0 = torch.linalg.norm(dU_r - dU_c @ R.T) / torch.clamp(torch.linalg.norm(dU_c), min=1e-8)
        assert rel_so2_0.item() < 1e-4

        # Also check with non-zero rolling history after one step
        st_c1 = update_optimizer_state(net, v_c, st_c, dU_c, 0.7 * dU_c, s_c, se_c)
        st_r1 = update_optimizer_state(net, v_r, st_r, dU_r, 0.7 * dU_r, s_r, se_r)
        U_c1 = U0 + 0.25 * dU_c
        U_r1 = U_rot + 0.25 * dU_r
        ev_c1 = symmetric_dirichlet(U_c1, mesh, compute_hess=True)
        ev_r1 = symmetric_dirichlet(U_r1, mesh, compute_hess=True)
        dU_c1, _, _, _ = net.step_proposal(mesh, ev_c1, st_c1)
        dU_r1, _, _, _ = net.step_proposal(mesh, ev_r1, st_r1, rot_angle=-theta)
        rel_so2_1 = torch.linalg.norm(dU_r1 - dU_c1 @ R.T) / torch.clamp(torch.linalg.norm(dU_c1), min=1e-8)
        assert rel_so2_1.item() < 1e-4
