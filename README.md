# NePO: Matrix-Free Multilevel Preconditioning and Learned Optimization for Injective Surface Parameterization

**Leyi Zhu** (in collaboration with **Google Gemini**)

- **Project & Interactive Demo:** https://zlyfunction.github.io/nepo/
- **Paper (PDF):** [`paper/main.pdf`](paper/main.pdf)

## Overview

NePO studies matrix-free multilevel optimization for locally injective surface parameterization around two complementary components:

1. **Seam-Triangle Diagonal Galerkin BPX (`Seam-BPX`):** Exploits translation invariance of finite-element gradients under piecewise-constant aggregation to assemble the exact $2\times 2$ block diagonal of $P_\ell^T H_{\mathrm{FEM}} P_\ell$ in $O(F)$ time from cluster-boundary seam triangles alone—with zero sparse matrices and zero interior cluster shear.
2. **NePO-Multi:** An unsupervised $\mathrm{SO}(2)$-equivariant learned multigrid optimizer ($113.7\text{K}$ parameters, trained in $823\text{ s}$ on small synthetic grids $\le 2.7\text{K}$ faces) paired with per-vertex inversion truncation (**Local-LIT**) and directional boundary truncation (**Planar-DAT**), generalizing zero-shot to unseen real meshes, ARAP distortion, and foldover untangling.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
PYTHONPATH=src pytest -q tests/test_math_and_safety.py
```

## Acknowledgments

This project was developed in collaboration with **Google Gemini** for algorithm exploration, implementation, benchmarking, and manuscript preparation.
