# Physics Migration

This note tracks the migration of `legacy/MdeMat/+physics` into MdeCpp.

## Target Split

| MATLAB package | C++ module | Status |
| --- | --- | --- |
| `+physics/+analysis` | `analyze` | Absolute FE metric, aligned Richardson reductions, and convergence-order analyzer migrated |
| `+physics/+visual` | `visualize` | Backend-independent dataset/database/visualizer state and FE dataset updates migrated |
| `+physics/+state` | `simulate` | Base, spatial, kinetic, Hermite, and macro-micro state containers migrated |
| `+physics/+scheme` | `simulate` | Config parser, scheme lifecycle, ODE/MoL naming, and physics-domain scheme defaults migrated |
| `+physics/+poisson` | `simulate`, `miniapps/poisson` | Base scheme configuration and a 1D Dirichlet Poisson miniapp migrated; full PDG/LDG parity remains future work |
| `+physics/+advection` | `simulate`, `miniapps/advection` | Base scheme configuration and a 1D periodic upwind advection miniapp migrated; full SLDG/UWDG parity remains future work |
| `+physics/+diffusion` | `simulate`, `miniapps/diffusion` | Base scheme configuration and a 1D periodic explicit diffusion miniapp migrated; full LDG parity remains future work |
| `+physics/+radiation` | `simulate`, `miniapps/radiation` | Base scheme configuration, macro-micro state, and a 1D two-stream radiation miniapp migrated; full MMDG parity remains future work |
| `+physics/+vlasov` | `simulate`, `miniapps/plasma`, `miniapps/vpfp` | Base scheme configuration, Hermite state, `expherm`, and a 1D1V plasma miniapp migrated; full DGHS/CDGHS parity remains future work |

## Design Notes

- Numerical state, metric values, and visualization fields use MdeCpp arrays (`DVector`, `DMatrix`) so CPU/GPU memory policy remains centralized.
- Visualization is split into a backend-independent data layer first. Real-time rendering can be attached later without forcing a dependency such as VTK, OpenGL, ImGui, or ParaView Catalyst into the core library.
- Concrete PDE simulators should live under `miniapps` and reuse `simulate` for lifecycle/configuration, `analyze` for error studies, and `visualize` for output data preparation.
