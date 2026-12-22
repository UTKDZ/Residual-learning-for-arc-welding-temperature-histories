# Residual learning for arc-welding temperature histories

Predict the thermal history `T(t)` at a point near an arc weld from process parameters
(net heat input `q`, travel speed `v`, plate thickness `t`, probe offset `y`) by learning
**only the error of a cheap physics model** instead of the whole curve:

    T_pred(tau) = T_Rosenthal(tau; q, v, t, y) + NN_residual(q, v, t, y, tau)

* **Backbone:** Rosenthal moving point source (analytical, instant, known to be wrong for finite plates).
* **"Truth":** own 3D transient finite-volume solver (`solver/thermal3d.py`): Goldak double-ellipsoid
  source, T-dependent k and cp (enthalpy-consistent), convection + radiation, finite thickness, half-plate symmetry.
* **Study:** pure NN vs Rosenthal-only vs residual model (vs optional physics-informed loss), across
  training-set sizes and on **held-out / extrapolated conditions**; metrics = history RMSE, peak-T error, t8/5 error.

## Status
- [x] Day 1-2: Rosenthal module, 3D solver, verification, mesh study, dataset generator
- [ ] Day 3: generate 300 simulations (`data/generate.py`)
- [ ] Day 4-5: baselines + residual model (`models/`)
- [ ] Day 6: ablations, extrapolation tests, plots, report

## Solver verification (run these first)
| Check | Result |
|---|---|
| vs Rosenthal (const. props, adiabatic, thick plate), peak and cooling branch | within 1% (`tests/verify_vs_rosenthal.py`) |
| Energy balance (input = stored + losses), T-dependent steel | within 0.6% (secant cp + 3 Picard passes) |
| Mesh sensitivity default -> fine mesh | peak 0.5%, t8/5 0.7% (`tests/mesh_convergence.py`) |
| Runtime per simulation | about 4 s (coarse mesh), about 14 s (default mesh) on 1 core |

![verification](figures/verify_vs_rosenthal.png)
![physics gap](figures/physics_gap.png)

*The physics gap the network must learn: thick-plate Rosenthal cools a 10 mm plate far too fast.*

## Run
```bash
pip install -r requirements.txt
python tests/verify_vs_rosenthal.py
python experiments/day1_physics_gap.py
python data/generate.py --n 300 --workers 2     # writes data/raw/weld_dataset.npz
```

## Layout
`solver/` truth simulator | `analytical/` Rosenthal + t8/5 | `data/generate.py` LHS dataset |
`models/` baselines + residual model | `experiments/` studies | `notebooks/` | `report/`

## Known simplifications
No melting/latent heat or fluid flow (peaks near the source are not physical), no phase-transformation heat,
no residual stress. Probe sits at the first cell centre below the top surface.
