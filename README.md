# Residual learning for arc-welding temperature histories

Can a small amount of simulation data predict the thermal history near an arc weld, and does it help to
let a cheap physics model do most of the work and train a network only on **what the physics gets wrong**?

    T_pred(tau) = T_Rosenthal(tau; q, v, t, y) + NN_residual(q, v, t, y)

This repo contains everything needed to answer that question end to end: a 3D transient thermal solver
written from scratch (the "truth"), a verified analytical backbone, a 300-run dataset generator, four learned
models, and studies that compare them across training-set sizes, on unseen heat inputs, plate thicknesses and
probe offsets, and across the number of PCA components.

**Headline result.** Rosenthal alone has a curve RMSE of roughly 180-200 °C on the main test sets. Learning only
its residual cuts the error of a pointwise MLP by about 1.5-3.4x (depending on training size and test set) and
keeps it useful with as few as 10 simulations. A compact PCA output representation helps even more. With PCA the
residual target usually still helps, but by less, and not on every test set (details below).

---

## 1. Problem setup

| | |
|---|---|
| **Inputs** | net heat input `q` [4.5-7.5 kW], travel speed `v` [3-7 mm/s], plate thickness `t` [6-16 mm], probe offset from the weld line `y` [4-8 mm] |
| **Output** | temperature history `T(tau)` at a near-surface point, `tau` = time since the source passed [-10, 90] s (200 samples) |
| **Truth** | own 3D finite-volume solver (this repo), see section 2 |
| **Backbone** | Rosenthal moving point source, thick plate, constant properties |
| **Quantities of interest** | RMSE over the whole curve, peak-temperature error, cooling time t8/5 (800 to 500 C) |

Why the backbone needs correcting: Rosenthal assumes an infinitely deep plate, so for 6-16 mm steel it cools far
too fast (t8/5 of about 4.6 s against 19 s from the solver for q = 6 kW, v = 4 mm/s).

![physics gap](figures/physics_gap.png)

## 2. The truth solver (`solver/thermal3d.py`)

Cell-centred finite volume, backward Euler, sparse Jacobi-preconditioned CG, half-plate by symmetry.

- Goldak double-ellipsoid volumetric heat source moving along the weld
- Temperature-dependent conductivity and specific heat (Curie peak included)
- Enthalpy-consistent (secant) heat capacity with 3 Picard passes per step, so energy is conserved
- Convection plus linearised radiation on top and bottom faces

**Verification** (`tests/verify_vs_rosenthal.py`, `tests/mesh_convergence.py`, `tests/check_dataset.py`):

| Check | Result |
|---|---|
| vs Rosenthal in its own regime (constant properties, adiabatic, thick plate) | peak and cooling branch within 1% |
| Energy balance (input = stored + losses), all 300 dataset runs | worst case 0.63% |
| Mesh sensitivity, default to fine mesh | peak 0.5%, t8/5 0.7% |
| Cost per run | about 4 s (coarse mesh used for the dataset) |

![verification](figures/verify_vs_rosenthal.png)

## 3. Dataset (`data/generate.py`)

300 runs, Latin-hypercube sampled over the four inputs (seed 0), generated in about 9 minutes on 2 cores.
Each run stores the truth history and the Rosenthal history on the same grid. The file is **not committed**;
regenerate it with `python data/generate.py`. 86% of runs reach 800 C, so a t8/5 exists for them.

## 4. Models (`models/`)

| Model | Input | Output | Notes |
|---|---|---|---|
| Rosenthal only | n/a | n/a | physics floor, no training |
| Pure NN | q, v, t, y, q/v, tau, log tau | T | pointwise MLP, 3x64 tanh, Adam |
| Residual NN | same | T_truth - T_Rosenthal | **identical** to Pure NN except the target |
| PCA pure | q, v, t, y, q/v | PCA coefficients of T | one sample per simulation, 10 modes, L-BFGS |
| PCA residual | same | PCA coefficients of the residual | identical to PCA pure except the target |

Within each pair the architecture, optimiser, step budget and inputs are identical, so the only difference is the
target. Nothing was hyperparameter-tuned.

## 5. Evaluation protocol (`experiments/run_day4.py`, `experiments/run_day6.py`)

- **Interpolation:** random 80/20 split of simulations.
- **Extrapolation in heat input:** train only on the middle 60% of q/v, test on the lowest 20% and highest 20%.
- **Extrapolation in thickness or probe offset:** the same 60/20/20 split on `t` or on `y`. Results are reported
  for both ends together and for the low and high ends separately.
- Splits are by **simulation**, never by time point, so no run leaks between train and test.
- Training sizes N = 10, 20, 40, 80, 160 as nested subsets, 3 seeds. The seed changes the subset and
  initialisation (and the split, for interpolation).
- t8/5 is scored only where the truth has one; predictions that fail to produce one are counted as invalid, not dropped.

## 6. Results: interpolation and unseen heat input

Mean over 3 seeds, N = 160 training simulations.

| Test set | Model | RMSE [C] | Peak error [C] | t8/5 error [s] |
|---|---|---|---|---|
| Interpolation | Rosenthal only | 177 | 163 | 9.5 |
| | Pure NN | 37 | 90 | 0.66 |
| | Residual NN | 13 | 33 | 0.73 |
| | PCA pure | 3.08 | 8.2 | 0.14 |
| | PCA residual | 2.95 | 8.8 | 0.11 |
| Extrapolation | Rosenthal only | 189 | 171 | 11.7 |
| | Pure NN | 62 | 84 | 1.16 |
| | Residual NN | 23 | 60 | 0.97 |
| | PCA pure | 11.2 | 29.8 | 0.59 |
| | PCA residual | **8.1** | **19.9** | **0.50** |

Curve RMSE [C] on the heat-input extrapolation set as the training set shrinks:

| N | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|
| Rosenthal only | 189 | 189 | 189 | 189 | 189 |
| Pure NN | 203 | 123 | 65 | 92 | 62 |
| Residual NN | 104 | 56 | 34 | 27 | 23 |
| PCA pure | 49 | 41 | 19 | 13 | 11 |
| PCA residual | 30 | 26 | 14 | 10 | 8.1 |

![extrapolation curves](figures/day4_curves_extrap.png)
![interpolation curves](figures/day4_curves_interp.png)
![example predictions](figures/day4_examples_extrap.png)

## 7. Results: unseen thickness and probe offset

Mean over 3 seeds, N = 160.

| Test set | Model | RMSE [C] | Peak error [C] | t8/5 error [s] |
|---|---|---|---|---|
| Thickness | Rosenthal only | 196 | 139 | 10.9 |
| | Pure NN | 43 | 66 | 0.93 |
| | Residual NN | 18 | 34 | 0.85 |
| | PCA pure | 6.7 | 18.4 | 0.26 |
| | PCA residual | **5.8** | **16.1** | **0.23** |
| Offset | Rosenthal only | 185 | 195 | 11.2 |
| | Pure NN | 53 | 73 | 0.85 |
| | Residual NN | 17 | 89 | 0.73 |
| | PCA pure | 13.8 | 59 | 0.40 |
| | PCA residual | **11.3** | **28** | **0.27** |

Curve RMSE [C] for each end separately, N = 160:

| Model | Thin plates | Thick plates | Small offset | Large offset |
|---|---|---|---|---|
| Rosenthal only | 298 | 93 | 202 | 167 |
| Pure NN | 46 | 39 | 82 | 23 |
| Residual NN | 22 | 15 | 21 | 13.5 |
| PCA pure | 9.5 | 3.9 | 15.9 | **11.7** |
| PCA residual | **8.5** | **3.1** | **8.9** | 13.7 |

![thickness extrapolation](figures/day6_curves_thickness.png)
![offset extrapolation](figures/day6_curves_offset.png)

Per-end curves: [thin](figures/day6_curves_thickness_low.png),
[thick](figures/day6_curves_thickness_high.png),
[small offset](figures/day6_curves_offset_low.png),
[large offset](figures/day6_curves_offset_high.png).

## 8. Results: how many PCA components are needed?

Curve RMSE [C] against the number of components K, mean over 3 seeds. "Extrapolation" here is the heat-input split.

| Test set, N = 160 | Model | K=2 | K=3 | K=5 | K=10 | K=20 |
|---|---|---|---|---|---|---|
| Interpolation | PCA pure | 17.0 | 10.1 | 5.6 | 3.08 | 3.13 |
| | PCA residual | 10.2 | 8.3 | 5.1 | 2.95 | 2.69 |
| Extrapolation | PCA pure | 29.0 | 17.5 | 13.8 | 11.2 | 9.3 |
| | PCA residual | 17.1 | 16.9 | 11.4 | 8.1 | 7.8 |

- On interpolation, going from 10 to 20 components changes little.
- On extrapolation, the pure model still improves from 10 to 20 (11.2 to 9.3 C); the residual model barely does
  (8.1 to 7.8 C).
- The residual target matters most with very few components (about 1.7x at K = 2).

Results for N = 40, plus peak and t8/5 errors, are in `experiments/results/day6_components.csv`.

## 9. What the data supports

1. **Residual learning clearly helps the pointwise MLP in curve RMSE.** The gain is 1.8-3.4x on interpolation and
   heat-input extrapolation, and about 1.5-3x on the thickness and offset splits. At N = 10 the pure NN is worse
   than Rosenthal on the heat-input and offset splits and only slightly better on the thickness split.
2. **It does not help every metric.** On the offset split at N = 160 the residual MLP has a larger peak error than
   the pure MLP (89 vs 73 C), driven by the small-offset end (155 vs 92 C).
3. **With PCA the residual gain is smaller and depends on the test set.** It is about 1.35-1.6x on heat-input
   extrapolation. On the thickness split it is small and at N = 80 the pure model is slightly ahead. On large
   offsets the pure model is better at N = 80 and 160.
4. **With PCA at large N on interpolation, residual and pure are tied** (2.95 vs 3.08 C, standard deviations about 0.4).
5. **The output representation matters a lot.** At N = 160 a pure PCA model beats the residual pointwise MLP by
   about 1.3-2.7x on the extrapolation splits and 4x on interpolation. This comparison also changes the optimiser
   and architecture, so it is not a clean ablation of representation alone.
6. **The pointwise MLP looks under-trained, not data-limited.** Its error is nearly flat from N = 40 to 160 on
   interpolation (pure: 41, 35, 37 C). Some predictions drift by up to about 100 C in the cooling tail.
7. **t8/5 is predicted far better by every learned model than by Rosenthal at N = 160.** On the thickness and
   offset splits the PCA models (0.23-0.40 s) are ahead of the pointwise models (0.73-0.93 s). Differences between
   PCA pure and PCA residual are small.

## 10. Limitations

- Only 3 seeds; error bars at small N are wide.
- Heat-input extrapolation is in q/v only. Because q and v were sampled independently, those test runs are still
  partly inside the range of each individual parameter.
- Thickness and offset were each held out one at a time. Combined shifts, and extrapolation in q or v alone, were
  not tested.
- The truth solver is simplified: no melting or latent heat, no fluid flow, no phase-transformation heat. Peak
  temperatures up to about 3000 C are therefore not physical. The study measures how well models learn this
  simulator, not real weld metallurgy.
- The Rosenthal backbone is weak for thin plates (298 C RMSE on the thin end against 93 C on the thick end).
- Nothing was tuned; the pointwise model in particular would likely improve with more training.

## 11. Reproduce

```bash
pip install -r requirements.txt
python tests/verify_vs_rosenthal.py            # solver vs Rosenthal
python data/generate.py --n 300 --workers 4    # ~10 min, writes data/raw/weld_dataset.npz
python tests/check_dataset.py                  # sanity check
python experiments/run_day4.py                 # interpolation and heat-input study
python experiments/run_day4.py --quick         # smoke run
python experiments/run_day6.py                 # thickness/offset study and PCA component ablation
```

## 12. Repository layout

```
analytical/   Rosenthal solution and t8/5 helper
solver/       3D transient finite-volume solver (the truth)
data/         dataset generator (data/raw is gitignored)
models/       common.py (features, metrics, splits), mlp.py (pointwise), pca.py (curve-level)
experiments/  Rosenthal_physics.py (physics-gap demo), run_day4.py, run_day6.py, results/*.csv
tests/        solver verification, mesh study, dataset check
figures/      plots used in this README
```

## 13. Next steps

- Backbone ablation: thick-plate Rosenthal vs a finite-thickness or thin-plate variant, with the same networks.
- One-sided and combined extrapolation (for example train on thin plates, test on thick; train on slow welds, test on fast).
- More seeds and light hyperparameter tuning for the pointwise model.
- Physics-informed loss as an additional baseline.

## License

See `LICENSE`.