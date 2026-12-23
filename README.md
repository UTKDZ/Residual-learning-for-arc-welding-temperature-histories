# Residual learning for arc-welding temperature histories

Can a small amount of simulation data predict the thermal history near an arc weld, and does it help to
let a cheap physics model do most of the work and train a network only on **what the physics gets wrong**?

    T_pred(tau) = T_Rosenthal(tau; q, v, t, y) + NN_residual(q, v, t, y)

This repo contains everything needed to answer that question end to end: a 3D transient thermal solver
written from scratch (the "truth"), a verified analytical backbone, a 300-run dataset generator, four learned
models, and a study that compares them across training-set sizes and on unseen heat inputs.

**Headline result.** Rosenthal alone has an RMSE of about 180 °C on this problem. Learning only its residual
cuts the error of a pointwise MLP by roughly 2-3x (1.8-3.4x depending on training size) and keeps it useful with
as few as 10 simulations, where on unseen heat inputs a pure NN is no better than the physics alone. A compact PCA output representation
helps even more (details and caveats below).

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

## 5. Evaluation protocol (`experiments/run_day4.py`)

- **Interpolation:** random 80/20 split of simulations.
- **Extrapolation in heat input:** train only on the middle 60% of q/v, test on the lowest 20% and highest 20%.
- Splits are by **simulation**, never by time point, so no run leaks between train and test.
- Training sizes N = 10, 20, 40, 80, 160 as nested subsets, 3 seeds (the seed changes the split, subset and initialisation).
- t8/5 is scored only where the truth has one; predictions that fail to produce one are counted as invalid, not dropped.

## 6. Results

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

Curve RMSE [C] on the extrapolation set as the training set shrinks:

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

### What the data supports

1. **Residual learning helps most where data is scarce or the test conditions are unseen.** With the pointwise MLP it
   cuts RMSE by roughly 2-3x (1.8x to 3.4x depending on N and split; 2.7-2.8x at N = 160). At N = 10 the pure NN (203 C) is worse than Rosenthal alone (189 C), while the
   residual model reaches 104 C. With PCA, the residual gain is about 1.35-1.6x in RMSE across N = 10-160 on the extrapolation set.
2. **With PCA at large N on interpolation, residual and pure are tied** (2.95 vs 3.08 C, standard deviations about 0.4).
   The backbone adds nothing there.
3. **The output representation mattered more than the backbone.** A pure PCA model beats the residual pointwise MLP by
   about 2x on extrapolation and 4x on interpolation. This comparison also changes the optimiser and architecture, so it is
   not a clean ablation of representation alone.
4. **The pointwise MLP is under-trained, not data-limited.** Its error is flat from N = 40 to 160 (pure: 41, 35, 37 C on
   interpolation). Some predictions drift by up to about 100 C in the cooling tail.
5. **t8/5 is predicted well by every learned model** (errors of 0.1-1.2 s against 9.5-11.7 s for Rosenthal). Differences between
   the learned models are mostly within the seed-to-seed noise, so no model is claimed to win on t8/5.

### Limitations

- Only 3 seeds; error bars at small N are wide.
- "Extrapolation" is in heat input q/v only. Because q and v were sampled independently, test runs are still partly inside the
  range of each individual parameter.
- The truth solver is simplified: no melting or latent heat, no fluid flow, no phase-transformation heat. Peak temperatures up to about 3000 C
  are therefore not physical. The study measures how well models learn this simulator, not real weld metallurgy.
- The Rosenthal backbone is weak for thin plates. A better backbone (thin-plate or finite-thickness) is the natural next experiment.
- Nothing was tuned; the pointwise model in particular would likely improve with more training.

## 7. Reproduce

```bash
pip install -r requirements.txt
python tests/verify_vs_rosenthal.py            # solver vs Rosenthal
python data/generate.py --n 300 --workers 4    # ~10 min, writes data/raw/weld_dataset.npz
python tests/check_dataset.py                  # sanity check
python experiments/run_day4.py                 # full study (3 seeds), writes results and figures
python experiments/run_day4.py --quick         # smoke run
```

## 8. Repository layout

```
analytical/   Rosenthal solution and t8/5 helper
solver/       3D transient finite-volume solver (the truth)
data/         dataset generator (data/raw is gitignored)
models/       common.py (features, metrics, splits), mlp.py (pointwise), pca.py (curve-level)
experiments/  Rosenthal_physics.py (physics-gap demo), run_day4.py (study), results/*.csv
tests/        solver verification, mesh study, dataset check
figures/      plots used in this README
report/       write-up
```

## 9. Next steps

- Backbone ablation: thick-plate Rosenthal vs a finite-thickness or thin-plate variant, with the same networks.
- Stronger extrapolation tests (train on thin plates, test on thick; train on slow welds, test on fast).
- More seeds and light hyperparameter tuning for the pointwise model.
- Physics-informed loss as an additional baseline.

## License

See `LICENSE`.