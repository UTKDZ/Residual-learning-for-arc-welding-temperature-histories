"""Rosenthal only vs pure NN vs residual NN (pointwise and PCA).

Splits:
  interp : random 80/20 split of simulations
  extrap : train on the middle 60% of q/v, test on both extremes (20% each side)

    python experiments/run_day4.py --quick      # smoke run
    python experiments/run_day4.py              # 3 seeds, N = 10..160

Outputs: experiments/results/day4_results.csv, day4_summary.csv, figures/day4_*.png
"""
import sys, argparse, time, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from models.common import (load_dataset, evaluate, split_interpolation,
                           split_extrapolation)
from models.mlp import PureNN, ResidualNN, rosenthal_only
from models.pca import PCAPure, PCAResidual

MODELS = {"pure": PureNN, "residual": ResidualNN,
          "pca_pure": PCAPure, "pca_residual": PCAResidual}
METRICS = [("rmse", "RMSE over curve [°C]"), ("peak", "Peak-T error [°C]"),
           ("t85", "t8/5 error [s]")]
STYLE = {"rosenthal":    ("C3", ":",  "Rosenthal only"),
         "pure":         ("C0", "-",  "Pure NN"),
         "residual":     ("C2", "-",  "Rosenthal + NN residual"),
         "pca_pure":     ("C0", "--", "Pure NN (PCA)"),
         "pca_residual": ("C2", "--", "Residual (PCA)")}
KEYS = ["rmse", "rmse_max", "peak", "t85", "t85_rel", "t85_scored", "t85_invalid"]


def mean_std(values):
    v = np.array(values, dtype=float)
    v = v[np.isfinite(v)]
    return (v.mean(), v.std()) if len(v) else (np.nan, np.nan)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise(rows):
    out = []
    for key in dict.fromkeys((r["split"], r["N"], r["model"]) for r in rows):
        group = [r for r in rows if (r["split"], r["N"], r["model"]) == key]
        line = dict(split=key[0], N=key[1], model=key[2])
        for k in KEYS:
            line[k], line[k + "_std"] = mean_std([r[k] for r in group])
        out.append(line)
    return out


def plot_learning_curves(summary, split, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, title) in zip(axes, METRICS):
        for model, (color, ls, label) in STYLE.items():
            g = [s for s in summary if s["split"] == split and s["model"] == model]
            if not g:
                continue
            if model == "rosenthal":
                ax.axhline(g[0][key], color=color, ls=ls, label=label)
                continue
            g.sort(key=lambda s: s["N"])
            ax.errorbar([s["N"] for s in g], [s[key] for s in g],
                        yerr=[s[key + "_std"] for s in g], color=color, ls=ls,
                        marker="o", ms=4, capsize=2, label=label)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("training simulations N"); ax.set_title(title); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{split} test set")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_examples(tau, X, Tt, preds, test, N, path):
    """Test runs with the lowest, median and highest q/v."""
    order = np.argsort(X[test, 0] / X[test, 1])
    picks = [order[0], order[len(order) // 2], order[-1]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, j in zip(axes, picks):
        i = test[j]
        ax.plot(tau, Tt[i], "k", lw=2.5, label="Truth (FV)")
        for model, T in preds.items():
            color, ls, label = STYLE[model]
            ax.plot(tau, T[j], color=color, ls=ls, lw=1.2, label=label)
        ax.set_ylim(0, 1.3 * Tt[i].max())
        ax.set_title(f"q/v = {X[i, 0] / X[i, 1] / 1e6:.2f} kJ/mm, "
                     f"t = {X[i, 2] * 1e3:.0f} mm, y = {X[i, 3] * 1e3:.1f} mm", fontsize=9)
        ax.set_xlabel("time from source passage [s]"); ax.grid(alpha=.3)
    axes[0].set_ylabel("T [°C]"); axes[0].legend(fontsize=8)
    fig.suptitle(f"Predictions with N = {N}")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.sizes = 1, [20, 60]

    X, tau, Tt, Tr = load_dataset(a.data)
    n = len(X)
    print(f"dataset: {n} runs, {len(tau)} time points")
    results = ROOT / "experiments" / "results"; results.mkdir(parents=True, exist_ok=True)
    figures = ROOT / "figures"; figures.mkdir(exist_ok=True)
    rows, examples = [], {}
    t0 = time.time()

    def record(split, seed, N, model, T_pred, idx):
        rows.append(dict(split=split, seed=seed, N=N, model=model,
                         **evaluate(T_pred, Tt[idx], tau)))

    for seed in range(a.seeds):
        for split in ("interp", "extrap"):
            if split == "interp":
                pool, test = split_interpolation(n, seed)
                subsets = {}
            else:
                pool, lo, hi = split_extrapolation(X)
                test = np.concatenate([lo, hi])
                subsets = {"extrap_low": lo, "extrap_high": hi}
            sizes = [N for N in a.sizes if N <= len(pool)]
            if not sizes:
                raise SystemExit(f"all sizes exceed the {split} training pool ({len(pool)})")

            def score(N, model, T_pred):
                record(split, seed, N, model, T_pred, test)
                for name, idx in subsets.items():   # low and high ends separately
                    record(name, seed, N, model, T_pred[np.isin(test, idx)],
                           test[np.isin(test, idx)])

            score(0, "rosenthal", rosenthal_only(Tr[test]))
            # same nested training subsets for every model
            perm = np.random.default_rng(1000 + seed).permutation(pool)
            for N in sizes:
                tr = perm[:N]
                preds = {}
                for name in a.models:
                    net = MODELS[name](seed=seed).fit(X[tr], tau, Tt[tr], Tr[tr])
                    preds[name] = net.predict(X[test], tau, Tr[test])
                    score(N, name, preds[name])
                if seed == 0 and N == sizes[-1]:
                    examples[split] = (test, N, {"rosenthal": Tr[test], **preds})
                print(f"[{time.time()-t0:5.0f}s] {split} seed={seed} N={N} done", flush=True)
            write_csv(results / "day4_results.csv", rows)   # save as we go

    summary = summarise(rows)
    write_csv(results / "day4_summary.csv", summary)
    for split in ("interp", "extrap", "extrap_low", "extrap_high"):
        plot_learning_curves(summary, split, figures / f"day4_curves_{split}.png")
    for split, (test, N, preds) in examples.items():
        plot_examples(tau, X, Tt, preds, test, N, figures / f"day4_examples_{split}.png")

    print(f"\n{'split':12s}{'N':>5s}  {'model':14s}{'RMSE':>8s}{'peak':>8s}"
          f"{'t8/5':>7s}{'scored':>8s}{'invalid':>8s}")
    for s in summary:
        print(f"{s['split']:12s}{s['N']:5d}  {s['model']:14s}{s['rmse']:8.1f}{s['peak']:8.1f}"
              f"{s['t85']:7.2f}{s['t85_scored']:8.0f}{s['t85_invalid']:8.1f}")


if __name__ == "__main__":
    main()
