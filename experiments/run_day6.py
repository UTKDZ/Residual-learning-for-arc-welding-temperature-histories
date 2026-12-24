"""Day 6: extrapolation in thickness and probe offset, plus a PCA component ablation.

    python experiments/run_day6.py

Outputs: experiments/results/day6_*.csv, figures/day6_*.png
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from models.common import (load_dataset, evaluate, split_interpolation,
                           split_extrapolation)
from models.mlp import rosenthal_only
from models.pca import PCAPure, PCAResidual
from experiments.run_day4 import MODELS, summarise, write_csv, plot_learning_curves

SEEDS = 3
SIZES = [10, 20, 40, 80, 160]
COMPONENTS = [2, 3, 5, 10, 20]


def split_on_column(X, col, frac=0.2):
    """Train pool = middle of X[:, col]; test on both ends."""
    order = np.argsort(X[:, col])
    k = int(round(frac * len(X)))
    return order[k:-k], order[:k], order[-k:]


def main():
    X, tau, Tt, Tr = load_dataset()
    results = ROOT / "experiments" / "results"; results.mkdir(parents=True, exist_ok=True)
    figures = ROOT / "figures"; figures.mkdir(exist_ok=True)

    # ---- 1. extrapolation in thickness and probe offset
    rows = []
    for split, col in (("thickness", 2), ("offset", 3)):
        pool, lo, hi = split_on_column(X, col)
        tests = {split: np.concatenate([lo, hi]),
                 f"{split}_low": lo, f"{split}_high": hi}

        def record(seed, N, model, predict):
            for name, idx in tests.items():
                rows.append(dict(split=name, seed=seed, N=N, model=model,
                                 **evaluate(predict(idx), Tt[idx], tau)))

        for seed in range(SEEDS):
            record(seed, 0, "rosenthal", lambda i: rosenthal_only(Tr[i]))
            perm = np.random.default_rng(1000 + seed).permutation(pool)
            for N in [n for n in SIZES if n <= len(pool)]:
                tr = perm[:N]
                for model, cls in MODELS.items():
                    net = cls(seed=seed).fit(X[tr], tau, Tt[tr], Tr[tr])
                    record(seed, N, model, lambda i: net.predict(X[i], tau, Tr[i]))
                print(f"{split} seed={seed} N={N} done", flush=True)

    summary = summarise(rows)
    write_csv(results / "day6_extrap_summary.csv", summary)
    for split in ("thickness", "thickness_low", "thickness_high",
                  "offset", "offset_low", "offset_high"):
        plot_learning_curves(summary, split, figures / f"day6_curves_{split}.png")

    # ---- 2. ablation: how many PCA components are needed?
    rows = []
    for seed in range(SEEDS):
        pool_i, test_i = split_interpolation(len(X), seed)
        pool_e, lo, hi = split_extrapolation(X)
        for split, pool, test in (("interp", pool_i, test_i),
                                  ("extrap", pool_e, np.concatenate([lo, hi]))):
            perm = np.random.default_rng(1000 + seed).permutation(pool)
            for N in (40, 160):
                tr = perm[:N]
                for K in COMPONENTS:
                    for model, cls in (("pca_pure", PCAPure), ("pca_residual", PCAResidual)):
                        net = cls(seed=seed, n_comp=K).fit(X[tr], tau, Tt[tr], Tr[tr])
                        m = evaluate(net.predict(X[test], tau, Tr[test]), Tt[test], tau)
                        rows.append(dict(split=split, seed=seed, N=N, model=model, K=K, **m))
        print(f"component ablation seed={seed} done", flush=True)

    table = []
    for key in dict.fromkeys((r["split"], r["N"], r["model"], r["K"]) for r in rows):
        g = [r for r in rows if (r["split"], r["N"], r["model"], r["K"]) == key]
        table.append(dict(split=key[0], N=key[1], model=key[2], K=key[3],
                          **{m: float(np.nanmean([r[m] for r in g]))
                             for m in ("rmse", "peak", "t85")}))
    write_csv(results / "day6_components.csv", table)

    print(f"\n{'split':8s}{'N':>5s} {'model':14s}{'K':>4s}{'RMSE':>8s}{'peak':>8s}{'t8/5':>7s}")
    for r in table:
        print(f"{r['split']:8s}{r['N']:5d} {r['model']:14s}{r['K']:4d}"
              f"{r['rmse']:8.1f}{r['peak']:8.1f}{r['t85']:7.2f}")

    print(f"\n{'split':16s}{'model':14s}{'RMSE':>8s}{'peak':>8s}{'t8/5':>7s}   (N=0 or 160)")
    for s in summary:
        if s["N"] in (0, 160):
            print(f"{s['split']:16s}{s['model']:14s}{s['rmse']:8.1f}{s['peak']:8.1f}{s['t85']:7.2f}")


if __name__ == "__main__":
    main()