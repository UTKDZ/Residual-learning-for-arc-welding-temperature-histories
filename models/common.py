"""Shared pieces for Day 4-5: dataset loading, features, metrics, splits.

Dataset (from data/generate.py):
    X        (n, 4)    columns q [W], v [m/s], t [m], y [m]
    tau      (m,)      time relative to source passage [s]
    T_truth  (n, m)    3D finite-volume solver ("truth")
    T_ros    (n, m)    Rosenthal backbone on the same grid
"""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analytical.rosenthal import t85  # noqa: E402

T_AMB = 20.0
T_SCALE = 1000.0  # [C] target scale for the networks


def load_dataset(path=None):
    path = Path(path) if path else ROOT / "data" / "raw" / "weld_dataset.npz"
    d = np.load(path)
    return d["X"], d["tau"], d["T_truth"], d["T_ros"]


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def sim_features(X):
    """(n, 5): q, v, t, y and q/v (heat input per length)."""
    q, v, t, y = (X[:, i] for i in range(4))
    return np.column_stack([q, v, t, y, q / v])


def build_features(X, tau):
    """(n*m, 7): one row per (simulation, time point), simulation-major."""
    per_sim = np.repeat(sim_features(X), len(tau), axis=0)
    tt = np.tile(tau, len(X))[:, None]
    tfeat = np.hstack([tt, np.log1p(np.maximum(tt, 0.0))])
    return np.hstack([per_sim, tfeat])


class Standardizer:
    def fit(self, A):
        self.mu = A.mean(0)
        self.sd = A.std(0) + 1e-12
        return self

    def __call__(self, A):
        return (A - self.mu) / self.sd


# --------------------------------------------------------------------------
# Metrics (per-curve, then averaged over test runs)
# --------------------------------------------------------------------------
def rmse_per_curve(T_pred, T_true):
    return np.sqrt(np.mean((T_pred - T_true) ** 2, axis=1))


def peak_err(T_pred, T_true):
    """Absolute peak-temperature error [C] per curve."""
    return np.abs(T_pred.max(1) - T_true.max(1))


def t85_all(tau, T):
    return np.array([t85(tau, c) for c in T], dtype=float)


def evaluate(T_pred, T_true, tau):
    """Scalar metrics. t8/5 is scored only where the truth has one; predictions that
    fail to produce a t8/5 are counted as invalid rather than silently dropped."""
    r = rmse_per_curve(T_pred, T_true)
    p = peak_err(T_pred, T_true)
    ts_true = t85_all(tau, T_true)
    ts_pred = t85_all(tau, T_pred)
    ok = np.isfinite(ts_true)
    valid = ok & np.isfinite(ts_pred)
    e = np.abs(ts_pred - ts_true)[valid]
    return dict(rmse=float(r.mean()), rmse_max=float(r.max()), peak=float(p.mean()),
                t85=float(e.mean()) if len(e) else np.nan,
                t85_rel=float(np.mean(e / ts_true[valid])) if len(e) else np.nan,
                t85_scored=int(ok.sum()), t85_invalid=int((ok & ~valid).sum()))


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
def split_interpolation(n, seed=0, test_frac=0.2):
    """Random split. Returns (train_pool, test) indices."""
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_frac * n))
    return perm[n_test:], perm[:n_test]


def split_extrapolation(X, frac=0.2):
    """Split on heat input q/v. Returns (middle_pool, low_test, high_test) indices."""
    order = np.argsort(X[:, 0] / X[:, 1])
    k = int(round(frac * len(X)))
    return order[k:-k], order[:k], order[-k:]
