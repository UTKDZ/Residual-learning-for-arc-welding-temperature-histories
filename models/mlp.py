"""Pointwise networks: one sample per (simulation, time point).

Both use identical architecture, optimiser, step budget and inputs, so the only
difference is the regression target:

    pure     : NN(q,v,t,y,q/v,tau,log-tau) -> T
    residual : NN(...)                     -> T_truth - T_Rosenthal
"""
import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

from .common import build_features, Standardizer, T_SCALE, T_AMB

HIDDEN = (64, 64, 64)
BATCH = 256
STEPS = 4000   # approx. number of minibatch updates, independent of dataset size
LR = 2e-3
ALPHA = 1e-5


class _Net:
    def __init__(self, mode, seed=0, hidden=HIDDEN, steps=STEPS, time_stride=2):
        assert mode in ("pure", "residual")
        self.mode, self.seed, self.hidden = mode, seed, hidden
        self.steps, self.stride = steps, time_stride

    def _target(self, T_true, T_ros):
        base = T_ros if self.mode == "residual" else T_AMB
        return (T_true - base) / T_SCALE

    def fit(self, X, tau, T_true, T_ros):
        s = self.stride                                   # subsample time for speed
        F = build_features(X, tau[::s])
        y = self._target(T_true[:, ::s], T_ros[:, ::s]).ravel()
        self.scaler = Standardizer().fit(F)
        epochs = int(np.clip(self.steps * BATCH / len(F), 20, 3000))
        self.net = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh",
                                solver="adam", learning_rate_init=LR,
                                batch_size=min(BATCH, len(F)), max_iter=epochs,
                                alpha=ALPHA, tol=0.0, n_iter_no_change=epochs + 1,
                                random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(self.scaler(F), y)
        return self

    def predict(self, X, tau, T_ros):
        F = build_features(X, tau)
        out = self.net.predict(self.scaler(F)).reshape(len(X), len(tau)) * T_SCALE
        return (T_ros + out) if self.mode == "residual" else (T_AMB + out)


def PureNN(**kw):
    return _Net("pure", **kw)


def ResidualNN(**kw):
    return _Net("residual", **kw)


def rosenthal_only(T_ros):
    """Physics-only floor: no training."""
    return T_ros
