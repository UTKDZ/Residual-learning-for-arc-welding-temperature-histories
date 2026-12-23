"""Low-dimensional models: compress whole curves with PCA, predict the coefficients.

    pca_pure     : (q,v,t,y,q/v) -> PCA coefficients of T_truth
    pca_residual : (q,v,t,y,q/v) -> PCA coefficients of T_truth - T_Rosenthal

One sample per simulation. The PCA basis is fitted on the training runs only.
"""
import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

from .common import sim_features, Standardizer, T_AMB


class _PCANet:
    def __init__(self, mode, seed=0, n_comp=10, hidden=(32, 32), alpha=1e-3):
        assert mode in ("pure", "residual")
        self.mode, self.seed, self.n_comp = mode, seed, n_comp
        self.hidden, self.alpha = hidden, alpha

    def fit(self, X, tau, T_true, T_ros):
        Y = T_true - (T_ros if self.mode == "residual" else T_AMB)
        self.mean = Y.mean(0)
        _, _, Vt = np.linalg.svd(Y - self.mean, full_matrices=False)
        k = min(self.n_comp, len(X) - 1, Vt.shape[0])
        self.basis = Vt[:k]                                  # (k, m)
        C = (Y - self.mean) @ self.basis.T                   # (n, k)
        # one common scale, so the loss weights each mode by its real size in deg C
        self.scale = C[:, 0].std() + 1e-12
        F = sim_features(X)
        self.scaler = Standardizer().fit(F)
        self.net = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh",
                                solver="lbfgs", alpha=self.alpha, max_iter=3000,
                                random_state=self.seed)
        target = C / self.scale
        if k == 1:
            target = target.ravel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(self.scaler(F), target)
        return self

    def predict(self, X, tau, T_ros):
        C = self.net.predict(self.scaler(sim_features(X))).reshape(len(X), -1) * self.scale
        Y = self.mean + C @ self.basis
        return Y + (T_ros if self.mode == "residual" else T_AMB)


def PCAPure(**kw):
    return _PCANet("pure", **kw)


def PCAResidual(**kw):
    return _PCANet("residual", **kw)
