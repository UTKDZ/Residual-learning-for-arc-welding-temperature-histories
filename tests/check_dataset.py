import numpy as np
d = np.load("data/raw/weld_dataset.npz")
X, tau, Tt, Tr = d["X"], d["tau"], d["T_truth"], d["T_ros"]
print(X.shape, Tt.shape, Tr.shape)             # expecting (300,4) (300,200) (300,200)
print("NaN:", np.isnan(Tt).sum(), "inf:", np.isinf(Tt).sum())
print("max |energy resid| %:", 100*abs(d["energy_resid"]).max())   # want under ~1-2
pk = Tt.max(1)
print("peak range:", pk.min().round(), pk.max().round(), "| frac > 800C:", (pk > 800).mean())