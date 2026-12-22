"""Generate the simulation dataset with Latin-hypercube sampling.

Inputs  : q (net power W), v (travel speed m/s), t (plate thickness m), y (probe offset m)
Outputs : truth temperature history on a fixed tau grid  +  Rosenthal history on the same grid

    python data/generate.py --n 300 --out data/raw/weld_dataset.npz --workers 2
"""
import sys, argparse, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.stats import qmc
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from solver.thermal3d import WeldSolver, Plate, Goldak, Surface, steel
from analytical.rosenthal import rosenthal_history

# parameter ranges: (low, high)
RANGES = dict(q=(4500.0, 7500.0), v=(0.003, 0.007), t=(0.006, 0.016), y=(0.004, 0.008))
TAU = np.linspace(-10.0, 90.0, 200)
MAT = steel()
K0, CP0 = float(MAT.k(300.0)), float(MAT.cp(300.0))   # constants handed to the analytical model
ALPHA0 = K0 / (MAT.rho * CP0)


def one(args):
    q, v, t, y = args
    s = WeldSolver(Plate(L=0.15, W=0.12, t=t, nx=80, ny=18, nz=6), MAT, Surface())
    r = s.run(q, v, Goldak(), probe=(None, y, None), t_post=90.0, tau_grid=TAU)
    Tr = rosenthal_history(TAU + 1e-9, y, s.zc[0], q, v, K0, ALPHA0)
    Tr = np.minimum(Tr, 5000.0)  # tame the singularity at tau ~ 0
    return r["T_tau"], Tr, r["energy"]["residual_rel"]


def sample(n, seed=0):
    u = qmc.LatinHypercube(d=4, seed=seed).random(n)
    lo = np.array([RANGES[k][0] for k in "qvty"]); hi = np.array([RANGES[k][1] for k in "qvty"])
    return lo + u * (hi - lo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--out", default=str(ROOT / "data/raw/weld_dataset.npz"))
    a = ap.parse_args()
    X = sample(a.n, a.seed); t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(one, [tuple(x) for x in X], chunksize=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X=X, tau=TAU, T_truth=np.stack([r[0] for r in res]),
                        T_ros=np.stack([r[1] for r in res]), energy_resid=np.array([r[2] for r in res]),
                        names=np.array(list("qvty")))
    print(f"{a.n} sims in {time.time()-t0:.0f}s -> {a.out}")
