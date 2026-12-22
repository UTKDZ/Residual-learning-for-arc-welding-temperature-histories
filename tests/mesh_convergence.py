"""Mesh sensitivity of the quantities we will actually predict (peak T, t8/5) at a HAZ probe."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.thermal3d import WeldSolver, Plate, Goldak, Surface, steel
from analytical.rosenthal import t85

tau = np.linspace(-10, 80, 600)
meshes = {"coarse (80x18x6)": (80, 18, 6), "default (100x22x8)": (100, 22, 8), "fine (150x32x12)": (150, 32, 12)}
for name, (nx, ny, nz) in meshes.items():
    s = WeldSolver(Plate(L=0.15, W=0.12, t=0.010, nx=nx, ny=ny, nz=nz), steel(), Surface())
    t0 = time.time()
    r = s.run(5000, 0.005, Goldak(), probe=(None, 0.004, None), t_post=80, tau_grid=tau)
    print(f"{name:20s} {time.time()-t0:5.1f}s  peak={r['T_tau'].max():7.1f} C  t8/5={t85(tau, r['T_tau']):5.2f} s  "
          f"energy resid={100*r['energy']['residual_rel']:+.2f}%")
