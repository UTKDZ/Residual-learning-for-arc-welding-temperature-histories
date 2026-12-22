"""Day-1 verification: FV solver vs Rosenthal in the regime where they should agree.

Regime: constant properties, no surface losses, thick plate, narrow-ish source,
probe far enough from the source that the distributed Goldak source looks like a point.
Expect: peak and cooling branch within a few %, mismatch growing near the source.
"""
import sys, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.thermal3d import WeldSolver, Plate, Goldak, Surface, constant_material
from analytical.rosenthal import rosenthal_history

k, cp, rho = 30.0, 550.0, 7850.0
alpha = k / (rho * cp)
mat = constant_material(k, cp, rho)
plate = Plate(L=0.20, W=0.16, t=0.030, nx=130, ny=24, nz=10, ry=1.15, rz=1.35)
surf = Surface(h_conv=0.0, emissivity=0.0)       # adiabatic -> matches Rosenthal
g = Goldak(af=0.003, ar=0.006, b=0.004, c=0.003)
q, v = 3000.0, 0.006
tau = np.linspace(-15, 90, 400)

res = {}
for yp in (0.010, 0.016):
    s = WeldSolver(plate, mat, surf)
    t0 = time.time()
    r = s.run(q, v, g, probe=(None, yp, None), t_post=90.0, tau_grid=tau)
    dt = time.time() - t0
    Tr = rosenthal_history(tau + 1e-9, yp, s.zc[0], q, v, k, alpha)
    mask = tau > 0
    peak_s, peak_r = r["T_tau"].max(), Tr[np.isfinite(Tr)].max()
    # compare cooling branch after the peak
    ip = np.argmax(r["T_tau"])
    # Rosenthal assumes an infinitely long weld: only compare while the source is still running
    tau_stop = 0.85 * ((plate.L - 3*g.af - 0.01) - 0.5*plate.L) / v
    last = np.searchsorted(tau, tau_stop)
    cool = slice(ip, last)
    rel = np.abs(r["T_tau"][cool] - Tr[cool]) / (Tr[cool] - 20.0)
    print(f"y={yp*1e3:.0f} mm | steps={r['steps']} | wall={dt:.1f}s | peak FV={peak_s:.1f} "
          f"Rosenthal={peak_r:.1f} ({100*(peak_s-peak_r)/(peak_r-20):+.1f}% of rise) | "
          f"cooling branch (until weld end) max rel err={100*rel.max():.1f}% mean={100*rel.mean():.1f}% | "
          f"energy residual={100*r['energy']['residual_rel']:+.2f}%")
    res[yp] = (r, Tr)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (yp, (r, Tr)) in zip(ax, res.items()):
    a.plot(tau, r["T_tau"], "k", lw=2, label="3D FV (Goldak)")
    a.plot(tau, Tr, "r--", lw=1.5, label="Rosenthal")
    a.set_ylim(0, 1.15 * r["T_tau"].max()); a.set_title(f"offset y = {yp*1e3:.0f} mm")
    a.set_xlabel("time from source passage [s]"); a.set_ylabel("T [°C]"); a.grid(alpha=.3); a.legend()
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "verify_vs_rosenthal.png"
fig.savefig(out, dpi=140); print("saved", out)
