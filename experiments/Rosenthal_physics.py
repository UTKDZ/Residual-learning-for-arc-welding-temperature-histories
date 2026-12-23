"""how wrong is Rosenthal against the 'truth' solver for a realistic 10 mm steel plate?
This gap (the residual) is exactly what the NN will be trained to predict."""
import sys, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from solver.thermal3d import WeldSolver, Plate, Goldak, Surface, steel
from analytical.rosenthal import rosenthal_history, t85

m = steel()
k0, cp0 = float(m.k(300.0)), float(m.cp(300.0))      # a typical "constant" choice for the analytical model
alpha0 = k0 / (m.rho * cp0)
plate = Plate(L=0.15, W=0.12, t=0.010, nx=80, ny=18, nz=6)
tau = np.linspace(-10, 60, 300)
fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.2))
for (q, v, c) in [(3500, 0.007, "C0"), (5000, 0.005, "C1"), (6000, 0.004, "C2")]:
    s = WeldSolver(plate, m, Surface())
    t0 = time.time(); r = s.run(q, v, Goldak(), probe=(None, 0.007, None), t_post=60.0, tau_grid=tau)
    Tr = rosenthal_history(tau + 1e-9, 0.008, s.zc[0], q, v, k0, alpha0)
    print(f"q={q} W v={v*1e3:.0f} mm/s | {r['steps']} steps {time.time()-t0:.1f}s | peak truth={r['T_tau'].max():.0f} "
          f"Rosenthal={np.nanmax(Tr):.0f} | t8/5 truth={t85(tau, r['T_tau']):.1f}s Rosenthal={t85(tau, Tr):.1f}s "
          f"| energy resid={100*r['energy']['residual_rel']:+.2f}%")
    ax.plot(tau, r["T_tau"], c, lw=2, label=f"truth q={q}, v={v*1e3:.0f}")
    ax.plot(tau, Tr, c, ls="--", label="Rosenthal")
ax.set_ylim(0, 1800); ax.set_xlabel("time from source passage [s]"); ax.set_ylabel("T [°C]")
ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(ROOT / "figures" / "physics_gap.png", dpi=140)
