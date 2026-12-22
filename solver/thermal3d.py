"""Simplified 3D transient conduction solver for arc welding (the "truth" simulator).

Physics
-------
    rho * cp(T) * dT/dt = div( k(T) grad T ) + Q(x, y, z, t)

* Goldak double-ellipsoid volumetric heat source moving along +x at speed v.
* Temperature-dependent k and cp (lagged one step, i.e. Picard with 1 iteration).
* Convection + linearised radiation on the top (z=0) and bottom (z=t) faces.
* Half-plate model: symmetry plane y=0 is adiabatic, so only y >= 0 is meshed
  and the source carries q/2 on that half.
* Cell-centred finite volume, implicit (backward Euler) time stepping, sparse LU.

Coordinates [m]: x along the weld, y transverse (0 = weld centreline),
z through-thickness (0 = top surface, t = bottom).

Not modelled on purpose (simplified simulator): melting / latent heat,
fluid flow in the pool, phase transformation heat, residual stress.
"""
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SIGMA = 5.670374419e-8  # Stefan-Boltzmann [W/m2K4]


# --------------------------------------------------------------------------
# Material
# --------------------------------------------------------------------------
@dataclass
class Material:
    """Tabulated k(T) [W/mK], cp(T) [J/kgK], constant rho [kg/m3]."""
    T_tab: np.ndarray
    k_tab: np.ndarray
    cp_tab: np.ndarray
    rho: float = 7850.0

    def k(self, T):
        return np.interp(T, self.T_tab, self.k_tab)

    def cp(self, T):
        return np.interp(T, self.T_tab, self.cp_tab)

    def enthalpy(self, T):
        """Specific enthalpy h(T) [J/kg], referenced to T_tab[0]."""
        Tf = np.linspace(self.T_tab[0], self.T_tab[-1], 4001)
        cf = self.cp(Tf)
        hf = np.concatenate([[0.0], np.cumsum(0.5 * (cf[1:] + cf[:-1]) * np.diff(Tf))])
        return np.interp(T, Tf, hf)


def steel() -> Material:
    """Representative low-carbon steel (smooth-ish, Curie peak in cp)."""
    T = np.array([0, 200, 400, 600, 720, 800, 1000, 1500, 2500], float)
    k = np.array([52, 49, 43, 37, 30, 27, 28, 33, 40], float)
    cp = np.array([450, 520, 590, 700, 1000, 650, 620, 700, 800], float)
    return Material(T, k, cp, 7850.0)


def constant_material(k=30.0, cp=550.0, rho=7850.0) -> Material:
    T = np.array([0.0, 3000.0])
    return Material(T, np.full(2, k), np.full(2, cp), rho)


# --------------------------------------------------------------------------
# Geometry / mesh
# --------------------------------------------------------------------------
def graded_faces(total, n, ratio):
    """Face coordinates of n cells over [0,total], each cell `ratio` x bigger than the last."""
    if abs(ratio - 1.0) < 1e-12:
        return np.linspace(0.0, total, n + 1)
    first = total * (ratio - 1.0) / (ratio**n - 1.0)
    widths = first * ratio ** np.arange(n)
    return np.concatenate([[0.0], np.cumsum(widths)])


@dataclass
class Plate:
    L: float = 0.15        # length  (x) [m]
    W: float = 0.12        # FULL width (y) [m]  -> half model uses W/2
    t: float = 0.010       # thickness (z) [m]
    nx: int = 100
    ny: int = 22
    nz: int = 8
    ry: float = 1.18       # y grading (fine at centreline)
    rz: float = 1.20       # z grading (fine at top surface)


@dataclass
class Goldak:
    """Double-ellipsoid dimensions [m]."""
    af: float = 0.003      # front semi-axis
    ar: float = 0.009      # rear semi-axis
    b: float = 0.005       # half width
    c: float = 0.004       # penetration depth


@dataclass
class Surface:
    h_conv: float = 15.0   # [W/m2K]
    emissivity: float = 0.7
    T_amb: float = 20.0    # [C]; also the initial temperature


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------
class WeldSolver:
    def __init__(self, plate: Plate, material: Material, surface: Surface = Surface()):
        self.p, self.m, self.s = plate, material, surface
        self.xf = np.linspace(0.0, plate.L, plate.nx + 1)
        self.yf = graded_faces(plate.W / 2.0, plate.ny, plate.ry)
        self.zf = graded_faces(plate.t, plate.nz, plate.rz)
        self.xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        self.yc = 0.5 * (self.yf[1:] + self.yf[:-1])
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.dx = np.diff(self.xf); self.dy = np.diff(self.yf); self.dz = np.diff(self.zf)
        nx, ny, nz = plate.nx, plate.ny, plate.nz
        self.shape = (nx, ny, nz)
        self.N = nx * ny * nz
        DX = self.dx[:, None, None]; DY = self.dy[None, :, None]; DZ = self.dz[None, None, :]
        self.vol = DX * DY * DZ
        self.Ax = DY * DZ  # face area normal to x
        self.Ay = DX * DZ
        self.Az = DX * DY
        self.idx = np.arange(self.N).reshape(self.shape)
        self.X, self.Y, self.Z = np.meshgrid(self.xc, self.yc, self.zc, indexing="ij")

    # ---- heat source ------------------------------------------------------
    def source(self, x0, q_net, g: Goldak):
        """Cell heat rates [W] for source centre at x0. Discretely normalised to q_net/2."""
        xi = self.X - x0
        a = np.where(xi >= 0.0, g.af, g.ar)
        w = np.exp(-3.0 * xi**2 / a**2 - 3.0 * self.Y**2 / g.b**2 - 3.0 * self.Z**2 / g.c**2)
        w = w / (a)  # equal front/rear prefactors (ff/af == fr/ar)
        w = w * self.vol
        return (0.5 * q_net) * w / w.sum()

    # ---- matrix assembly --------------------------------------------------
    def _assemble(self, T, dt, Tprev):
        # properties lagged at T (previous step); Tprev is the previous-step field
        k = self.m.k(T)
        dT = T - Tprev
        small = np.abs(dT) < 1e-6
        # secant (enthalpy-consistent) heat capacity: exact energy conservation at convergence
        cp_eff = np.where(small, self.m.cp(T),
                          (self.m.enthalpy(T) - self.m.enthalpy(Tprev)) / np.where(small, 1.0, dT))
        C = self.m.rho * cp_eff * self.vol
        idx = self.idx
        rows, cols, vals = [], [], []
        diag = C / dt

        def link(Aface, dl_a, dl_b, ka, kb, ia, ib):
            G = Aface / (dl_a / (2 * ka) + dl_b / (2 * kb))
            rows.extend([ia.ravel(), ib.ravel()]); cols.extend([ib.ravel(), ia.ravel()])
            vals.extend([-G.ravel(), -G.ravel()])
            return G

        DXn = self.dx[:, None, None] * np.ones(self.shape)
        DYn = self.dy[None, :, None] * np.ones(self.shape)
        DZn = self.dz[None, None, :] * np.ones(self.shape)
        # x links
        Gx = link((self.Ax * np.ones(self.shape))[:-1], DXn[:-1], DXn[1:],
                  k[:-1], k[1:], idx[:-1], idx[1:])
        diag[:-1] += Gx; diag[1:] += Gx
        # y links
        Gy = link((self.Ay * np.ones(self.shape))[:, :-1], DYn[:, :-1], DYn[:, 1:],
                  k[:, :-1], k[:, 1:], idx[:, :-1], idx[:, 1:])
        diag[:, :-1] += Gy; diag[:, 1:] += Gy
        # z links
        Gz = link((self.Az * np.ones(self.shape))[:, :, :-1], DZn[:, :, :-1], DZn[:, :, 1:],
                  k[:, :, :-1], k[:, :, 1:], idx[:, :, :-1], idx[:, :, 1:])
        diag[:, :, :-1] += Gz; diag[:, :, 1:] += Gz

        # surface losses (top and bottom), linearised radiation about previous T
        rhs_loss = np.zeros(self.shape)
        Gs_total = np.zeros(self.shape)
        for kk in (0, -1):
            Ts = T[:, :, kk]
            Tk = Ts + 273.15; Ta = self.s.T_amb + 273.15
            h = self.s.h_conv + self.s.emissivity * SIGMA * (Tk**2 + Ta**2) * (Tk + Ta)
            hs = np.maximum(h, 1e-12)  # h=0 -> adiabatic surface (Gs ~ 0)
            Gs = self.Az[:, :, 0] / (self.dz[kk] / (2 * k[:, :, kk]) + 1.0 / hs)
            diag[:, :, kk] += Gs
            rhs_loss[:, :, kk] += Gs * self.s.T_amb
            Gs_total[:, :, kk] = Gs
        A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(self.N, self.N)).tocsc()
        A = A + sp.diags(diag.ravel(), 0, format="csc")
        b_const = (C / dt) * Tprev + rhs_loss
        return A, b_const, Gs_total

    # ---- probe interpolation ---------------------------------------------
    def _probe_weights(self, xp, yp, zp):
        """Trilinear weights on cell-centre values (point must lie within centre bounds)."""
        def w1(c, p):
            i = np.clip(np.searchsorted(c, p) - 1, 0, len(c) - 2)
            f = (p - c[i]) / (c[i + 1] - c[i])
            return i, f
        ix, fx = w1(self.xc, xp); iy, fy = w1(self.yc, yp)
        if zp <= self.zc[0]:
            iz, fz = 0, 0.0
        else:
            iz, fz = w1(self.zc, zp)
        return ix, fx, iy, fy, iz, fz

    @staticmethod
    def _probe(T, wts):
        ix, fx, iy, fy, iz, fz = wts
        out = 0.0
        for a, wa in ((0, 1 - fx), (1, fx)):
            for b, wb in ((0, 1 - fy), (1, fy)):
                for c, wc in ((0, 1 - fz), (1, fz)):
                    out += wa * wb * wc * T[ix + a, iy + b, min(iz + c, T.shape[2] - 1)]
        return out

    # ---- main entry -------------------------------------------------------
    def run(self, q_net, v, goldak: Goldak = Goldak(), x_start=None, x_end=None,
            probe=(None, 0.008, None), t_post=60.0, tau_grid=None, dt_max=2.0,
            growth=1.15, courant=0.5, picard=3, return_field=False):
        """Simulate one bead.

        q_net  net heat input [W] (= eta*U*I), v travel speed [m/s].
        probe  (x, y, z); None -> x = plate mid-length, z = first cell centre (near top surface).
        Returns dict with probe history resampled on `tau_grid` (tau = t - t_pass)
        plus diagnostics (energy balance, steps, peak T).
        """
        p = self.p
        x_start = 3 * goldak.ar if x_start is None else x_start
        x_end = p.L - 3 * goldak.af - 0.01 if x_end is None else x_end
        xp = 0.5 * p.L if probe[0] is None else probe[0]
        zp = self.zc[0] if probe[2] is None else probe[2]
        wts = self._probe_weights(xp, probe[1], zp)
        t_pass = (xp - x_start) / v
        t_weld = (x_end - x_start) / v
        t_final = t_pass + t_post

        T = np.full(self.shape, self.s.T_amb)
        t = 0.0
        ts, Tp = [0.0], [self._probe(T, wts)]
        dt_weld = min(courant * self.dx.min() / v, dt_max)
        E_in = E_loss = 0.0
        nsteps = 0
        dt_cool = None
        while t < t_final - 1e-12:
            if t < t_weld - 1e-12:
                dt = min(dt_weld, t_weld - t)
            else:
                dt_cool = dt_weld if dt_cool is None else min(dt_cool * growth, dt_max)
                dt = dt_cool
            dt = min(dt, t_final - t)
            x0 = x_start + v * (t + dt)  # source position at end of step (implicit)
            Q = self.source(x0, q_net, goldak) if t < t_weld - 1e-12 else 0.0
            Tn = T
            for _ in range(picard):  # properties evaluated at the latest iterate
                A, b_const, Gs = self._assemble(Tn, dt, T)
                b = b_const + Q
                # A is SPD and strongly diagonally dominant at small dt -> Jacobi-CG, warm-started
                Tn_, info = spla.cg(A, b.ravel(), x0=Tn.ravel(), rtol=1e-10, atol=0.0,
                                    M=sp.diags(1.0 / A.diagonal()), maxiter=2000)
                if info != 0:
                    Tn_ = spla.spsolve(A, b.ravel())  # fallback: direct solve
                Tn = Tn_.reshape(self.shape)
            if t < t_weld - 1e-12:
                E_in += float(np.sum(Q)) * dt
            E_loss += float(np.sum(Gs * (Tn - self.s.T_amb))) * dt
            T = Tn; t += dt; nsteps += 1
            ts.append(t); Tp.append(self._probe(T, wts))

        ts = np.array(ts); Tp = np.array(Tp)
        # energy balance (enthalpy-based)
        E_store = float(np.sum(self.m.rho * self.vol * (self.m.enthalpy(T) - self.m.enthalpy(self.s.T_amb))))
        out = dict(t=ts, T_probe=Tp, t_pass=t_pass, steps=nsteps, T_peak_probe=float(Tp.max()),
                   energy=dict(input=E_in, stored=E_store, losses=E_loss,
                               residual_rel=(E_in - E_store - E_loss) / max(E_in, 1e-12)),
                   T_final_max=float(T.max()))
        if tau_grid is not None:
            out["tau"] = np.asarray(tau_grid)
            out["T_tau"] = np.interp(out["tau"] + t_pass, ts, Tp)
        if return_field:
            out["T_field"] = T
        return out
