"""
gnsslib.py - shared geometry for the GNSS-free NB-IoT validation suite.

Model (every script uses it):
  * LEO satellite on a circular orbit, 550 km above the sub-satellite point
    (geodetic height on WGS-84, radial height on the sphere).
  * The payload points a beam at (geodetic) nadir, pre-compensates the downlink
    Doppler of a stationary ground point at the beam centre (the reference P0)
    and post-compensates the uplink with the same value. A device locked to the
    downlink then carries an uplink residual
        eps = KAPPA * (D(device) - D(P0)),   KAPPA = 2,
    with D = f/c * (v_sat - v_ground) . u_hat (u_hat: satellite-to-ground unit vector).
  * Link contour of a beam with half-power width `beam`:
        12 (theta/beam)^2 + 20 log10(R/R_ref) <= M   (Gaussian main lobe + range loss),
    with R_ref = the nominal nadir slant range (550 km), fixed: the payload has a fixed EIRP and M is
    the link margin of the nadir design point. A pointing error or a commanded steering angle moves
    the beam but does not raise the transmitted power, so the range loss is always counted from 550 km.
Coordinates: e1 = along-track (horizontal part of the satellite velocity), e2 = cross-track,
e3 = nadir. A direction is written D = u e1 + v e2 + e3 (gnomonic coordinates u, v).
Only numpy and scipy are needed.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

# ------------------------------------------------------------------ constants
C = 299_792_458.0                 # m/s
MU = 3.986004418e14               # m^3/s^2, WGS-84 GM
OMEGA_E = 7.2921150e-5            # rad/s, Earth rotation
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
R_SPHERE = 6_371_000.0

H = 550e3                         # orbit height, m
F_UL = 2.0e9                      # carrier, Hz (S-band MSS)
KAPPA = 2.0                       # downlink-locked device: residual counted twice
W_TEST = 200.0                    # Hz, NPRACH test frequency offset (TS 36.141)
W_FMT0 = 1.0 / (2 * 1.4e-3)       # 357.14 Hz, format-0 symbol-group unambiguous range 1/(2 T_SG)
CP_US = {0: 2048 / 30.72, 1: 8192 / 30.72, 2: 24576 / 30.72}   # NPRACH cyclic prefixes, us (TS 36.211)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ------------------------------------------------------------------ checks
CHECKS = []


def check(cid, claim, stated, computed, tol=None, kind="approx", unit_="", note=""):
    """Record one claim. kind: approx |computed - stated| <= tol; max computed <= stated;
    min computed >= stated; true computed is True."""
    if kind == "approx":
        ok = abs(computed - stated) <= tol
    elif kind == "max":
        ok = computed <= stated
    elif kind == "min":
        ok = computed >= stated
    elif kind == "true":
        ok = bool(computed)
    else:
        raise ValueError(kind)
    CHECKS.append(dict(id=cid, claim=claim, stated=stated, computed=computed, tolerance=tol, kind=kind,
                       unit=unit_, status="PASS" if ok else "FAIL", note=note))
    return ok


def print_checks(rows):
    print("\n" + "-" * 108)
    print(f"{'id':6s} {'status':6s} {'stated':>10s} {'computed':>12s}  claim")
    print("-" * 108)
    for r in rows:
        comp = r["computed"]
        cs = f"{comp:.4g}" if isinstance(comp, (float, np.floating)) else str(comp)
        print(f"{r['id']:6s} {r['status']:6s} {str(r['stated']):>10s} {cs:>12s}  {r['claim']} {r['unit']}")
    print("-" * 108)


# ------------------------------------------------------------------ Earth and orbit
def ellipsoid_hit(rs, D, a, b):
    """Range parameter t of the first intersection of rs + t D with the ellipsoid (NaN if missed)."""
    A = (D[..., 0] ** 2 + D[..., 1] ** 2) / a ** 2 + D[..., 2] ** 2 / b ** 2
    B = 2 * ((rs[0] * D[..., 0] + rs[1] * D[..., 1]) / a ** 2 + rs[2] * D[..., 2] / b ** 2)
    Cc = (rs[0] ** 2 + rs[1] ** 2) / a ** 2 + rs[2] ** 2 / b ** 2 - 1.0
    disc = B * B - 4 * A * Cc
    t = (-B - np.sqrt(np.where(disc >= 0, disc, np.nan))) / (2 * A)
    return np.where(t > 0, t, np.nan)


def geodetic_point(lat, lon, a, b):
    """ECEF position of the surface point at geodetic latitude/longitude (rad)."""
    e2 = 1 - (b / a) ** 2
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.stack([N * np.cos(lat) * np.cos(lon), N * np.cos(lat) * np.sin(lon),
                     N * (1 - e2) * np.sin(lat)], -1)


def ecef_to_geodetic_latlon(r, a, b):
    e2 = 1 - (b / a) ** 2
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(8):
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        hgt = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - e2 * N / (N + hgt)))
    return lat, np.arctan2(y, x)


class Scene:
    """Instantaneous geometry: satellite ascending through geodetic latitude lat_deg on an orbit of
    inclination inc_deg, at height h above the sub-satellite point."""

    def __init__(self, earth="sphere", rotating=False, lat_deg=0.0, inc_deg=53.0, h=H, f=F_UL):
        self.earth, self.rotating, self.lat, self.inc, self.f = earth, rotating, lat_deg, inc_deg, f
        self.a, self.b = (R_SPHERE, R_SPHERE) if earth == "sphere" else (WGS84_A, WGS84_B)
        self.omega = np.array([0.0, 0.0, OMEGA_E if rotating else 0.0])
        phi = np.radians(lat_deg)
        self.P0 = geodetic_point(phi, 0.0, self.a, self.b)            # beam centre = reference
        n0 = np.array([np.cos(phi), 0.0, np.sin(phi)])                 # surface normal at P0
        self.rs = self.P0 + h * n0
        r = np.linalg.norm(self.rs)
        rh = self.rs / r
        i = np.radians(inc_deg)
        phic = np.arcsin(rh[2])
        hz = np.cos(i)
        hx = -hz * np.tan(phic)
        hy = -np.sqrt(max(1 - hx * hx - hz * hz, 0.0))
        self.vs = np.sqrt(MU / r) * np.cross(np.array([hx, hy, hz]), rh)  # circular, ascending
        self.e3 = -n0
        self.e1 = unit(self.vs - (self.vs @ self.e3) * self.e3)
        self.e2 = np.cross(self.e3, self.e1)
        self.h_true = np.linalg.norm(self.rs - self.P0)
        self.R_nom = self.h_true          # link-budget reference range: nominal nadir slant range (fixed)
        self.Dref = self.doppler(self.P0[None, :], self.e3[None, :])[0]

    # -------------------------------------------------------------- rays
    def rays(self, u, v):
        u, v = np.asarray(u, float), np.asarray(v, float)
        return u[..., None] * self.e1 + v[..., None] * self.e2 + self.e3

    def hit(self, D):
        t = ellipsoid_hit(self.rs, D, self.a, self.b)
        return t, self.rs + t[..., None] * D

    def slant(self, D):
        t, _ = self.hit(D)
        return t * np.linalg.norm(D, axis=-1)

    def doppler(self, p, D):
        """One-way Doppler (Hz) seen by a stationary ground point p along direction D."""
        vrel = self.vs - np.cross(self.omega, p)
        return self.f / C * np.sum(vrel * unit(D), -1)

    def eps(self, u, v):
        """Uplink residual (Hz) of a downlink-locked device at gnomonic position (u, v)."""
        D = self.rays(u, v)
        _, p = self.hit(D)
        return KAPPA * (self.doppler(p, D) - self.Dref)

    def area_weight(self, D):
        """Ground area per unit du dv for (unnormalised) gnomonic rays D = u e1 + v e2 + e3."""
        nD = np.linalg.norm(D, axis=-1)
        t, p = self.hit(D)
        nrm = unit(np.stack([p[..., 0] / self.a ** 2, p[..., 1] / self.a ** 2, p[..., 2] / self.b ** 2], -1))
        cosa = np.abs(np.sum(D / nD[..., None] * nrm, -1))
        return (t * nD) ** 2 / (nD ** 3 * cosa)

    def boresight(self, delta_deg=0.0, beta_deg=0.0):
        """Nadir tilted by delta toward azimuth beta (0 = along-track, 90 = cross-track)."""
        d, be = np.radians(delta_deg), np.radians(beta_deg)
        return np.cos(d) * self.e3 + np.sin(d) * (np.cos(be) * self.e1 + np.sin(be) * self.e2)

    def gradient(self, du=1e-5):
        """d eps / du and d eps / dv at the reference (Hz per unit gnomonic coordinate)."""
        z = np.array([0.0])
        gu = (self.eps(z + du, z) - self.eps(z - du, z))[0] / (2 * du)
        gv = (self.eps(z, z + du) - self.eps(z, z - du))[0] / (2 * du)
        return gu, gv


# ------------------------------------------------------------------ closed forms (sphere, nadir)
def k_oneway(f=F_UL, h=H):
    """One-way Doppler sensitivity at nadir, Hz per rad of along-track off-nadir angle."""
    vs = np.sqrt(MU / (R_SPHERE + h))
    return f * vs / C


def ground_speed(h=H):
    vs = np.sqrt(MU / (R_SPHERE + h))
    return vs * R_SPHERE / (R_SPHERE + h)


def strip_closed_form(W, f=F_UL, h=H):
    k = k_oneway(f, h)
    xW = h * W / (KAPPA * k)                         # half-width, m
    vg = ground_speed(h)
    return dict(width_km=2 * xW / 1e3, window_s=2 * xW / vg, ramp_Hz_s=KAPPA * k * vg / h)


def share_closed_form(W, beam_deg, f=F_UL, h=H):
    """Eq. (5): fraction of a nadir half-power footprint inside the strip (flat-Earth limit)."""
    psi = np.radians(beam_deg / 2)
    return 4 / np.pi * W / (KAPPA * k_oneway(f, h) * np.tan(psi))


def link_radius_nadir(beam_deg, M, h=H):
    """Off-boresight angle (deg) of the nadir link contour on the sphere."""
    RS = R_SPHERE + h

    def R(th):
        return RS * np.cos(th) - np.sqrt(R_SPHERE ** 2 - (RS * np.sin(th)) ** 2)

    g = lambda th: 12 * (np.degrees(th) / beam_deg) ** 2 + 20 * np.log10(R(th) / h) - M
    return np.degrees(brentq(g, 1e-9, np.arcsin(R_SPHERE / RS) - 1e-6))


def strip_edges(sc, level):
    """Ground distances (m) from the reference P0 to the two strip edges, |eps| = level, measured along
    the strip normal (the direction of the residual gradient). Their sum is the physical strip width on
    the (rotating) Earth; the smaller one is the known-position tolerance when level = W - nu."""
    gu, gv = sc.gradient()
    n = np.array([gu, gv]) / np.hypot(gu, gv)
    out = []
    for s in (1.0, -1.0):
        f = lambda r: abs(sc.eps(np.array([s * r * n[0]]), np.array([s * r * n[1]]))[0]) - level
        r = brentq(f, 0.0, 0.05, xtol=1e-12)
        _, p = sc.hit(sc.rays(np.array([s * r * n[0]]), np.array([s * r * n[1]])))
        out.append(float(np.linalg.norm(p[0] - sc.P0)))
    return out[0], out[1]


# ------------------------------------------------------------------ Monte Carlo share
def share_mc(scenes, W, beam_deg, n=4_000_000, seed=11, chunk=1_000_000):
    """Fraction of ground area inside the half-power cone (no range loss) that lies in the strip.
    The same random directions (in each scene's local frame) are used for every scene, so ratios
    between scenes carry little Monte Carlo noise. Returns per-scene (share, standard error)."""
    rng = np.random.default_rng(seed)
    psi = np.radians(beam_deg / 2)
    acc = {i: [] for i in range(len(scenes))}
    for s0 in range(0, n, chunk):
        m = min(chunk, n - s0)
        ct = rng.uniform(np.cos(psi), 1.0, m)                 # uniform in solid angle
        st = np.sqrt(1 - ct * ct)
        ph = rng.uniform(0, 2 * np.pi, m)
        u, v = st * np.cos(ph) / ct, st * np.sin(ph) / ct     # gnomonic coordinates of the ray
        for i, sc in enumerate(scenes):
            D = sc.rays(u, v)
            w = sc.area_weight(D) * (1 + u * u + v * v) ** 1.5   # ground area per steradian
            ins = np.abs(sc.eps(u, v)) <= W
            acc[i].append((np.sum(w * ins), np.sum(w), np.sum((w * ins) ** 2), np.sum(w ** 2),
                           np.sum(w * w * ins), m))
    out = []
    for i in range(len(scenes)):
        a = np.array(acc[i]).sum(0)
        F = a[0] / a[1]
        # ratio-estimator variance
        N = a[5]
        var = (a[2] - 2 * F * a[4] + F * F * a[3]) / (a[1] / N) ** 2 / N ** 2
        out.append((F, np.sqrt(max(var, 0))))
    return out


def cone_area(sc, beam_deg, n_th=200, n_ph=720):
    """Ground area (m^2) inside the half-power cone about nadir, by Gauss-Legendre quadrature."""
    psi = np.radians(beam_deg / 2)
    x, w = np.polynomial.legendre.leggauss(n_th)
    th = (x + 1) / 2 * psi
    wth = w * psi / 2
    ph = np.linspace(0, 2 * np.pi, n_ph, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    d = (np.cos(TH)[..., None] * sc.e3 + np.sin(TH)[..., None] * (np.cos(PH)[..., None] * sc.e1
                                                                 + np.sin(PH)[..., None] * sc.e2))
    t, p = sc.hit(d)
    nrm = unit(np.stack([p[..., 0] / sc.a ** 2, p[..., 1] / sc.a ** 2, p[..., 2] / sc.b ** 2], -1))
    per_sr = t ** 2 / np.abs(np.sum(d * nrm, -1))
    return float(np.sum(per_sr * np.sin(TH) * wth[:, None]) * 2 * np.pi / n_ph)


def share_band(scenes, W, beam_deg, n=4_000_000, seed=11, chunk=1_000_000):
    """Beam share by importance sampling: devices are drawn only in a sheared band around each
    scene's strip centre line (same random numbers for every scene), the cone area comes from
    quadrature. Returns per-scene (share, standard error from 4 batches)."""
    rng = np.random.default_rng(seed)
    tp = np.tan(np.radians(beam_deg / 2))
    par = []
    for sc in scenes:
        gu, gv = sc.gradient()
        par.append((-gv / gu, 1.6 * W / abs(gu) + 2e-4))
    U0 = max(p[1] for p in par)
    num = np.zeros((len(scenes), 4))
    for k, s0 in enumerate(range(0, n, chunk)):
        m = min(chunk, n - s0)
        v = rng.uniform(-tp, tp, m)
        s = rng.uniform(-U0, U0, m)
        bt = np.arange(m) % 4
        for i, sc in enumerate(scenes):
            u = par[i][0] * v + s
            ins = (np.abs(sc.eps(u, v)) <= W) & (u * u + v * v <= tp * tp)
            if np.any(ins & (np.abs(s) > 0.97 * U0)):
                raise RuntimeError("strip wider than the sampling band")
            w = sc.area_weight(sc.rays(u, v)) * ins
            num[i] += np.bincount(bt, weights=w, minlength=4)
    out = []
    for i, sc in enumerate(scenes):
        A = cone_area(sc, beam_deg)
        parts = num[i] * 4 * (4 * U0 * tp / n) / A          # each batch scaled to the full sample
        out.append((float(parts.mean()), float(parts.std(ddof=1) / 2)))
    return out


# ------------------------------------------------------------------ walk-off (served-device) Monte Carlo
class WalkoffMC:
    """Ground-area Monte Carlo of the strip, used to count served devices when the beam is
    mispointed while the reference stays at P0.

    Devices are sampled uniformly in a sheared box around the strip centre line in gnomonic (u, v)
    coordinates (unit Jacobian), weighted by ground area, and kept if |eps| <= W. A device is served
    on a pass if it is inside the link contour when the strip crosses it, so the served share of a
    pass is the strip area inside the contour. Loss(delta) = 1 - A_served(delta) / A_served(0)."""

    def __init__(self, scene, beam_deg, M, W=W_FMT0, n=4_000_000, seed=5, delta_max=8.0, chunk=1_000_000):
        self.sc, self.beam, self.M, self.W = scene, beam_deg, M, W
        gu, gv = scene.gradient()
        self.tilt_deg = np.degrees(np.arctan2(abs(gv), abs(gu)))
        slope = -gv / gu
        U0 = 1.6 * W / abs(gu) + 2e-4
        psiM = link_radius_nadir(beam_deg, M)
        Vmax = np.tan(np.radians(min(psiM + delta_max + 4.0, 70.0)))
        self.Vmax = Vmax
        rng = np.random.default_rng(seed)
        keep = []
        for s0 in range(0, n, chunk):
            m = min(chunk, n - s0)
            v = rng.uniform(-Vmax, Vmax, m)
            s = rng.uniform(-U0, U0, m)
            u = slope * v + s
            e = scene.eps(u, v)
            ins = np.abs(e) <= W
            if np.any(ins & (np.abs(s) > 0.97 * U0)):
                raise RuntimeError("strip wider than the sampling band: raise U0")
            u, v, s = u[ins], v[ins], s[ins]
            D = scene.rays(u, v)
            w = scene.area_weight(D) * (4 * U0 * Vmax / n)
            keep.append((unit(D), np.log10(scene.slant(D)), w, v))
        self.Dn = np.concatenate([k[0] for k in keep])
        self.logR = np.concatenate([k[1] for k in keep])
        self.w = np.concatenate([k[2] for k in keep])
        self.v = np.concatenate([k[3] for k in keep])
        self.n_strip = self.w.size
        self.batches = [np.arange(j, self.n_strip, 4) for j in range(4)]    # for the standard error
        vin = np.abs(self.v[self.inside(0.0)])
        if vin.size and vin.max() > 0.97 * Vmax:
            raise RuntimeError("contour reaches the sampling edge: raise Vmax")

    def inside(self, delta, beta=0.0, idx=None):
        b = self.sc.boresight(delta, beta)
        Dn, logR = (self.Dn, self.logR) if idx is None else (self.Dn[idx], self.logR[idx])
        th = np.degrees(np.arccos(np.clip(Dn @ b, -1, 1)))
        # range loss from the fixed nominal nadir range: a pointing error moves the beam, it does not
        # raise the EIRP (the earlier code used the mispointed boresight range, a phantom margin gain)
        L = 12 * (th / self.beam) ** 2 + 20 * (logR - np.log10(self.sc.R_nom))
        return L <= self.M

    def served(self, delta, beta=0.0, idx=None):
        w = self.w if idx is None else self.w[idx]
        return np.sum(w[self.inside(delta, beta, idx)])

    def loss(self, delta, beta=0.0, idx=None):
        return 1 - self.served(delta, beta, idx) / self.served(0.0, 0.0, idx)

    def allocation(self, target=0.01, beta=0.0, idx=None, hi=8.0, tol=1e-4):
        """Pointing error (deg) at which `target` of the devices served with perfect pointing lose their pass."""
        A0 = self.served(0.0, 0.0, idx)
        f = lambda d: 1 - self.served(d, beta, idx) / A0
        if f(hi) < target:
            return np.inf
        lo = 0.0
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return 0.5 * (lo + hi)

    def allocation_with_se(self, target=0.01, beta=0.0):
        full = self.allocation(target, beta)
        parts = [self.allocation(target, beta, idx=ix) for ix in self.batches]
        return full, float(np.std(parts, ddof=1) / 2.0)


def eq6_allocation(beam_deg, M, L=0.01):
    """Closed form: tan(delta) = sqrt(2L - L^2) tan(psi_M)."""
    return np.degrees(np.arctan(np.sqrt(2 * L - L * L) * np.tan(np.radians(link_radius_nadir(beam_deg, M)))))


# ------------------------------------------------------------------ timing: delay extremes on a link contour
def _frame(sc, b):
    q1 = sc.e1 - (sc.e1 @ b) * b
    if np.linalg.norm(q1) < 1e-9:
        q1 = sc.e2 - (sc.e2 @ b) * b
    q1 = unit(q1)
    return q1, np.cross(b, q1)


def contour_edge(sc, b, beam_deg, M, phi, R_ref=None):
    """Off-boresight angle (rad) where a ray leaving b at azimuth phi first leaves the contour.
    R_ref: link-budget reference range (default: the scene's fixed nominal nadir range)."""
    phi = np.atleast_1d(phi)
    q1, q2 = _frame(sc, b)
    Rb = sc.R_nom if R_ref is None else R_ref
    dirs = np.cos(phi)[:, None] * q1 + np.sin(phi)[:, None] * q2

    def loss(th):
        """th: (n_phi,) or (n_phi, n_th) off-boresight angles in rad."""
        dd = dirs if th.ndim == 1 else dirs[:, None, :]
        d = np.cos(th)[..., None] * b + np.sin(th)[..., None] * dd
        R = sc.slant(d)
        with np.errstate(invalid="ignore", divide="ignore"):
            L = 12 * (np.degrees(th) / beam_deg) ** 2 + 20 * np.log10(R / Rb)
        return np.where(np.isfinite(L), L, np.inf)

    grid = np.radians(np.arange(0.0, 89.9, 0.25))
    Ls = loss(np.broadcast_to(grid, (phi.size, grid.size)))
    first = np.argmax(Ls > M, axis=1)
    if np.any(first == 0) or not np.all((Ls > M).any(axis=1)):
        raise RuntimeError("contour not closed within 90 deg")
    lo, hi = grid[first - 1], grid[first]
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        ins = loss(mid) <= M
        lo, hi = np.where(ins, mid, lo), np.where(ins, hi, mid)
    return lo, dirs


def delay_extremes(sc, b, beam_deg, M, n_phi=360, R_ref=None):
    """(Rmin, Rmax) slant range over the link contour around boresight b, with the azimuth of the
    extremes refined by bounded scalar optimisation (no azimuth grid limit). (NaN, NaN) if even the
    boresight does not close the link (the beam covers nobody)."""
    Rr = sc.R_nom if R_ref is None else R_ref
    if 20 * np.log10(sc.slant(b[None, :])[0] / Rr) > M:
        return np.nan, np.nan
    q1, q2 = _frame(sc, b)
    phis = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    th, dirs = contour_edge(sc, b, beam_deg, M, phis, Rr)
    d = np.cos(th)[:, None] * b + np.sin(th)[:, None] * dirs
    R = sc.slant(d)

    def R_at(phi):
        t, dd = contour_edge(sc, b, beam_deg, M, np.array([phi]), Rr)
        return sc.slant(np.cos(t)[:, None] * b + np.sin(t)[:, None] * dd)[0]

    step = 2 * np.pi / n_phi
    i = int(np.nanargmax(R))
    r = minimize_scalar(lambda p: -R_at(p), bounds=(phis[i] - step, phis[i] + step), method="bounded",
                        options=dict(xatol=1e-7))
    Rmax = max(-r.fun, R[i])
    # minimum: nadir if inside the contour, else on the edge
    nad = sc.e3
    Rn = sc.slant(nad[None, :])[0]
    thn = np.degrees(np.arccos(np.clip(nad @ b, -1, 1)))
    if 12 * (thn / beam_deg) ** 2 + 20 * np.log10(Rn / Rr) <= M:
        Rmin = Rn
    else:
        j = int(np.nanargmin(R))
        r = minimize_scalar(lambda p: R_at(p), bounds=(phis[j] - step, phis[j] + step), method="bounded",
                            options=dict(xatol=1e-7))
        Rmin = min(r.fun, R[j])
    return Rmin, Rmax


def delay_extremes_grid(sc, b, beam_deg, M, n=1201, R_ref=None):
    """Brute-force cross-check: (Rmin, Rmax) over a 2-D gnomonic grid around b."""
    q1, q2 = _frame(sc, b)
    Rb = sc.R_nom if R_ref is None else R_ref
    X = np.tan(np.radians(min(beam_deg / 2 * np.sqrt((M + 8) / 3) + 3, 80)))
    for stage in range(2):
        x = np.linspace(-X, X, n)
        XX, YY = np.meshgrid(x, x, indexing="ij")
        D = b + XX[..., None] * q1 + YY[..., None] * q2
        Dn = unit(D)
        R = sc.slant(Dn)
        th = np.degrees(np.arccos(np.clip(Dn @ b, -1, 1)))
        with np.errstate(invalid="ignore", divide="ignore"):
            ins = (12 * (th / beam_deg) ** 2 + 20 * np.log10(R / Rb)) <= M
        ins &= np.isfinite(R)
        ext = max(np.abs(XX[ins]).max(), np.abs(YY[ins]).max())
        step = x[1] - x[0]
        if ext > X - 1.5 * step:
            raise RuntimeError("contour reaches the grid edge")
        X = ext + 2 * step                     # stage 2: tight box, finer step
    return np.nanmin(R[ins]), np.nanmax(R[ins])


def spread_us(sc, boresights, beam_deg, M, R_ref=None):
    """Round-trip arrival spread 2 (Rmax - Rmin) / c (us) over the union of the contours.
    Requiring it to fit one cyclic prefix assumes every device applies the same timing advance and the
    satellite anchors its NPRACH receive window at the EARLIEST arrival (the nearest point, Rmin), which
    it can do because it knows the geometry. A window anchored at the beam centre would need room on
    both sides of the centre arrival and is a stricter condition than this one."""
    ex = [delay_extremes(sc, b, beam_deg, M, R_ref=R_ref) for b in boresights]
    if any(np.isnan(e[0]) for e in ex):
        return np.nan
    return 2 * (max(e[1] for e in ex) - min(e[0] for e in ex)) / C * 1e6


def timing_allocation(sc, beam_deg, M, fmt, steer_deg=0.0, n_dir=4, dmax=20.0, tol=1e-3):
    """Largest pointing error (deg) for which the union of the contours over error directions
    (n_dir azimuths, plus zero error) keeps the round-trip spread within one cyclic prefix (common
    timing advance, receive window anchored at the earliest arrival; see spread_us). A hard limit, not
    an RMS value. NaN: infeasible at zero error; inf: above dmax."""
    T = CP_US[fmt]
    b0 = sc.boresight(steer_deg, 90.0)
    q1, q2 = _frame(sc, b0)

    def tilted(delta):
        out = [b0]
        for ph in np.linspace(0, 2 * np.pi, n_dir, endpoint=False):
            d, p = np.radians(delta), ph
            out.append(np.cos(d) * b0 + np.sin(d) * (np.cos(p) * q1 + np.sin(p) * q2))
        return out

    if spread_us(sc, [b0], beam_deg, M) > T:
        return np.nan
    if spread_us(sc, tilted(dmax), beam_deg, M) <= T:
        return np.inf
    lo, hi = 0.0, dmax
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if spread_us(sc, tilted(mid), beam_deg, M) <= T else (lo, mid)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ coast bound
def coast_bound(sigma_sun_deg, bias_deg_h, arw_deg_rt_h=0.0, rrw_deg_h_rt_h=0.0, t_min=35.0):
    """RMS attitude error (deg) on one axis at eclipse exit: sunlit knowledge, uncompensated bias,
    angle random walk and rate random walk, root-sum-square."""
    t = t_min / 60.0
    return float(np.sqrt(sigma_sun_deg ** 2 + (bias_deg_h * t) ** 2 + arw_deg_rt_h ** 2 * t
                         + rrw_deg_h_rt_h ** 2 * t ** 3 / 3.0))


def max_bias(allocation_deg, sigma_sun_deg, t_min=35.0):
    if allocation_deg <= sigma_sun_deg:
        return float("nan")
    return float(np.sqrt(allocation_deg ** 2 - sigma_sun_deg ** 2) / (t_min / 60.0))


def coast_mc(sigma_sun_deg, bias_deg_h, arw_deg_rt_h=0.0, rrw_deg_h_rt_h=0.0, t_min=35.0,
             n=20000, dt_s=1.0, seed=3):
    """Propagate the single-axis error through the eclipse with a gyro model:
    theta' = beta + ARW white noise, beta' = RRW white noise, beta(0) ~ N(0, bias^2)."""
    rng = np.random.default_rng(seed)
    dt = dt_s / 3600.0                                   # hours
    th = rng.normal(0, sigma_sun_deg, n)
    be = rng.normal(0, bias_deg_h, n)
    for _ in range(int(round(t_min * 60 / dt_s))):
        th += be * dt + arw_deg_rt_h * np.sqrt(dt) * rng.standard_normal(n)
        be += rrw_deg_h_rt_h * np.sqrt(dt) * rng.standard_normal(n)
    return th
