#!/usr/bin/env python3
"""
v1_doppler_strip.py - Doppler strip, access window, ramp and beam share, sphere vs rotating WGS-84.

Claims checked
  V1.1-2  strip width 2.2 km (W = 200 Hz) and 3.9 km (W = 357 Hz)          closed form
  V1.3-4  access window 0.31 s and 0.56 s per pass                       time-stepped pass
  V1.5    residual ramp 1286 Hz/s                                        time-stepped pass
  V1.6    time-stepped pass agrees with the closed form (sanity)
  V1.7-8  beam share 0.7 % (200 Hz, 40 deg beam) to 5.1 % (357 Hz, 10 deg)  Monte Carlo
  V1.9    Monte Carlo share agrees with closed-form Eq. (5) (sanity)
  V1.10-11 rotating WGS-84 changes the share by about +4 % (i = 53 deg) and -1 % (i = 97.5 deg)
  V1.12   strip tilt from Earth rotation up to 3.7 deg
  V1.13   with rotation switched off, WGS-84 and sphere agree (sanity: the change is rotation)
  V1.14   Earth rotation changes the access window by -2 % (i = 97.5 deg) to +8 % (i = 53 deg)
  V1.15   ... and the ramp to 1187-1312 Hz/s (time-stepped pass)
  V1.16   sanity: two Monte Carlo estimators of the beam share agree (within 3 SE)
  V1.17   sanity: time-stepped window = geometric strip width / speed of the sub-satellite point over
          the rotating ground, along the strip normal (ties the pass simulation to the geometry)

Three independent methods: (a) closed form, (b) a time-stepped pass of a fixed ground device
under a circular orbit over a rotating Earth (no gradients, no small-angle algebra), (c) a
ground-area Monte Carlo of the beam footprint.

Usage:  python v1_doppler_strip.py [--quick] [--out results]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find gnsslib.py next to this script
import gnsslib as g  # noqa: E402

CASES = [("sphere", False, 0.0, 53.0), ("wgs84", False, 0.0, 53.0),
         ("wgs84", True, 0.0, 53.0), ("wgs84", True, 45.0, 53.0),
         ("wgs84", True, 0.0, 97.5), ("wgs84", True, 60.0, 97.5)]


def label(c):
    e, rot, lat, inc = c
    return "sphere, no rotation" if e == "sphere" else f"WGS-84 {'rotating' if rot else 'not rotating'} i={inc} lat={lat:g}"


def rz(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])


def pass_residual(sc):
    """Residual eps(t) of a device fixed on the (rotating) Earth that sits at the beam centre at
    t = 0, while the satellite flies its circular orbit and the beam centre follows (geodetic) nadir."""
    r0, v0 = sc.rs.copy(), sc.vs.copy()
    n = np.sqrt(g.MU / np.linalg.norm(r0) ** 3)
    om = sc.omega
    wz = om[2]

    def eps(t):
        rs = r0 * np.cos(n * t) + v0 / n * np.sin(n * t)
        vs = -r0 * n * np.sin(n * t) + v0 * np.cos(n * t)
        R = rz(wz * t)
        pdev = R @ sc.P0
        lat, lon = g.ecef_to_geodetic_latlon(R.T @ rs, sc.a, sc.b)
        pref = R @ g.geodetic_point(lat, lon, sc.a, sc.b)

        def dop(p):
            u = (p - rs) / np.linalg.norm(p - rs)
            return sc.f / g.C * ((vs - np.cross(om, p)) @ u)

        return g.KAPPA * (dop(pdev) - dop(pref))

    return eps


def ssp_ground_velocity(sc, dt=0.01):
    """Velocity (m/s, Earth-fixed frame) of the geodetic sub-satellite point at t = 0, i.e. how fast the
    strip, which travels with the satellite, moves over the rotating ground."""
    r0, v0 = sc.rs.copy(), sc.vs.copy()
    n = np.sqrt(g.MU / np.linalg.norm(r0) ** 3)
    pts = []
    for t in (-dt, dt):
        rs = r0 * np.cos(n * t) + v0 / n * np.sin(n * t)
        lat, lon = g.ecef_to_geodetic_latlon(rz(sc.omega[2] * t).T @ rs, sc.a, sc.b)
        pts.append(g.geodetic_point(lat, lon, sc.a, sc.b))
    return (pts[1] - pts[0]) / (2 * dt)


def window_and_ramp(eps, W):
    t1 = brentq(lambda t: eps(t) - W, -3.0, 0.0, xtol=1e-9)
    t2 = brentq(lambda t: eps(t) + W, 0.0, 3.0, xtol=1e-9)
    dt = 1e-3
    ramp = (eps(dt) - eps(-dt)) / (2 * dt)
    tt = np.linspace(t1, t2, 201)
    nonlin = max(abs(eps(t) - ramp * t) for t in tt)
    return t2 - t1, ramp, nonlin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo samples (about 4x faster)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_tab, n_wgs = (1_000_000, 2_000_000) if a.quick else (2_000_000, 4_000_000)
    t0 = time.time()
    pd.set_option("display.width", 200)

    # ---------------------------------------------------------------- (a) closed form
    print("(a) Closed form, sphere, nadir, 550 km, 2 GHz, kappa = 2")
    print(f"    v_sat = {np.sqrt(g.MU / (g.R_SPHERE + g.H)):.1f} m/s, ground speed = {g.ground_speed():.1f} m/s, "
          f"k = {g.k_oneway() * np.pi / 180:.1f} Hz/deg one-way, kappa*k = {g.KAPPA * g.k_oneway() * np.pi / 180:.1f} Hz/deg")
    cf = pd.DataFrame([dict(W_Hz=W, **g.strip_closed_form(W)) for W in (g.W_TEST, g.W_FMT0)])
    print(cf.round(4).to_string(index=False))
    cf.to_csv(out / "v1_strip_closed_form.csv", index=False)

    # ---------------------------------------------------------------- (b) time-stepped pass
    print("\n(b) Time-stepped pass: device fixed on the ground, beam centre at geodetic nadir")
    rows = []
    for c in CASES:
        sc = g.Scene(*c)
        eps = pass_residual(sc)
        gu, gv = sc.gradient()
        n_ground = (gu * sc.e1 + gv * sc.e2) / np.hypot(gu, gv)      # strip normal on the ground
        v_cross = abs(ssp_ground_velocity(sc) @ n_ground)             # strip speed over the ground, m/s
        for W in (g.W_TEST, g.W_FMT0):
            TW, ramp, nl = window_and_ramp(eps, W)
            width = sum(g.strip_edges(sc, W))                         # physical width on this Earth model
            rows.append(dict(case=label(c), W_Hz=round(W, 2), window_s=TW, ramp_Hz_s=ramp, max_nonlinearity_Hz=nl,
                             strip_width_km=width / 1e3, crossing_speed_km_s=v_cross / 1e3,
                             window_from_geometry_s=width / v_cross))
    td = pd.DataFrame(rows)
    base = td[td.case == "sphere, no rotation"].set_index("W_Hz").window_s
    td["window_vs_sphere_pct"] = [100 * (r.window_s / base[r.W_Hz] - 1) for r in td.itertuples()]
    print(td.round(4).to_string(index=False))
    td.to_csv(out / "v1_pass_time_domain.csv", index=False)

    # ---------------------------------------------------------------- (c) beam share, sphere
    print(f"\n(c) Beam share, sphere, half-power footprint: band Monte Carlo ({n_tab:,} samples) vs Eq. (5)")
    sph = g.Scene("sphere")
    rows = []
    for W in (g.W_TEST, g.W_FMT0):
        for beam in (10, 20, 30, 40):
            (F, se), = g.share_band([sph], W, beam, n=n_tab, seed=100 + beam)
            F5 = g.share_closed_form(W, beam)
            rows.append(dict(W_Hz=round(W, 2), beam_deg=beam, share_mc_pct=100 * F, se_pct=100 * se,
                             share_eq5_pct=100 * F5, eq5_over_mc=F5 / F))
    sh = pd.DataFrame(rows)
    print(sh.round(4).to_string(index=False))
    sh.to_csv(out / "v1_share_sphere.csv", index=False)
    (Fc, sec), = g.share_mc([sph], g.W_FMT0, 20, n=n_wgs, seed=3)       # cone sampling, a second estimator
    Fb = sh[(sh.W_Hz == round(g.W_FMT0, 2)) & (sh.beam_deg == 20)].iloc[0]
    zc = (100 * Fc - Fb.share_mc_pct) / np.hypot(100 * sec, Fb.se_pct)
    print(f"    cross-check, 357 Hz, 20 deg beam: cone sampling {100 * Fc:.4f} +- {100 * sec:.4f} %, "
          f"band sampling {Fb.share_mc_pct:.4f} +- {Fb.se_pct:.4f} %  (z = {zc:.2f})")

    # ---------------------------------------------------------------- (d) WGS-84 vs sphere
    print(f"\n(d) Rotating WGS-84 vs sphere: 20 deg beam, W = 357 Hz, band Monte Carlo, common random numbers ({n_wgs:,})")
    scenes = [g.Scene(*c) for c in CASES]
    res = g.share_band(scenes, g.W_FMT0, 20, n=n_wgs, seed=7)
    rows = []
    for c, sc, (F, se) in zip(CASES, scenes, res):
        gu, gv = sc.gradient()
        rows.append(dict(case=label(c), share_pct=100 * F, se_pct=100 * se, share_vs_sphere_pct=100 * (F / res[0][0] - 1),
                         strip_tilt_deg=np.degrees(np.arctan2(abs(gv), abs(gu))),
                         geodetic_height_km=sc.h_true / 1e3))
    wg = pd.DataFrame(rows)
    print(wg.round(3).to_string(index=False))
    wg.to_csv(out / "v1_wgs84_vs_sphere.csv", index=False)

    # ---------------------------------------------------------------- checks
    s = td[td.case == "sphere, no rotation"].set_index("W_Hz")
    w200, w357 = round(g.W_TEST, 2), round(g.W_FMT0, 2)
    g.check("V1.1", "strip width, W = 200 Hz", 2.2, cf.width_km[0], 0.05, unit_="km")
    g.check("V1.2", "strip width, W = 357 Hz", 3.9, cf.width_km[1], 0.05, unit_="km")
    g.check("V1.3", "access window per pass, W = 200 Hz (time-stepped)", 0.31, s.window_s[w200], 0.005, unit_="s")
    g.check("V1.4", "access window per pass, W = 357 Hz (time-stepped)", 0.56, s.window_s[w357], 0.005, unit_="s")
    g.check("V1.5", "residual ramp rate (time-stepped, magnitude)", 1286, abs(s.ramp_Hz_s[w200]), 0.5, unit_="Hz/s")
    dev = max(abs(s.window_s[w200] / cf.window_s[0] - 1), abs(s.window_s[w357] / cf.window_s[1] - 1),
              abs(abs(s.ramp_Hz_s[w200]) / cf.ramp_Hz_s[0] - 1))
    g.check("V1.6", "sanity: time-stepped pass vs closed form, max relative difference", 0.001, dev, kind="max")
    F40 = sh[(sh.W_Hz == w200) & (sh.beam_deg == 40)].iloc[0]
    F10 = sh[(sh.W_Hz == w357) & (sh.beam_deg == 10)].iloc[0]
    g.check("V1.7", "beam share, 200 Hz, 40 deg beam", 0.7, F40.share_mc_pct, 0.05 + 3 * F40.se_pct, unit_="%")
    g.check("V1.8", "beam share, 357 Hz, 10 deg beam", 5.1, F10.share_mc_pct, 0.05 + 3 * F10.se_pct, unit_="%")
    g.check("V1.9", "sanity: Eq. (5) vs Monte Carlo, max relative difference", 0.03,
            float(np.max(np.abs(sh.eq5_over_mc - 1))), kind="max")
    r = wg.set_index("case").share_vs_sphere_pct
    g.check("V1.10", "rotating WGS-84 share change, i = 53 deg (equator)", 4.0, r["WGS-84 rotating i=53.0 lat=0"], 0.5, unit_="%")
    g.check("V1.11", "rotating WGS-84 share change, i = 97.5 deg (equator)", -1.0, r["WGS-84 rotating i=97.5 lat=0"], 0.5, unit_="%")
    g.check("V1.12", "largest strip tilt from Earth rotation", 3.7, wg.strip_tilt_deg.max(), 0.05, unit_="deg")
    g.check("V1.13", "sanity: WGS-84 without rotation vs sphere, share change (abs)", 0.5,
            abs(r["WGS-84 not rotating i=53.0 lat=0"]), kind="max", unit_="%")
    g.check("V1.16", "sanity: cone-sampling vs band-sampling Monte Carlo share, |z|", 3.0, abs(zc), kind="max")
    rot = td[td.case.str.contains("WGS-84 rotating")]
    g.check("V1.14a", "rotating WGS-84: largest access-window lengthening (i = 53 deg)", 8.3, rot.window_vs_sphere_pct.max(), 0.1, unit_="%")
    g.check("V1.14b", "rotating WGS-84: largest access-window shortening (i = 97.5 deg)", -2.0, rot.window_vs_sphere_pct.min(), 0.1, unit_="%")
    g.check("V1.15a", "rotating WGS-84: slowest ramp", 1187, abs(rot.ramp_Hz_s).min(), 1.0, unit_="Hz/s")
    g.check("V1.15b", "rotating WGS-84: fastest ramp", 1312, abs(rot.ramp_Hz_s).max(), 1.0, unit_="Hz/s")
    g.check("V1.17", "sanity: time-stepped window vs width / ground crossing speed, max relative difference",
            0.005, float(np.max(np.abs(td.window_s / td.window_from_geometry_s - 1))), kind="max")
    g.print_checks(g.CHECKS)
    pd.DataFrame(g.CHECKS).to_csv(out / "checks_v1.csv", index=False)
    print(f"v1 done in {time.time() - t0:.0f} s")
    return g.CHECKS


if __name__ == "__main__":
    main()
