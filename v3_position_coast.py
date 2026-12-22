#!/usr/bin/env python3
"""
v3_position_coast.py - known-position tolerance, attitude-derived reference, eclipse coast bound.

Claims checked
  V3.1   devices with positions known to 0.8 km stay within 357 Hz despite a 200 Hz oscillator error
         (worst case over sphere and rotating WGS-84)
  V3.2   sanity: exact geometry within 2 % of the closed form h (W - nu) / (kappa k)
  V3.3-4 a reference taken from attitude needs 0.11 deg (200 Hz) and 0.20 deg (357 Hz)
  V3.5-6 coast bound, 1 deg sunlit error + 1 deg/h bias, 35 min eclipse: 1.16 deg RMS, 3.47 deg 3-sigma
  V3.7   sanity: Monte Carlo propagation of the gyro error model matches the closed form (within 3 SE)
  V3.8   sanity: Monte Carlo 99.73 % quantile within 3 % of 3 x RMS (the error is Gaussian)
  V3.9   largest gyro bias for a 20 deg beam at its 3 dB contour (format 1, walk-off binds): 1.68 deg/h
  V3.10  a 10 deg beam at its 3 dB contour needs a Sun sensor better than 1 deg
  V3.11a allocation read as RMS: Gaussian pitch error with that RMS loses about 1 % of served devices, 3 dB
  V3.11b same at 10 dB (the loss at a 3-sigma error is logged in the note and in v3_rms_reading.csv)
  V3.12  at 10 dB on format 1 the binding RMS requirement (timing limit / 3) is below a 1 deg Sun sensor

Inputs from v2 (run v2_timing_walkoff.py first; run_all.py does): v2_walkoff_allocation.csv,
v2_binding_constraint.csv and v2_served_loss_curve.csv, so v2 and v3 use the same walk-off numbers.

The coast bound is an open-loop, single-axis error budget at eclipse exit:
    sigma^2 = sigma_sun^2 + (b t)^2 + ARW^2 t + RRW^2 t^3 / 3
It is NOT a closed-loop MEKF result. The Monte Carlo below propagates the same gyro error model
sample by sample, which checks the algebra and the units, not a filter.

Usage:  python v3_position_coast.py [--quick] [--out results]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq  # noqa: F401  (kept for users extending the script)

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find gnsslib.py next to this script
import gnsslib as g  # noqa: E402

GEOM = [("sphere", False, 0.0, 53.0), ("wgs84", True, 0.0, 53.0), ("wgs84", True, 45.0, 53.0),
        ("wgs84", True, 0.0, 97.5), ("wgs84", True, 60.0, 97.5)]


def label(c):
    return "sphere" if c[0] == "sphere" else f"WGS-84 rotating i={c[3]} lat={c[2]:g}"


def known_position_tolerance(sc, level):
    """Ground distance (m) from the reference, along the strip normal, at which |eps| = level; worst side.
    Uses the same strip-edge routine as v1's strip width, so the two scripts cannot disagree."""
    return min(g.strip_edges(sc, level))


def read_v2(out):
    need = ["v2_walkoff_allocation.csv", "v2_binding_constraint.csv", "v2_served_loss_curve.csv"]
    missing = [f for f in need if not (out / f).exists()]
    if missing:
        sys.exit(f"v3 needs {', '.join(missing)} in {out}: run v2_timing_walkoff.py --out {out} first")
    wo = pd.read_csv(out / need[0])
    wo = wo[(wo.case == "sphere") & (wo.W_Hz > 300)].set_index(["beam_deg", "M_dB"]).alloc_deg
    return wo, pd.read_csv(out / need[1]).set_index(["format", "M_dB"]), pd.read_csv(out / need[2])


def attitude_reference_tolerance(sc, W):
    """Pitch error (deg) of an attitude-derived reference at which devices at the true beam centre
    reach |eps| = W."""
    def f(d):
        b = sc.boresight(d, 0.0)
        _, pref = sc.hit(b[None, :])
        _, ptrue = sc.hit(sc.e3[None, :])
        e = g.KAPPA * (sc.doppler(ptrue, sc.e3[None, :]) - sc.doppler(pref, b[None, :]))[0]
        return abs(e) - W
    return brentq(f, 1e-6, 2.0, xtol=1e-10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo samples")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_paths = 5000 if a.quick else 20000
    t0 = time.time()
    pd.set_option("display.width", 200)
    alloc, binding, curve = read_v2(out)
    b_lim = g.max_bias(alloc[(20, 3)], 1.0)          # largest bias, 20 deg beam, 3 dB, 1 deg Sun sensor

    # ---------------------------------------------------------------- (a) known-position tolerance
    print("(a) Known-position tolerance: largest position error along the strip normal (km)")
    kk = g.KAPPA * g.k_oneway()
    rows = []
    for c in GEOM:
        sc = g.Scene(*c)
        for W in (g.W_TEST, g.W_FMT0):
            for nu in (0.0, 100.0, 200.0):
                if nu >= W:
                    continue
                rows.append(dict(geometry=label(c), W_Hz=round(W, 2), nu_Hz=nu,
                                 closed_form_km=g.H * (W - nu) / kk / 1e3,
                                 exact_km=known_position_tolerance(sc, W - nu) / 1e3))
    kp = pd.DataFrame(rows)
    kp["exact_vs_closed_pct"] = 100 * (kp.exact_km / kp.closed_form_km - 1)
    print(kp.round(4).to_string(index=False))
    kp.to_csv(out / "v3_known_position.csv", index=False)

    # ---------------------------------------------------------------- (b) attitude-derived reference
    print("\n(b) Attitude-derived reference: pitch error that pushes the beam centre to |eps| = W (deg)")
    rows = []
    for c in GEOM:
        sc = g.Scene(*c)
        for W in (g.W_TEST, g.W_FMT0):
            rows.append(dict(geometry=label(c), W_Hz=round(W, 2), closed_form_deg=np.degrees(W / kk),
                             exact_deg=attitude_reference_tolerance(sc, W)))
    ar = pd.DataFrame(rows)
    print(ar.round(4).to_string(index=False))
    ar.to_csv(out / "v3_attitude_reference.csv", index=False)

    # ---------------------------------------------------------------- (c) coast bound vs Monte Carlo
    print(f"\n(c) Eclipse coast bound (35 min), closed form vs Monte Carlo ({n_paths:,} paths, 1 s steps)")
    cases = [("1 deg Sun, 1 deg/h bias", 1.0, 1.0, 0.0, 0.0),
             (f"1 deg Sun, {b_lim:.3f} deg/h bias (limit for the 20 deg beam at 3 dB)", 1.0, b_lim, 0.0, 0.0),
             ("1 deg Sun, 1 deg/h bias, ARW 0.3 deg/rt-h, RRW 1 deg/h/rt-h", 1.0, 1.0, 0.3, 1.0),
             ("1 deg Sun, 1 deg/h bias, ARW 1 deg/rt-h, RRW 3 deg/h/rt-h", 1.0, 1.0, 1.0, 3.0)]
    rows = []
    for i, (name, ss, bb, arw, rrw) in enumerate(cases):
        cf = g.coast_bound(ss, bb, arw, rrw)
        th = g.coast_mc(ss, bb, arw, rrw, n=n_paths, seed=40 + i)
        rms = float(np.sqrt(np.mean(th ** 2)))
        se = rms / np.sqrt(2 * n_paths)
        q = float(np.quantile(np.abs(th), 0.9973))
        rows.append(dict(case=name, closed_rms_deg=cf, mc_rms_deg=rms, mc_se_deg=se, z=(rms - cf) / se,
                         closed_3sigma_deg=3 * cf, mc_q99_73_deg=q))
    cb = pd.DataFrame(rows)
    print(cb.round(4).to_string(index=False))
    cb.to_csv(out / "v3_coast_bound.csv", index=False)

    # ---------------------------------------------------------------- (d) gyro and Sun-sensor limits
    print("\n(d) Largest gyro bias with a 1 deg Sun sensor (allocations read from v2; format 1 requirement = "
          "min(walk-off RMS, timing limit / 3))")
    rows = []
    for beam, M in ((10, 3), (10, 10), (20, 3), (20, 10)):
        al = alloc[(beam, M)]
        req = min(al, binding.loc[(1, M)].timing_rms_3sigma_deg) if beam == 20 else al
        rows.append(dict(beam_deg=beam, M_dB=M, walkoff_rms_deg=al, max_bias_walkoff_deg_h=g.max_bias(al, 1.0),
                         fmt1_rms_requirement_deg=req, max_bias_fmt1_deg_h=g.max_bias(req, 1.0),
                         sun_sensor_needed_with_1deg_h_bias=np.sqrt(max(req ** 2 - (1.0 * 35 / 60) ** 2, 0.0))))
    gy = pd.DataFrame(rows)
    print(gy.round(3).to_string(index=False))
    gy.to_csv(out / "v3_gyro_limits.csv", index=False)

    # ---------------------------------------------------------------- (e) RMS reading of the allocation
    print("\n(e) Expected served-device loss when the pitch error is Gaussian with RMS = allocation")
    xh, wh = np.polynomial.hermite_e.hermegauss(40)          # probabilists' Gauss-Hermite
    rows = []
    for key, col in (((20, 3), "loss_20deg_3dB"), ((20, 10), "loss_20deg_10dB")):
        al = alloc[key]
        L = lambda d: np.interp(np.abs(d), curve.pitch_deg, curve[col])   # v2's loss curve, 0-12 deg
        if 3 * al > curve.pitch_deg.max():
            sys.exit("v2 loss curve too short for a 3-sigma error")
        EL = sum(w * L(al * x) for x, w in zip(xh, wh)) / np.sqrt(2 * np.pi)
        rows.append(dict(beam_deg=key[0], M_dB=key[1], rms_deg=al, expected_loss_pct=100 * EL,
                         loss_at_1sigma_pct=100 * L(al), loss_at_3sigma_pct=100 * L(3 * al)))
    el = pd.DataFrame(rows)
    print(el.round(3).to_string(index=False))
    el.to_csv(out / "v3_rms_reading.csv", index=False)

    # ---------------------------------------------------------------- checks
    w357 = kp[(kp.W_Hz == round(g.W_FMT0, 2)) & (kp.nu_Hz == 200.0)]
    g.check("V3.1", "known-position tolerance, 357 Hz with 200 Hz oscillator error (worst geometry)", 0.8,
            w357.exact_km.min(), kind="min", unit_="km")
    sp = kp[kp.geometry == "sphere"]
    g.check("V3.2", "sanity: exact vs closed form on the sphere, max |difference|", 2.0,
            float(sp.exact_vs_closed_pct.abs().max()), kind="max", unit_="%")
    arw = ar[ar.geometry == "sphere"].set_index("W_Hz").exact_deg
    g.check("V3.3", "attitude-derived reference, W = 200 Hz", 0.11, arw[round(g.W_TEST, 2)], 0.005, unit_="deg")
    g.check("V3.4", "attitude-derived reference, W = 357 Hz", 0.20, arw[round(g.W_FMT0, 2)], 0.005, unit_="deg")
    c0 = cb.iloc[0]
    g.check("V3.5", "coast bound RMS, 1 deg Sun + 1 deg/h bias", 1.16, c0.closed_rms_deg, 0.005, unit_="deg")
    g.check("V3.6", "coast bound 3-sigma, same case", 3.47, c0.closed_3sigma_deg, 0.005, unit_="deg")
    g.check("V3.7", "sanity: Monte Carlo vs closed form, largest |z|", 3.0, float(cb.z.abs().max()), kind="max")
    g.check("V3.8", "sanity: MC 99.73 % quantile vs 3 x RMS, largest relative difference", 0.03,
            float(np.max(np.abs(cb.mc_q99_73_deg / (3 * cb.mc_rms_deg) - 1))), kind="max")
    gyi = gy.set_index(["beam_deg", "M_dB"])
    g.check("V3.9", "largest gyro bias, 20 deg beam at 3 dB, 1 deg Sun sensor", 1.68, gyi.loc[(20, 3)].max_bias_fmt1_deg_h,
            0.02, unit_="deg/h")
    g.check("V3.10", "10 deg beam at 3 dB: allocation below the 1 deg Sun-sensor error", True,
            bool(gyi.loc[(10, 3)].walkoff_rms_deg < 1.0), kind="true",
            note=f"allocation {gyi.loc[(10, 3)].walkoff_rms_deg:.3f} deg")
    e = el.set_index("M_dB")
    for cid, M in (("V3.11a", 3), ("V3.11b", 10)):
        g.check(cid, f"RMS reading: expected loss with Gaussian pitch error (20 deg beam, {M} dB)", 1.0,
                float(e.loc[M].expected_loss_pct), 0.2, unit_="%",
                note=f"loss at 1 sigma {e.loc[M].loss_at_1sigma_pct:.2f} %, at 3 sigma {e.loc[M].loss_at_3sigma_pct:.2f} %")
    g.check("V3.12", "10 dB, format 1: binding RMS requirement below the 1 deg Sun-sensor error", True,
            bool(gyi.loc[(20, 10)].fmt1_rms_requirement_deg < 1.0), kind="true",
            note=f"requirement {gyi.loc[(20, 10)].fmt1_rms_requirement_deg:.3f} deg RMS (timing limit / 3)")
    g.print_checks(g.CHECKS)
    pd.DataFrame(g.CHECKS).to_csv(out / "checks_v3.csv", index=False)
    print(f"v3 done in {time.time() - t0:.0f} s")
    return g.CHECKS


if __name__ == "__main__":
    main()
