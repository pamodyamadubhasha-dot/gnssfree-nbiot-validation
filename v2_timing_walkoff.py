#!/usr/bin/env python3
"""
v2_timing_walkoff.py - cyclic-prefix limits and pointing allocations.

Claims checked
  V2.1a  at 20 deg steering every beam (10-40 deg, 3 and 10 dB) overruns the format 0 cyclic prefix
  V2.1b  at 20 deg steering every beam of 20 deg or wider overruns the format 1 cyclic prefix
  V2.1c  at 20 deg steering a 10 deg beam at 3 dB still fits format 1 (fixed-EIRP link budget)
  V2.2   at 40 deg steering every beam overruns the format 1 cyclic prefix
  V2.3   a 20 deg nadir beam fits format 0 at its 3 dB contour (zero pointing error)
  V2.4   sanity: boundary-optimisation and brute-force grid give the same delay spread
  V2.5   timing allocation (hard limit), 20 deg nadir beam, format 0 at 3 dB: 0.66 deg
  V2.6   timing allocation (hard limit), 20 deg nadir beam, format 1 at 10 dB: 2.62 deg
  V2.7   sanity: 16 error directions instead of 4 do not tighten the timing allocations by > 0.02 deg
  V2.8   walk-off allocation (RMS pitch error for 1 % expected loss of served devices), 20 deg beam, 3 dB: 1.40 deg
  V2.9   same at 10 dB: 2.48 deg
  V2.10  10 deg beam at 3 dB: 0.71 deg (below a 1 deg Sun sensor)
  V2.11  rotating WGS-84 changes the 20 deg beam allocations by under 1 %
  V2.12  sanity: the allocation does not depend on the tolerance W (200 vs 357 Hz)
  V2.13a sanity: a cross-track (roll) error of the same size loses at most 0.5 % ...
  V2.13b ... and gains at most 0.5 % (a small gain is real: the shifted contour covers slightly more
         oblique, hence larger, ground area of the strip); either way pitch (1 %) is the worst axis
  V2.14a 10 dB, format 1: the hard timing limit, read at 3 sigma (limit / 3), binds before the walk-off RMS
  V2.14b 3 dB, format 1: the walk-off RMS binds before the timing limit read at 3 sigma
  V2.15  sanity: closed-form Eq. (6) within 5 % of the Monte Carlo allocation, after 3 SE of MC noise

Methods
  * Link contour: 12 (theta/beam)^2 + 20 log10(R/R_ref) <= M with R_ref = 550 km fixed (fixed EIRP, M is
    the nadir link margin). A steered beam therefore starts 0.59 dB (20 deg) or 2.59 dB (40 deg) down at its
    boresight. The table also lists the spread with R_ref = commanded boresight range (a link budget
    closed separately for every steering angle), for comparison only.
  * Delay spread: the contour is traced in every azimuth (first exit, bisection) and the azimuth of the
    largest and smallest slant range is refined by bounded scalar optimisation; a brute-force 2-D grid
    cross-checks it. Spread = 2 (Rmax - Rmin) / c: common timing advance, receive window anchored at the
    earliest arrival.
  * Timing allocation: union of contours over pointing errors in n_dir directions plus zero error,
    round-trip spread <= cyclic prefix; bisection. This is a HARD limit. To compare it with an RMS
    allocation it is divided by 3 (1-axis 3 sigma); the 2-axis Rayleigh 99.73 % factor 3.44 is listed too.
  * Walk-off allocation: ground-area Monte Carlo of the strip (gnsslib.WalkoffMC); the reference stays
    at the nominal beam centre while the beam is mispointed in pitch.

Usage:  python v2_timing_walkoff.py [--quick] [--out results]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find gnsslib.py next to this script
import gnsslib as g  # noqa: E402

WGS_CASES = [(0.0, 53.0), (45.0, 53.0), (0.0, 97.5), (60.0, 97.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo samples, no WGS-84 10 dB cases")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_mc = 1_000_000 if a.quick else 4_000_000
    t0 = time.time()
    pd.set_option("display.width", 200)
    sph = g.Scene("sphere")

    # ---------------------------------------------------------------- (a) contour radii
    print("(a) Nadir link-contour radius (deg off boresight), Gaussian lobe + range loss")
    rad = pd.DataFrame([dict(beam_deg=b, M_dB=M, psi_M_deg=g.link_radius_nadir(b, M)) for b in (10, 20, 30, 40) for M in (3, 10)])
    print(rad.pivot(index="beam_deg", columns="M_dB", values="psi_M_deg").round(3).to_string())

    # ---------------------------------------------------------------- (b) delay spread
    print("\n(b) Round-trip delay spread over the link contour (us), zero pointing error, cross-track steering")
    rows = []
    for steer in (0, 20, 40):
        b = sph.boresight(steer, 90.0)
        R_cmd = sph.slant(b[None, :])[0]
        for M in (3, 10):
            for beam in (10, 20, 30, 40):
                S = g.spread_us(sph, [b], beam, M)                       # fixed 550 km reference
                S_cmd = g.spread_us(sph, [b], beam, M, R_ref=R_cmd)      # per-steering link budget
                rows.append(dict(steer_deg=steer, M_dB=M, beam_deg=beam, spread_us=S,
                                 fits_fmt0=S <= g.CP_US[0], fits_fmt1=S <= g.CP_US[1], fits_fmt2=S <= g.CP_US[2],
                                 boresight_loss_dB=20 * np.log10(R_cmd / sph.R_nom), spread_us_beam_ref=S_cmd))
    sp = pd.DataFrame(rows)
    print(sp.round(1).to_string(index=False))
    print(f"    cyclic prefixes: format 0 {g.CP_US[0]:.2f} us, format 1 {g.CP_US[1]:.2f} us, format 2 {g.CP_US[2]:.2f} us")
    sp.to_csv(out / "v2_delay_spread.csv", index=False)

    print("    brute-force grid cross-check:")
    xs = []
    for steer, M, beam in ((0, 3, 20), (0, 10, 20), (20, 3, 10), (40, 3, 10)):
        b = sph.boresight(steer, 90.0)
        Rmin, Rmax = g.delay_extremes_grid(sph, b, beam, M, n=1201)
        Sg = 2 * (Rmax - Rmin) / g.C * 1e6
        So = sp[(sp.steer_deg == steer) & (sp.M_dB == M) & (sp.beam_deg == beam)].spread_us.iloc[0]
        xs.append(abs(Sg - So))
        print(f"    steer {steer}, {beam} deg beam, {M} dB: optimisation {So:.2f} us, grid {Sg:.2f} us")

    # ---------------------------------------------------------------- (c) timing allocations
    print("\n(c) Timing allocations, 20 deg nadir beam (deg of pointing error; nan = infeasible, inf = above 20)")
    trows = []
    for fmt, M in ((0, 3), (1, 3), (1, 10), (2, 10)):
        al4 = g.timing_allocation(sph, 20, M, fmt, n_dir=4)
        al16 = g.timing_allocation(sph, 20, M, fmt, n_dir=16)
        trows.append(dict(format=fmt, M_dB=M, alloc_4dir_deg=al4, alloc_16dir_deg=al16,
                          rms_equiv_3sigma_deg=al4 / 3.0, rms_equiv_2axis_9973_deg=al4 / np.sqrt(-2 * np.log(0.0027))))
    ta = pd.DataFrame(trows)
    print(ta.round(3).to_string(index=False))
    ta.to_csv(out / "v2_timing_allocation.csv", index=False)

    # ---------------------------------------------------------------- (d) walk-off allocations
    print(f"\n(d) Walk-off allocation: pitch error at which 1 % of served devices lose their pass ({n_mc:,} samples)")
    wrows, mcs = [], {}
    for beam, M in ((10, 3), (10, 10), (20, 3), (20, 10)):
        mc = g.WalkoffMC(sph, beam, M, W=g.W_FMT0, n=n_mc, seed=10 + beam + M)
        al, se = mc.allocation_with_se()
        mcs[(beam, M)] = mc
        wrows.append(dict(case="sphere", beam_deg=beam, M_dB=M, W_Hz=357.14, alloc_deg=al, se_deg=se,
                          eq6_deg=g.eq6_allocation(beam, M), roll_loss_at_alloc_pct=100 * mc.loss(al, 90.0)))
    mc200 = g.WalkoffMC(sph, 20, 3, W=g.W_TEST, n=n_mc, seed=99)
    al, se = mc200.allocation_with_se()
    wrows.append(dict(case="sphere", beam_deg=20, M_dB=3, W_Hz=200.0, alloc_deg=al, se_deg=se,
                      eq6_deg=g.eq6_allocation(20, 3), roll_loss_at_alloc_pct=100 * mc200.loss(al, 90.0)))
    for lat, inc in WGS_CASES:
        sc = g.Scene("wgs84", True, lat, inc)
        for M in ((3,) if a.quick else (3, 10)):
            mc = g.WalkoffMC(sc, 20, M, W=g.W_FMT0, n=n_mc, seed=int(lat + inc) + M)
            al, se = mc.allocation_with_se()
            wrows.append(dict(case=f"WGS-84 rotating i={inc} lat={lat:g}", beam_deg=20, M_dB=M, W_Hz=357.14,
                              alloc_deg=al, se_deg=se, eq6_deg=np.nan, roll_loss_at_alloc_pct=np.nan))
    wo = pd.DataFrame(wrows)
    ref = {M: wo[(wo.case == "sphere") & (wo.beam_deg == 20) & (wo.M_dB == M) & (wo.W_Hz > 300)].alloc_deg.iloc[0] for M in (3, 10)}
    wo["vs_sphere_pct"] = [100 * (r.alloc_deg / ref[r.M_dB] - 1) if r.beam_deg == 20 else np.nan for r in wo.itertuples()]
    print(wo.round(4).to_string(index=False))
    wo.to_csv(out / "v2_walkoff_allocation.csv", index=False)

    # served-device loss vs pitch error, read by v3 (v3 no longer runs its own Monte Carlo)
    dgrid = np.round(np.concatenate([np.arange(0.0, 6.0, 0.04), np.arange(6.0, 12.001, 0.1)]), 3)
    lc = {}
    for key in ((20, 3), (20, 10)):
        A0 = mcs[key].served(0.0)                                  # same samples, same A0 as the allocation
        lc[key] = [1 - mcs[key].served(d) / A0 for d in dgrid]
    curve = pd.DataFrame(dict(pitch_deg=dgrid, loss_20deg_3dB=lc[(20, 3)], loss_20deg_10dB=lc[(20, 10)]))
    curve.to_csv(out / "v2_served_loss_curve.csv", index=False)

    # ---------------------------------------------------------------- (e) which limit binds
    print("\n(e) Binding constraint, 20 deg nadir beam: walk-off RMS vs hard timing limit read at 3 sigma")
    t = ta.set_index(["format", "M_dB"])
    w = wo[wo.case == "sphere"].set_index(["beam_deg", "M_dB", "W_Hz"])
    brows = []
    for fmt, M in ((0, 3), (1, 3), (1, 10)):
        wrms = w.loc[(20, M, 357.14)].alloc_deg
        thard = t.loc[(fmt, M)].alloc_4dir_deg
        brows.append(dict(format=fmt, M_dB=M, walkoff_rms_deg=wrms, timing_hard_deg=thard,
                          timing_rms_3sigma_deg=thard / 3.0, timing_rms_2axis_deg=t.loc[(fmt, M)].rms_equiv_2axis_9973_deg,
                          binding="timing" if thard / 3.0 < wrms else "walk-off",
                          rms_requirement_deg=min(wrms, thard / 3.0)))
    bc = pd.DataFrame(brows)
    print(bc.round(3).to_string(index=False))
    bc.to_csv(out / "v2_binding_constraint.csv", index=False)

    # ---------------------------------------------------------------- checks
    s20 = sp[sp.steer_deg == 20]
    s40 = sp[sp.steer_deg == 40]
    g.check("V2.1a", "20 deg steering: smallest spread exceeds the format 0 CP (66.67 us)", round(g.CP_US[0], 2),
            s20.spread_us.min(), kind="min", unit_="us")
    g.check("V2.1b", "20 deg steering, beams >= 20 deg: smallest spread exceeds the format 1 CP (266.67 us)",
            round(g.CP_US[1], 2), s20[s20.beam_deg >= 20].spread_us.min(), kind="min", unit_="us")
    g.check("V2.1c", "20 deg steering, 10 deg beam at 3 dB: spread within the format 1 CP (266.67 us)",
            round(g.CP_US[1], 2), s20[(s20.beam_deg == 10) & (s20.M_dB == 3)].spread_us.iloc[0], kind="max", unit_="us")
    g.check("V2.2", "40 deg steering: smallest spread exceeds the format 1 CP (266.67 us)", round(g.CP_US[1], 2),
            s40.spread_us.min(), kind="min", unit_="us")
    n20 = sp[(sp.steer_deg == 0) & (sp.beam_deg == 20) & (sp.M_dB == 3)].spread_us.iloc[0]
    g.check("V2.3", "20 deg nadir beam, 3 dB: spread within the format 0 CP (66.67 us)", round(g.CP_US[0], 2), n20,
            kind="max", unit_="us")
    g.check("V2.4", "sanity: grid vs optimisation spread, max difference", 1.0, max(xs), kind="max", unit_="us")
    g.check("V2.5", "timing allocation (hard), format 0, 3 dB, 20 deg beam", 0.66, t.loc[(0, 3)].alloc_4dir_deg, 0.005, unit_="deg")
    g.check("V2.6", "timing allocation (hard), format 1, 10 dB, 20 deg beam", 2.62, t.loc[(1, 10)].alloc_4dir_deg, 0.005, unit_="deg")
    fin = ta[np.isfinite(ta.alloc_4dir_deg) & np.isfinite(ta.alloc_16dir_deg)]
    g.check("V2.7", "sanity: 16 vs 4 error directions, largest tightening", 0.02,
            float((fin.alloc_4dir_deg - fin.alloc_16dir_deg).max()), kind="max", unit_="deg")
    r3, r10, r10b = w.loc[(20, 3, 357.14)], w.loc[(20, 10, 357.14)], w.loc[(10, 3, 357.14)]
    g.check("V2.8", "walk-off allocation (RMS), 20 deg beam, 3 dB", 1.40, r3.alloc_deg, 0.005 + 3 * r3.se_deg, unit_="deg")
    g.check("V2.9", "walk-off allocation (RMS), 20 deg beam, 10 dB", 2.48, r10.alloc_deg, 0.005 + 3 * r10.se_deg, unit_="deg")
    g.check("V2.10", "walk-off allocation, 10 deg beam, 3 dB", 0.71, r10b.alloc_deg, 0.005 + 3 * r10b.se_deg, unit_="deg")
    g.check("V2.11", "rotating WGS-84 change of the 20 deg beam allocations (largest |change|)", 1.0,
            float(np.nanmax(np.abs(wo[wo.case != "sphere"].vs_sphere_pct))), kind="max", unit_="%")
    g.check("V2.12", "sanity: allocation at W = 200 Hz minus W = 357 Hz (abs)", 0.02 + 3 * r3.se_deg,
            abs(w.loc[(20, 3, 200.0)].alloc_deg - r3.alloc_deg), kind="max", unit_="deg")
    g.check("V2.13a", "sanity: roll-error loss at the pitch allocation, largest (pitch loses 1 %)", 0.5,
            float(w.roll_loss_at_alloc_pct.max()), kind="max", unit_="%")
    g.check("V2.13b", "sanity: roll-error loss at the pitch allocation, smallest (negative = oblique-area gain)", -0.5,
            float(w.roll_loss_at_alloc_pct.min()), kind="min", unit_="%")
    b10, b3 = bc.set_index(["format", "M_dB"]).loc[(1, 10)], bc.set_index(["format", "M_dB"]).loc[(1, 3)]
    g.check("V2.14a", "10 dB, format 1: timing limit / 3 is below the walk-off RMS (timing binds)", True,
            bool(b10.timing_rms_3sigma_deg < b10.walkoff_rms_deg), kind="true",
            note=f"timing {b10.timing_hard_deg:.3f} deg hard = {b10.timing_rms_3sigma_deg:.3f} deg RMS vs walk-off {b10.walkoff_rms_deg:.3f} deg RMS")
    g.check("V2.14b", "3 dB, format 1: walk-off RMS is below timing limit / 3 (walk-off binds)", True,
            bool(b3.walkoff_rms_deg < b3.timing_rms_3sigma_deg), kind="true",
            note=f"walk-off {b3.walkoff_rms_deg:.3f} deg RMS vs timing {b3.timing_rms_3sigma_deg:.3f} deg RMS")
    # within 5 % of the Monte Carlo value once its own 3-SE noise is allowed for (as in V2.8-V2.10);
    # Eq. (6) is a flat-geometry closed form and overstates the 10 dB allocation by about 5 %
    excess = np.abs(w.eq6_deg - w.alloc_deg) - 3 * w.se_deg
    g.check("V2.15", "sanity: Eq. (6) vs Monte Carlo allocation, largest relative gap beyond 3 SE", 0.05,
            float(np.max(excess / w.alloc_deg)), kind="max",
            note=f"raw largest gap {100 * float(np.max(np.abs(w.eq6_deg / w.alloc_deg - 1))):.2f} %")
    g.print_checks(g.CHECKS)
    pd.DataFrame(g.CHECKS).to_csv(out / "checks_v2.csv", index=False)
    print(f"v2 done in {time.time() - t0:.0f} s")
    return g.CHECKS


if __name__ == "__main__":
    main()
