# GNSS-free NB-IoT from LEO CubeSats: validation suite (revision 2)

Reproduces every number in the SmallSat Europe 2027 abstract
("Does GNSS-free CubeSat NB-IoT need a star tracker?") from first principles,
with a second, independent method for each claim. 51 checks, all PASS.
Revision 2 applies the fixes of an independent code audit; section 6 lists them and
`CHANGES.diff` holds the line-by-line diff against revision 1.

## 1. Setup (about 5 minutes)

Needs Python 3.9 or later and three packages (tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0).

```bash
cd gnssfree-nbiot-validation
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # same as: pip install numpy scipy pandas
python run_all.py --quick            # smoke test, about 1.5 minutes on 2 cores
python run_all.py                    # full run, about 2.5 minutes on 2 cores
```

`run_all.py` runs v1, v2, v3 in that order (v3 reads v2's CSVs), exits with code 0 only if every
check passes, and writes `results/validation_summary.csv`.

Not needed, and why:

* **skyfield / sgp4**: no claim depends on a real ephemeris. A circular Keplerian orbit, the WGS-84
  ellipsoid and Earth rotation carry all the physics; every window here lasts under one second.
* **Basilisk**: the abstract claims an open-loop eclipse coast bound, not a closed-loop MEKF result.
  Add Basilisk only if you add a closed-loop attitude-filter claim.
* **matplotlib**: the scripts print tables and write CSVs.

## 2. Folder structure

```
gnssfree-nbiot-validation/
  README.md              this file
  CHANGES.diff           diff of revision 2 against revision 1 (code, README, abstract)
  requirements.txt       numpy, scipy, pandas
  gnsslib.py             shared geometry: sphere / WGS-84, Earth rotation, Doppler residual, link
                         contour, strip edges, Monte Carlo samplers, coast bound, check() helper
  v1_doppler_strip.py    strip width, access window, ramp, beam share, WGS-84 effects
  v2_timing_walkoff.py   cyclic-prefix limits, timing and walk-off allocations, binding constraint
  v3_position_coast.py   known-position tolerance, attitude-derived reference, coast bound, gyro limits
  run_all.py             runs all three, merges the checks
  abstract_validated.txt the abstract these checks support
  results/               CSV tables, checks_v1..3.csv, validation_summary.csv, old_vs_new.csv,
                         run_all_output.txt (reference console output)
```

## 3. The model (shared by every script)

* Satellite on a circular orbit 550 km above the sub-satellite point, beam at geodetic nadir, 2 GHz.
* The payload pre-compensates the downlink and post-compensates the uplink with the Doppler of a
  stationary ground point at the beam centre P0. A device locked to the downlink keeps the residual
  `eps = 2 * (D(device) - D(P0))`, with `D = f/c (v_sat - v_ground) . u` (Earth rotation in `v_ground`).
* Link contour: `12 (theta/beam)^2 + 20 log10(R / R_ref) <= M`, Gaussian main lobe plus range loss, with
  **R_ref = 550 km fixed** (fixed EIRP; M is the link margin of the nadir design point; M is the link margin of the nadir design point). A pointing error
  or a commanded steering angle moves the beam but does not raise the transmitted power, so a steered beam
  starts 0.59 dB (20 deg) or 2.59 dB (40 deg) down at its boresight. `v2_delay_spread.csv` also lists the
  spread for a link budget closed separately at every steering angle (`spread_us_beam_ref`), for comparison.
* Timing: a common timing advance, with the satellite's NPRACH receive window anchored at the earliest
  arrival (nearest point of the contour); the round-trip spread `2 (Rmax - Rmin) / c` must fit one cyclic
  prefix. The timing allocation is a **hard** limit. Walk-off allocations are **RMS** values (1-axis pitch
  error that loses 1 % of the served devices in expectation). They are compared by reading the hard
  timing limit at 3 sigma (limit / 3); the 2-axis Rayleigh 99.73 % factor 3.44 is listed as well.
* Tolerances: W = 200 Hz (NPRACH test offset, TS 36.141) and W = 357.14 Hz = 1/(2 x 1.4 ms)
  (format-0 symbol-group unambiguous range; format 1 would be 312.5 Hz). The walk-off allocations do not
  depend on W (check V2.12). Strip, window and attitude-reference numbers assume zero oscillator error;
  the known-position tolerance subtracts a 200 Hz oscillator error. Cyclic prefixes 66.67 / 266.67 / 800 us.

## 4. Scripts: how to run, what to expect

Each script takes `--quick` and `--out DIR`, prints its tables and a PASS/FAIL list, and writes CSVs.
Random seeds are fixed, so a full run prints the same numbers every time.

### v1_doppler_strip.py (about 15 s)

Methods: closed form; a **time-stepped pass** (device fixed on the rotating Earth, satellite flown along its
orbit, window found by root-finding on eps(t)); the **geometric strip width** (edges found along the strip
normal, shared with v3); a **band Monte Carlo** of the footprint share, cross-checked by cone sampling.

| Quantity | Value |
|---|---|
| strip width, W = 200 / 357 Hz (sphere) | 2.173 / 3.880 km |
| access window, time-stepped (sphere) | 0.311 / 0.555 s |
| residual ramp | -1286.13 Hz/s |
| beam share, 200 Hz & 40 deg / 357 Hz & 10 deg | 0.703 % / 5.14 % |
| rotating WGS-84: strip width, 357 Hz | 4.038 km (i = 53 deg), 3.840 km (i = 97.5 deg) |
| rotating WGS-84: speed of the strip over the ground | 6.711 km/s (i = 53), 7.055 km/s (i = 97.5) vs 6.986 sphere |
| rotating WGS-84: access window | +8.3 to +8.4 % (i = 53), -2.0 % (i = 97.5) |
| rotating WGS-84: ramp | 1187 Hz/s (i = 53) to 1312 Hz/s (i = 97.5) |
| rotating WGS-84: instantaneous share | +4.06 to +4.09 % (i = 53), -0.97 to -1.02 % (i = 97.5) |
| strip tilt from Earth rotation | 1.5 to 3.7 deg |

The window moves about twice as much as the strip width because Earth rotation both widens the strip
(about 4 %) and slows the strip's motion over the ground (about 4 % on a 53 deg orbit). V1.17 checks that
window = width / crossing speed to 1e-8.

### v2_timing_walkoff.py (about 2 min)

| Quantity | Value |
|---|---|
| 20 deg nadir beam, 3 dB: delay spread | 58.74 us (fits format 0, 66.67 us) |
| 20 deg steering: spread, 10 / 20 / 30 / 40 deg beams at 3 dB | 242.4 / 465.2 / 652.7 / 796.3 us |
| 20 deg steering: format 0 | overruns for every beam |
| 20 deg steering: format 1 | overruns for beams of 20 deg or wider; a 10 deg beam at 3 dB fits (242.4 us) |
| 40 deg steering: smallest spread | 312.8 us (format 1 overruns for every beam) |
| timing allocation (hard), 20 deg beam: format 0 at 3 dB / format 1 at 3 dB / format 1 at 10 dB | 0.660 / 11.38 / 2.618 deg |
| walk-off allocation (RMS), 20 deg beam, 3 dB / 10 dB | 1.398 +- 0.002 / 2.476 +- 0.005 deg |
| walk-off allocation (RMS), 10 deg beam, 3 dB / 10 dB | 0.710 / 1.275 deg |
| binding constraint, format 1, 3 dB | walk-off: 1.398 deg RMS (timing / 3 = 3.79) |
| binding constraint, format 1, 10 dB | **timing**: 2.618 / 3 = 0.873 deg RMS (walk-off 2.476) |
| binding constraint, format 0, 3 dB | timing: 0.220 deg RMS |
| rotating WGS-84 change of the walk-off allocations | -0.55 to +0.79 % |
| roll error of the same size | -0.28 to +0.004 % (a small gain: oblique ground area) |

### v3_position_coast.py (about 10 s; reads v2's CSVs)

| Quantity | Value |
|---|---|
| known-position tolerance, 357 Hz with 200 Hz oscillator error | 0.854 km (sphere), 0.845 to 0.889 km (rotating WGS-84) |
| attitude-derived reference, 200 / 357 Hz | 0.113 / 0.202 deg |
| coast bound, 1 deg Sun + 1 deg/h bias, 35 min | 1.158 deg RMS, 3.47 deg 3-sigma |
| largest gyro bias, 1 deg Sun sensor, 20 deg beam, 3 dB | 1.676 deg/h |
| 20 deg beam at 10 dB, format 1 | requirement 0.873 deg RMS < 1 deg Sun sensor: needs a better Sun sensor |
| 10 deg beam at 3 dB | 0.710 deg < 1 deg Sun sensor: needs a better Sun sensor |
| Gaussian pitch error with RMS = allocation | expected loss 1.01 % (3 dB), 1.00 % (10 dB); 9.37 % / 9.26 % at 3 sigma |

## 5. Sanity checks that guard against bugs

| Check | What it rules out |
|---|---|
| V1.6 time-stepped pass = closed form (7e-6) | sign, unit or frame errors in the Doppler model |
| V1.9 Monte Carlo share = Eq. (5) (< 3 %) | a wrong ground-area weight |
| V1.13 WGS-84 without rotation = sphere | ellipsoid errors masquerading as rotation effects |
| V1.16 band = cone-sampling estimator (< 3 SE) | a bias from sampling only near the strip |
| V1.17 window = geometric width / ground speed | a strip width computed with the wrong ground speed (the revision-1 bug) |
| V2.4 grid = optimisation (< 1 us) | a missed contour extreme |
| V2.7 16 = 4 error directions | an optimistic timing union |
| V2.12 allocation independent of W | a strip-width artefact in the walk-off count |
| V2.13a/b roll loss within +-0.5 % | a wrong mispointing axis (both signs checked) |
| V2.14a/b binding constraint on a common RMS basis | comparing an RMS allocation with a hard limit |
| V2.15 Eq. (6) within 5 % of Monte Carlo, beyond 3 SE of MC noise | a gross Monte Carlo error (Eq. (6), a flat-geometry closed form, overstates the 10 dB allocation by 4.9 %: quote the Monte Carlo value) |
| V3.2 exact = closed form (< 0.001 %) | errors in the known-position geometry |
| V3.7-3.8 Monte Carlo = coast bound, Gaussian tails | unit errors in the bound (this checks the algebra, not a filter) |
| V3.11a/b expected loss 1 % at both contours | a wrong RMS reading of the allocation |

## 6. Revision 2: audit fixes and their effect

| Fix | Effect |
|---|---|
| `gnsslib`: link-budget reference range fixed at 550 km (was the mispointed / steered boresight range) | walk-off 1.434 -> **1.398 deg** (3 dB), 2.540 -> **2.476 deg** (10 dB); gyro limit 1.76 -> **1.68 deg/h**; 20 deg steering, 10 deg beam: 270.9 -> 242.4 us (now fits format 1); 40 deg steering: 823 -> 313 us |
| `gnsslib`: spread docstrings state the receive-window anchoring (earliest arrival) | documentation only |
| `v1`: strip width from geometry, not crossing time x non-rotating ground speed | rotating i = 53: 4.203 -> **4.038 km** (= 2 x v3 half-width) |
| `v2`: binding constraint compares RMS with hard limit / 3 | 10 dB, format 1: was "walk-off binds", now **timing binds (0.873 deg RMS)** |
| `v2`: V2.13 checks both signs of the roll loss; V2.1/V2.2 restated for the corrected spreads | |
| `v3`: reads v2's allocations and loss curve (no second Monte Carlo); bias label computed | v2 and v3 now share one set of walk-off numbers |
| `v3`: V3.11 checks both contours, logs the 3-sigma loss; V3.12 added | |
| `v2`: V2.15 allows 3 SE of Monte Carlo noise, like V2.8-V2.10 (the 5 % limit is unchanged) | quick mode no longer fails on noise |

Full old-vs-new numbers: `results/old_vs_new.csv`.

Earlier (revision 1) correction, kept: the quadrature that gave 1.42 / 2.58 deg was under-resolved; this
Monte Carlo replaced it.

## 7. What the code does not establish

* A real antenna pattern (Gaussian main lobe; a uniform aperture's 10 dB contour is narrower), scan loss,
  orbit perturbations or attitude dynamics.
* Closed-loop attitude-filter (MEKF) performance, attitude control error or antenna alignment: the coast
  bound is an open-loop knowledge budget.
* Gyro and Sun-sensor numbers for a specific unit: the inputs are scenario values, not datasheet values.
* NPRACH detection, the random-access procedure (Msg2/Msg3) or how a device times its transmission into
  the window: the suite bounds the geometry only.

## 8. Reference output

`results/run_all_output.txt` is the console output of the full run (51 checks, 51 PASS). With the fixed
seeds your numbers should match it to the printed digits, apart from the last digit of Monte Carlo values
on a different numpy version.
