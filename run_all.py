#!/usr/bin/env python3
"""
run_all.py - run the three validation scripts and merge their checks.

Usage:  python run_all.py [--quick] [--out results]
Exit code 0 only if every check passes. Writes <out>/validation_summary.csv.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SCRIPTS = ["v1_doppler_strip.py", "v2_timing_walkoff.py", "v3_position_coast.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for s in SCRIPTS:
        print(f"\n{'=' * 30} {s} {'=' * 30}", flush=True)
        cmd = [sys.executable, str(HERE / s), "--out", str(out)] + (["--quick"] if a.quick else [])
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"{s} stopped with exit code {r.returncode}")
            sys.exit(r.returncode)
    checks = pd.concat([pd.read_csv(out / f"checks_v{i}.csv") for i in (1, 2, 3)], ignore_index=True)
    checks.to_csv(out / "validation_summary.csv", index=False)
    n_fail = int((checks.status != "PASS").sum())
    print(f"\n{len(checks)} checks, {len(checks) - n_fail} PASS, {n_fail} FAIL, {time.time() - t0:.0f} s in all")
    if n_fail:
        print(checks[checks.status != "PASS"][["id", "claim", "stated", "computed"]].to_string(index=False))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
