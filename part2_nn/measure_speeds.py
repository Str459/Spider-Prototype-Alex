"""Checks every GA gait file and measures how fast each one really walks in Webots.

Run from the repo folder:
    python -m part2_nn.measure_speeds          # writes data/ga_gaits/speeds.json and physics_check.txt
    python -m part2_nn.measure_speeds --check  # only tests the file checking (no Webots)

The gaits go in data/ga_gaits/ as <name>.csv: a header with the 24 motor names, then 300 rows of
24 angles in radians (legs L1 L2 L3 L4 R4 R3 R2 R1, each hip, thigh, knee). They should be gaits
from the same GA at different strides (sweep_strides.py), so the network can learn between them.

Each gait is walked 4 cycles in Webots with self-collision on. The speed we give the network is
the measured distance / 4, because that is what the gait actually does, not what the GA aimed for.
This is also where we check the GA's gaits really walk (distance, sliding, tilt, heading, legs
stepping). Gaits that fell or didn't move are left out of speeds.json.
"""
import glob
import json
import os
import sys

import numpy as np

from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO, MOTOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GA_DIR = os.path.join(ROOT, "data", "ga_gaits")
SPEEDS = os.path.join(GA_DIR, "speeds.json")
MIN_GAITS = 6               # 1 test + 3 validation speeds + the slowest and fastest for training
LIMIT_TOL = 1e-6            # small tolerance on the motor limits for rounding


def check(path):
    """Read a gait file and check it is in the right format. Returns the (300, 24) angles."""
    with open(path, encoding="utf-8-sig") as f:          # utf-8-sig in case the CSV was saved from Excel
        header = f.readline().strip().split(",")
    if header != MOTOR_NAMES:
        raise ValueError(f"{path}: header must be the 24 motor names in order {MOTOR_NAMES[:3]}... got {header[:3]}...")
    frames = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig")
    if frames.shape != (FRAMES, 24):
        raise ValueError(f"{path}: expected {FRAMES} rows x 24 angles, got {frames.shape}")
    if (frames < MOTOR_LO - LIMIT_TOL).any() or (frames > MOTOR_HI + LIMIT_TOL).any():
        raise ValueError(f"{path}: angles outside the motor limits (radians expected, not degrees?)")
    return frames


def main():
    """Check all the gaits, walk them in Webots and save the speeds."""
    from part2_nn.webots import CYCLES, save_gait, walk_all      # only needed here
    files = sorted(glob.glob(os.path.join(GA_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"no gaits in {GA_DIR}")
    print(f"{len(files)} gait files: {', '.join(os.path.basename(f) for f in files)}", flush=True)
    names = [os.path.splitext(os.path.basename(p))[0] for p in files]
    folders = {n: save_gait("ga_" + n, check(p)) for n, p in zip(names, files)}
    walked = walk_all(folders.values())
    speeds, left_out = {}, []
    table = [f"The GA's gaits walked {CYCLES} cycles in Webots (self-collision on): validation in physics", "",
             f"{'gait':24s} {'m/cycle':>8s} {'forward':>8s} {'slide':>7s} {'tilt':>6s} {'heading':>8s} {'legs stepping':>14s}"]
    for n, folder in folders.items():
        m = walked[folder]
        if m is None or m.get("fell") or m["forward"] <= 0:
            left_out.append(n)
            why = "walk failed" if m is None else "fell" if m.get("fell") else "no forward motion"
            table.append(f"{n:24s} {'-':>8s}   left out: {why}")
            continue
        speeds[n] = round(m["forward"] / CYCLES, 6)
        flag = "  <- idle legs: check this gait" if m.get("idle_legs") else ""
        table.append(f"{n:24s} {speeds[n]:8.3f} {m['forward']:7.2f}m {m.get('slide', np.nan):6.2f}m "
                     f"{np.degrees(m.get('pitch', np.nan)):5.1f}d {m['heading_deg']:+7.1f}d "
                     f"{8 - m.get('idle_legs', 0):11.0f}/8{flag}")
    print("\n".join(table))
    v = np.sort(list(speeds.values()))
    if len(v) < 4:          # probably a Webots problem, so don't overwrite the old file
        raise SystemExit(f"only {len(v)} gaits measured successfully: {SPEEDS} NOT written (the old one is kept). "
                         "Check the 'walk failed' messages above, or the gaits that fell.")
    if len(v) < MIN_GAITS:
        print(f"warning: only {len(v)} usable gaits; the network needs at least {MIN_GAITS}")
    if (np.diff(v) < 0.01).any():
        print("warning: two gaits within 0.01 m/cycle of each other: the network gets near-identical inputs "
              "with different targets; keep one of them")
    with open(SPEEDS, "w") as fh:
        json.dump(speeds, fh, indent=1)
    with open(os.path.join(GA_DIR, "physics_check.txt"), "w") as fh:
        fh.write("\n".join(table) + "\n")
    print(f"saved {SPEEDS} ({len(speeds)} gaits{'; left out: ' + ', '.join(left_out) if left_out else ''})")


def _self_check():
    """Test check(): good files are accepted, files in degrees / too short / wrong header are rejected."""
    import tempfile
    d = tempfile.mkdtemp()
    good = np.zeros((FRAMES, 24))

    def write(name, frames, header=",".join(MOTOR_NAMES), encoding="utf-8"):
        path = os.path.join(d, name)
        with open(path, "w", encoding=encoding) as f:
            f.write(header + "\n" + "\n".join(",".join(f"{a:.6f}" for a in row) for row in frames) + "\n")
        return path

    assert check(write("good.csv", good)).shape == (FRAMES, 24)
    assert check(write("bom.csv", good, encoding="utf-8-sig")).shape == (FRAMES, 24)
    for name, frames, header in (("degrees.csv", good + 60.0, ",".join(MOTOR_NAMES)),
                                 ("short.csv", good[:100], ",".join(MOTOR_NAMES)),
                                 ("header.csv", good, ",".join(reversed(MOTOR_NAMES)))):
        try:
            check(write(name, frames, header))
        except ValueError:
            continue
        raise AssertionError(f"check() accepted {name}")
    print("measure_speeds self-check passed: good and BOM files accepted; degrees, short file, wrong header rejected")


if __name__ == "__main__":
    _self_check() if "--check" in sys.argv else main()
