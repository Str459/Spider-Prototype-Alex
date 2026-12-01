"""Runs the Part 1 GA at different stride lengths to get gaits at different speeds for Part 2.

    python sweep_strides.py            # saves results/stride_family/stride_<s>.csv + cycle.json

The network in Part 2 needs the same kind of gait at several speeds. Each stride uses exactly the
same GA as run_part1.py (same settings and seed), only the stride is different, so the gaits are
similar to each other. Every gait gets the same checks as the main run and is left out if it fails.
The gaits are saved with the 24 motor names as the header and 300 rows of angles in radians.
cycle.json says how to play them: 300 frames x 0.016 s = 4.8 s per cycle, starting in the first pose.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_part1 as part1
from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, SEED, evolve_cycle
from webots_mapping import FRAME_SECONDS, MOTORS, export_webots_gait

# strides from 0.24 to 0.60 (0.44 is the main run). Above 0.60 the robot doesn't get any faster in Webots
STRIDES = tuple(round(s, 2) for s in np.arange(0.24, 0.601, 0.04))
OUT = part1.RESULTS / "stride_family"


def gait_for_stride(stride):
    """Run the GA for one stride. Returns (stride, gait or None, metrics or the error message)."""
    neutral_feet = part1.foot_positions(np.array([part1.NEUTRAL]))[0]
    targets, stance = part1.walking_targets(neutral_feet, stride)
    angles, history, seam_before = evolve_cycle(targets, part1.NEUTRAL, part1.foot_positions,
                                                (part1.LOWER, part1.UPPER), FOLLOW_SETTINGS, FIRST_SETTINGS, SEED)
    feet = part1.foot_positions(angles)
    try:
        part1.check_gait(angles, feet, targets, stance, neutral_feet[0, 2], history, seam_before)
        mapped, metrics = export_webots_gait(part1.PHASE, feet - neutral_feet, folder=None)
    except ValueError as error:
        return stride, None, str(error)
    return stride, mapped, metrics


def main():
    """Run all the strides in parallel and save the ones that pass."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(gait_for_stride, STRIDES))
    for stride, mapped, result in results:
        path = OUT / f"stride_{stride:.2f}.csv"
        if mapped is None:
            path.unlink(missing_ok=True)            # delete an old file for this stride if there is one
            print(f"stride {stride:.2f}: left out ({result})")
            continue
        print(f"stride {stride:.2f}: kept, worst foot error {result['webots_max_foot_error_m'] * 100:.2f} cm, "
              f"peak joint speed {result['max_motor_speed_rad_s']:.2f} rad/s")
        part1.write_csv(path.relative_to(part1.RESULTS), MOTORS, mapped)
    (OUT / "cycle.json").write_text(json.dumps({"period_s": len(part1.PHASE) * FRAME_SECONDS, "start": "pose"}) + "\n",
                                    encoding="utf-8")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
