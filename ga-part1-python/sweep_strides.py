"""Run the Part 1 GA at several stride lengths: a family of gaits at different speeds for Part 2.

    python sweep_strides.py            # -> results/stride_family/stride_<s>.csv + cycle.json

Part 2's speed network learns how a gait changes with walking speed, so it needs the GA's gait at several
speeds, all made the same way. Each stride runs exactly the GA in run_part1.py (same settings and seed):
the walking pattern's foot targets are built with that stride, the GA evolves the 300 poses on the
coursework model, then webots_mapping.py evolves the corresponding Webots motor poses. Only the stride
differs between gaits, so neighbouring gaits are similar, which is what lets the network interpolate.

Each gait gets the main run's checks (run_part1.check_gait on the coursework model, then webots_mapping's
motor limits, foot tracking and joint speed); a gait that fails any of them is left out. Kept gaits are
written in the format Part 2 reads: a header of the 24 Webots motor names, then 300 rows of motor angles
in radians. cycle.json records how to play them: 300 frames x 0.016 s = 4.8 s per cycle, starting in the
first pose (as ga_playback.py does).
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_part1 as part1
from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, SEED, evolve_cycle
from webots_mapping import FRAME_SECONDS, MOTORS, export_webots_gait

# 0.44 = the main run's stride. Past 0.60 the speed stops rising in Webots (a longer stride leaves legs
# idle), so a longer stride would give the same speed as a shorter one with a very different gait.
STRIDES = tuple(round(s, 2) for s in np.arange(0.24, 0.601, 0.04))
OUT = part1.RESULTS / "stride_family"


def gait_for_stride(stride):
    """-> (stride, Webots gait (300, 24) or None, metrics dict or the error message)."""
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
    """Run every stride in parallel, keep the gaits that pass the checks, write them out."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(gait_for_stride, STRIDES))
    for stride, mapped, result in results:
        path = OUT / f"stride_{stride:.2f}.csv"
        if mapped is None:
            path.unlink(missing_ok=True)            # never leave an older passing run's gait behind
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
