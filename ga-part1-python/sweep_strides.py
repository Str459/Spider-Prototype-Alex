"""Run the Part 1 GA at several stride lengths: a family of gaits at different speeds for Part 2.

    python sweep_strides.py            # -> results/stride_family/stride_<s>.csv + cycle.json

Part 2's speed network learns how a gait changes with walking speed, so it needs the GA's gait at several
speeds, all made the same way. Each stride runs exactly the GA in run_part1.py (same settings and seed):
the walking pattern's foot targets are built with that stride, the GA evolves the 300 poses on the MATLAB
model, then the corresponding Webots motor poses. Only the stride differs between gaits, so neighbouring
gaits are similar, which is what lets the network interpolate between them.

Each gait is checked like the main run (Webots foot tracking, motor limits, joint speed) and written in the
format Part 2 reads: a header of the 24 Webots motor names, then 300 rows of motor angles in radians.
cycle.json records how to play them: 300 frames x 0.016 s = 4.8 s per cycle, starting in the first pose.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_part1 as ga

# 0.44 = the main run's stride. Range from measurements in Webots: 0.20 breaks the 1.9 rad/s joint-speed limit;
# past 0.60 the speed stops rising (0.68: 0.349 m/cycle with a leg idle; 0.76: 0.318 with two idle), so a longer
# stride would give the same speed as a shorter one with a very different gait.
STRIDES = tuple(round(s, 2) for s in np.arange(0.24, 0.601, 0.04))
OUT = ga.RESULTS / "stride_family"


def gait_for_stride(stride):
    """The GA's Webots gait (300, 24) for one stride, plus its tracking error and peak joint speed."""
    neutral = ga.SIMPLIFIED.neutral_feet()
    targets, _, _ = ga.walking_targets(neutral, stride)
    angles, _, _, _ = ga.evolve_cycle(ga.SIMPLIFIED, targets, ga.WARM, ga.COLD, ga.SEED)
    feet = ga.SIMPLIFIED.feet(angles)
    webots_targets = ga.WEBOTS.neutral_feet() + ga.WEBOTS_SCALE * (feet - neutral)
    mapped, _, _, _ = ga.evolve_cycle(ga.WEBOTS, webots_targets, ga.WEBOTS_WARM, ga.WEBOTS_COLD, ga.SEED + 1000)
    error = np.linalg.norm(ga.WEBOTS.feet(mapped) - webots_targets, axis=2)
    speed = np.abs(np.roll(mapped, -1, axis=0) - mapped).max() / ga.PERIOD
    return stride, mapped, float(error.mean()), float(error.max()), float(speed)


def main():
    """Run every stride in parallel, keep the gaits that pass the main run's checks, write them out."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(gait_for_stride, STRIDES))
    print(f"{'stride':>7s} {'mean foot err':>14s} {'max':>8s} {'peak joint speed':>17s}  kept")
    for stride, mapped, mean_err, max_err, speed in results:
        # the same limits run_tests applies to the main gait
        ok = (max_err < .025 and speed < 1.9 and np.all(mapped >= ga.WEBOTS.lower) and np.all(mapped <= ga.WEBOTS.upper))
        print(f"{stride:7.2f} {mean_err * 100:12.2f}cm {max_err * 100:6.2f}cm {speed:13.2f}rad/s  {'yes' if ok else 'NO'}")
        if ok:
            ga.write_csv(OUT / f"stride_{stride:.2f}.csv", ga.MOTOR_COLUMNS, mapped)
    # how Part 2 must play these gaits: 4.8 s per cycle, starting in the first pose (as ga_playback.py does), since
    # the foot lift is planned for the body height that pose gives
    (OUT / "cycle.json").write_text(json.dumps({"period_s": len(ga.PHASE) * ga.PERIOD, "start": "pose"}) + "\n",
                                    encoding="utf-8")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
