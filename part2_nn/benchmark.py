"""Compares the network's gaits with the GA's gaits (run after train_speed).

Run from the repo folder:  python -m part2_nn.benchmark

For every GA gait we ask the network for a gait at the same speed and compare them in two ways:
1. Feet: how far the network's feet are from the GA's feet in every frame (in cm), using the
   forward kinematics. This is similar to how the GA scores its own poses.
2. Physics: both gaits are walked 4 cycles in Webots (self-collision on) and we compare distance,
   foot sliding, tilt, heading and whether all 8 legs step. If a walk falls over it is marked FELL
   and not counted in the averages.
Then we also ask the network for speeds halfway between the GA's gaits, where the GA has no gait.
Results are saved to outputs/nn_speed/benchmark.txt.
"""
import os

import numpy as np

from part2_nn import nn
from part2_nn.kinematics import forward_kinematics
from part2_nn.webots import CYCLES, save_gait, walk_all
from part2_nn.predict import gait_for_speed, write_gait
from part2_nn.speed_data import RUNS, load_frames
from part2_nn.train_speed import MODEL_PATH, OUT


def foot_error_cm(net, ga):
    """Mean and worst distance between the network's feet and the GA's feet, in cm."""
    d = np.linalg.norm(forward_kinematics(net)[..., 3, :] - forward_kinematics(ga)[..., 3, :], axis=-1)
    return 100 * d.mean(), 100 * d.max()


def main():
    """Walk every GA gait and the network's version of it, then the in-between speeds, and write the table."""
    _, extra = nn.load(MODEL_PATH)
    trained, held_out = set(map(str, extra["train_runs"])), str(extra["held_out"])
    if trained | {held_out} != set(RUNS):                 # model was trained on different gaits
        raise SystemExit("the model was trained on different GA gaits than data/ga_gaits/speeds.json lists: "
                         "run python -m part2_nn.train_speed first")
    order = sorted(RUNS, key=RUNS.get)
    pairs = [(run, RUNS[run], save_gait("ga_" + run, load_frames(run)), write_gait(RUNS[run])) for run in order]
    v = [RUNS[r] for r in order]
    between = [(a + b) / 2 for a, b in zip(v, v[1:])]     # speeds halfway between the GA's gaits
    extra_runs = [(s, write_gait(s)) for s in between]
    walked = walk_all([f for _, _, ga, net in pairs for f in (ga, net)] + [f for _, f in extra_runs])

    def cols(m):
        """Format one walk's results as table columns."""
        if m is None:
            return f"{'walk failed':>38s}"
        return (f"{m['forward']:6.2f}m {m.get('slide', np.nan):6.2f}m {np.degrees(m.get('pitch', np.nan)):5.1f}d "
                f"{m['heading_deg']:+6.1f}d {8 - m.get('idle_legs', np.nan):3.0f}/8" + (" FELL" if m.get("fell") else ""))

    head = f"{'forward':>7s} {'slide':>7s} {'tilt':>6s} {'heading':>7s} {'legs':>4s}"
    lines = [f"Speed network vs the GA's gaits: feet (a foot-position measure like the GA's), then {CYCLES} cycles "
             "in Webots (self-collision on)", "",
             f"{'GA gait':20s} {'speed':>6s}   {'feet vs GA (cm)':>15s}   GA: {head}   network: {head}   {'net/GA':>6s}"]
    ratios, feet = [], []
    test_feet = test_ratio = None
    for run, speed, ga, net in pairs:
        g, n = walked[ga], walked[net]
        feet.append(foot_error_cm(gait_for_speed(speed), load_frames(run)))
        if run == held_out:
            test_feet = feet[-1][0]
        ok = g is not None and n is not None and g["forward"] > 0 and not g.get("fell") and not n.get("fell")
        if ok:
            ratios.append(n["forward"] / g["forward"])
            if run == held_out:
                test_ratio = ratios[-1]
        mark = "  <- test speed, never trained on" if run == held_out else ""
        lines.append(f"{run:20s} {speed:6.3f}   {feet[-1][0]:6.2f} (max {feet[-1][1]:4.1f})   {cols(g)}   {cols(n)}   "
                     f"{f'{ratios[-1]:6.0%}' if ok else '     -'}{mark}")
    lines += ["", f"feet: network within {np.mean([f[0] for f in feet]):.2f} cm of the GA's feet on average "
                  f"(worst {max(f[1] for f in feet):.1f} cm) over {len(feet)} gaits "
                  f"({len(feet) - 1} trained on; test speed {test_feet:.2f} cm)"]
    if ratios:
        lines += [f"physics: network distance / GA distance: mean {np.mean(ratios):.0%}, "
                  f"range {min(ratios):.0%}-{max(ratios):.0%} over {len(ratios)} gaits"
                  + (f"; test speed {test_ratio:.0%}" if test_ratio is not None else "")]
    lines += ["", "Halfway between neighbouring GA speeds, where the GA has no gait (requested -> walked, m per cycle):"]
    for s, f in extra_runs:
        m = walked[f]
        walked_s = (f"{m['forward'] / CYCLES:.3f}  ({m['forward'] / CYCLES / s - 1:+.0%})"
                    if m and not m.get("fell") else "-")
        lines.append(f"  {s:.3f} -> {walked_s:16s}   {cols(m)}")
    text = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "benchmark.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
