"""Benchmark the network-controlled gaits against the raw GA gaits, in Webots (run after train_speed).

    cd spider_rebuild
    python -m part2_nn.benchmark

The module brief asks for "benchmarking the NN-controlled gait against the raw GA-generated baseline".
For every GA gait in data/ga_gaits/ the speed network is asked for a gait at that gait's measured speed;
both are walked 4 cycles in Webots (self-collision on) and compared: distance, foot sliding, body tilt,
heading change, and whether all 8 legs step. The test speed (never trained on) is marked.
Then it asks the network for the speed halfway between each pair of neighbouring GA gaits, where the GA has
no gait at all: this is what the network adds over the GA's fixed set of gaits.
Writes outputs/nn_speed/benchmark.txt; the network gaits are in outputs/nn_speed_<speed>/.
"""
import os

import numpy as np

from part2_nn import nn
from part2_nn.ik.webots import CYCLES, save_gait, walk_all
from part2_nn.predict import write_gait
from part2_nn.speed_data import RUNS, load_frames
from part2_nn.train_speed import MODEL_PATH, OUT


def main():
    """Walk every GA gait and the network's gait at the same speed, then the in-between speeds; write benchmark.txt."""
    _, extra = nn.load(MODEL_PATH)
    trained, held_out = set(map(str, extra["train_runs"])), str(extra["held_out"])
    if trained | {held_out} != set(RUNS):                 # the gaits changed since the model was trained
        raise SystemExit("the model was trained on different GA gaits than data/ga_gaits/speeds.json lists: "
                         "run python -m part2_nn.train_speed first")
    order = sorted(RUNS, key=RUNS.get)
    pairs = [(run, RUNS[run], save_gait("ga_" + run, load_frames(run)), write_gait(RUNS[run])) for run in order]
    v = [RUNS[r] for r in order]
    between = [(a + b) / 2 for a, b in zip(v, v[1:])]     # halfway between neighbours: never on a GA speed
    extra_runs = [(s, write_gait(s)) for s in between]
    walked = walk_all([f for _, _, ga, net in pairs for f in (ga, net)] + [f for _, f in extra_runs])

    def cols(m):
        """One walk's distance, sliding, mean tilt, heading change and legs stepping, as table columns."""
        if m is None:
            return f"{'walk failed':>38s}"
        return (f"{m['forward']:6.2f}m {m.get('slide', np.nan):6.2f}m {np.degrees(m.get('pitch', np.nan)):5.1f}d "
                f"{m['heading_deg']:+6.1f}d {8 - m.get('idle_legs', np.nan):3.0f}/8")

    head = f"{'forward':>7s} {'slide':>7s} {'tilt':>6s} {'heading':>7s} {'legs':>4s}"
    lines = [f"Speed network vs the GA's gaits, {CYCLES} cycles in Webots (self-collision on)", "",
             f"{'GA gait':20s} {'speed':>6s}   GA: {head}   network: {head}   {'net/GA':>6s}"]
    ratios = []
    for run, speed, ga, net in pairs:
        g, n = walked[ga], walked[net]
        ok = g is not None and n is not None and g["forward"] > 0
        if ok:
            ratios.append(n["forward"] / g["forward"])
        mark = "  <- test speed, never trained on" if run == held_out else ""
        lines.append(f"{run:20s} {speed:6.3f}   {cols(g)}   {cols(n)}   "
                     f"{f'{ratios[-1]:6.0%}' if ok else '     -'}{mark}")
    if ratios:
        lines += ["", f"network distance / GA distance: mean {np.mean(ratios):.0%}, "
                      f"range {min(ratios):.0%}-{max(ratios):.0%} over {len(ratios)} gaits"]
    lines += ["", "Halfway between neighbouring GA speeds, where the GA has no gait (requested -> walked, m per cycle):"]
    for s, f in extra_runs:
        m = walked[f]
        walked_s = f"{m['forward'] / CYCLES:.3f}  ({m['forward'] / CYCLES / s - 1:+.0%})" if m else "-"
        lines.append(f"  {s:.3f} -> {walked_s:16s}   {cols(m)}")
    text = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "benchmark.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
