"""Uses the trained network to make a gait at any speed.

Run from the repo folder:
    python -m part2_nn.predict                    # gait for the test speed -> outputs/nn_speed_<speed>/
    python -m part2_nn.predict 0.18 0.24 0.30     # gaits for these speeds (m per cycle)

The network gets [sin phase, cos phase, speed] for each of the 300 frames and gives back the
24 angles. The gait is saved as best_gait.csv in the same format as the GA's gaits, so it can be
played in Webots the same way (webots/worlds/spider.wbt with
controllerArgs ["nn_speed_0.300" "4.8" "start=pose"]).
"""
import json
import os
import sys

import numpy as np

from part2_nn import nn
from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO
from part2_nn.webots import GA_PERIOD_S, save_gait

MAX_JOINT_SPEED = 1.9       # rad/s, same limit as the GA (the motors can do 2.0)
from part2_nn.speed_data import HELD_OUT, ROOT, RUNS, inputs, unscale
from part2_nn.train_speed import MODEL_PATH


def gait_for_speed(speed, model_path=MODEL_PATH):
    """Get the 300 x 24 angles for a speed from the saved network.
    Prints a warning if the speed is outside the training speeds."""
    model, extra = nn.load(model_path)
    if "speed_min" in extra and not float(extra["speed_min"]) <= speed <= float(extra["speed_max"]):
        print(f"warning: {speed:.3f} m/cycle is outside the training speeds "
              f"{float(extra['speed_min']):.3f}-{float(extra['speed_max']):.3f}: the network extrapolates", flush=True)
    x = inputs(speed, float(extra["speed_mean"]), float(extra["speed_std"]))
    return unscale(model.forward(x))


def write_gait(speed, model_path=MODEL_PATH):
    """Make the gait for a speed, check it, and save it to outputs/nn_speed_<speed>/."""
    frames = gait_for_speed(speed, model_path)
    if frames.shape != (FRAMES, 24) or (frames < MOTOR_LO).any() or (frames > MOTOR_HI).any():
        raise ValueError(f"network gait for {speed} is not {FRAMES} x 24 legal motor angles")
    rate = np.abs(np.roll(frames, -1, axis=0) - frames).max() * FRAMES / GA_PERIOD_S   # fastest joint speed
    if rate >= MAX_JOINT_SPEED:
        print(f"warning: network gait for {speed:.3f} moves a joint at {rate:.2f} rad/s, at or above the GA's "
              f"{MAX_JOINT_SPEED} rad/s limit", flush=True)
    out = save_gait(f"nn_speed_{speed:.3f}", frames)
    with open(os.path.join(out, "nn_info.json"), "w") as f:
        json.dump({"source": "part2_nn speed network", "model": os.path.relpath(model_path, ROOT),
                   "requested_speed_m_per_cycle": speed}, f, indent=1)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:] or [str(RUNS[HELD_OUT])]:
        print(write_gait(float(arg)))
