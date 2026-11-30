"""Generate a gait from the trained speed network (option A) at any speed.

    cd spider_rebuild
    python -m part2_nn.predict                    # the held-out test speed -> outputs/nn_speed_<speed>/
    python -m part2_nn.predict 0.12 0.24 0.30 0.45

This is the network as the controller: give it a speed, it gives every joint angle of one cycle (one forward
pass per frame: input [sin phase, cos phase, normalised speed] -> 24 angles). It writes the same
best_gait.csv format as the GA (header of motor names, 300 rows of motor angles), so the network's gaits are
walked exactly like the GA's: python -m part2_nn.benchmark compares them in Webots, and the Webots
gait_player plays one (webots/worlds/spider.wbt, controllerArgs ["nn_speed_0.300"]).
"""
import json
import os
import sys

from part2_nn import nn
from part2_nn.ik.kinematics import FRAMES, MOTOR_HI, MOTOR_LO
from part2_nn.ik.webots import save_gait
from part2_nn.speed_data import HELD_OUT, ROOT, RUNS, inputs, unscale
from part2_nn.train_speed import MODEL_PATH


def gait_for_speed(speed, model_path=MODEL_PATH):
    """Speed in metres per cycle -> (300, 24) motor angles from the saved network. Warns when the speed lies
    outside the training speeds: there the network extrapolates and its gait is a guess."""
    model, extra = nn.load(model_path)
    if "speed_min" in extra and not float(extra["speed_min"]) <= speed <= float(extra["speed_max"]):
        print(f"warning: {speed:.3f} m/cycle is outside the training speeds "
              f"{float(extra['speed_min']):.3f}-{float(extra['speed_max']):.3f}: the network extrapolates", flush=True)
    x = inputs(speed, float(extra["speed_mean"]), float(extra["speed_std"]))
    return unscale(model.forward(x))


def write_gait(speed, model_path=MODEL_PATH):
    """Generate the gait for `speed` (m per cycle) and save it as outputs/nn_speed_<speed>/best_gait.csv in the
    GA's format, checked to be 300 x 24 legal motor angles -> the folder (what webots.walk takes)."""
    frames = gait_for_speed(speed, model_path)
    if frames.shape != (FRAMES, 24) or (frames < MOTOR_LO).any() or (frames > MOTOR_HI).any():
        raise ValueError(f"network gait for {speed} is not {FRAMES} x 24 legal motor angles")
    out = save_gait(f"nn_speed_{speed:.3f}", frames)
    with open(os.path.join(out, "nn_info.json"), "w") as f:
        json.dump({"source": "part2_nn speed network", "model": os.path.relpath(model_path, ROOT),
                   "requested_speed_m_per_cycle": speed}, f, indent=1)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:] or [str(RUNS[HELD_OUT])]:
        print(write_gait(float(arg)))
