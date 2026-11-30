"""Spider-like gaits from foot paths + the per-leg IK network (option E put to work).

    cd spider_rebuild
    python -m part2_nn.ik.foot_gait                          # self-check, then sweep stride / lift / duty in Webots
    python -m part2_nn.ik.foot_gait --check                  # self-check only
    python -m part2_nn.ik.foot_gait 0.4 0.24 0.5             # one gait: stride (m), lift (m), duty
    python -m part2_nn.ik.foot_gait 0.9 0.381 0.522 -0.38 0.881 1.4 0.232   # all 7: + height, reach, spread, wave
    add --motor to use the motor-range per-leg network instead of the pose-range one

A real spider plants a foot and keeps it still on the ground while the body passes over it, then lifts it
and swings it forward; legs L1 L3 R2 R4 and L2 L4 R1 R3 take turns (alternating tetrapod). A gait made of one
sine per joint can only approximate that, so its feet slide. Here each foot's path is written down directly,
in the body frame (x forward, z up), over one 300-frame cycle:
    stance (share `duty` of the cycle): straight back along x by `stride`, at ground height
    swing  (the rest): forward again by `stride`, lifted by up to `lift`
`wave` > 0 starts each pair's step that share of a cycle after the pair behind it (a back-to-front ripple,
as in real spiders). The per-leg network turns every foot target into its leg's 3 angles, giving the
brief's 300 x 24 gait.
Writes outputs/foot_<model>_s<stride>_h<lift>_d<duty>[...]/best_gait.csv and info.json, and the sweep
table outputs/nn_ik/foot_sweep_<model>.txt.
"""
import itertools
import json
import os
import sys

import numpy as np

from part2_nn import nn
from part2_nn.ik.ik_data import MOTOR_HI, MOTOR_LO, foot_error_cm, from_per_leg, per_leg, unscale
from part2_nn.ik.kinematics import FRAMES, collision_fraction
from part2_nn.ik.train import LEG_MODEL_PATH, LEG_MOTOR_MODEL_PATH, ROOT
from part2_nn.ik.webots import CYCLES, save_gait, walk_all

GROUP_B = np.array([0, 1, 0, 1, 0, 1, 0, 1])          # L1 L2 L3 L4 R4 R3 R2 R1: L1 L3 R4 R2 step together
POSITION = np.array([0, 1, 2, 3, 3, 2, 1, 0])         # 0 = front pair .. 3 = hind pair
SWEEP = {"stride": (0.2, 0.3, 0.4), "lift": (0.06, 0.12, 0.18, 0.24), "duty": (0.5, 0.65)}
# Neutral foot positions (x, y) in the body frame: each leg's average foot over a GA gait (pi0) whose fan and
# reach walk without self-collision. Scaled by `spread` (x) and `reach` (y) below.
NEUTRAL_XY = np.array([[0.816332, 1.228262], [0.203344, 1.335619], [-0.362770, 1.287552], [-0.811695, 1.221095],
                       [-0.822265, -1.225784], [-0.369912, -1.294485], [0.203570, -1.348529], [0.824749, -1.238661]])
# Ground height in the body frame (m). At the neutral foot positions a leg reaches no lower than -0.75 (knee at
# its limit). A grid search over all legal angles found every target of a 0.4 m stride reachable within ~1 cm at
# -0.60, missing by 3 / 7 / 11 cm at -0.65 / -0.70 / -0.75.
HEIGHT = -0.60


def neutral_feet(height=HEIGHT, reach=1.0, spread=1.0):
    """Neutral foot position of each leg, x scaled by `spread` (front/hind feet further forward/back) and y by
    `reach` (feet further out), at ground height `height`: (8, 3)."""
    return np.column_stack([NEUTRAL_XY * [spread, reach], np.full(8, height)])


def foot_paths(stride, lift, duty, wave=0.0, height=HEIGHT, reach=1.0, spread=1.0, matched=True):
    """Foot targets (FRAMES, 24) in the body frame for one cycle.
    matched=True: the swing leaves and lands with the stance's backward speed (a cubic Hermite curve), so the
    foot is still over the ground at lift-off and touch-down. matched=False: a half-cosine that stops relative
    to the body, so the foot lands moving forward at body speed and skids (kept to show the difference)."""
    u = (np.arange(FRAMES)[:, None] / FRAMES + 0.5 * GROUP_B + wave * POSITION) % 1.0      # (T, 8) step phase
    stance = u < duty
    s = np.where(stance, u / duty, (u - duty) / (1 - duty))                                 # 0..1 in each part
    if matched:
        m = -stride * (1 - duty) / duty               # stance speed dx/ds, in swing time units
        swing = (-stride / 2 * (2 * s**3 - 3 * s**2 + 1) + stride / 2 * (-2 * s**3 + 3 * s**2)
                 + m * (s**3 - 2 * s**2 + s) + m * (s**3 - s**2))
    else:
        swing = -stride / 2 + stride * (1 - np.cos(np.pi * s)) / 2
    dx = np.where(stance, stride / 2 - stride * s, swing)
    dz = np.where(stance, 0.0, lift * np.sin(np.pi * s))
    feet = np.broadcast_to(neutral_feet(height, reach, spread), (FRAMES, 8, 3)).copy()
    feet[..., 0] += dx
    feet[..., 2] += dz
    return feet.reshape(FRAMES, 24)


def load_leg_model(motor=False):
    """The pose-range per-leg network (default), or the motor-range one. Every foot target here lies in the
    pose range, where the pose-range network is about 4x more precise."""
    path = LEG_MOTOR_MODEL_PATH if motor else LEG_MODEL_PATH
    model, extra = nn.load(path)
    return model, extra, os.path.basename(path)


def angles_for(feet, leg_model=None):
    """Foot targets (n, 24) -> motor angles (n, 24) through the per-leg network, clipped to the motor limits."""
    model, extra, _ = leg_model or load_leg_model()
    f, _ = per_leg(feet, np.zeros_like(feet))
    angles = from_per_leg(unscale(model.forward((f - extra["mean"]) / extra["std"]), MOTOR_LO[:3], MOTOR_HI[:3]))
    return np.clip(angles, MOTOR_LO, MOTOR_HI)


def make(stride, lift, duty, height=HEIGHT, reach=1.0, spread=1.0, wave=0.0, leg_model=None):
    """Build, check and save one gait -> (folder, info). info has the IK foot error (how far the network puts
    each foot from its target), the self-collision share and the ideal speed if no foot slipped."""
    leg_model = leg_model or load_leg_model()
    feet = foot_paths(stride, lift, duty, wave, height, reach, spread)
    angles = angles_for(feet, leg_model)
    err = foot_error_cm(angles, feet)
    info = {"stride": stride, "lift": lift, "duty": duty, "height": height, "reach": reach, "spread": spread,
            "wave": wave, "model": leg_model[2],
            "ik_foot_cm_mean": float(err.mean()), "ik_foot_cm_max": float(err.max()),
            "self_collision": float(collision_fraction(angles)),
            "ideal_m_per_cycle": stride / duty}
    tag = "motor" if leg_model[2] == os.path.basename(LEG_MOTOR_MODEL_PATH) else "pose"
    run = f"foot_{tag}_s{stride:.2f}_h{lift:.2f}_d{duty:.2f}"
    if (height, reach, spread, wave) != (HEIGHT, 1.0, 1.0, 0.0):
        run += f"_z{height:.2f}_r{reach:.2f}_p{spread:.2f}_w{wave:.2f}"
    folder = save_gait(run, angles)
    with open(os.path.join(folder, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return folder, info


def main():
    """Build the gaits named on the command line (or the whole SWEEP), walk each in Webots, print/save the table."""
    args = [a for a in sys.argv[1:] if a != "--motor"]
    leg_model = load_leg_model(motor="--motor" in sys.argv)
    if args:
        v = list(map(float, args))
        made = [make(*v[:3], *v[3:6], wave=v[6] if len(v) > 6 else 0.0, leg_model=leg_model)]
    else:
        made = [make(s, h, d, leg_model=leg_model)
                for s, h, d in itertools.product(SWEEP["stride"], SWEEP["lift"], SWEEP["duty"])]
    by_folder = walk_all(f for f, _ in made)
    walked = [by_folder[f] for f, _ in made]
    lines = [f"Spider foot-path gaits through the per-leg network ({leg_model[2]}), {CYCLES} cycles in Webots",
             "ideal = stride / duty per cycle (no slipping); slide = all 8 feet's sliding on the floor", "",
             f"{'run':50s} {'IK err':>7s} {'coll':>5s} {'ideal':>6s} {'forward':>8s} {'slide':>6s} "
             f"{'heading':>8s} {'pitch':>6s} fell"]
    for (folder, info), w in zip(made, walked):
        result = ("  walk failed" if w is None else
                  f"{w['forward']:7.2f}m {w.get('slide', np.nan):5.2f}m {w['heading_deg']:+7.1f}d "
                  f"{w.get('pitch', np.nan):6.3f} {w.get('fell', np.nan):4.0f}")
        lines.append(f"{os.path.basename(folder):50s} {info['ik_foot_cm_mean']:5.2f}cm {info['self_collision']:5.2f} "
                     f"{info['ideal_m_per_cycle'] * CYCLES:5.2f}m {result}")
    text = "\n".join(lines)
    if len(made) > 1:
        out = os.path.join(ROOT, "outputs", "nn_ik")
        os.makedirs(out, exist_ok=True)
        tag = "motor" if "--motor" in sys.argv else "pose"
        with open(os.path.join(out, f"foot_sweep_{tag}.txt"), "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    feet = foot_paths(0.3, 0.1, 0.6)
    for matched, worst in ((True, 0.15), (False, None)):                     # one-frame differences, L1
        x = foot_paths(0.3, 0.1, 0.6, matched=matched).reshape(FRAMES, 8, 3)[:, 0, 0]
        v = x[1] - x[0]                                                       # stance speed (stance from frame 0)
        gaps = [abs((x[0] - x[-1]) - v) / abs(v), abs((x[181] - x[180]) - v) / abs(v)]  # touch-down, lift-off
        assert max(gaps) < worst if matched else min(gaps) > 0.8, (matched, gaps)   # matched lands at stance speed
    stance = feet.reshape(FRAMES, 8, 3)[..., 2] == neutral_feet()[:, 2]
    assert np.allclose(stance.mean(0), 0.6, atol=1 / FRAMES)                  # each foot is down 60% of the time
    assert (stance[:, [0, 2, 4, 6]].all(1) | ~stance[:, [0, 2, 4, 6]].any(1)).all()  # a tetrapod moves as one
    xs = feet.reshape(FRAMES, 8, 3)[..., 0]
    assert np.allclose(np.ptp(np.where(stance, xs, np.nan)[:, 0][stance[:, 0]]), 0.3, atol=0.002)  # stance = stride
    assert np.ptp(xs, axis=0).max() <= 0.3 * 1.1          # the matched swing overshoots back only a little
    print("foot_gait self-check passed")
    args = [a for a in sys.argv[1:] if a != "--motor"]
    if args != ["--check"]:
        main()
