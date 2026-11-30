"""Real-gait test: can the IK networks rebuild the groupmate's GA gaits? (run after part2_nn.ik.train)

    cd spider_rebuild
    python -m part2_nn.ik.gait_test            # offline: foot error on every GA gait
    python -m part2_nn.ik.gait_test --walk     # also walk each original and rebuilt gait in Webots (webots.py)

The networks are trained and tested on random poses, which is not what the robot is asked to do. Here each
GA gait in data/ga_gaits/ (Part 1, 300 frames x 24 motor angles) is turned into foot positions with the
forward kinematics, fed through every trained IK network, and the predicted angles are scored:
  1. offline: how far each foot lands from where the GA put it (cm), and the angle RMSE against the GA's angles;
  2. with --walk: the rebuilt gait is walked 4 cycles in Webots next to the original, so we see how much of
     the GA's distance survives the network's error.
This is the brief's "comparison of predicted outputs with expected or target configurations".
Rebuilt gaits are saved as outputs/ik_<network>_<gait>/best_gait.csv; writes outputs/nn_ik/gait_test.txt.
"""
import glob
import os
import sys

import numpy as np

from part2_nn import nn
from part2_nn.ik.ik_data import (MOTOR_HI, MOTOR_LO, SIGN, feet_of, foot_error_cm, from_per_leg, per_leg,
                                 unscale)
from part2_nn.ik.kinematics import FRAMES, POSE_HI, POSE_LO
from part2_nn.ik.train import LEG_MODEL_PATH, LEG_MOTOR_MODEL_PATH, MODEL_PATH, OUT, ROOT
from part2_nn.ik.webots import CYCLES, save_gait, walk_all

GA_GAITS = os.path.join(ROOT, "data", "ga_gaits")


def predict(feet):
    """Foot positions (n, 24) -> {"body", "leg"[, "leg_motor"]: (n, 24) motor angles} for every trained model
    (leg_motor: the per-leg network trained on the full motor range, if train.py --leg-motor has been run)."""
    model, extra = nn.load(MODEL_PATH)
    out = {"body": unscale(model.forward((feet - extra["mean"]) / extra["std"]))}
    f, _ = per_leg(feet, np.zeros_like(feet))
    for name, path in (("leg", LEG_MODEL_PATH), ("leg_motor", LEG_MOTOR_MODEL_PATH)):
        if os.path.exists(path):
            leg_model, leg_extra = nn.load(path)
            out[name] = from_per_leg(unscale(leg_model.forward((f - leg_extra["mean"]) / leg_extra["std"]),
                                             MOTOR_LO[:3], MOTOR_HI[:3]))
    return out


def outside_training_box(angles):
    """True where an angle lies outside the ranges the training poses were drawn from (ik_data.py)."""
    a = angles * SIGN
    return (a < np.tile(POSE_LO[:3], 8) - 1e-9) | (a > np.tile(POSE_HI[:3], 8) + 1e-9)


def main():
    """Rebuild every GA gait through every trained IK network, score it, optionally walk it; write gait_test.txt."""
    walking = "--walk" in sys.argv
    files = sorted(glob.glob(os.path.join(GA_GAITS, "*.csv")))
    if not files:
        raise SystemExit(f"no GA gaits in {GA_GAITS}")
    rows, folders = [], {}
    for path in files:
        g = os.path.splitext(os.path.basename(path))[0]
        frames = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig")
        if frames.shape != (FRAMES, 24):
            raise SystemExit(f"{path}: expected {FRAMES} rows x 24 angles, got {frames.shape}")
        feet = feet_of(frames)
        outside = outside_training_box(frames)
        frame_out = outside.reshape(-1, 8, 3).any(-1)                     # (300, 8): leg has an angle outside
        if walking:                                                       # the original, to compare distances
            folders[g] = save_gait("ga_" + g, frames)
        for net, pred in predict(feet).items():
            err = foot_error_cm(pred, feet)                               # (300, 8)
            ang = np.degrees(pred - frames)
            rows.append({"gait": g, "net": net, "foot_cm": err.mean(), "foot_cm_p95": np.percentile(err, 95),
                         "foot_cm_in": err[~frame_out].mean(),
                         "foot_cm_out": err[frame_out].mean() if frame_out.any() else np.nan,
                         "angle_rmse": np.sqrt(np.mean(ang ** 2)), "outside": outside.mean()})
            folders[f"ik_{net}_{g}"] = save_gait(f"ik_{net}_{g}", pred)

    walked = {}
    if walking:
        by_folder = walk_all(folders.values())
        walked = {name: by_folder[f] for name, f in folders.items()}

    lines = [f"IK networks on the GA gaits in data/ga_gaits ({len(files)} gaits, {FRAMES} frames x 8 feet each)"
             + (f", walked {CYCLES} cycles in Webots" if walking else ""), "",
             f"{'gait':20s} {'network':10s} {'foot err':>9s} {'95%':>6s} {'in box':>7s} {'out box':>8s} "
             f"{'angle RMSE':>10s}" + (f"   {'forward':>8s} {'GA':>6s} {'kept':>5s} {'heading':>8s} fell" if walking else "")]
    for r in rows:
        line = (f"{r['gait']:20s} {r['net']:10s} {r['foot_cm']:7.2f}cm {r['foot_cm_p95']:6.2f} "
                f"{r['foot_cm_in']:7.2f} {r['foot_cm_out']:8.2f} {r['angle_rmse']:8.2f}deg")
        if walking:
            w, ga = walked[f"ik_{r['net']}_{r['gait']}"], walked[r["gait"]]
            if w is None or ga is None or ga["forward"] <= 0:              # a walk failed: no distance to compare
                line += "   walk failed or GA gait did not move"
            else:
                r.update(forward=w["forward"], ga_forward=ga["forward"])
                line += (f"   {w['forward']:7.2f}m {ga['forward']:5.2f}m {w['forward'] / ga['forward']:5.0%} "
                         f"{w['heading_deg']:+7.1f}d {w.get('fell', np.nan):4.0f}")
        lines.append(line)
    lines += ["", "in box / out box: mean foot error on legs whose angles all lie inside / partly outside "
              "the POSE ranges the body and leg networks' training poses were drawn from (part2_nn/ik/ik_data.py). "
              "leg_motor was trained on the wider motor range, so its 'out box' legs were inside its own training data.",
              "share of GA angles outside those ranges: "
              + ", ".join(f"{g} {next(r['outside'] for r in rows if r['gait'] == g):.0%}"
                          for g in dict.fromkeys(r["gait"] for r in rows))]
    for net in dict.fromkeys(r["net"] for r in rows):
        sel = [r for r in rows if r["net"] == net]
        kept = [r["forward"] / r["ga_forward"] for r in sel if "forward" in r]
        lines.append(f"{net:9s} mean over gaits: foot error {np.mean([r['foot_cm'] for r in sel]):.2f} cm"
                     + (f", distance kept {np.mean(kept):.0%}" if kept else ""))
    text = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "gait_test.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
