"""Converts the foot motion from the lecturer's model to the Webots robot."""

import json
from pathlib import Path

import numpy as np

from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, LEG_ORDER, SEED, evolve_cycle


# the playback files go in the Webots controller folder
CONTROLLER = Path(__file__).resolve().parent / "Webots GA" / "controllers" / "ga_playback"
# +1 for left legs, -1 for right legs, and the x position of each hip
SIDE = np.array([1, 1, 1, 1, -1, -1, -1, -1])
HIP_X = np.array([0.4875, 0.1625, -0.1625, -0.4875, -0.4875, -0.1625, 0.1625, 0.4875])
# 1 unit in the lecturer's model = 0.42 m on the robot. Each frame is 16 ms (two 8 ms physics steps)
METRES_PER_MODEL_UNIT = 0.42
FRAME_SECONDS = 0.016
MOTOR_SPEED_LIMIT = 1.9
# motor names in the Webots robot
MOTORS = [f"{leg}_{joint}_joint" for leg in LEG_ORDER for joint in ("hip", "thigh", "knee")]


def foot_positions(poses):
    """Forward kinematics of the Webots robot (from SpiderOctopod.proto)."""
    hip, thigh, knee = poses.reshape(-1, 8, 3).transpose(2, 0, 1)
    # position of the foot in the leg's own plane, then the 45 degree roll of the leg mount
    roll = SIDE * 0.785400
    y0 = SIDE * (0.5 + 0.6 * np.cos(thigh)) + 0.7 * np.sin(thigh + knee)
    z0 = SIDE * 0.6 * np.sin(thigh) - 0.7 * np.cos(thigh + knee)
    y = y0 * np.cos(roll) - z0 * np.sin(roll)
    z = y0 * np.sin(roll) + z0 * np.cos(roll)

    # the hip turns around a tilted axis, so rotate the foot around it (Rodrigues' formula)
    axis_length = np.hypot(0.707108, 0.707105)
    axis_y = -SIDE * 0.707108 / axis_length
    axis_z = 0.707105 / axis_length
    sine = np.sin(hip)
    cosine = np.cos(hip)
    projection = (y * axis_y + z * axis_z) * (1 - cosine)
    # then add the position of the hip on the body
    return np.stack((
        HIP_X + sine * (axis_y * z - axis_z * y),
        0.20 * SIDE + y * cosine + projection * axis_y,
        z * cosine + projection * axis_z,
    ), axis=2)


def export_webots_gait(phase, foot_displacements, folder=CONTROLLER):
    # returns the motor angles and some checks. folder=None means don't write the files
    # standing pose and motor limits of the robot (left and right are mirrored)
    neutral = np.column_stack((np.zeros(8), -1.07 * SIDE, 0.58 * SIDE)).ravel()
    lower = np.tile([-1.5708, -1.5708, -2.0], 8)
    upper = np.tile([1.5708, 1.5708, 1.0], 8)
    neutral_feet = foot_positions(np.array([neutral]))[0]
    # the two robots have different legs, so we copy how far each foot moves from its
    # standing position, and then use the GA again to find the robot's angles
    targets = neutral_feet + METRES_PER_MODEL_UNIT * foot_displacements

    # same GA, with smaller mutations because the frames are close together
    follow = dict(FOLLOW_SETTINGS, generations=110, mutation_size=0.0035, start_spread=0.006)
    first = dict(FIRST_SETTINGS, mutation_size=0.012)
    angles, _, _ = evolve_cycle(
        targets, neutral, foot_positions, (lower, upper), follow, first, SEED + 1000
    )

    # check the foot error (m) and the fastest joint speed (rad/s), including the loop back to frame 0
    feet = foot_positions(angles)
    tracking_error = np.linalg.norm(feet - targets, axis=2)
    max_step = max(np.abs(np.diff(angles, axis=0)).max(), np.abs(angles[-1] - angles[0]).max())
    max_speed = max_step / FRAME_SECONDS
    if not np.isfinite(angles).all() or np.any(angles < lower) or np.any(angles > upper):
        raise ValueError("Webots motor angles must be finite and within the robot's limits.")
    if tracking_error.max() >= 0.025 or max_speed >= MOTOR_SPEED_LIMIT:
        raise ValueError(f"The Webots gait exceeds the tracking or motor speed limit (worst foot error "
                         f"{tracking_error.max():.4f} m, limit 0.025; peak speed {max_speed:.2f} rad/s, "
                         f"limit {MOTOR_SPEED_LIMIT}).")

    if folder is not None:
        # save the motor angles (phase + 24 angles per row) for the playback controller
        np.savetxt(folder / "gait_webots_rad.csv", np.column_stack((phase, angles)),
                   fmt="%.17g", delimiter=",", header=",".join(["Phase"] + MOTORS), comments="")
        # starting body height: from the lowest foot in frame 0, plus 14 mm so it drops onto the floor
        metadata = {
            "sample_seconds": FRAME_SECONDS,
            "initial_body_height_m": float(-feet[0, :, 2].min() + 0.014),
        }
        (folder / "retarget_metrics.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    return angles, {
        "webots_max_foot_error_m": float(tracking_error.max()),
        "max_motor_speed_rad_s": float(max_speed),
    }
