"""Part 1: runs the GA to make the gait, checks it, makes the plots and the Webots files."""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ga import FIRST_SETTINGS, FOLLOW_SETTINGS, LEG_ORDER, SEED, evolve_cycle, pose_fitness, search_pose
from webots_mapping import export_webots_gait


# results are saved in the results folder next to this file
RESULTS = Path(__file__).resolve().parent / "results"
# 300 frames for one cycle (phase 0 to just before 1)
PHASE = np.arange(300) / 300

# the lecturer's spider model: the legs are attached around an ellipse
BASE_YAW = np.deg2rad([45, 75, 105, 135, -135, -105, -75, -45])
COXA_PITCH = math.radians(30)
LENGTHS = (1.2, 0.7, 1.0)
ANCHORS = np.column_stack((1.5 * np.cos(BASE_YAW), np.sin(BASE_YAW), np.zeros(8)))
# standing pose and angle limits (same for every leg)
NEUTRAL = np.tile(np.deg2rad([0, -45, -55]), 8)
LOWER = np.tile(np.deg2rad([-32, -74, -89]), 8)
UPPER = np.tile(np.deg2rad([32, -12, -22]), 8)


def foot_positions(poses):
    """Foot positions of the 8 legs for each pose (forward kinematics of the lecturer's model)."""
    legs = poses.reshape(-1, 8, 3)
    yaw = BASE_YAW + legs[:, :, 0]
    femur = COXA_PITCH + legs[:, :, 1]
    tibia = femur + legs[:, :, 2]
    coxa_length, femur_length, tibia_length = LENGTHS
    # horizontal reach and height of the leg, then turned by the yaw angle
    reach = coxa_length * math.cos(COXA_PITCH) + femur_length * np.cos(femur) + tibia_length * np.cos(tibia)
    height = coxa_length * math.sin(COXA_PITCH) + femur_length * np.sin(femur) + tibia_length * np.sin(tibia)
    return ANCHORS + np.stack((reach * np.cos(yaw), reach * np.sin(yaw), height), axis=2)


def leg_joints(leg, angles):
    """The 4 points of one leg (body, end of coxa, femur, tibia) for drawing it."""
    yaw = BASE_YAW[leg] + angles[0]
    femur = COXA_PITCH + angles[1]
    pitches = (COXA_PITCH, femur, femur + angles[2])
    points = [ANCHORS[leg]]
    for length, pitch in zip(LENGTHS, pitches):
        reach = length * math.cos(pitch)
        direction = [reach * math.cos(yaw), reach * math.sin(yaw), length * math.sin(pitch)]
        points.append(points[-1] + direction)
    return np.asarray(points)


def walking_targets(neutral_feet, stride=0.44):
    # where each foot should be in each frame. duty 0.6 = on the ground 60% of the time,
    # so the two groups of legs overlap a bit. The stride sets the speed.
    height, duty = 0.20, 0.60
    targets = np.zeros((len(PHASE), 8, 3))
    stance = np.zeros((len(PHASE), 8), dtype=bool)
    for frame, phase in enumerate(PHASE):
        for leg, neutral_foot in enumerate(neutral_feet):
            # two groups of 4 legs, half a cycle apart
            leg_phase = (phase + 0.5 * (leg % 2)) % 1
            if leg_phase < duty:
                # on the ground: the foot moves backwards
                x = stride * (0.5 - leg_phase / duty)
                z = 0
                stance[frame, leg] = True
            else:
                # in the air: the foot moves forward and is lifted
                swing = (leg_phase - duty) / (1 - duty)
                x = -0.5 * stride * math.cos(math.pi * swing)
                z = height * math.sin(math.pi * swing) ** 2
            targets[frame, leg] = neutral_foot + [x, 0, z]
    return targets, stance


def compare_operators(targets, floor):
    # compare the full GA with no mutation and with no crossover.
    # each comparison uses the same seed, start and number of evaluations
    variants = (FIRST_SETTINGS, dict(FIRST_SETTINGS, mutation_rate=0),
                dict(FIRST_SETTINGS, crossover_rate=0))
    budget = FIRST_SETTINGS["population"] * (FIRST_SETTINGS["generations"] + 1)
    rows = []
    # 3 poses x 5 seeds = 15 comparisons
    for frame in (0, 75, 150):
        for seed in range(SEED + 501, SEED + 506):
            initial_scores = []
            final_scores = []
            for settings in variants:
                _, history = search_pose(
                    targets[frame], NEUTRAL, foot_positions, (LOWER, UPPER), floor,
                    settings, seed,
                )
                initial_scores.append(history[0, 0])
                final_scores.append(history[-1, 0])
            # all three should start from the same fitness
            if initial_scores.count(initial_scores[0]) != len(variants):
                raise ValueError("The operator comparisons must start with the same fitness.")
            rows.append([PHASE[frame], seed, budget, initial_scores[0]] + final_scores)
    return rows


def write_csv(filename, columns, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def check_gait(angles, feet, targets, stance, floor, history, seam_before):
    # checks on the final gait before it is saved
    foot_error = np.linalg.norm(feet - targets, axis=2)
    seam = np.degrees(np.abs(angles[-1] - angles[0])).max()          # jump from the last frame to the first
    step = np.degrees(np.abs(np.diff(angles, axis=0))).max()         # biggest jump between frames
    floor_depth = max(0.0, floor - feet[:, :, 2].min())
    plotted_feet = [leg_joints(leg, angles[75, 3 * leg:3 * leg + 3])[-1] for leg in range(8)]
    checks = {
        "300 finite 24-angle poses": angles.shape == (300, 24) and np.isfinite(angles).all(),
        "Joint limits": np.all(angles >= LOWER) and np.all(angles <= UPPER),
        "Plotted legs match the fitness model": np.allclose(plotted_feet, feet[75], atol=1e-10),
        "Foot tracking": foot_error.mean() < 0.008 and foot_error.max() < 0.04,
        "Floor clearance": floor_depth < 0.005,
        "At least four planned stance feet": np.all(stance.sum(axis=1) >= 4),
        # the refining step must not make the loop join worse
        "Cycle continuity": seam < 2 and step < 3.5 and seam <= seam_before + 1e-12,
        "Best fitness rises and elitism preserves it":
            history[-1, 0] > history[0, 0] and np.all(np.diff(history[:, 0]) >= -1e-12),
    }
    for name, passed in checks.items():
        if not passed:
            raise ValueError(f"Gait check failed: {name}")
    metrics = {
        "mean_foot_error": float(foot_error.mean()),
        "max_foot_error": float(foot_error.max()),
        "max_floor_depth": float(floor_depth),
        "min_planned_stance_legs": int(stance.sum(axis=1).min()),
        "max_step_degrees": float(max(step, seam)),
        "seam_step_degrees_before_refinement": seam_before,
        "seam_step_degrees": float(seam),
    }
    return metrics, list(checks)


def save_plots(history, comparison, angles, stance):
    # fitness over the generations of the first pose search
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(history[:, 0], label="Best")
    ax.plot(history[:, 1], label="Average")
    ax.set(xlabel="Generation", ylabel="Fitness (higher is better)",
           title="GA fitness during the initial pose search")
    ax.legend()
    fig.savefig(RESULTS / "ga_evaluation.png", dpi=150)
    plt.close(fig)

    # operator comparison (1 - fitness, so lower is better)
    final_fitness = np.asarray(comparison)[:, -3:]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(["Full GA", "No mutation", "No crossover"], (1 - final_fitness).mean(axis=0))
    ax.set(ylabel="Mean gap to ideal fitness (lower is better)",
           title="GA operator comparison across 15 matched trials")
    fig.savefig(RESULTS / "operator_comparison.png", dpi=150)
    plt.close(fig)

    # 3D picture of the spider at frame 75 (blue legs on the ground, orange in the air)
    fig = plt.figure(figsize=(8, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    frame = 75
    outline = np.linspace(0, 2 * np.pi, 100)
    ax.plot(1.5 * np.cos(outline), np.sin(outline), np.zeros(100), color="black")
    for leg, pose in enumerate(angles[frame].reshape(8, 3)):
        points = leg_joints(leg, pose)
        color = "tab:blue" if stance[frame, leg] else "tab:orange"
        ax.plot(points[:, 0], points[:, 1], points[:, 2], color=color, marker="o")
    ax.set(xlabel="X (forward)", ylabel="Y", zlabel="Z (height)", zlim=(-1, 1),
           title="Pose at frame 75, phase 0.25 (blue standing, orange swinging)")
    ax.set_box_aspect((7.7, 7, 3.2))
    fig.savefig(RESULTS / "gait_pose.png", dpi=150)
    plt.close(fig)


def save_frame_plot(angles, feet, targets, stance, floor):
    # fitness and foot error for every frame of the final gait
    fitness = np.array([pose_fitness(angles[[frame]], targets[frame], angles[frame - 1],
                                     foot_positions, floor, 0.003)[0] for frame in range(len(angles))])
    foot_error = np.linalg.norm(feet - targets, axis=2)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    top.semilogy(1 - fitness)            # log scale because all the values are close to 1
    top.set(ylabel="1 - fitness (lower is better)",
            title="Every frame of the gait: the GA's chosen pose")
    bottom.plot(foot_error.mean(axis=1), label="Mean over the 8 feet")
    bottom.plot(foot_error.max(axis=1), label="Worst foot")
    # grey = frames where L1's group is in the air
    bottom.fill_between(np.arange(len(angles)), 0, foot_error.max(), where=~stance[:, 0],
                        color="grey", alpha=0.15, label="L1's group swinging")
    bottom.set(xlabel="Frame", ylabel="Foot error (model units)")
    bottom.legend()
    fig.savefig(RESULTS / "frame_errors.png", dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    # 1. plan where the feet should go
    neutral_feet = foot_positions(np.array([NEUTRAL]))[0]
    targets, stance = walking_targets(neutral_feet)
    # 2. run the GA for all 300 frames
    print("Evolving 300 poses for the coursework model...", flush=True)
    angles, history, seam_before = evolve_cycle(
        targets, NEUTRAL, foot_positions, (LOWER, UPPER), FOLLOW_SETTINGS, FIRST_SETTINGS, SEED
    )
    feet = foot_positions(angles)
    floor = neutral_feet[0, 2]
    # 3. check the gait and compare the operators
    metrics, checks = check_gait(angles, feet, targets, stance, floor, history, seam_before)
    comparison = compare_operators(targets, floor)
    # 4. convert the foot motion to the Webots robot
    print("Mapping the gait to the Webots robot...", flush=True)
    metrics.update(export_webots_gait(PHASE, feet - neutral_feet)[1])

    # 5. save everything
    joints = [f"{leg}_{joint}" for leg in LEG_ORDER for joint in ("coxa", "femur", "tibia")]
    write_csv("gait_angles_rad.csv", ["Phase"] + joints, np.column_stack((PHASE, angles)))
    write_csv("gait_metrics.csv", metrics.keys(), [metrics.values()])
    write_csv("operator_comparison.csv",
              ["Phase", "Seed", "EvaluationsPerMethod", "InitialFitness",
               "FullGA", "NoMutation", "NoCrossover"], comparison)
    checks += ["Matched operator trials", "Webots motor limits, command speed and tracking"]
    write_csv("test_report.csv", ["Check", "Status"], [(name, "PASS") for name in checks])
    save_plots(history, comparison, angles, stance)
    save_frame_plot(angles, feet, targets, stance, floor)
    print(f"{len(checks)} checks passed. Results saved in {RESULTS}.")


if __name__ == "__main__":
    main()
