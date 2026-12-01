"""Genetic algorithm that finds the 24 joint angles (3 per leg) for one pose."""

import numpy as np


# a chromosome is 24 angles, 3 for each leg in this order
LEG_ORDER = ("L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1")
# fixed seed so the results are the same every run
SEED = 33174

# settings for the frames after the first one. They start close to the last pose so a
# smaller search is enough. The first frame starts from standing so it gets a bigger search.
FOLLOW_SETTINGS = {
    "population": 89,
    "generations": 95,
    "crossover_rate": 0.65,      # the lecture said 60-70% is typical
    "mutation_rate": 0.08,       # chance of each angle being mutated (about 2 per child)
    "mutation_size": 0.006,      # biggest mutation, as a fraction of the joint's range
    "start_spread": 0.008,       # how far the starting candidates are spread around the last pose
}
FIRST_SETTINGS = dict(
    FOLLOW_SETTINGS, population=121, generations=260, mutation_size=0.024, start_spread=0.075
)


def pose_fitness(poses, target, previous_pose, foot_positions, floor, continuity_weight):
    """Fitness of each candidate pose (higher is better, 1 is perfect)."""
    # poses is (candidates, 24), feet is (candidates, 8, 3)
    feet = foot_positions(poses)
    foot_error = feet - target
    # squared distance of each foot from its target, averaged over the 8 feet
    tracking_error = np.mean(np.sum(foot_error ** 2, axis=2), axis=1)
    # penalty for feet going below the floor
    below_floor = np.maximum(floor - feet[:, :, 2], 0)
    floor_error = np.mean(below_floor ** 2, axis=1)
    # small penalty for changing the angles a lot from the last pose (smoother motion)
    joint_change = np.mean((poses - previous_pose) ** 2, axis=1)
    total_error = tracking_error + 5 * floor_error + continuity_weight * joint_change
    # turn the error into a fitness between 0 and 1
    return 1 / (1 + total_error)


def next_population(population, fitness, best, limits, settings, rng):
    """Make the next generation: selection, crossover, mutation and elitism."""
    lower, upper = limits
    count, joint_count = population.shape
    parent_count = 2 * (count // 2)
    first_choices = rng.integers(count, size=parent_count)
    second_choices = rng.integers(count - 1, size=parent_count)
    children = np.empty((parent_count, joint_count))

    # tournament selection with 2 candidates
    for child, (first, second) in enumerate(zip(first_choices, second_choices)):
        if second >= first:      # makes sure the two candidates are different
            second += 1
        winner = first if fitness[first] >= fitness[second] else second
        children[child] = population[winner]

    # single point crossover, only cutting between legs (every 3 angles)
    # so a leg's 3 angles always come from the same parent
    pair_count = parent_count // 2
    cuts = 3 * rng.integers(1, joint_count // 3, size=pair_count)
    crossing = rng.random(pair_count) < settings["crossover_rate"]
    for pair, cut in enumerate(cuts):
        if crossing[pair]:
            first = 2 * pair
            second = first + 1
            first_tail = children[first, cut:].copy()
            children[first, cut:] = children[second, cut:]
            children[second, cut:] = first_tail

    # mutation: some angles get a small random change (scaled by the joint's range)
    children = children[:count - 1]      # leave one space for the elite
    mutate = rng.random(children.shape) < settings["mutation_rate"]
    changes = rng.uniform(-1, 1, children.shape) * settings["mutation_size"] * (upper - lower)
    for child, joint in np.argwhere(mutate):
        children[child, joint] += changes[child, joint]
    children = np.clip(children, lower, upper)
    # elitism: keep the best one unchanged
    return np.vstack((population[best], children))


def search_pose(target, previous_pose, foot_positions, limits, floor, settings, seed,
                *, existing_pose=None, continuity_weight=0.003):
    # runs the GA for one pose: finds the angles that put the feet on the target
    lower, upper = limits
    rng = np.random.default_rng(seed)
    count = settings["population"]
    population = rng.uniform(lower, upper, size=(count, len(lower)))

    # 80% of the starting population is near the last pose because the feet only move a
    # little each frame, the other 20% are random
    nearby = int(0.8 * count)
    offsets = rng.uniform(-1, 1, size=(nearby, len(lower)))
    population[:nearby] = previous_pose + offsets * settings["start_spread"] * (upper - lower)
    population[0] = previous_pose
    if existing_pose is not None:        # used when refining the end of the cycle
        population[1] = existing_pose
    population = np.clip(population, lower, upper)

    # keep the best and mean fitness of every generation for the plot
    history = []
    generations = settings["generations"]
    for generation in range(generations + 1):
        fitness = pose_fitness(poses=population, target=target, previous_pose=previous_pose,
                               foot_positions=foot_positions, floor=floor,
                               continuity_weight=continuity_weight)
        best = int(np.argmax(fitness))
        history.append([fitness[best], fitness.mean()])
        if generation == generations:
            return population[best].copy(), np.asarray(history)
        population = next_population(population, fitness, best, limits, settings, rng)


def refine_cycle_join(angles, targets, foot_positions, limits, floor, settings, seed):
    """Improve the last and first frames so the loop joins up smoothly."""
    # frame 299 goes back to frame 0 when the gait loops, so we search those two poses
    # again (twice each, because changing one affects the other)
    local = dict(settings, generations=110, start_spread=0.005,
                 mutation_size=0.65 * settings["mutation_size"])
    last = len(angles) - 1
    for attempt, frame in enumerate((last, 0, last, 0)):
        before = angles[frame - 1]
        after = angles[0 if frame == last else frame + 1]
        other_end = before if frame == 0 else after
        # aim for the average of the two neighbours, with a bigger smoothness weight
        anchor = (before + after) / 2
        current = angles[frame]
        candidate, _ = search_pose(
            targets[frame], anchor, foot_positions, limits, floor, local,
            seed + 2001 + attempt, existing_pose=current, continuity_weight=0.06,
        )
        old_score, new_score = pose_fitness(
            np.array([current, candidate]), targets[frame], anchor, foot_positions, floor, 0.06
        )
        # only keep the new pose if the fitness is at least as good, the biggest jump to a
        # neighbour gets smaller, and the jump across the loop doesn't get worse
        old_seam = np.max(np.abs(current - other_end))
        new_seam = np.max(np.abs(candidate - other_end))
        old_jump = max(np.max(np.abs(current - before)), np.max(np.abs(current - after)))
        new_jump = max(np.max(np.abs(candidate - before)), np.max(np.abs(candidate - after)))
        if new_score >= old_score and new_jump < old_jump and new_seam <= old_seam:
            angles[frame] = candidate


def evolve_cycle(targets, neutral, foot_positions, limits, follow, first, seed):
    # the floor is the height of the feet in the standing pose
    floor = foot_positions(np.array([neutral]))[0, 0, 2]
    # first solve the frame before frame 0 (the last frame) starting from standing
    previous_pose, history = search_pose(
        targets[-1], neutral, foot_positions, limits, floor, first, seed
    )
    # then each frame starts from the answer of the frame before it
    poses = []
    for frame, target in enumerate(targets):
        previous_pose, _ = search_pose(
            target, previous_pose, foot_positions, limits, floor, follow, seed + frame + 1
        )
        poses.append(previous_pose)
    angles = np.asarray(poses)       # 300 x 24 table of angles
    seam_before = np.degrees(np.max(np.abs(angles[-1] - angles[0])))
    refine_cycle_join(angles, targets, foot_positions, limits, floor, follow, seed)
    return angles, history, float(seam_before)
