"""Builds the training data for the speed network from the GA's gaits.

Run from the repo folder:  python -m part2_nn.speed_data   (self-check)

The GA was run at several stride lengths (ga-part1-python/sweep_strides.py), which gives a set of
similar gaits that only differ in stride. Each gait (data/ga_gaits/<name>.csv) is 300 frames x 24
angles, one cycle. We walked each one in Webots to get its real speed (measure_speeds.py).

Every frame becomes one training example:
    input  = [sin(phase), cos(phase), speed]    phase = 2*pi*k/300 for frame k
    output = the 24 motor angles, scaled to about -0.9..0.9 using the motor limits

We use sin and cos so that frame 299 and frame 0 are close together (the gait is a loop).
The speed is normalised with the mean and std of the training speeds.
The scaling means a tanh output can only give angles inside the motor limits.

We split by whole gaits, not random frames, because frames from the same gait are almost
the same, so a random split would not really test a new speed. The middle speed is the test
gait and 3 other speeds are used for validation (leave-one-speed-out).
"""
import json
import os

import numpy as np

from part2_nn.kinematics import FRAMES, MOTOR_HI, MOTOR_LO

from part2_nn.measure_speeds import GA_DIR, MIN_GAITS, ROOT, SPEEDS


def _load_speeds():
    """Load the measured speed of each gait (metres per cycle) from speeds.json."""
    if not os.path.exists(SPEEDS):
        raise SystemExit(f"{SPEEDS} missing: put the GA gaits in data/ga_gaits/ and run python -m part2_nn.measure_speeds")
    with open(SPEEDS) as fh:
        runs = json.load(fh)
    # make sure speeds.json matches the gait files that are there
    csvs = {f[:-4] for f in os.listdir(GA_DIR) if f.endswith(".csv")}
    missing = sorted(set(runs) - csvs)
    if missing:
        raise SystemExit(f"speeds.json lists gaits with no .csv in data/ga_gaits/ ({', '.join(missing)}): "
                         "the gaits changed; run python -m part2_nn.measure_speeds")
    unused = sorted(csvs - set(runs))
    if unused:                                       # gaits that fell over are not in speeds.json
        print(f"speed_data: not used (not in speeds.json): {', '.join(unused)}. If you added gaits, "
              "run python -m part2_nn.measure_speeds", flush=True)
    return runs


def choose_splits(runs):
    """Pick the test gait (middle speed) and 3 validation gaits.
    The slowest and fastest gaits always stay in training so we never have to extrapolate."""
    order = sorted(runs, key=runs.get)
    test = order[len(order) // 2]
    inner = [r for r in order[1:-1] if r != test]
    if not inner:
        raise SystemExit(f"the network needs at least 4 gaits at different speeds ({MIN_GAITS} or more recommended)")
    folds = tuple(chunk[0] for chunk in np.array_split(np.array(inner, dtype=object), min(3, len(inner))))
    return test, folds


RUNS = _load_speeds()
HELD_OUT, FOLDS = choose_splits(RUNS)    # with our 8 gaits: test stride_0.40, validation 0.28 / 0.36 / 0.48
MID = (MOTOR_HI + MOTOR_LO) / 2         # middle of each motor's range
HALF = 1.1 * (MOTOR_HI - MOTOR_LO) / 2  # half the range plus 10%


def load_frames(run):
    """Read one gait file -> (300, 24) angles in radians."""
    return np.loadtxt(os.path.join(GA_DIR, run + ".csv"), delimiter=",", skiprows=1)


def scale(angles):
    """Angles -> network targets (each joint scaled by its own range)."""
    return (np.asarray(angles) - MID) / HALF


def unscale(y):
    """Network output -> angles, clipped to the motor limits."""
    return np.clip(MID + HALF * np.asarray(y), MOTOR_LO, MOTOR_HI)


def inputs(speed, speed_mean, speed_std, n=FRAMES):
    """Network inputs for one whole cycle at a given speed, shape (n, 3)."""
    phase = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.sin(phase), np.cos(phase), np.full(n, (speed - speed_mean) / speed_std)])


def neighbours(run):
    """The next slower and next faster gait."""
    others = sorted((r for r in RUNS if r != run), key=RUNS.get)
    lower = [r for r in others if RUNS[r] < RUNS[run]]
    upper = [r for r in others if RUNS[r] > RUNS[run]]
    return lower[-1], upper[0]


def blend(run):
    """Simple baseline with no learning: mix the two neighbouring gaits in proportion to speed."""
    lo, hi = neighbours(run)
    w = (RUNS[run] - RUNS[lo]) / (RUNS[hi] - RUNS[lo])
    return (1 - w) * load_frames(lo) + w * load_frames(hi)


def build(held_out=HELD_OUT, val_run=None, val_frac=0.15, seed=0):
    """Make the train / validation / test arrays.
    val_run = a gait to use for validation. If None, a random val_frac of the frames is used.
    val_frac = 0 is for the final model, which trains on everything."""
    non_test = [r for r in RUNS if r != held_out]
    speeds = np.array([RUNS[r] for r in non_test])
    mean, std = float(speeds.mean()), float(speeds.std())
    train_runs = [r for r in non_test if r != val_run]
    X = np.vstack([inputs(RUNS[r], mean, std) for r in train_runs])
    Y = np.vstack([scale(load_frames(r)) for r in train_runs])
    if val_run is None:
        idx = np.random.default_rng(seed).permutation(len(X))
        n_val = int(val_frac * len(X))
        val, tr = idx[:n_val], idx[n_val:]
        X_val, Y_val, X, Y = (X[val], Y[val], X[tr], Y[tr]) if n_val else (X, Y, X, Y)
    else:
        X_val, Y_val = inputs(RUNS[val_run], mean, std), scale(load_frames(val_run))
    return {"X_train": X, "Y_train": Y, "X_val": X_val, "Y_val": Y_val,
            "X_test": inputs(RUNS[held_out], mean, std), "Y_test": scale(load_frames(held_out)),
            "speed_mean": mean, "speed_std": std, "train_runs": train_runs, "held_out": held_out}


if __name__ == "__main__":
    # quick tests
    d = build()
    assert d["X_train"].shape[1] == 3 and d["Y_train"].shape[1] == 24
    assert len(d["X_train"]) + len(d["X_val"]) == (len(RUNS) - 1) * FRAMES and d["X_test"].shape == (FRAMES, 3)
    assert np.abs(d["Y_train"]).max() <= 1 / 1.1 + 1e-6                     # targets fit inside tanh
    f = load_frames(FOLDS[0])
    assert np.allclose(unscale(scale(f)), f)                                  # scale then unscale gives the same angles
    assert not np.any(np.isclose(d["X_train"][:, 2], d["X_test"][0, 2]))      # test speed is not in training
    f2 = build(val_run=FOLDS[0])
    assert len(f2["X_train"]) == (len(RUNS) - 2) * FRAMES and np.isclose(f2["X_val"][0, 2], (RUNS[FOLDS[0]] - d["speed_mean"]) / d["speed_std"])
    assert len(build(val_frac=0)["X_train"]) == (len(RUNS) - 1) * FRAMES
    # the splits should also work with other numbers of gaits
    assert choose_splits({"a": .05, "b": .10, "c": .15, "d": .20}) == ("c", ("b",))
    assert choose_splits({k: v for k, v in zip("abcdef", (.05, .1, .15, .2, .25, .3))}) == ("d", ("b", "c", "e"))
    print(f"speed_data self-check passed: {len(d['X_train'])} train, {len(d['X_val'])} val, "
          f"{len(d['X_test'])} test frames; train speeds {[round(RUNS[r], 3) for r in d['train_runs']]}, "
          f"held out {d['held_out']} = {RUNS[d['held_out']]:.3f} m/cycle")
