"""Trains the speed network and runs the hyperparameter experiments.

Run from the repo folder:
    python -m part2_nn.train_speed            # all experiments + the final model
    python -m part2_nn.train_speed --quick    # only 300 epochs per run, to test that everything works

How we choose the settings (leave-one-speed-out): each configuration is trained 3 times, each time
with a different speed hidden for validation. Its score is the average angle error (RMSE in degrees)
on the hidden speeds. The test speed is never used to choose anything, only reported at the end.

Each experiment changes one setting from BASE. The final model is the configuration with the lowest
validation error, retrained on all the non-test speeds and saved to part2_nn/models/speed_model.npz.
Results go to outputs/nn_speed/ (experiments.json and summary.txt).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process, since we run many processes

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from part2_nn import nn
from part2_nn.speed_data import FOLDS, HELD_OUT, ROOT, RUNS, blend, build, load_frames, scale, unscale

BASE = {"sizes": [64, 64], "hidden": "tanh", "opt": "adam", "lr": 1e-3, "batch": 64,
        "l2": 0.0, "epochs": 3000, "patience": 300, "seed": 0}
EXPERIMENTS = {
    "learning rate (Adam)": [{"lr": x} for x in (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)],
    "learning rate (SGD + momentum 0.9)": [{"opt": "sgd", "lr": x} for x in (3e-3, 1e-2, 3e-2, 1e-1, 3e-1)],
    "hidden activation": [{"hidden": a} for a in ("tanh", "relu", "sigmoid")],
    "architecture": [{"sizes": s} for s in ([16, 16], [32, 32], [64, 64], [128, 128], [64], [64, 64, 64])],
    "batch size": [{"batch": b} for b in (16, 64, 256)],
    "weight decay (L2)": [{"l2": x} for x in (0.0, 1e-4, 1e-3, 1e-2)],
}
LABEL = {"learning rate (Adam)": lambda c: f"lr {c['lr']:g}",
         "learning rate (SGD + momentum 0.9)": lambda c: f"lr {c['lr']:g}",
         "hidden activation": lambda c: c["hidden"],
         "architecture": lambda c: "x".join(map(str, c["sizes"])),
         "batch size": lambda c: f"batch {c['batch']}",
         "weight decay (L2)": lambda c: f"l2 {c['l2']:g}"}

OUT = os.path.join(ROOT, "outputs", "nn_speed")
MODEL_PATH = os.path.join(ROOT, "part2_nn", "models", "speed_model.npz")


def make_model(cfg):
    """New network 3 -> hidden layers -> 24 (tanh output) and its optimiser."""
    model = nn.MLP([3, *cfg["sizes"], 24], cfg["hidden"], "tanh", seed=cfg["seed"])
    opt = nn.Adam(cfg["lr"]) if cfg["opt"] == "adam" else nn.SGD(cfg["lr"], momentum=0.9)
    return model, opt


def rmse_deg(pred_scaled, target_scaled):
    """RMS angle error in degrees."""
    return float(np.degrees(np.sqrt(np.mean((unscale(pred_scaled) - unscale(target_scaled)) ** 2))))


def mae_deg(pred_scaled, target_scaled):
    """Mean absolute angle error in degrees."""
    return float(np.degrees(np.mean(np.abs(unscale(pred_scaled) - unscale(target_scaled)))))


def fit(cfg, data, epochs=None, early_stop=True):
    """Train one network, with early stopping on the validation data."""
    model, opt = make_model(cfg)
    t0 = time.perf_counter()
    hist = nn.train(model, data["X_train"], data["Y_train"], data["X_val"], data["Y_val"], opt,
                    epochs=epochs or cfg["epochs"], batch_size=cfg["batch"],
                    patience=cfg["patience"] if early_stop else 10 ** 9, seed=cfg["seed"], l2=cfg["l2"],
                    restore_best=early_stop)      # without early stopping we keep the last epoch
    return model, hist, time.perf_counter() - t0


def run_config(cfg):
    """Train one configuration on each validation fold and return the scores."""
    folds = []
    for val_run in FOLDS:
        data = build(val_run=val_run)
        model, hist, secs = fit(cfg, data)
        folds.append({"val_run": val_run, "train": hist["train"], "val": hist["val"],
                      "best_epoch": hist["best_epoch"], "val_rmse_deg": rmse_deg(model.forward(data["X_val"]), data["Y_val"]),
                      "test_rmse_deg": rmse_deg(model.forward(data["X_test"]), data["Y_test"]), "seconds": secs})
    return {"config": cfg, "folds": folds,
            "cv_rmse_deg": float(np.mean([f["val_rmse_deg"] for f in folds])),
            "test_rmse_deg": float(np.mean([f["test_rmse_deg"] for f in folds])),
            "best_epoch": int(np.mean([f["best_epoch"] for f in folds])),
            "seconds": float(sum(f["seconds"] for f in folds))}


def baseline():
    """Error of the blend baseline on the test speed."""
    guess, target = scale(blend(HELD_OUT)), scale(load_frames(HELD_OUT))
    return rmse_deg(guess, target), mae_deg(guess, target)


def main(argv=None):
    """Run all experiments, pick the best configuration, retrain it and save everything."""
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="300 epochs per run")
    args = p.parse_args(argv)
    base = dict(BASE, **({"epochs": 300, "patience": 100} if args.quick else {}))
    out, model_path = OUT, MODEL_PATH
    if args.quick:                               # quick runs save to separate files so they don't overwrite the real model
        out, model_path = OUT + "_quick", MODEL_PATH.replace(".npz", "_quick.npz")
    os.makedirs(out, exist_ok=True)

    jobs = [(name, dict(base, **change)) for name, changes in EXPERIMENTS.items() for change in changes]
    # some configurations appear in more than one experiment, so only train each one once
    distinct = list({json.dumps(cfg, sort_keys=True): cfg for _, cfg in jobs}.values())
    print(f"training {len(distinct)} configurations x {len(FOLDS)} folds in parallel...", flush=True)
    with ProcessPoolExecutor() as pool:
        done = dict(zip((json.dumps(c, sort_keys=True) for c in distinct), pool.map(run_config, distinct)))
    results, by_exp = [], {}
    for name, cfg in jobs:
        r = dict(done[json.dumps(cfg, sort_keys=True)], label=LABEL[name](cfg))
        results.append(r)
        by_exp.setdefault(name, []).append(r)

    b_rmse, b_mae = baseline()
    lines = [f"baseline (blend of the neighbouring gaits): test RMSE {b_rmse:.2f} deg, mean abs {b_mae:.2f} deg",
             "per configuration: leave-one-speed-out RMSE (used to choose) | test-speed RMSE (reported only)"]
    for name, runs in by_exp.items():
        lines.append(f"\n{name}")
        for r in runs:
            lines.append(f"  {r['label']:10s} LOSO {r['cv_rmse_deg']:5.2f} deg | test {r['test_rmse_deg']:5.2f} deg"
                         f"  best epoch ~{r['best_epoch']:5d}  {r['seconds']:6.1f} s")
    print("\n".join(lines), flush=True)

    # final model: best configuration, trained on all non-test gaits for the average best epoch (+1 as it counts from 0)
    sel = min(results, key=lambda r: r["cv_rmse_deg"])
    final = sel["config"]
    epochs = sel["best_epoch"] + 1
    data = build(val_frac=0)
    model, hist, secs = fit(final, data, epochs=epochs, early_stop=False)
    test_rmse, test_mae = rmse_deg(model.forward(data["X_test"]), data["Y_test"]), mae_deg(model.forward(data["X_test"]), data["Y_test"])
    lines.append(f"\nfinal {final}\n  LOSO {sel['cv_rmse_deg']:.2f} deg; trained {epochs} epochs on all {len(data['X_train'])} "
                 f"frames of the {len(RUNS) - 1} non-test speeds; test-speed RMSE {test_rmse:.2f} deg, mean abs {test_mae:.2f} deg ({secs:.1f} s)")
    print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    train_speeds = [RUNS[r] for r in data["train_runs"]]
    # also save which gaits and speeds it was trained on
    nn.save(model, model_path, speed_mean=data["speed_mean"], speed_std=data["speed_std"],
            train_runs=np.array(data["train_runs"]), held_out=HELD_OUT,
            speed_min=min(train_speeds), speed_max=max(train_speeds))

    with open(os.path.join(out, "experiments.json"), "w") as f:
        json.dump({"base": base, "folds": FOLDS, "experiments": by_exp, "baseline_rmse_deg": b_rmse,
                   "baseline_mae_deg": b_mae, "final": {"config": final, "epochs": epochs, "loso": sel,
                                                         "train": hist["train"], "test_rmse_deg": test_rmse,
                                                         "test_mae_deg": test_mae}}, f)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {model_path} and {out}", flush=True)


if __name__ == "__main__":
    main()
