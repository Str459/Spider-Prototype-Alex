"""Helper functions for saving gaits and walking them in Webots without the window.
Used by measure_speeds, predict and benchmark.

The Webots files are in webots/ (the world spider.wbt, the robot proto and the gait_measure
controller). A gait is a folder with best_gait.csv in it. walk() makes a copy of the world that
runs gait_measure on that folder, runs Webots, and reads the results it prints
("measure <folder>: forward ... slide ... pitch ... fell ...").
"""
import json
import os
import queue
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from part2_nn.kinematics import MOTOR_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repo folder
WORLDS = os.path.join(ROOT, "webots", "worlds")
# where Webots R2025a installs on Windows by default; set WEBOTS_EXE if yours is somewhere else
WEBOTS = os.environ.get("WEBOTS_EXE", os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Webots",
                                                   "msys64", "mingw64", "bin", "webots.exe"))
CYCLES = 4                  # how many gait cycles each walk lasts
# how the GA's gaits are played (from data/ga_gaits/cycle.json). The network's gaits are played the same way.
#   period_s = seconds per 300-frame cycle
#   start = "pose" to start in the first pose, or "stand" to stand up first
_CYCLE = os.path.join(ROOT, "data", "ga_gaits", "cycle.json")
_GA = json.load(open(_CYCLE)) if os.path.exists(_CYCLE) else {}
GA_PERIOD_S = _GA.get("period_s", 2.0)
GA_START = _GA.get("start", "stand")
PARALLEL = 6                # how many Webots run at the same time
TIMEOUT_S = 900             # in case Webots hangs
# every Webots needs its own port, otherwise two of them can end up on the same one and crash,
# so each walk takes a port from this list and gives it back after
_PORTS = queue.Queue()
for _p in range(1240, 1252):
    _PORTS.put(_p)


def save_gait(name, angles):
    """Save 300 x 24 angles to outputs/<name>/best_gait.csv (motor names as the header). Returns the folder."""
    folder = os.path.join(ROOT, "outputs", name)
    os.makedirs(folder, exist_ok=True)
    np.savetxt(os.path.join(folder, "best_gait.csv"), angles, delimiter=",", fmt="%.6f",
               header=",".join(MOTOR_NAMES), comments="")
    return folder


def walk(run_dir, cycles=CYCLES, period=None, start=None):
    """Walk the gait in run_dir in Webots for some cycles and return what was measured
    (forward distance, sliding, pitch, fell, heading...)."""
    period, start = period or GA_PERIOD_S, start or GA_START
    run = os.path.abspath(run_dir).replace("\\", "/")          # forward slashes for the .wbt file
    with open(os.path.join(WORLDS, "spider.wbt")) as f:
        world = f.read()
    world = re.sub(r'^  controller ".*"$', '  controller "gait_measure"', world, flags=re.M)
    world = re.sub(r"^  controllerArgs .*$",
                   f'  controllerArgs ["{run}" "cycles={cycles}" "period={period}" "start={start}"]', world, flags=re.M)
    path = os.path.join(WORLDS, f"_walk_{os.path.basename(run)}.wbt")      # temporary world file
    with open(path, "w") as f:
        f.write(world)
    port = _PORTS.get()
    try:
        out = subprocess.run([WEBOTS, f"--port={port}", "--batch", "--mode=fast", "--stdout", "--stderr",
                              "--minimize", "--no-rendering", path],
                             capture_output=True, text=True, timeout=TIMEOUT_S).stdout
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{run}: Webots did not finish within {TIMEOUT_S} s") from None
    finally:
        _PORTS.put(port)
        try:
            os.remove(path)
        except OSError:                                         # Webots might still have it open
            pass
    line = next((l for l in out.splitlines() if f"measure {run}:" in l), None)
    if line is None:
        raise RuntimeError(f"{run}: no measure line from Webots:\n{out[-2000:]}")
    # read the numbers from the line (nan or inf means the physics went wrong)
    m = {k: float(v) for k, v in re.findall(r"(\w+) ([+-](?:[\d.]+|nan|inf))", line.split(":", 2)[-1])}
    if not np.isfinite(m.get("forward", np.nan)):
        raise RuntimeError(f"{run}: unusable measurement: {line}")
    head = re.search(rf"path {re.escape(run)}:.*heading ([+-][\d.]+) deg", out)
    m["heading_deg"] = float(head.group(1)) if head else np.nan
    return m


def walk_all(folders, period=None, start=None):
    """Walk all the folders, a few at a time. If one walk fails it is printed and gives None."""
    def safe(folder):
        try:
            return walk(folder, period=period, start=start)
        except RuntimeError as e:
            print(f"walk failed: {e}", flush=True)
            return None

    folders = list(folders)
    with ThreadPoolExecutor(PARALLEL) as pool:
        return dict(zip(folders, pool.map(safe, folders)))
