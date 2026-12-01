# M33174 spider coursework: Part 2, neural networks

This is Part 2 of group 8's spider coursework. The brief asks for the output of the GA to train a multilayer neural network, with the GA generating the data and the network acting as the controller. The network here is a multilayer perceptron written from scratch in numpy: forward pass, backpropagation, Adam and SGD, and early stopping. PyTorch is used only to check it.

The GA's gaits become the network's training set: the input is `[sin phase, cos phase, speed]` and the output is the 24 joint angles, so given any speed the network produces a whole gait. Its gaits are benchmarked against the GA's own gaits in Webots.

```
ga-part1-python/        Part 1, Kacper's GA: run_part1.py (one gait), sweep_strides.py (the gait family for
                        Part 2), and its own Webots world and playback controller in "Webots GA/"
data/ga_gaits/          the GA's gaits (<name>.csv: 300 frames x 24 motor angles) + speeds.json (measured)
part2_nn/nn.py          the MLP: forward, MSE, hand-written backprop, SGD/Adam, early stopping, gradient check
part2_nn/measure_speeds.py  check each GA gait and measure its real speed in Webots -> speeds.json
part2_nn/speed_data.py  the dataset: GA gaits -> (phase, speed) -> 24 angles; test/validation chosen automatically
part2_nn/train_speed.py experiments (leave-one-speed-out) + final model -> part2_nn/models/speed_model.npz
part2_nn/predict.py     the network as the controller: speed -> a whole gait (best_gait.csv)
part2_nn/benchmark.py   network gaits vs the GA's gaits, walked in Webots; plus speeds the GA has no gait for
part2_nn/nn_plots.py    figures: loss curves, learning-rate sweep, experiments, predicted vs target, poses
part2_nn/compare_pytorch.py  the same network in PyTorch with the same weights and batches
part2_nn/kinematics.py  the Webots robot: motor names and limits, forward kinematics, pose plot
part2_nn/webots.py      save a gait; walk gaits headless in Webots and read back distance, sliding, tilt, heading
webots/                 the Webots world (spider.wbt), the SpiderOctopod proto, and two controllers:
                        gait_measure (walks a gait, prints what happened) and gait_player (plays one to watch)
outputs/                results and figures (not in git; regenerate with the commands below)
```

## How to run
You need Python 3 with numpy and matplotlib. PyTorch is only needed for the comparisons, and Webots R2025a for anything that walks a gait (set `WEBOTS_EXE` if Webots isn't in its default install folder). The repository has everything Webots needs in `webots/`. The network uses only the GA's output gaits in `data/ga_gaits/`, none of the GA's code.

```bash
cd spider_rebuild/ga-part1-python
python run_part1.py                        # Part 1: the GA's own run (stride 0.44) -> results/
python sweep_strides.py                    # the GA at 10 strides -> results/stride_family/ (copy the kept ones to data/ga_gaits/)
cd ..
python -m part2_nn.nn                      # network self-check, including the gradient check
python -m part2_nn.measure_speeds          # GA gaits: check them and measure their speeds (Webots)
python -m part2_nn.speed_data              # dataset self-check
python -m part2_nn.kinematics              # forward kinematics checked against the robot model
python -m part2_nn.train_speed             # experiments + final model (~40 min on 16 cores)
python -m part2_nn.nn_plots                # figures -> outputs/nn_speed/
python -m part2_nn.benchmark               # network vs GA gaits in Webots -> outputs/nn_speed/benchmark.txt
python -m part2_nn.predict 0.30            # a gait for any speed (m per cycle) -> outputs/nn_speed_0.300/
python -m part2_nn.compare_pytorch         # the same network in PyTorch
```

To watch a gait, open `webots/worlds/spider.wbt` in Webots. Its robot runs `gait_player` on `nn_speed_0.280`, a network gait at a speed the GA has no gait for, played at the GA gaits' 4.8 s per cycle and started in its first pose (`start=pose`). Change `controllerArgs` to another folder in `outputs/`, such as `["ga_stride_0.44" "4.8" "start=pose"]` for the GA's own gait, or to the path of any `best_gait.csv`.

## The GA's gaits
`data/ga_gaits/` holds the group's Part 1 output: 8 gaits from Kacper's GA, made by running it at several stride lengths (`ga-part1-python/sweep_strides.py`). `data/ga_gaits/cycle.json` says how they are played: 4.8 s per cycle, starting in the first pose. Our earlier GA's gaits are kept in `data/ga_gaits_earlier/` for comparison. To retrain on a new set of gaits:
1. Put the gaits in `data/ga_gaits/`, one `<name>.csv` per gait. Each file has a header row of the 24 motor names, then 300 rows of motor angles in radians, legs in the order L1 L2 L3 L4 R4 R3 R2 R1, each (hip, thigh, knee). Add a `cycle.json` if they are played differently from 2 s per cycle with a standing start. For option A you need at least 6 gaits from one family at different speeds.
2. Run `python -m part2_nn.measure_speeds`. It checks each file and stops with a clear message if the format is wrong. It then walks each gait in Webots and saves the measured speeds, warning about gaits that fell, idle legs, or two gaits at nearly the same speed.
3. Rerun everything from `train_speed` down. The test and validation speeds are chosen from the gaits present (`speed_data.choose_splits`), so nothing else needs editing.

Progress, results and the reason for each choice are in `PROGRESS.md`.
