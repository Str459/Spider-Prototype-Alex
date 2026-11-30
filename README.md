# M33174 spider coursework: Part 2, neural networks

Part 2 of the spider coursework for group 8. The module brief says: "Part 2 involves using the output of the GA to train a multi layer Neural Network", with "the GA as the data generator and the NN as the controller". Both networks here are multilayer perceptrons written from scratch in numpy (forward pass, backpropagation, Adam and SGD, early stopping), with PyTorch used only to check them.

- **Option A, the main network (the GA's output trains it):** the GA's gaits become a supervised training set. Input `[sin phase, cos phase, speed]`, output the 24 joint angles. Given any speed, the network produces a whole gait: it is the controller. Its gaits are benchmarked against the GA's own gaits in Webots.
- **Option E, the second network (inverse kinematics):** input a foot position, output that leg's 3 joint angles. Trained on poses from the forward kinematics and tested on the GA's gaits; it also turns spider-like foot paths into walking gaits.

```
data/ga_gaits/          the GA's gaits (<name>.csv: 300 frames x 24 motor angles) + speeds.json (measured)
part2_nn/nn.py          the MLP: forward, MSE, hand-written backprop, SGD/Adam, early stopping, gradient check
part2_nn/measure_speeds.py  check each GA gait and measure its real speed in Webots -> speeds.json
part2_nn/speed_data.py  option A dataset: GA gaits -> (phase, speed) -> 24 angles; test/validation chosen automatically
part2_nn/train_speed.py option A experiments (leave-one-speed-out) + final model -> part2_nn/models/speed_model.npz
part2_nn/predict.py     option A as the controller: speed -> a whole gait (best_gait.csv)
part2_nn/benchmark.py   network gaits vs the GA's gaits, walked in Webots; plus speeds the GA has no gait for
part2_nn/nn_plots.py    option A figures: loss curves, learning-rate sweep, experiments, predicted vs target, poses
part2_nn/compare_pytorch.py  option A in PyTorch with the same weights and batches
part2_nn/ik/            option E: kinematics, dataset, training, plots, GA-gait test, foot-path gaits, PyTorch check
part2_nn/ik/webots.py   walk a gait headless in Webots and read back distance, sliding, tilt, heading
webots/                 the Webots world (spider.wbt), the SpiderOctopod proto, and two controllers:
                        gait_measure (walks a gait, prints what happened) and gait_player (plays one to watch)
outputs/                results and figures (not in git; regenerate with the commands below)
```

## How to run
Needs Python 3 with numpy and matplotlib; PyTorch only for the comparisons; Webots R2025a for anything that walks a gait (set `WEBOTS_EXE` if it isn't in the default install folder). The repository is self-contained: the world, the spider proto and the two controllers are in `webots/`, and nothing here uses the GA's code, only its output gaits.

```bash
cd spider_rebuild
python -m part2_nn.nn                      # network self-check, including the gradient check
python -m part2_nn.measure_speeds          # GA gaits: check them and measure their speeds (Webots)
python -m part2_nn.speed_data              # option A dataset self-check
python -m part2_nn.train_speed             # option A experiments + final model (~40 min on 16 cores)
python -m part2_nn.nn_plots                # option A figures -> outputs/nn_speed/
python -m part2_nn.benchmark               # network vs GA gaits in Webots -> outputs/nn_speed/benchmark.txt
python -m part2_nn.predict 0.30            # a gait for any speed (m per cycle) -> outputs/nn_speed_0.300/
python -m part2_nn.compare_pytorch         # option A in PyTorch
python -m part2_nn.ik.train                # option E experiments + models (~75 min)
python -m part2_nn.ik.ik_plots             # option E figures -> outputs/nn_ik/
python -m part2_nn.ik.gait_test --walk     # GA gaits rebuilt through the IK networks (Webots)
python -m part2_nn.ik.foot_gait            # spider-like foot-path gaits (Webots)
python -m part2_nn.ik.compare_pytorch      # option E in PyTorch
```

To watch a gait, open `webots/worlds/spider.wbt` in Webots. Its robot runs `gait_player` on `nn_speed_0.300` with heading feedback; change `controllerArgs` to another folder in `outputs/` (e.g. `["foot_pose_s0.40_h0.24_d0.50"]`), or to any `best_gait.csv` path.

## Training on a different GA's gaits
The gaits in `data/ga_gaits/` now are from the GA in our earlier project. To train on the group's GA instead:
1. Replace the files in `data/ga_gaits/` with the GA's gaits, one `<name>.csv` per gait: a header row of the 24 motor names, then 300 rows of motor angles in radians, legs in the order L1 L2 L3 L4 R4 R3 R2 R1, each (hip, thigh, knee). For option A they should be one family at different speeds (the GA evolving one gait per target speed, every run starting from the same gait), at least 6 of them.
2. `python -m part2_nn.measure_speeds`: checks each file (it stops with a clear message if the format is wrong), walks each gait in Webots, and saves the measured speeds. It warns about gaits that fell, idle legs, or two gaits at nearly the same speed.
3. Rerun from `train_speed` down. The test speed and the validation speeds are chosen automatically from the gaits present (`speed_data.choose_splits`); nothing else needs editing. Option E's training doesn't use the GA's gaits; rerun `ik.gait_test --walk` to test it on the new ones.

Progress, results and the reasons behind each choice are in `PROGRESS.md`.
