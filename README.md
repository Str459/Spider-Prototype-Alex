# M33174 spider coursework: Part 2, neural networks

This is Part 2 of group 8's spider coursework. The brief asks for the output of the GA to train a multilayer neural network, with the GA generating the data and the network acting as the controller. Both networks here are multilayer perceptrons written from scratch in numpy: forward pass, backpropagation, Adam and SGD, and early stopping. PyTorch is used only to check them.

Option A is the main network. The GA's gaits become its training set: the input is `[sin phase, cos phase, speed]` and the output is the 24 joint angles, so given any speed the network produces a whole gait. Its gaits are benchmarked against the GA's own gaits in Webots.

Option E is the second network, for inverse kinematics. It takes a foot position and returns that leg's 3 joint angles. It is trained on poses from the forward kinematics and tested on the GA's gaits, and it also turns spider-like foot paths into walking gaits.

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
You need Python 3 with numpy and matplotlib. PyTorch is only needed for the comparisons, and Webots R2025a for anything that walks a gait (set `WEBOTS_EXE` if Webots isn't in its default install folder). The repository has everything Webots needs in `webots/`, and it uses only the GA's output gaits, none of its code.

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

To watch a gait, open `webots/worlds/spider.wbt` in Webots. Its robot runs `gait_player` on `nn_speed_0.300` with heading feedback. Change `controllerArgs` to another folder in `outputs/` (for example `["foot_pose_s0.40_h0.24_d0.50"]`) or to the path of any `best_gait.csv`.

## Training on a different GA's gaits
The gaits in `data/ga_gaits/` come from the GA in our earlier project. To train on the group's GA instead:
1. Replace the files in `data/ga_gaits/` with the GA's gaits, one `<name>.csv` per gait. Each file has a header row of the 24 motor names, then 300 rows of motor angles in radians, legs in the order L1 L2 L3 L4 R4 R3 R2 R1, each (hip, thigh, knee). For option A you need at least 6 gaits from one family at different speeds, which means the GA evolving one gait per target speed, with every run starting from the same gait.
2. Run `python -m part2_nn.measure_speeds`. It checks each file and stops with a clear message if the format is wrong. It then walks each gait in Webots and saves the measured speeds, warning about gaits that fell, idle legs, or two gaits at nearly the same speed.
3. Rerun everything from `train_speed` down. The test and validation speeds are chosen from the gaits present (`speed_data.choose_splits`), so nothing else needs editing. Option E's training doesn't use the GA's gaits; rerun `ik.gait_test --walk` to test it on the new ones.

Progress, results and the reason for each choice are in `PROGRESS.md`.
