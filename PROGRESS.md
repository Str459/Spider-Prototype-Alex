# Progress

This repository is Part 2 of the coursework, the neural networks. The module brief asks for the GA's output to train a multilayer network, with the GA generating the data and the network acting as the controller, and for the network-controlled gait to be benchmarked against the GA's own gaits.

The GA's gaits are the network's training set: it maps `[sin phase, cos phase, speed]` to the 24 joint angles, makes a gait for any speed, and is benchmarked against the GA's gaits in Webots. (An inverse-kinematics network, option E, was also built and compared earlier; the group chose not to submit it, and it is in the git history at commit `afd397b`.)

Everything is built and has been run, and every check passes. The commands are in `README.md` and the results in `outputs/` (not in git).

## The GA data

`data/ga_gaits/` holds the group's Part 1 GA output: 8 gaits from Kacper's GA (`ga-part1-python/run_part1.py`, copied from the `kacper-ga` branch). His GA evolves the 300 poses of a walking cycle so the feet follow a planned walking pattern, first on the MATLAB model and then on the Webots robot. One run gives one gait, at one stride. `ga-part1-python/sweep_strides.py` runs the same GA, unchanged, at several strides, which gives one family of gaits at different speeds. Stride 0.44 is his own run, identical to the last digit.

| stride | 0.24 | 0.28 | 0.32 | 0.36 | 0.40 | 0.44 | 0.48 | 0.60 |
|---|---|---|---|---|---|---|---|---|
| speed in Webots (m per 4.8 s cycle) | 0.160 | 0.187 | 0.212 | 0.241 | 0.267 (test) | 0.293 | 0.320 | 0.344 |

Some strides were left out, each for a measured reason. Stride 0.20 breaks his GA's own 1.9 rad/s joint-speed limit. Past 0.48 the speed stops rising: 0.52 and 0.56 walk within 0.013 m per cycle of 0.60, and 0.68 and 0.76 leave legs idle and walk slower. A speed shared by very different gaits would give the network conflicting targets, so 0.60 is kept as the top speed.

`data/ga_gaits/cycle.json` says how these gaits must be played. Each cycle takes 4.8 s (his 0.016 s per frame), and a walk starts with the robot placed in the first pose at the body height that pose implies, as his own playback does. His walking pattern plans the foot lift for that height. Started from a crouch, as our earlier GA's gaits were, the body walks lower and the feet drag: stride 0.44 then managed 0.50 m in 4 cycles instead of the 1.17 m his playback and our measuring now both give.

The gaits from our earlier GA (`straight0xx_tuned`, the first training set) are kept in `data/ga_gaits_earlier/` for comparison.

| # | Step | File(s) | Done-check | Result |
|---|---|---|---|---|
| 1 | MLP: forward, MSE, backprop, gradient check | `part2_nn/nn.py` | finite-difference relative error < 1e-5 on every weight | done: passes for tanh/ReLU/sigmoid × tanh/linear |
| 2 | Optimisers, training loop | `part2_nn/nn.py` | Adam and SGD converge on a toy fit; early stopping keeps the best epoch | done |
| 3 | GA data: check + measure speeds | `measure_speeds.py` | every gait 300 × 24 legal angles; speeds measured in Webots; gaits that fell are left out | done: 8 gaits, 0.160 to 0.344 m/cycle, all 8 legs step, none fell |
| 4 | Option A dataset | `speed_data.py` | samples from every gait; test = a whole unseen gait; splits chosen automatically; speeds checked against the gait files | done: 2100 training samples; test 0.267 m/cycle; validation 0.187 / 0.241 / 0.320 |
| 5 | Option A experiments + final model | `train_speed.py` | settings chosen by leave-one-speed-out only; final model on every frame | done: 16×16 tanh, Adam 0.001; test 0.23° (blend baseline 0.18°) |
| 6 | Benchmark vs the GA in Webots | `benchmark.py` | network gaits walked next to the GA's | done: network walks 99% of the GA's distance on average (95 to 103%), 98% at the unseen test speed |
| 7 | Option A figures + PyTorch | `nn_plots.py`, `compare_pytorch.py` | loss, sweeps, predicted vs target, poses; same result in torch | done: gradients agree to 2.8e-17; identical final loss, weights within 1e-14, same test error |
| 8 | Forward kinematics (feet from measured angles, plots) | `kinematics.py` | matches the proto; standing feet level | done |
| 9 | Comments | every file | module docstring; every function documented; every choice says why | done |

## The speed-conditioned gait network (option A)

The network details the brief asks for:

| | |
|---|---|
| Layers | 3 → 16 → 16 → 24 (two hidden layers of 16) |
| Activations | tanh hidden; tanh output with angles scaled to the motor limits (+10% margin), so every output is a legal angle |
| Loss | MSE on the scaled angles |
| Training | Adam, learning rate 0.001, batch 64, Xavier initialisation. Final model: 1429 epochs (the folds' mean early-stopping epoch, counted from 1) on every frame, keeping the last epoch's weights |
| Data | 7 GA gaits × 300 frames = 2100 samples; input (sin, cos of phase, measured speed normalised); test = the whole 0.267 m/cycle gait |
| Saved model | `part2_nn/models/speed_model.npz` (weights, speed normalisation, and the gaits and speed range it was trained on) |

The experiments each change one setting of a base of 64×64 tanh, Adam 0.001, batch 64. The score is the leave-one-speed-out RMSE, which chose the settings (`outputs/nn_speed/summary.txt`). Adam learning rates from 3e-4 to 1e-2 all scored 0.29°, while 3e-2 was worse at 0.43°. ReLU was clearly worst at 0.62°, against 0.29° for tanh and sigmoid. The smallest architecture, 16×16, scored best at 0.26° and became the final model. These gaits change smoothly with stride, so a small network is enough.

Frames of one gait are near-copies, so a random split of frames leaks training data into validation. That is why validation hides whole speeds instead.

Linearly blending the two neighbouring GA gaits gives 0.18° on the test speed, and the network gives 0.23°. Kacper's gaits differ only in stride, so their angles change almost linearly with speed, and a straight-line blend is hard to beat on angles. Both are well under a degree. The network's advantage is that it is one smooth model that gives every joint angle for any phase and speed, and its gaits walk as the benchmark below shows. (On our earlier GA's less regular gaits, the network beat the blend: 1.64° against 1.90°.)

The benchmark walks each GA gait and the network's gait for the same speed for 4 cycles in Webots, with self-collision on (`outputs/nn_speed/benchmark.txt`):

| | GA gait | network gait at the same speed |
|---|---|---|
| distance | 100% | 99% on average (95 to 103%); 98% at the unseen test speed |
| foot sliding | 1.9 to 3.4 m | 1.3 to 2.7 m (less than the GA's) |
| tilt | 0.1 to 0.6° | 0.1 to 0.4° |
| heading change | within 0.3° | within 1.0° |
| legs stepping, falls | 8/8, none | 8/8, none |

The network's gaits slide less than the GA's. It learns a smooth function of phase and speed, which irons out small frame-to-frame differences that the GA leaves between its separately evolved poses.

Halfway between each pair of neighbouring GA speeds there are 7 speeds the GA has no gait for. There the network's gaits walk within -5% to +4% of the requested speed. The GA would need a new run for each speed; the network gives one in a single forward pass per frame.

In PyTorch, the same network with the same weights and batches gives gradients that agree to 2.8e-17, an identical final training loss (1.009179e-5), weights equal to within 1e-14, and a test error of 0.235° in both.

## Notes
- The original project (our earlier GA and the first versions of these networks) is the `AI project` folder next to this one. The reasons and history are in its `spider_cw/docs/nn_design.txt`, `ik_comparison.md` and `decisions.md`.
- The Webots world, proto and controllers are in `webots/`. The proto is the course's SpiderOctopod with its joints named (`GA_<motor>`), as in Kacper's copy, so a controller can place the robot in a pose. `part2_nn/webots.py` gives each parallel Webots its own port.
- The module page also asks for a 2000-word report (±10%), which isn't written yet.
- Never copy `Info/` or the brief into this repo, because it is public.
- Deadline: 2 Dec 2026, 13:00.
