# Progress

This repository is Part 2 of the coursework, the neural networks. The module brief asks for the GA's output to train a multilayer network, with the GA generating the data and the network acting as the controller, and for the network-controlled gait to be benchmarked against the GA's own gaits.

Option A is the main network. The GA's gaits are its training set: it maps `[sin phase, cos phase, speed]` to the 24 joint angles, makes a gait for any speed, and is benchmarked against the GA's gaits in Webots. Option E is a second network for inverse kinematics (the brief's "Inverse and Forward Kinematics" skill): it maps a foot position to that leg's 3 angles. It is trained on forward-kinematics poses and tested on the GA's gaits.

Everything is built and has been run, and every check passes. The commands are in `README.md` and the results in `outputs/` (not in git). The numbers below reproduce the original project.

`data/ga_gaits/` holds 9 gaits from the GA in our earlier project. They are the `straight0xx_tuned` gaits: one family evolved to 9 target speeds, then steered straight. The group's GA isn't ready yet. When it is, its gaits replace these with no code changes (see "Training on a different GA's gaits" in `README.md`). Option A needs at least 6 of them, from one family at different speeds.

| # | Step | File(s) | Done-check | Result |
|---|---|---|---|---|
| 1 | MLP: forward, MSE, backprop, gradient check | `part2_nn/nn.py` | finite-difference relative error < 1e-5 on every weight | done: passes for tanh/ReLU/sigmoid × tanh/linear |
| 2 | Optimisers, training loop | `part2_nn/nn.py` | Adam and SGD converge on a toy fit; early stopping keeps the best epoch | done |
| 3 | GA data: check + measure speeds | `measure_speeds.py` | every gait 300 × 24 legal angles; speeds measured in Webots; gaits that fell are left out | done: 9 gaits, 0.121 to 0.477 m/cycle, all 8 legs step, none fell |
| 4 | Option A dataset | `speed_data.py` | 2400 samples; test = a whole unseen gait; splits chosen automatically; speeds checked against the gait files | done: test 0.366 m/cycle; validation 0.164 / 0.312 / 0.405 |
| 5 | Option A experiments + final model | `train_speed.py` | settings chosen by leave-one-speed-out only; final model on every frame | done: Adam lr 0.03; test 1.64° (blend baseline 1.90°) |
| 6 | Benchmark vs the GA in Webots | `benchmark.py` | network gaits walked next to the GA's | done: network walks 103% of the GA's distance on average (97 to 113%), 103% at the unseen test speed |
| 7 | Option A figures + PyTorch | `nn_plots.py`, `compare_pytorch.py` | loss, sweeps, predicted vs target, poses; same result in torch | done: gradients agree to 3.5e-17; identical final loss, weights within 1e-12, same test error |
| 8 | Forward kinematics | `ik/kinematics.py` | matches the proto; standing feet level | done |
| 9 | Option E dataset + training | `ik/ik_data.py`, `ik/train.py` | test set used once; per-leg vs whole-body | done: per-leg 0.50 cm, whole-body 3.67 cm |
| 10 | Option E on the GA gaits | `ik/gait_test.py --walk` | GA gaits rebuilt through the IK networks, walked | done: per-leg 2.90 cm, keeps 100% of the GA's distance |
| 11 | Foot-path gaits | `ik/foot_gait.py` | foot paths → per-leg network → gait, walked | done: 2.53 m in 4 cycles (hand-set); 6.54 m (footwide_s2 settings) |
| 12 | Option E figures + PyTorch | `ik/ik_plots.py`, `ik/compare_pytorch.py` | as step 7 | done: gradients agree to 6.8e-16, identical losses |
| 13 | Comments | every file | module docstring; every function documented; every choice says why | done |

## Option A: speed-conditioned gait network (main)

The network details the brief asks for:

| | |
|---|---|
| Layers | 3 → 64 → 64 → 24 (two hidden layers of 64) |
| Activations | tanh hidden; tanh output with angles scaled to the motor limits (+10% margin), so every output is a legal angle |
| Loss | MSE on the scaled angles |
| Training | Adam, learning rate 0.03, batch 64, Xavier initialisation. Final model: 108 epochs (the folds' mean early-stopping epoch, counted from 1) on every frame, keeping the last epoch's weights |
| Data | 8 GA gaits × 300 frames = 2400 samples; input (sin, cos of phase, measured speed normalised); test = the whole 0.366 gait |
| Saved model | `part2_nn/models/speed_model.npz` (weights, speed normalisation, and the gaits and speed range it was trained on) |

The experiments below each change one setting of a base of 64×64 tanh, Adam 0.001, batch 64. The score is the leave-one-speed-out RMSE, which chose the settings (`outputs/nn_speed/summary.txt`):

| Setting | Results (degrees) |
|---|---|
| Adam learning rate | 3e-4: 2.27, 1e-3: 2.18, 3e-3: 2.08, 1e-2: 1.88, 3e-2: 1.83 (best) |
| SGD + momentum | 3e-3: 2.54 … 0.3: 2.19 (needs up to 2096 epochs, against Adam's 107 to 216) |
| Activation | tanh 2.18, sigmoid 2.06, ReLU 2.97 (piecewise linear interpolates worst) |
| Architecture | 16×16 2.23, 32×32 2.14, 64×64 2.18, 128×128 1.99, 64 2.24, 64×64×64 2.16: size matters little |
| Batch size | 16: 2.05, 64: 2.18, 256: 2.26 |
| Weight decay | 0: 2.18, 1e-4: 2.19, 1e-3: 2.92, 1e-2: 9.12 (too strong flattens the gait) |

Frames of one gait are near-copies, so a random split of frames leaks training data into validation. That is why validation hides whole speeds instead: on a random split, the models that fitted best were the worst on a new speed.

Linearly blending the two neighbouring GA gaits gives 1.90° on the test speed, and the network gives 1.64°. The blend is a strong baseline because the gaits form a near-linear family. The network beats it, and as one smooth model it gives every joint angle for any phase and speed.

The review found a bug that this result reflects. Training used to roll back to the best-validation epoch even with early stopping off, so the saved model was picked by a random-frame validation split and trained on only 85% of the frames (test 1.86°). The final model now trains on every frame and keeps its last weights (test 1.64°).

The benchmark walks each GA gait and the network's gait for the same speed for 4 cycles in Webots, with self-collision on (`outputs/nn_speed/benchmark.txt`):

| | GA gait | network gait at the same speed |
|---|---|---|
| distance | 100% | 103% on average (97 to 113%); 103% at the unseen test speed |
| foot sliding | 4.2 to 5.0 m | 4.8 to 5.4 m (about 5 to 15% more) |
| tilt | 1.4 to 3.7° | 1.4 to 3.6° |
| legs stepping, falls | 8/8, none | 8/8, none |

The largest gap is at the slowest gait (113%). That is the edge of the training speeds, where the network has the fewest neighbours to learn from.

Halfway between each pair of neighbouring GA speeds there are 8 speeds the GA has no gait for. There the network's gaits walk within -2% to +8% of the requested speed. The GA would need a new run for each speed; the network gives one in a single forward pass per frame.

In PyTorch, the same network with the same weights and batches gives gradients that agree to 3.5e-17, an identical final training loss (1.541509e-4), weights equal to within 9e-13, and a test error of 1.635° in both. numpy took 3.5 s and PyTorch 7.1 s on one thread, because torch's per-call overhead dominates on a network this small.

## Option E: inverse-kinematics network

| | |
|---|---|
| Layers | per-leg 3 → 64 → 64 → 3 (4,611 weights), one network shared by all 8 legs; whole-body 24 → 128 → 128 → 24 (22,808) for comparison |
| Activations, loss | tanh hidden and output (angles scaled to the motor limits), MSE |
| Training | Adam, learning rate 0.001, batch 512 (per-leg) / 64 (whole-body), up to 500 epochs, early stopping after 40 |
| Data | 50,000 random poses through the forward kinematics, split 40k / 5k / 5k; per-leg: 320,000 training samples (each foot relative to its hip, right legs mirrored) |
| Saved models | `part2_nn/ik/ik_leg_model.npz`, `ik_model.npz`, `ik_leg_model_motor.npz` |

On the test poses the per-leg network puts feet 0.50 cm from their targets on average (1.30 cm at the 95th percentile), against 3.67 cm for the whole-body network. The networks are judged by foot error because near a hip's axis many hip angles put the foot in the same place: the hip error there is 4.3°, but the foot still lands within 0.6 cm.

In the whole-body experiments (validation foot error), Adam at 1e-3 was best at 5.16 cm, while 1e-1 diverged at 69.8 cm. SGD needed a learning rate of 0.3 to reach 5.26 cm. tanh scored 5.16 cm, sigmoid 6.58 and ReLU 8.25, and the best architecture was 128×128 at 3.65 cm.

The 9 GA gaits, rebuilt through each network and walked, give a foot error of 2.90 cm for the per-leg network, which keeps 100% of the GA's distance. The whole-body network gives 7.19 cm and keeps 77%. Between 16 and 19% of the GA's angles lie outside the ranges the training poses were drawn from, mostly thighs at the -1.57 limit, and there the per-leg error rises from about 0.9 cm to 5 or 6 cm.

The foot-path gaits keep stance feet still, lift the swing feet, and step in a back-to-front ripple, all through the per-leg network. The best hand-set gait walks 2.53 m in 4 cycles, and the footwide_s2 settings (from our earlier GA) walk 6.54 m.

In PyTorch the gradients agree to 6.8e-16, and the losses and test error are identical.

## Notes
- The original project (the GA and the first versions of these networks) is the `AI project` folder next to this one. The reasons and history are in its `spider_cw/docs/nn_design.txt`, `ik_comparison.md` and `decisions.md`.
- The Webots world, proto and controllers are in `webots/`. `gait_measure` measures exactly as the GA trainer's measure mode did, to the last digit. `part2_nn/ik/webots.py` gives each parallel Webots its own port.
- The module page also asks for a 2000-word report (±10%), which isn't written yet.
- Never copy `Info/` or the brief into this repo, because it is public.
- Deadline: 2 Dec 2026, 13:00.
