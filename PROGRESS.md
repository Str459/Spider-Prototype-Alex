# Progress

**Scope:** Part 2, the neural networks. The module brief: "Part 2 involves using the output of the GA to train a multi layer Neural Network", with the GA as the data generator and the NN as the controller, and "benchmarking the NN-controlled gait against the raw GA-generated baseline".

- **Option A (main):** the GA's gaits are the training set. Input `[sin phase, cos phase, speed]` → 24 joint angles; the network makes a gait for any speed and is benchmarked against the GA's gaits in Webots.
- **Option E (second network):** inverse kinematics, foot position → that leg's 3 angles (the brief's "Inverse and Forward Kinematics" skill). Trained on forward-kinematics poses, tested on the GA's gaits.

**Status: built and run; every check passes.** Commands are in `README.md`; results are in `outputs/` (not in git). Every number below reproduces the original project.

**The GA data:** `data/ga_gaits/` holds 9 gaits from the GA in our earlier project (`straight0xx_tuned`: one family evolved to 9 target speeds, then steered straight). The group's GA isn't ready yet; when it is, its gaits replace these with no code changes (`README.md`, "Training on a different GA's gaits"). Option A needs them to be one family at different speeds, at least 6.

| # | Step | File(s) | Done-check | Result |
|---|---|---|---|---|
| 1 | MLP: forward, MSE, backprop, gradient check | `part2_nn/nn.py` | finite-difference relative error < 1e-5 on every weight | **done**: passes for tanh/ReLU/sigmoid × tanh/linear |
| 2 | Optimisers, training loop | `part2_nn/nn.py` | Adam and SGD converge on a toy fit; early stopping keeps the best epoch | **done** |
| 3 | GA data: check + measure speeds | `measure_speeds.py` | every gait 300 × 24 legal angles; speeds measured in Webots; gaits that fell are left out | **done**: 9 gaits, 0.121–0.477 m/cycle, all 8 legs step, none fell |
| 4 | Option A dataset | `speed_data.py` | 2400 samples; test = a whole unseen gait; splits chosen automatically; speeds checked against the gait files | **done**: test 0.366 m/cycle; validation 0.164 / 0.312 / 0.405 |
| 5 | Option A experiments + final model | `train_speed.py` | settings chosen by leave-one-speed-out only; final model on every frame | **done**: Adam lr 0.03; test **1.64°** (blend baseline 1.90°) |
| 6 | **Benchmark vs the GA in Webots** | `benchmark.py` | network gaits walked next to the GA's | **done**: network walks **103%** of the GA's distance on average (97–113%); 103% at the unseen test speed |
| 7 | Option A figures + PyTorch | `nn_plots.py`, `compare_pytorch.py` | loss, sweeps, predicted vs target, poses; same result in torch | **done**: gradients agree to 3.5e-17; identical final loss, weights within 1e-12, same test error |
| 8 | Forward kinematics | `ik/kinematics.py` | matches the proto; standing feet level | **done** |
| 9 | Option E dataset + training | `ik/ik_data.py`, `ik/train.py` | test set used once; per-leg vs whole-body | **done**: per-leg **0.50 cm**, whole-body 3.67 cm |
| 10 | Option E on the GA gaits | `ik/gait_test.py --walk` | GA gaits rebuilt through the IK networks, walked | **done**: per-leg 2.90 cm, keeps **100%** of the GA's distance |
| 11 | Foot-path gaits | `ik/foot_gait.py` | foot paths → per-leg network → gait, walked | **done**: 2.53 m in 4 cycles (hand-set); 6.54 m (footwide_s2 settings) |
| 12 | Option E figures + PyTorch | `ik/ik_plots.py`, `ik/compare_pytorch.py` | as step 7 | **done**: gradients agree to 6.8e-16, identical losses |
| 13 | Comments | every file | module docstring; every function documented; every choice says why | **done** |

## Option A: speed-conditioned gait network (main)

**Network details** (the brief's required list):

| | |
|---|---|
| Layers | 3 → 64 → 64 → 24 (two hidden layers of 64) |
| Activations | tanh hidden; tanh output with angles scaled to the motor limits (+10% margin), so every output is a legal angle |
| Loss | MSE on the scaled angles |
| Training | Adam, learning rate 0.03, batch 64, Xavier initialisation. Final model: 108 epochs (the folds' mean early-stopping epoch, counted from 1) on every frame, keeping the last epoch's weights |
| Data | 8 GA gaits × 300 frames = 2400 samples; input (sin, cos of phase, measured speed normalised); test = the whole 0.366 gait |
| Saved model | `part2_nn/models/speed_model.npz` (weights, speed normalisation, and the gaits and speed range it was trained on) |

**Experiments** (leave-one-speed-out RMSE, used to choose; `outputs/nn_speed/summary.txt`). Each changes one setting of 64×64 tanh, Adam 0.001, batch 64:

| Setting | Results (degrees) |
|---|---|
| Adam learning rate | 3e-4: 2.27, 1e-3: 2.18, 3e-3: 2.08, 1e-2: 1.88, **3e-2: 1.83** |
| SGD + momentum | 3e-3: 2.54 … 0.3: 2.19 (needs up to 2096 epochs against Adam's ~107–216) |
| Activation | tanh 2.18, **sigmoid 2.06**, ReLU 2.97 (piecewise linear interpolates worst) |
| Architecture | 16×16 2.23, 32×32 2.14, 64×64 2.18, 128×128 1.99, 64 2.24, 64×64×64 2.16: size matters little |
| Batch size | 16: 2.05, 64: 2.18, 256: 2.26 |
| Weight decay | 0: 2.18, 1e-4: 2.19, 1e-3: 2.92, 1e-2: 9.12 (too strong flattens the gait) |

- **Why leave-one-speed-out:** frames of one gait are near-copies, so a random frame split leaks. On a random split, the models that fitted best were the worst on a new speed.
- **Baseline:** linearly blending the two neighbouring GA gaits gives 1.90° on the test speed; the network gives 1.64°. The gaits are a near-linear family, so the blend is a strong baseline. The network beats it and is one smooth model that gives every joint angle for any phase and speed.
- **A bug the review found:** training used to roll back to the best-validation epoch even with early stopping off, so the saved model was picked by a random-frame validation split and trained on only 85% of the frames (test 1.86°). The final model now trains on every frame and keeps its last weights (test 1.64°).

**Benchmark against the GA in Webots** (`outputs/nn_speed/benchmark.txt`, 4 cycles, self-collision on):

| | GA gait | network gait at the same speed |
|---|---|---|
| distance | 100% | **103% on average** (97–113%); 103% at the unseen test speed |
| foot sliding | 4.2–5.0 m | 4.8–5.4 m (about 5–15% more) |
| tilt | 1.4–3.7° | 1.4–3.6° |
| legs stepping, falls | 8/8, none | 8/8, none |

The largest gap is at the slowest gait (113%): the edge of the training speeds, where the network has the fewest neighbours to learn from.

Halfway between each pair of neighbouring GA speeds (8 speeds the GA has no gait for), the network's gaits walk within −2% to +8% of the requested speed. The GA would need a new run per speed; the network gives any speed in one forward pass per frame.

**PyTorch:** the same network, weights and batches: gradients agree to 3.5e-17; final training loss identical (1.541509e-4), weights equal to within 9e-13, test error 1.635° in both. numpy took 3.5 s, PyTorch 7.1 s (one thread; torch's per-call overhead dominates on a network this small).

## Option E: inverse-kinematics network

| | |
|---|---|
| Layers | per-leg 3 → 64 → 64 → 3 (4,611 weights), one network shared by all 8 legs; whole-body 24 → 128 → 128 → 24 (22,808) for comparison |
| Activations, loss | tanh hidden and output (angles scaled to the motor limits), MSE |
| Training | Adam, learning rate 0.001, batch 512 (per-leg) / 64 (whole-body), up to 500 epochs, early stopping after 40 |
| Data | 50,000 random poses through the forward kinematics, split 40k / 5k / 5k; per-leg: 320,000 training samples (each foot relative to its hip, right legs mirrored) |
| Saved models | `part2_nn/ik/ik_leg_model.npz`, `ik_model.npz`, `ik_leg_model_motor.npz` |

- **Test poses:** per-leg 0.50 cm mean foot error (95th percentile 1.30 cm); whole-body 3.67 cm. Judged by foot error because near a hip's axis many hip angles put the foot in the same place (hip error 4.3° there, foot still within 0.6 cm).
- **Experiments** (whole-body, validation foot error): Adam 1e-3 best at 5.16 cm (1e-1 diverged at 69.8 cm); SGD needed lr 0.3 for 5.26 cm; tanh 5.16 against sigmoid 6.58 and ReLU 8.25; 128×128 best at 3.65 cm.
- **On the GA's gaits** (9 gaits rebuilt through each network and walked): per-leg 2.90 cm, keeping 100% of the GA's distance; whole-body 7.19 cm, 77%. 16–19% of the GA's angles lie outside the training-pose ranges (mostly thighs at the −1.57 limit), where the per-leg error rises from about 0.9 cm to 5–6 cm.
- **Foot-path gaits:** stance feet still, swing lifted, back-to-front ripple, all through the per-leg network. Best hand-set gait 2.53 m in 4 cycles; the footwide_s2 settings (from our earlier GA) 6.54 m.
- **PyTorch:** gradients agree to 6.8e-16; identical losses and test error.

## Notes
- Original project (GA + first NN versions, read-only reference): the `AI project` folder next to this one; reasons and history in `spider_cw/docs/nn_design.txt`, `ik_comparison.md` and `decisions.md`.
- Self-contained: the Webots world, proto and controllers are in `webots/` (`gait_measure` measures exactly as the GA trainer's measure mode did: same numbers to the last digit). `part2_nn/ik/webots.py` gives each parallel Webots its own port.
- The module page also asks for a 2000-word report (±10%), not written yet.
- Never copy `Info/` or the brief into this repo (it is public).
- Deadline: 2 Dec 2026, 13:00.
