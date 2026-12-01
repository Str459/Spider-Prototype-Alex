# M33174 Spider Coursework - Group 8

Part 1 is a genetic algorithm (Kacper's GA, in `ga-part1-python/`) that makes walking gaits for the spider.
Part 2 is a neural network that we wrote from scratch in numpy. It is trained on the GA's gaits, so it can
make a gait for any walking speed. PyTorch is only used to compare against our network.

The network's input is `[sin(phase), cos(phase), speed]` and its output is the 24 joint angles, so for one
speed we run it for all 300 frames to get a whole gait.

## Folders

| Folder / file | What it is |
|---|---|
| `ga-part1-python/` | Part 1: `ga.py` (the GA), `run_part1.py` (runs the GA, checks the gait, makes the plots), `webots_mapping.py` (converts the gait to the Webots robot), `sweep_strides.py` (runs the GA at different strides for Part 2), and a Webots world in `Webots GA/` |
| `data/ga_gaits/` | the GA's gaits we train on (300 x 24 angles each), their measured speeds, and the Webots check |
| `part2_nn/nn.py` | the neural network (forward pass, backprop, SGD/Adam, early stopping, gradient check) |
| `part2_nn/speed_data.py` | makes the training data from the GA's gaits |
| `part2_nn/train_speed.py` | the experiments and the final model |
| `part2_nn/predict.py` | uses the network to make a gait for a speed |
| `part2_nn/benchmark.py` | compares the network's gaits with the GA's in Webots |
| `part2_nn/nn_plots.py` | the graphs |
| `part2_nn/compare_pytorch.py` | the same network in PyTorch |
| `part2_nn/measure_speeds.py`, `kinematics.py`, `webots.py` | helpers: measuring gaits in Webots and the robot's geometry |
| `webots/` | the Webots world, the robot and the controllers |
| `outputs/nn_speed/` and `ga-part1-python/results/` | our results and graphs |

## How to run

You need Python 3 with numpy and matplotlib (PyTorch only for the comparison) and Webots R2025a.
If Webots isn't in the default folder, set `WEBOTS_EXE`.

```bash
cd ga-part1-python
pip install -r requirements.txt
python run_part1.py               # Part 1: runs the GA, checks and plots -> results/
python sweep_strides.py           # GA at 10 strides -> results/stride_family/ (we copied 8 of them to data/ga_gaits/)
cd ..
python -m part2_nn.nn             # tests the network (gradient check)
python -m part2_nn.measure_speeds # walks the GA's gaits in Webots to get their speeds
python -m part2_nn.train_speed    # experiments + final model (takes about 20 min)
python -m part2_nn.nn_plots       # graphs -> outputs/nn_speed/
python -m part2_nn.benchmark      # network vs GA in Webots
python -m part2_nn.predict 0.30   # make a gait for 0.30 m per cycle
python -m part2_nn.compare_pytorch
```

To watch a gait, open `webots/worlds/spider.wbt` in Webots. It plays `nn_speed_0.290`, a gait from the network
at a speed the GA doesn't have. To play a different one, change `controllerArgs`, for example
`["../../../data/ga_gaits/stride_0.44.csv" "4.8" "start=pose"]` for the GA's own gait.

## Results

We used 8 of the GA's 10 strides. We left out 0.52 and 0.56 because they walk almost the same speed as the
gait next to them (within 0.01 m per cycle), which would confuse the network. The 8 gaits walk from 0.151 to
0.336 m per cycle.

The final network is 3 -> 128 -> 128 -> 24 with tanh and Adam (learning rate 0.001). On the test speed, which
it never saw in training, the angle error is 0.22 degrees. Just blending the two nearest GA gaits gets 0.18
degrees, so the blend is a bit better on angles, because these gaits change almost linearly with the stride.
The good thing about the network is that it's one model that works for any speed. In Webots its gaits walk 98%
of the GA's distance on average, and at in-between speeds it walks within -5% to +2% of the speed we asked for.
Its joints also move more smoothly (peak joint speed 0.30-0.39 rad/s compared to 1.28-1.59 rad/s for the GA).

The 16x16 network was almost as good as 128x128 (0.271 vs 0.268 degrees), so a smaller network would also work.

## Notes

- The GA uses fixed seeds so it gives the same gaits every time.
- The trained model is saved in `part2_nn/models/speed_model.npz`, so you don't need to retrain to run
  `predict`, `benchmark` or `nn_plots`.
- Retraining on a different computer can give slightly different numbers.
- To train on new gaits, put them in `data/ga_gaits/` (motor names as the header, 300 rows of angles),
  run `measure_speeds`, then run everything from `train_speed` onwards.
