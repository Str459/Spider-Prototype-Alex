"""Copy a from-scratch numpy MLP (nn.MLP) into PyTorch, for the library comparisons only.

Used by part2_nn/compare_pytorch.py (option A) and part2_nn/ik/compare_pytorch.py (option E). PyTorch is never
used to train or run the real networks: only to check that our hand-written forward pass and
backpropagation compute the same thing as a standard library.
"""
import torch

ACT = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU, "sigmoid": torch.nn.Sigmoid, "linear": torch.nn.Identity}


def torch_copy(model):
    """A torch.nn.Sequential with the same layers, activations and weights (float64) as a numpy MLP."""
    layers = []
    for i, act in enumerate(model._acts()):
        W, b = model.params[2 * i], model.params[2 * i + 1]
        lin = torch.nn.Linear(W.shape[0], W.shape[1]).double()
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(W.T.copy()))      # torch stores (out, in), we store (in, out)
            lin.bias.copy_(torch.from_numpy(b.copy()))
        layers += [lin, ACT[act]()]
    return torch.nn.Sequential(*layers)
