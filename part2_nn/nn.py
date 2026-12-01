"""Our neural network, written from scratch with numpy (no ML libraries).

It has the forward pass, backpropagation, MSE loss, SGD and Adam, mini-batch training with early
stopping, saving/loading and a gradient check. PyTorch is only used in compare_pytorch.py.

Example:
    model = MLP([3, 128, 128, 24], hidden="tanh", output="tanh")
    hist = train(model, X, Y, Xval, Yval, Adam(1e-3), epochs=500, batch_size=512, patience=40)
    save(model, "model.npz"); model, extra = load("model.npz")

X has shape (samples, inputs) and Y has shape (samples, outputs).
Self-check: python -m part2_nn.nn
"""
import numpy as np

# each activation: (the function, its derivative written using the output y)
# using the output means we don't have to store the values before the activation
ACTIVATIONS = {
    "tanh": (np.tanh, lambda y: 1.0 - y ** 2),
    "relu": (lambda x: np.maximum(x, 0.0), lambda y: (y > 0).astype(float)),
    "sigmoid": (lambda x: 1.0 / (1.0 + np.exp(-x)), lambda y: y * (1.0 - y)),
    "linear": (lambda x: x, lambda y: np.ones_like(y)),
}


class MLP:
    """Fully connected network. sizes = [inputs, hidden1, ..., outputs].
    Weights start with Xavier initialisation (He for ReLU) so the signals don't vanish or explode."""

    def __init__(self, sizes, hidden="tanh", output="tanh", seed=0):
        if hidden not in ACTIVATIONS or output not in ACTIVATIONS:
            raise ValueError(f"activations must be one of {list(ACTIVATIONS)}")
        rng = np.random.default_rng(seed)
        self.sizes, self.hidden, self.output = list(sizes), hidden, output
        self.params = []                                   # [W0, b0, W1, b1, ...]
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            act = output if i == len(sizes) - 2 else hidden
            std = np.sqrt(2.0 / n_in) if act == "relu" else np.sqrt(2.0 / (n_in + n_out))
            self.params += [rng.normal(0.0, std, (n_in, n_out)), np.zeros(n_out)]
        self.grads = [np.zeros_like(p) for p in self.params]

    def _acts(self):
        """Activation of each layer (the last layer uses the output activation)."""
        n = len(self.sizes) - 1
        return [self.output if i == n - 1 else self.hidden for i in range(n)]

    def forward(self, X):
        """Forward pass. Saves each layer's output because backward() needs them."""
        self.outs = [np.asarray(X, dtype=float)]
        for i, act in enumerate(self._acts()):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            self.outs.append(ACTIVATIONS[act][0](self.outs[-1] @ W + b))
        return self.outs[-1]

    def backward(self, dY):
        """Backpropagation. dY is dLoss/dOutput. Fills self.grads in the same order as self.params."""
        delta = None
        for i in reversed(range(len(self.sizes) - 1)):
            act = self._acts()[i]
            y, a_prev = self.outs[i + 1], self.outs[i]       # output and input of this layer
            # gradient coming into this layer: dY for the last layer, otherwise the next layer's delta times its weights
            d_out = dY if delta is None else delta @ self.params[2 * (i + 1)].T
            # chain rule through the activation
            delta = d_out * ACTIVATIONS[act][1](y)
            self.grads[2 * i] = a_prev.T @ delta              # dL/dW
            self.grads[2 * i + 1] = delta.sum(axis=0)        # dL/db
        return self.grads


def mse(pred, target):
    """Mean squared error and its gradient. We use MSE because the outputs are angles (regression)
    and it punishes big errors more. L = mean((pred - target)^2) so dL/dpred = 2(pred - target)/N."""
    diff = pred - target
    return float(np.mean(diff ** 2)), 2.0 * diff / diff.size


class SGD:
    """Stochastic gradient descent with momentum: v = m*v - lr*g, then p = p + v."""

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr, self.momentum, self.v = lr, momentum, None

    def step(self, params, grads):
        """Update every parameter once."""
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.momentum
            v -= self.lr * g
            p += v


class Adam:
    """Adam optimiser (Kingma and Ba, 2015). Keeps a running average of the gradient (m) and of the
    gradient squared (v), so each weight gets its own step size."""

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        """Update every parameter once (t counts the steps)."""
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g                           # average gradient
            v *= self.b2
            v += (1 - self.b2) * g * g                       # average squared gradient
            # m and v start at 0 so we correct them at the start
            m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train(model, X, Y, Xval, Yval, optimizer, epochs=1000, batch_size=64, patience=100, seed=0, log_every=0,
          l2=0.0, restore_best=True):
    """Train with mini-batches and early stopping on the validation loss.
    l2 > 0 adds weight decay (only on the weights, not the biases).
    If restore_best is True the model keeps the weights from the best validation epoch,
    otherwise it keeps the last epoch. Returns the train and validation loss per epoch."""
    rng = np.random.default_rng(seed)
    hist = {"train": [], "val": [], "best_epoch": 0}
    best, best_params, wait = np.inf, [p.copy() for p in model.params], 0
    for epoch in range(epochs):
        order = rng.permutation(len(X))                   # shuffle every epoch
        for start in range(0, len(X), batch_size):
            idx = order[start:start + batch_size]
            _, d = mse(model.forward(X[idx]), Y[idx])     # forward pass
            grads = model.backward(d)                     # backpropagation
            if l2:                                        # weight decay (weights are at even indices)
                grads = [g + l2 * p if i % 2 == 0 else g for i, (g, p) in enumerate(zip(grads, model.params))]
            optimizer.step(model.params, grads)
        # record the losses for the loss curves
        hist["train"].append(mse(model.forward(X), Y)[0])
        hist["val"].append(mse(model.forward(Xval), Yval)[0])
        if log_every and epoch % log_every == 0:
            print(f"epoch {epoch:5d}  train {hist['train'][-1]:.6f}  val {hist['val'][-1]:.6f}", flush=True)
        if hist["val"][-1] < best:                        # new best validation loss
            best, best_params, wait, hist["best_epoch"] = hist["val"][-1], [p.copy() for p in model.params], 0, epoch
        else:
            wait += 1
            if wait >= patience:                          # early stopping
                break
    if restore_best:
        for p, q in zip(model.params, best_params):
            p[...] = q
    return hist


def save(model, path, **extra):
    """Save the weights, the layer sizes and any extra values to a .npz file."""
    arrays = {f"p{i}": p for i, p in enumerate(model.params)}
    np.savez(path, sizes=np.array(model.sizes), hidden=model.hidden, output=model.output, **arrays,
             **{f"extra_{k}": np.asarray(v) for k, v in extra.items()})


def load(path):
    """Load a model saved with save(). Returns (model, extra)."""
    with np.load(path) as f:
        model = MLP(f["sizes"].tolist(), str(f["hidden"]), str(f["output"]))
        for i in range(len(model.params)):
            model.params[i][...] = f[f"p{i}"]
        extra = {k[6:]: f[k] for k in f.files if k.startswith("extra_")}
    return model, extra


def gradient_check(model, X, Y, eps=1e-6):
    """Compare the backprop gradients with numerical ones, (L(p+eps) - L(p-eps)) / 2eps.
    Returns the biggest relative difference. Under 1e-5 means backprop is correct."""
    _, d = mse(model.forward(X), Y)
    analytic = [g.copy() for g in model.backward(d)]
    worst = 0.0
    for p, g in zip(model.params, analytic):
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps
            up = mse(model.forward(X), Y)[0]
            p[i] = old - eps
            down = mse(model.forward(X), Y)[0]
            p[i] = old
            num = (up - down) / (2 * eps)
            worst = max(worst, abs(num - g[i]) / max(1e-8, abs(num) + abs(g[i])))
    return worst


if __name__ == "__main__":
    import os
    import tempfile

    # test 1: gradient check for every activation
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(8, 3)), rng.uniform(-0.9, 0.9, size=(8, 2))
    for hidden in ("tanh", "relu", "sigmoid"):
        for output in ("tanh", "linear"):
            err = gradient_check(MLP([3, 5, 4, 2], hidden, output, seed=1), X, Y)
            assert err < 1e-5, (hidden, output, err)
    print("gradient check passed for tanh/relu/sigmoid hidden x tanh/linear output")

    # test 2: both optimisers can learn a simple curve
    t = rng.uniform(0, 2 * np.pi, 400)
    Xs, Ys = np.column_stack([np.sin(t), np.cos(t)]), 0.8 * np.column_stack([np.sin(2 * t), np.cos(3 * t)])
    for opt in (SGD(0.05, 0.9), Adam(0.01)):
        m = MLP([2, 32, 32, 2], "tanh", "tanh", seed=0)
        h = train(m, Xs[:300], Ys[:300], Xs[300:], Ys[300:], opt, epochs=400, batch_size=32, patience=100)
        assert h["val"][h["best_epoch"]] < 0.01 * h["val"][0], (type(opt).__name__, h["val"][0], min(h["val"]))
        print(f"{type(opt).__name__:4s} converged: val loss {h['val'][0]:.4f} -> {min(h['val']):.6f}")

    # test 3: weight decay should make the weights smaller
    norms = []
    for l2 in (0.0, 1e-2):
        m_l2 = MLP([2, 32, 32, 2], "tanh", "tanh", seed=0)
        train(m_l2, Xs[:300], Ys[:300], Xs[300:], Ys[300:], Adam(0.01), epochs=100, patience=100, l2=l2)
        norms.append(sum(float((w ** 2).sum()) for w in m_l2.params[0::2]))
    assert norms[1] < norms[0], norms
    print(f"weight decay shrinks the weights: sum W^2 {norms[0]:.1f} -> {norms[1]:.1f}")

    # test 4: save and load give the same model
    path = os.path.join(tempfile.mkdtemp(), "m.npz")
    save(m, path, mean=np.arange(3.0))
    m2, extra = load(path)
    assert np.allclose(m2.forward(Xs), m.forward(Xs)) and np.allclose(extra["mean"], np.arange(3.0))
    print("save/load round trip passed\nnn self-check passed")
