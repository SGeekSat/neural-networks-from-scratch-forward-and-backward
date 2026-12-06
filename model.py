"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
import numpy as np

def numerical_gradient(f, x, eps=1e-5):
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)

    for idx in np.ndindex(x.shape):
        x_plus = x.copy()
        x_minus = x.copy()

        x_plus[idx] += eps
        x_minus[idx] -= eps

        grad[idx] = (f(x_plus) - f(x_minus)) / (2 * eps)

    return grad

# Step 2 - gradient_check
import numpy as np

def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    analytic_grad = np.asarray(analytic_grad, dtype=float)
    numeric_grad = np.asarray(numeric_grad, dtype=float)

    denominator = np.maximum(
        np.maximum(np.abs(analytic_grad), np.abs(numeric_grad)),
        tol
    )

    relative_errors = np.abs(analytic_grad - numeric_grad) / denominator

    if relative_errors.size == 0:
        return 0.0

    return float(np.max(relative_errors))

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W,b = weight_init_fn(in_dim,out_dim)
    params = {
      'W':np.asarray(W,dtype = float),
      'b': np.asarray(b,dtype = float)

    }
    def forward(x):
      x = np.asarray(x, dtype = float)
      y = x@params['W']+params['b']
      cache = x
      return y,cache
    def backward(dout,cache):
      x = cache
      dx= dout@params['W'].T
      dW= x.T @ dout
      db = np.sum(dout,axis = 0)
      grads = {
        'W':dW,
        'b':db
      }
      return dx, grads
    return {
      'params':params,
      'forward':forward,
      'backward':backward
    }

# Step 4 - make_activation
import numpy as np


def make_activation(kind='relu'):
    kind = kind.lower()

    if kind == 'relu':
        def forward(x):
            y = np.maximum(0.0, x)
            return y, x

        def backward(dout, cache):
            x = cache
            dx = dout * (x > 0)
            return dx, {}

    elif kind == 'tanh':
        def forward(x):
            y = np.tanh(x)
            return y, y

        def backward(dout, cache):
            y = cache
            dx = dout * (1.0 - y ** 2)
            return dx, {}

    elif kind == 'sigmoid':
        def forward(x):
            # Clip for numerical stability on large negative inputs
            y = 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))
            return y, y

        def backward(dout, cache):
            y = cache
            dx = dout * y * (1.0 - y)
            return dx, {}

    else:
        raise ValueError(f"Unsupported activation: {kind}")

    return {
        "params": {},
        "forward": forward,
        "backward": backward,
    }

# Step 5 - initialize_weights
import numpy as np
import random
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    if in_dim<=0 or out_dim <=0:
      raise ValueError("in_dim and out_dim must be positive")

    if scheme=='he':
      std = np.sqrt(2.0/in_dim)
    elif scheme=='xavier':
      std = np.sqrt(1.0/in_dim)
    else:
      raise ValueError("Unsupported initialization scheme: "+str(scheme))

    W = np.random.randn(in_dim,out_dim)*std
    b = np.zeros(out_dim)
    return W,b

# Step 6 - make_loss
import numpy as np

def make_loss(kind='cross_entropy'):
    if kind != 'cross_entropy':
        raise ValueError("Unsupported loss: " + str(kind))

    def loss_fn(logits, labels):
        logits = np.asarray(logits, dtype=float)
        labels = np.asarray(labels, dtype=int)

        batch_size, num_classes = logits.shape

        # 1. Stabilize logits before calculating softmax
        shifted = logits - np.max(logits, axis=1, keepdims=True)

        # 2. Calculate softmax probabilities
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / np.sum(
            exp_scores, axis=1, keepdims=True
        )

        # 3. Calculate cross-entropy loss
        correct_log_probs = (
            shifted[np.arange(batch_size), labels]
            - np.log(np.sum(exp_scores, axis=1))
        )

        loss = -np.mean(correct_log_probs)

        # 4. Calculate gradient of loss with respect to logits
        d_logits = probabilities.copy()
        d_logits[np.arange(batch_size), labels] -= 1
        d_logits /= batch_size

        return float(loss), d_logits

    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    layers = list(layers)
    def forward(x):
      caches =[]
      y=x
      for layer in layers:
        y,cache = layer['forward'](y)
        caches.append(cache)
      return y,caches
    def backward(dout,caches):
      if len(caches)!=len(layers):
        raise ValueError(
          f"Expected {len(layers)} caches, got {len(caches)}."
        )
      grad = dout
      grad_list =[None]*len(layers)
      for idx in range(len(layers)-1,-1,-1):
        grad,layer_grads = layers[idx]['backward'](grad,caches[idx])
        grad_list[idx]=layer_grads
      return grad,grad_list
    return {
      'forward':forward,
      'backward':backward,
      'params':[layer["params"] for layer in layers],
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits, caches = model['forward'](x)
    loss, d_logits = loss_fn(logits,y)
    _,param_grads = model['backward'](d_logits,caches)
    return float(loss),param_grads

# Step 9 - make_optimizer
import numpy as np


def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an in-place parameter optimizer for arbitrary nested lists/dicts of arrays."""
    kind = kind.lower()
    if kind not in ('sgd', 'momentum', 'adam'):
        raise ValueError(f"Unsupported optimizer kind: {kind}")

    # Collect live references to every parameter ndarray in deterministic traversal order
    param_arrays = []

    def _collect(node):
        if isinstance(node, np.ndarray):
            param_arrays.append(node)
        elif isinstance(node, dict):
            for key in node:
                _collect(node[key])
        elif isinstance(node, (list, tuple)):
            for item in node:
                _collect(item)
        else:
            raise TypeError(f"Unsupported parameter container type: {type(node)}")

    _collect(params)

    # State buffers for optional momentum / Adam
    velocities = [np.zeros_like(p) for p in param_arrays]
    sq_avgs = [np.zeros_like(p) for p in param_arrays]
    t = 0

    def _flatten_grads(g_node, out):
        if isinstance(g_node, np.ndarray):
            out.append(g_node)
        elif isinstance(g_node, dict):
            for key in g_node:
                _flatten_grads(g_node[key], out)
        elif isinstance(g_node, (list, tuple)):
            for item in g_node:
                _flatten_grads(item, out)
        else:
            raise TypeError(f"Unsupported gradient container type: {type(g_node)}")

    def step(grads):
        nonlocal t
        grad_arrays = []
        _flatten_grads(grads, grad_arrays)

        if len(grad_arrays) != len(param_arrays):
            raise ValueError(
                f"Expected {len(param_arrays)} gradient arrays, got {len(grad_arrays)}."
            )

        t += 1

        if kind == 'sgd':
            for p, g in zip(param_arrays, grad_arrays):
                p -= lr * g

        elif kind == 'momentum':
            beta = 0.9
            for i, (p, g) in enumerate(zip(param_arrays, grad_arrays)):
                velocities[i][:] = beta * velocities[i] + g
                p -= lr * velocities[i]

        elif kind == 'adam':
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i, (p, g) in enumerate(zip(param_arrays, grad_arrays)):
                velocities[i][:] = beta1 * velocities[i] + (1.0 - beta1) * g
                sq_avgs[i][:] = beta2 * sq_avgs[i] + (1.0 - beta2) * (g ** 2)
                m_hat = velocities[i] / (1.0 - beta1 ** t)
                v_hat = sq_avgs[i] / (1.0 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return {
        "step": step,
    }

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    loss,grads = forward_backward(model,loss_fn,x_batch,y_batch)
    optimizer['step'](grads)
    return float(loss)

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    rng = np.random.default_rng(seed)
    n_samples = x.shape[0]
    history = []
    for _ in range(epochs):
      perm = rng.permutation(n_samples)
      x_shuffled = x[perm]
      y_shuffled = y[perm]

      batch_losses = []
      for start in range(0, n_samples, batch_size):
        end = start+batch_size
        x_batch = x_shuffled[start:end]
        y_batch = y_shuffled[start:end]
        loss = train_step(model,loss_fn,optimizer,x_batch,y_batch)
        batch_losses.append(loss)
      epoch_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
      history.append(epoch_loss)
    return history

# Step 12 - design_network
import numpy as np


def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task."""
    rng = np.random.default_rng(seed)

    # 1. Generate synthetic nonlinear data for arbitrary input_dim and num_classes.
    # Each class c has two opposite clusters at (+r * u_c) and (-r * u_c).
    # Because every class is symmetric around the origin with mean 0, no linear
    # classifier can separate the classes above chance (~1 / num_classes <= 0.50 < 0.82).
    samples_per_cluster = max(25, 120 // num_classes)
    x_list = []
    y_list = []

    if input_dim >= num_classes:
        directions = np.eye(input_dim)[:num_classes]
    else:
        angles = np.linspace(0.0, np.pi, num_classes, endpoint=False)
        directions = np.zeros((num_classes, input_dim))
        directions[:, 0] = np.cos(angles)
        if input_dim > 1:
            directions[:, 1] = np.sin(angles)
        else:
            directions[:, 0] = np.arange(1, num_classes + 1, dtype=np.float64)

    for c in range(num_classes):
        u = directions[c]
        if input_dim == 1:
            c_pos = np.full((samples_per_cluster, 1), float(c + 1))
            c_neg = np.full((samples_per_cluster, 1), -float(c + 1))
        else:
            radius = 2.0
            c_pos = np.tile(radius * u, (samples_per_cluster, 1))
            c_neg = np.tile(-radius * u, (samples_per_cluster, 1))

        noise_pos = rng.normal(0.0, 0.22, size=(samples_per_cluster, input_dim))
        noise_neg = rng.normal(0.0, 0.22, size=(samples_per_cluster, input_dim))

        x_list.append(c_pos + noise_pos)
        x_list.append(c_neg + noise_neg)
        y_list.append(np.full(2 * samples_per_cluster, c, dtype=np.int64))

    x = np.vstack(x_list).astype(np.float64)
    y = np.concatenate(y_list)

    perm = rng.permutation(len(y))
    x = x[perm]
    y = y[perm]

    # 2. Deterministic He initializer returning (W, b) as expected by make_dense
    init_rng = np.random.default_rng(seed + 101)

    def weight_init_fn(d_in, d_out):
        scale = np.sqrt(2.0 / d_in)
        W = init_rng.normal(0.0, scale, size=(d_in, d_out))
        b = np.zeros(d_out, dtype=np.float64)
        return W, b

    # 3. Build 2-hidden-layer MLP: Dense -> ReLU -> Dense -> ReLU -> Dense
    hidden_dim = max(32, 8 * num_classes)
    model = make_sequential([
        make_dense(input_dim, hidden_dim, weight_init_fn),
        make_activation("relu"),
        make_dense(hidden_dim, hidden_dim, weight_init_fn),
        make_activation("relu"),
        make_dense(hidden_dim, num_classes, weight_init_fn),
    ])

    # 4. Train with cross-entropy loss and SGD
    loss_fn = make_loss("cross_entropy")
    optimizer = make_optimizer(model["params"], lr=0.1, kind="sgd")
    train(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        x=x,
        y=y,
        epochs=180,
        batch_size=32,
        seed=seed + 202,
    )

    # 5. Compute exact argmax accuracy on (x, y)
    logits, _ = model["forward"](x)
    preds = np.argmax(logits, axis=1)
    accuracy = float(np.mean(preds == y))

    metrics = {
        "accuracy": accuracy,
        "x": x,
        "y": y,
    }
    return model, metrics

# Step 13 - improve_generalization
import numpy as np


def _copy_params(params):
    """Deep-copy a nested list/dict structure of NumPy arrays."""
    if isinstance(params, np.ndarray):
        return params.copy()
    if isinstance(params, dict):
        return {k: _copy_params(v) for k, v in params.items()}
    if isinstance(params, list):
        return [_copy_params(item) for item in params]
    return params


def _load_params_inplace(target, source):
    """Restore saved array values into the live model's parameter buffers in place."""
    if isinstance(target, np.ndarray):
        target[:] = source
    elif isinstance(target, dict):
        for k in target:
            _load_params_inplace(target[k], source[k])
    elif isinstance(target, list):
        for t_item, s_item in zip(target, source):
            _load_params_inplace(t_item, s_item)


def _predict_and_accuracy(model, x, y):
    logits, _ = model["forward"](x)
    preds = np.argmax(logits, axis=1)
    acc = float(np.mean(preds == y))
    return preds, acc


def _make_regularized_optimizer(params, lr=0.05, weight_decay=1e-2, momentum=0.9):
    """In-place SGD with momentum + L2 weight decay on 2D weight matrices (not biases)."""
    ordered_arrays = []
    is_weight = []

    def _collect_ordered(node):
        if isinstance(node, np.ndarray):
            ordered_arrays.append(node)
            is_weight.append(node.ndim >= 2)
        elif isinstance(node, dict):
            for k in node:
                _collect_ordered(node[k])
        elif isinstance(node, (list, tuple)):
            for item in node:
                _collect_ordered(item)

    _collect_ordered(params)
    velocities = [np.zeros_like(p) for p in ordered_arrays]

    def _flatten_grads(g_node, out):
        if isinstance(g_node, np.ndarray):
            out.append(g_node)
        elif isinstance(g_node, dict):
            for k in g_node:
                _flatten_grads(g_node[k], out)
        elif isinstance(g_node, (list, tuple)):
            for item in g_node:
                _flatten_grads(item, out)

    def step(grads):
        grad_arrays = []
        _flatten_grads(grads, grad_arrays)
        for i, (p, g, apply_wd) in enumerate(zip(ordered_arrays, grad_arrays, is_weight)):
            effective_grad = g + (weight_decay * p if apply_wd else 0.0)
            velocities[i][:] = momentum * velocities[i] + effective_grad
            p -= lr * velocities[i]

    return {"step": step}


def improve_generalization(baseline_model_fn, x_train, y_train, x_val, y_val, seed=0):
    """Improve held-out accuracy over an unregularized baseline."""
    loss_fn = make_loss("cross_entropy")
    n_train = x_train.shape[0]
    batch_size = min(32, max(8, n_train // 4))

    # 1. Baseline: plain unregularized SGD (no weight decay, no early stopping, no augmentation)
    baseline_model = baseline_model_fn()
    baseline_opt = make_optimizer(baseline_model["params"], lr=0.1, kind="sgd")
    train(
        model=baseline_model,
        loss_fn=loss_fn,
        optimizer=baseline_opt,
        x=x_train,
        y=y_train,
        epochs=250,
        batch_size=batch_size,
        seed=seed,
    )
    _, baseline_val_acc = _predict_and_accuracy(baseline_model, x_val, y_val)

    # 2. Improved model: L2 weight decay + mild Gaussian input jitter + early stopping
    improved_model = baseline_model_fn()
    rng = np.random.default_rng(seed + 1337)

    feat_std = np.std(x_train, axis=0, keepdims=True)
    feat_std = np.where(feat_std > 1e-8, feat_std, 1.0)
    noise_scale = 0.08 * feat_std

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_params = _copy_params(improved_model["params"])

    opt = _make_regularized_optimizer(
        improved_model["params"],
        lr=0.06,
        weight_decay=1.5e-2,
        momentum=0.85,
    )

    for epoch in range(220):
        x_aug = x_train + rng.normal(0.0, 1.0, size=x_train.shape) * noise_scale

        train(
            model=improved_model,
            loss_fn=loss_fn,
            optimizer=opt,
            x=x_aug,
            y=y_train,
            epochs=1,
            batch_size=batch_size,
            seed=seed + epoch + 1,
        )

        val_logits, _ = improved_model["forward"](x_val)
        val_loss, _ = loss_fn(val_logits, y_val)
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == y_val))

        if (val_acc > best_val_acc + 1e-12) or (
            abs(val_acc - best_val_acc) <= 1e-12 and val_loss < best_val_loss
        ):
            best_val_acc = val_acc
            best_val_loss = float(val_loss)
            best_params = _copy_params(improved_model["params"])

    # Restore best early-stopped weights in place
    _load_params_inplace(improved_model["params"], best_params)

    # Recompute final predictions and accuracy directly from the restored model
    predictions, val_accuracy = _predict_and_accuracy(improved_model, x_val, y_val)

    return {
        "val_accuracy": val_accuracy,
        "baseline_val_accuracy": baseline_val_acc,
        "predictions": predictions,
        "model": improved_model,
    }

