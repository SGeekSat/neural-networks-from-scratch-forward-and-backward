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
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    if kind !='relu':
      raise ValueError('Unsupported activation'+kind)
    params = {}
    def forward(x):
      y = np.maximum(0,x)
      cache =x
      return y,cache
    def backward(dout,cache):
      dx = dout*(cache>0)
      return dx,{}
    return {
      'params':params,
      'forward':forward,
      'backward':backward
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

# Step 7 - make_sequential (not yet solved)
# TODO: implement

# Step 8 - forward_backward (not yet solved)
# TODO: implement

# Step 9 - make_optimizer (not yet solved)
# TODO: implement

# Step 10 - train_step (not yet solved)
# TODO: implement

# Step 11 - train (not yet solved)
# TODO: implement

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

