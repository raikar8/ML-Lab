"""
title: LayerNorm and RMSNorm backward by hand (NumPy) with a numerical gradient check
week: 6
day: 3
level: hard
time: 35
tags: numpy, backprop, layernorm, rmsnorm, gradient-check, interview-format
core: yes

"Write the backward pass of LayerNorm" is a recurring from-scratch prompt in 2025–26 ML coding rounds (hand-written
gradients appear in OpenAI and Anthropic reports). It tests whether you can backprop through a mean and a variance
without autograd. Work row-wise: `x` has shape `(N, D)`, normalisation is over the last axis.

1. `layernorm_forward(x, gamma, beta, eps)` → `(y, cache)`, `y = gamma · (x − μ) / sqrt(σ² + eps) + beta`
   with the **biased** variance.
2. `layernorm_backward(dy, cache)` → `(dx, dgamma, dbeta)`. Use the compact form
   `dx = (1/σ̂) · (dx̂ − mean(dx̂) − x̂ · mean(dx̂ · x̂))` where `x̂` is the normalised input and `dx̂ = dy · gamma`.
3. `rmsnorm_forward(x, gamma, eps)` → `(y, cache)`, `y = gamma · x / sqrt(mean(x²) + eps)`.
4. `rmsnorm_backward(dy, cache)` → `(dx, dgamma)`.
5. `numerical_grad(f, x, h)` → central-difference gradient of the scalar function `f` at `x` (any shape) — use it to
   check your answers. No autograd anywhere (tests forbid importing torch in this file).

Derivation for RMSNorm: with `r = sqrt(mean(x²) + eps)` and `g = dy · gamma`,
`dx = g / r − x · mean(g · x) / r³`.
"""

import numpy as np

def layernorm_forward(x, gamma, beta, eps=1e-5):
    raise NotImplementedError  # TODO: implement


def layernorm_backward(dy, cache):
    raise NotImplementedError  # TODO: implement


def rmsnorm_forward(x, gamma, eps=1e-6):
    raise NotImplementedError  # TODO: implement


def rmsnorm_backward(dy, cache):
    raise NotImplementedError  # TODO: implement


def numerical_grad(f, x, h=1e-5):
    raise NotImplementedError  # TODO: implement
