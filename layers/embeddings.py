"""
embeddings.py — timestep + class conditioning shared by every ResBlock.
"""
from __future__ import annotations

import math

import tensorflow as tf
from tensorflow.keras import layers


class SinusoidalTimestepEmbed(layers.Layer):
    """Standard transformer-style sinusoidal embedding for the diffusion step."""

    def __init__(self, dim: int, max_period: int = 10_000, **kwargs):
        super().__init__(**kwargs)
        assert dim % 2 == 0
        self.dim = dim
        self.max_period = max_period

    def call(self, t: tf.Tensor) -> tf.Tensor:
        # t: (B,) integer timesteps
        half = self.dim // 2
        freqs = tf.exp(
            -math.log(self.max_period)
            * tf.range(half, dtype=tf.float32) / float(half)
        )
        args = tf.cast(t, tf.float32)[:, None] * freqs[None, :]
        return tf.concat([tf.cos(args), tf.sin(args)], axis=-1)


class ConditionMLP(layers.Layer):
    """Project the sinusoidal timestep + class embedding into FiLM space.

    Output dim is the FiLM scale/shift width, sized per ResBlock.
    """

    def __init__(self, hidden: int, **kwargs):
        super().__init__(**kwargs)
        self.fc1 = layers.Dense(hidden, activation="swish")
        self.fc2 = layers.Dense(hidden)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return self.fc2(self.fc1(x))
