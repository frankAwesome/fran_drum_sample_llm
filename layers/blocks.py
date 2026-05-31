"""
blocks.py
---------
1-D ResBlock + 1-D self-attention for the diffusion U-Net.

Tensor shape convention: (B, T, C) where T is time and C is channels.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


class GroupNorm1D(layers.Layer):
    """Channel-axis GroupNorm for (B, T, C) tensors."""

    def __init__(self, groups: int = 8, eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups
        self.eps = eps

    def build(self, input_shape):
        c = int(input_shape[-1])
        # Snap groups down to a factor of c. Channels at every level should
        # already be divisible by 8, but be defensive in case a user retunes.
        g = self.groups
        while c % g != 0 and g > 1:
            g -= 1
        self.groups_eff = g
        # Force fp32 for the affine params even under mixed precision —
        # otherwise the running normalization math drifts and Keras refuses
        # to add an fp16 bias to an fp32 activation.
        self.gamma = self.add_weight(
            name="gamma", shape=(c,), initializer="ones",
            trainable=True, dtype="float32")
        self.beta = self.add_weight(
            name="beta", shape=(c,), initializer="zeros",
            trainable=True, dtype="float32")

    def call(self, x: tf.Tensor) -> tf.Tensor:
        b = tf.shape(x)[0]
        t = tf.shape(x)[1]
        c = x.shape[-1]
        g = self.groups_eff
        # Cast for numerical stability under fp16.
        x_f = tf.cast(x, tf.float32)
        x_g = tf.reshape(x_f, (b, t, g, c // g))
        mean, var = tf.nn.moments(x_g, axes=[1, 3], keepdims=True)
        x_g = (x_g - mean) * tf.math.rsqrt(var + self.eps)
        x_f = tf.reshape(x_g, (b, t, c))
        # Cast affine params explicitly — under Keras 3 mixed-precision
        # autocast they may otherwise arrive as fp16 mid-op.
        gamma = tf.cast(self.gamma, tf.float32)
        beta = tf.cast(self.beta, tf.float32)
        x_f = x_f * gamma + beta
        return tf.cast(x_f, x.dtype)


class ResBlock1D(layers.Layer):
    """GroupNorm → SiLU → Conv1D → +FiLM(cond) → GroupNorm → SiLU → Drop → Conv1D + skip."""

    def __init__(self, out_channels: int, cond_dim: int, dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.out_channels = out_channels
        self.norm1 = GroupNorm1D(groups=8)
        self.conv1 = layers.Conv1D(out_channels, 3, padding="same")
        # FiLM: cond projected to (2*C) — split into scale & shift
        self.cond_proj = layers.Dense(2 * out_channels)
        self.norm2 = GroupNorm1D(groups=8)
        self.dropout = layers.Dropout(dropout)
        self.conv2 = layers.Conv1D(out_channels, 3, padding="same",
                                   kernel_initializer="zeros")
        self.skip: layers.Layer | None = None

    def build(self, input_shape):
        in_c = int(input_shape[-1])
        if in_c != self.out_channels:
            self.skip = layers.Conv1D(self.out_channels, 1, padding="same")
        super().build(input_shape)

    def call(self, x: tf.Tensor, cond: tf.Tensor, training=False) -> tf.Tensor:
        h = self.norm1(x)
        h = tf.nn.silu(h)
        h = self.conv1(h)

        # FiLM: (B, 2C) -> scale (B,1,C), shift (B,1,C)
        scale_shift = self.cond_proj(tf.nn.silu(cond))
        scale, shift = tf.split(scale_shift, 2, axis=-1)
        h = h * (1.0 + scale[:, None, :]) + shift[:, None, :]

        h = self.norm2(h)
        h = tf.nn.silu(h)
        h = self.dropout(h, training=training)
        h = self.conv2(h)

        if self.skip is not None:
            x = self.skip(x)
        return x + h


class SelfAttention1D(layers.Layer):
    """Plain multi-head self-attention over the time axis."""

    def __init__(self, channels: int, n_heads: int = 4, **kwargs):
        super().__init__(**kwargs)
        assert channels % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = channels // n_heads
        self.norm = GroupNorm1D(groups=8)
        self.qkv = layers.Conv1D(channels * 3, 1)
        self.proj = layers.Conv1D(channels, 1, kernel_initializer="zeros")

    def call(self, x: tf.Tensor) -> tf.Tensor:
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = tf.split(qkv, 3, axis=-1)

        b = tf.shape(x)[0]
        t = tf.shape(x)[1]

        def _split_heads(z):
            z = tf.reshape(z, (b, t, self.n_heads, self.head_dim))
            return tf.transpose(z, (0, 2, 1, 3))  # (B, H, T, Dh)

        q, k, v = map(_split_heads, (q, k, v))
        scale = tf.cast(self.head_dim, q.dtype) ** -0.5
        attn = tf.matmul(q, k, transpose_b=True) * scale
        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.matmul(attn, v)                            # (B, H, T, Dh)
        out = tf.transpose(out, (0, 2, 1, 3))
        out = tf.reshape(out, (b, t, self.n_heads * self.head_dim))
        return x + self.proj(out)


class Downsample1D(layers.Layer):
    """Strided conv: T → T/2 (channels unchanged)."""

    def __init__(self, channels: int, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv1D(channels, 3, strides=2, padding="same")

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return self.conv(x)


class Upsample1D(layers.Layer):
    """Nearest-neighbor T→2T + conv (no checkerboard artifacts)."""

    def __init__(self, channels: int, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv1D(channels, 3, padding="same")

    def call(self, x: tf.Tensor) -> tf.Tensor:
        x = tf.repeat(x, repeats=2, axis=1)
        return self.conv(x)
