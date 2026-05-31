"""
diffusion.py
------------
Forward (q) and reverse (DDIM) processes for the drum DDPM.

Schedule
~~~~~~~~
Cosine alpha-bar schedule from Nichol & Dhariwal (2021):

    \\bar{α}_t = cos^2( (t/T + s) / (1 + s) * π/2 ),   s = 0.008

We pre-compute the chain of α, ᾱ, β, √ᾱ, √(1-ᾱ) once at construction.

Forward
~~~~~~~
    x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε,   ε ∼ N(0, I)

Training loss is plain ε-MSE:

    L = E_{t, x_0, ε} ‖ ε − ε_θ(x_t, t, y) ‖^2

Inference uses DDIM (η=0 by default → deterministic, 50 steps for good
drum quality on this signal class).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from config import DDPMConfig


@dataclass
class Schedule:
    betas: tf.Tensor                # (T,)
    alphas: tf.Tensor               # (T,)
    alpha_bar: tf.Tensor            # (T,)
    sqrt_alpha_bar: tf.Tensor       # (T,)
    sqrt_one_minus_ab: tf.Tensor    # (T,)


def _cosine_alpha_bar(T: int, s: float = 0.008) -> np.ndarray:
    t = np.linspace(0, T, T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return f / f[0]


def make_schedule(cfg: DDPMConfig) -> Schedule:
    T = cfg.n_train_timesteps
    if cfg.beta_schedule == "cosine":
        ab = _cosine_alpha_bar(T)
        betas = np.clip(1 - ab[1:] / ab[:-1], a_min=1e-8, a_max=0.999)
    else:
        betas = np.linspace(1e-4, 0.02, T)
    alphas = 1.0 - betas
    alpha_bar = np.cumprod(alphas)

    return Schedule(
        betas=tf.constant(betas, tf.float32),
        alphas=tf.constant(alphas, tf.float32),
        alpha_bar=tf.constant(alpha_bar, tf.float32),
        sqrt_alpha_bar=tf.constant(np.sqrt(alpha_bar), tf.float32),
        sqrt_one_minus_ab=tf.constant(np.sqrt(1.0 - alpha_bar), tf.float32),
    )


# ---------------------------------------------------------------------------
# Forward process — used at training time
# ---------------------------------------------------------------------------
def q_sample(x0: tf.Tensor, t: tf.Tensor, sched: Schedule, noise: tf.Tensor
             ) -> tf.Tensor:
    """x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε  (matches x0.dtype for AMP friendliness)"""
    sab = tf.cast(tf.gather(sched.sqrt_alpha_bar, t), x0.dtype)
    somab = tf.cast(tf.gather(sched.sqrt_one_minus_ab, t), x0.dtype)
    sab = sab[:, None, None]
    somab = somab[:, None, None]
    return sab * x0 + somab * noise


# ---------------------------------------------------------------------------
# Reverse process — DDIM sampling
# ---------------------------------------------------------------------------
def ddim_sample(
    model: tf.keras.Model,
    cfg: DDPMConfig,
    sched: Schedule,
    y: tf.Tensor,
    steps: int | None = None,
    eta: float | None = None,
    seed: int | None = None,
) -> tf.Tensor:
    """Generate clean waveforms from pure noise via DDIM.

    Args:
        y: (B,) class ids — one waveform per entry.

    Returns:
        (B, audio_length, 1) tensor in roughly [-1, 1].
    """
    steps = steps or cfg.ddim_sample_steps
    eta = cfg.ddim_eta if eta is None else eta
    B = int(tf.shape(y)[0])
    T = cfg.n_train_timesteps

    if seed is not None:
        tf.random.set_seed(seed)

    # Pick `steps` evenly-spaced indices from the training schedule.
    step_indices = np.linspace(0, T - 1, steps, dtype=np.int64)[::-1]

    x = tf.random.normal((B, cfg.audio_length, 1))

    for i, t_now in enumerate(step_indices):
        t_batch = tf.fill([B], int(t_now))
        eps = model(x, t_batch, y, training=False)

        ab_t = sched.alpha_bar[t_now]
        # ᾱ at the previous (i.e. less-noisy) step
        if i + 1 < len(step_indices):
            ab_prev = sched.alpha_bar[int(step_indices[i + 1])]
        else:
            ab_prev = tf.constant(1.0)

        # Predicted x_0 from ε-prediction
        x0_pred = (x - tf.sqrt(1.0 - ab_t) * eps) / tf.sqrt(ab_t)
        x0_pred = tf.clip_by_value(x0_pred, -1.0, 1.0)

        # DDIM update with optional stochasticity η
        sigma = eta * tf.sqrt(
            (1.0 - ab_prev) / (1.0 - ab_t) * (1.0 - ab_t / ab_prev)
        )
        dir_xt = tf.sqrt(tf.maximum(1.0 - ab_prev - sigma ** 2, 0.0)) * eps
        noise = tf.random.normal(tf.shape(x)) if eta > 0 else 0.0
        x = tf.sqrt(ab_prev) * x0_pred + dir_xt + sigma * noise

    return tf.clip_by_value(x, -1.0, 1.0)
