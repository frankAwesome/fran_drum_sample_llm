"""Quick structural sanity check: import everything, build the model,
forward pass, q_sample, one DDIM step. Runs on CPU in <1 minute."""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from config import DDPMConfig
from diffusion import ddim_sample, make_schedule, q_sample
from model import build_model


def main():
    # Tiny config so it's quick on CPU.
    cfg = DDPMConfig(
        audio_length=4096,            # 0.25s, still divisible by 2^5
        base_channels=16,
        channel_mults=[1, 2, 4, 4],   # 4 levels
        attn_resolutions=[512, 256],
        res_blocks_per_level=1,
        n_train_timesteps=100,
        ddim_sample_steps=10,
        per_device_batch_size=2,
        mixed_precision=False,
    )
    cfg.validate()

    model = build_model(cfg)
    n_params = sum(int(np.prod(v.shape)) for v in model.trainable_variables)
    print(f"model params: {n_params:,}")

    sched = make_schedule(cfg)
    x0 = tf.random.normal((2, cfg.audio_length, 1))
    t = tf.constant([10, 90], dtype=tf.int32)
    y = tf.constant([0, 1], dtype=tf.int32)
    noise = tf.random.normal(tf.shape(x0))

    x_t = q_sample(x0, t, sched, noise)
    eps_pred = model(x_t, t, y, training=True)
    loss = tf.reduce_mean(tf.square(eps_pred - noise))
    print(f"forward OK — x_t {x_t.shape}, eps_pred {eps_pred.shape}, "
          f"loss {float(loss):.4f}")

    samples = ddim_sample(model, cfg, sched, tf.constant([0, 1, 2]))
    print(f"DDIM OK — samples {samples.shape} "
          f"[min={float(tf.reduce_min(samples)):.2f}, "
          f"max={float(tf.reduce_max(samples)):.2f}]")

    print("smoke test PASSED")


if __name__ == "__main__":
    main()
