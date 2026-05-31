"""
train.py
--------
DDPM training loop for the 1-D drum U-Net.

Highlights:
    * AdamW + linear-warmup + cosine-to-min schedule
    * Mixed precision (fp16 compute, fp32 master weights)
    * EMA copy of the weights — used for sampling
    * Periodic class-conditional WAV samples written to samples/epoch_*.wav
    * Best-loss checkpoint to outputs/checkpoints/best.weights.h5
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf
from tensorflow.keras import mixed_precision

from config import DDPMConfig
from dataset import make_dataset
from diffusion import make_schedule, q_sample, ddim_sample
from model import build_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class EMA:
    """Exponential moving average of model weights, kept on CPU."""

    def __init__(self, model: tf.keras.Model, decay: float):
        self.decay = decay
        self.shadow: List[tf.Variable] = [
            tf.Variable(v.numpy(), trainable=False, dtype=v.dtype, name=f"ema_{v.name}")
            for v in model.trainable_variables
        ]

    def update(self, model: tf.keras.Model) -> None:
        for ema_v, v in zip(self.shadow, model.trainable_variables):
            ema_v.assign(self.decay * ema_v + (1.0 - self.decay) * v)

    def copy_to(self, model: tf.keras.Model) -> List[tf.Tensor]:
        backup = [v.numpy() for v in model.trainable_variables]
        for ema_v, v in zip(self.shadow, model.trainable_variables):
            v.assign(ema_v)
        return backup

    def restore(self, model: tf.keras.Model, backup: List[tf.Tensor]) -> None:
        for v, b in zip(model.trainable_variables, backup):
            v.assign(b)


def lr_schedule(step: int, cfg: DDPMConfig, total_steps: int) -> float:
    if step < cfg.warmup_steps:
        return cfg.peak_lr * (step + 1) / max(1, cfg.warmup_steps)
    # cosine to min_lr
    progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return cfg.min_lr + 0.5 * (cfg.peak_lr - cfg.min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def _write_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")


def _save_samples(model, cfg: DDPMConfig, sched, epoch: int) -> None:
    classes = []
    for cls_id in range(cfg.n_classes):
        classes += [cls_id] * cfg.n_samples_per_class
    y = tf.constant(classes, dtype=tf.int32)
    wavs = ddim_sample(model, cfg, sched, y).numpy()  # (B, T, 1)
    for i, cls_id in enumerate(classes):
        name = cfg.class_names[cls_id]
        out = Path(cfg.sample_dir) / f"epoch{epoch:03d}_{name}_{i:02d}.wav"
        _write_wav(out, wavs[i, :, 0], cfg.sample_rate)


# ---------------------------------------------------------------------------
# Main training entrypoint
# ---------------------------------------------------------------------------
def train(cfg: DDPMConfig) -> Dict[str, list]:
    cfg.validate()
    if cfg.mixed_precision:
        mixed_precision.set_global_policy("mixed_float16")

    tf.random.set_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ---- data ---------------------------------------------------------------
    train_ds = make_dataset(cfg, split="train", training=True)
    val_ds = make_dataset(cfg, split="val", training=False)

    # Count training examples so we can size the LR schedule.
    n_train = sum(
        1 for _ in tf.data.TFRecordDataset(
            tf.io.gfile.glob(str(Path(cfg.proc_data_dir) / "train" / "*.tfrecord"))
        )
    )
    steps_per_epoch = max(1, n_train // cfg.per_device_batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    print(f"[train] {n_train} train clips, {steps_per_epoch} steps/epoch, "
          f"{total_steps} total steps")

    # ---- model & schedule --------------------------------------------------
    model = build_model(cfg)
    n_params = sum(int(np.prod(v.shape)) for v in model.trainable_variables)
    print(f"[train] model parameters: {n_params:,}")

    sched = make_schedule(cfg)

    # Optimizer — Keras AdamW. Keras 3 LossScaleOptimizer handles AMP scaling
    # internally; we just wrap and use apply_gradients normally.
    base_opt = tf.keras.optimizers.AdamW(
        learning_rate=cfg.peak_lr,
        weight_decay=cfg.weight_decay,
        beta_1=0.9, beta_2=0.999,
        clipnorm=cfg.grad_clip_norm,
    )
    optimizer = (
        tf.keras.mixed_precision.LossScaleOptimizer(base_opt)
        if cfg.mixed_precision else base_opt
    )
    ema = EMA(model, cfg.ema_decay)

    # ---- step function ------------------------------------------------------
    compute_dtype = (
        tf.float16 if cfg.mixed_precision else tf.float32
    )

    @tf.function
    def train_step(wav: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        x0 = tf.cast(wav[..., None], compute_dtype)          # (B, T, 1)
        B = tf.shape(x0)[0]
        t = tf.random.uniform(
            (B,), minval=0, maxval=cfg.n_train_timesteps, dtype=tf.int32)
        noise = tf.random.normal(tf.shape(x0), dtype=compute_dtype)
        x_t = q_sample(x0, t, sched, noise)

        with tf.GradientTape() as tape:
            eps_pred = model(x_t, t, y, training=True)
            loss = tf.reduce_mean(tf.square(eps_pred - noise))
            loss = tf.cast(loss, tf.float32)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def val_step(wav: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        x0 = tf.cast(wav[..., None], compute_dtype)
        B = tf.shape(x0)[0]
        t = tf.random.uniform(
            (B,), minval=0, maxval=cfg.n_train_timesteps, dtype=tf.int32)
        noise = tf.random.normal(tf.shape(x0), dtype=compute_dtype)
        x_t = q_sample(x0, t, sched, noise)
        eps_pred = model(x_t, t, y, training=False)
        return tf.cast(tf.reduce_mean(tf.square(eps_pred - noise)), tf.float32)

    # ---- loop ---------------------------------------------------------------
    history = {"train_loss": [], "val_loss": [], "lr": []}
    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    global_step = 0

    iterator = iter(train_ds)
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_losses = []
        for _ in range(steps_per_epoch):
            # Cosine LR with warmup
            lr = lr_schedule(global_step, cfg, total_steps)
            optimizer.learning_rate.assign(lr)

            wav, y = next(iterator)
            y = tf.cast(y, tf.int32)
            loss = train_step(wav, y)
            train_losses.append(float(loss.numpy()))
            ema.update(model)
            global_step += 1

        val_losses = [float(val_step(w, tf.cast(y, tf.int32)).numpy())
                      for w, y in val_ds]
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(float(optimizer.learning_rate.numpy()))

        dt = time.time() - t0
        print(f"[epoch {epoch:3d}] train={train_loss:.4f}  val={val_loss:.4f}  "
              f"lr={history['lr'][-1]:.2e}  {dt:.1f}s")

        # Save best (val) checkpoint
        if val_loss < best_val:
            best_val = val_loss
            model.save_weights(str(ckpt_dir / "best.weights.h5"))
        model.save_weights(str(ckpt_dir / "last.weights.h5"))

        # Periodic samples — generated with the EMA weights
        if epoch % cfg.sample_every_epochs == 0 or epoch == cfg.epochs:
            backup = ema.copy_to(model)
            try:
                _save_samples(model, cfg, sched, epoch)
            finally:
                ema.restore(model, backup)

    # Persist EMA weights as the canonical model for inference.
    backup = ema.copy_to(model)
    model.save_weights(str(ckpt_dir / "ema.weights.h5"))
    ema.restore(model, backup)

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.output_dir) / "history.json").write_text(json.dumps(history, indent=2))
    cfg.to_json(Path(cfg.output_dir) / "active_config.json")
    return history
