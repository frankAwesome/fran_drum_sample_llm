"""
inference.py
------------
Load trained weights and emit a folder of class-conditional drum WAVs.

    python main.py --mode inference --n 16

writes:

    samples/inference/kick_00.wav ... kick_15.wav
    samples/inference/snare_00.wav ...
    samples/inference/hat_00.wav   ...
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf

from config import DDPMConfig
from diffusion import ddim_sample, make_schedule
from model import build_model


def _choose_weights(cfg: DDPMConfig) -> Path:
    ckpt = Path(cfg.checkpoint_dir)
    for name in ("ema.weights.h5", "best.weights.h5", "last.weights.h5"):
        p = ckpt / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No checkpoint found under {ckpt}")


def generate(cfg: DDPMConfig, n_per_class: int = 8,
             weights: Path | None = None) -> Path:
    cfg.validate()
    model = build_model(cfg)
    w = weights or _choose_weights(cfg)
    print(f"[infer] loading weights from {w}")
    model.load_weights(str(w))

    sched = make_schedule(cfg)
    out_dir = Path(cfg.sample_dir) / "inference"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls_id, name in enumerate(cfg.class_names):
        y = tf.fill([n_per_class], cls_id)
        wavs = ddim_sample(model, cfg, sched, y).numpy()  # (B, T, 1)
        for i in range(n_per_class):
            path = out_dir / f"{name}_{i:02d}.wav"
            sf.write(str(path), wavs[i, :, 0].astype(np.float32),
                     cfg.sample_rate, subtype="PCM_16")
        print(f"[infer] wrote {n_per_class} × {name} → {out_dir}")
    return out_dir
