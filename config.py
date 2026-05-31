"""
config.py
---------
Single source of truth for the drum one-shot diffusion model.

`DDPMConfig` is a dataclass with JSON load/save so a run is reproducible
from a saved config.json alongside the weights.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List


@dataclass
class DDPMConfig:
    # ---- Audio --------------------------------------------------------------
    sample_rate: int = 16_000          # 16 kHz mono — power-of-two friendly
    audio_length: int = 16_384         # 1.024 s clips, divisible by 2^N
    n_classes: int = 3                 # kick / snare / hat
    class_names: List[str] = field(default_factory=lambda: ["kick", "snare", "hat"])

    # ---- 1D U-Net architecture ---------------------------------------------
    # Sized to fit a 16 GB consumer GPU (RTX 4070 Ti SUPER) at batch=16, fp32.
    base_channels: int = 32            # channels at the highest resolution
    channel_mults: List[int] = field(default_factory=lambda: [1, 2, 4, 4, 8, 8])
    # → channels at each level: 32, 64, 128, 128, 256, 256
    # → temporal length at each level: 16384, 8192, 4096, 2048, 1024, 512
    attn_resolutions: List[int] = field(default_factory=lambda: [1024, 512])
    res_blocks_per_level: int = 2
    dropout: float = 0.1
    time_embed_dim: int = 256          # sinusoidal -> MLP -> FiLM
    class_embed_dim: int = 256
    n_attn_heads: int = 4

    # ---- Diffusion ---------------------------------------------------------
    n_train_timesteps: int = 1_000
    beta_schedule: str = "cosine"      # "cosine" | "linear"
    prediction_type: str = "epsilon"   # what the U-Net predicts
    ddim_sample_steps: int = 50        # inference steps
    ddim_eta: float = 0.0              # 0 = deterministic DDIM

    # ---- Training ----------------------------------------------------------
    per_device_batch_size: int = 16
    grad_accum_steps: int = 1
    epochs: int = 200
    peak_lr: float = 2e-4
    min_lr: float = 1e-5
    warmup_steps: int = 1_000
    weight_decay: float = 0.0          # diffusion typically uses 0
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.9999
    mixed_precision: bool = True
    seed: int = 42

    # ---- Data --------------------------------------------------------------
    raw_data_dir: str = "data/raw"     # downloaded packs go here
    proc_data_dir: str = "data/proc"   # tfrecord shards live here
    shard_size: int = 1_000            # samples per tfrecord
    val_frac: float = 0.05
    augment_gain_db: float = 3.0       # ± random gain on the fly
    augment_polarity: bool = True       # 50% chance polarity flip (drums are symmetric)

    # ---- I/O ---------------------------------------------------------------
    output_dir: str = "outputs"
    checkpoint_dir: str = "outputs/checkpoints"
    log_dir: str = "outputs/logs"
    sample_dir: str = "samples"
    sample_every_epochs: int = 5
    n_samples_per_class: int = 4

    # ------------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------------
    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "DDPMConfig":
        data = json.loads(Path(path).read_text())
        return cls(**data)

    def n_levels(self) -> int:
        return len(self.channel_mults)

    def validate(self) -> None:
        assert self.audio_length % (2 ** (self.n_levels() - 1)) == 0, (
            f"audio_length={self.audio_length} must be divisible by "
            f"2^(n_levels-1)={2 ** (self.n_levels() - 1)}"
        )
        assert self.n_classes == len(self.class_names)
        assert self.beta_schedule in ("cosine", "linear")
        assert self.prediction_type in ("epsilon", "v")


DEFAULT_CONFIG = DDPMConfig()
