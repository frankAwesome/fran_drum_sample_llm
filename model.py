"""
model.py — 1D U-Net diffusion backbone.

Structure (channels grow ×2 deeper; time shrinks /2):

    encoder: [ResBlock × N, (Attn at low res), Downsample] per level
    middle : ResBlock → SelfAttention → ResBlock
    decoder: [Concat(skip), ResBlock × N+1, (Attn at low res), Upsample] per level

Class conditioning is a learnable embedding table; the [time + class] vector
is broadcast into every ResBlock via FiLM.

For a 1.024-second 16 kHz drum clip and the default config this is ~25M params.
"""
from __future__ import annotations

from typing import List

import tensorflow as tf
from tensorflow.keras import layers, Model

from config import DDPMConfig
from layers.blocks import (
    Downsample1D,
    ResBlock1D,
    SelfAttention1D,
    Upsample1D,
    GroupNorm1D,
)
from layers.embeddings import ConditionMLP, SinusoidalTimestepEmbed


class DrumUNet1D(Model):
    def __init__(self, cfg: DDPMConfig, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

        # ---- conditioning ----------------------------------------------------
        self.t_embed = SinusoidalTimestepEmbed(cfg.time_embed_dim)
        self.t_mlp = ConditionMLP(cfg.time_embed_dim)
        # class 0..n_classes-1 → embedding; extra index for "unconditional"
        # (useful if we want classifier-free guidance later).
        self.class_embed = layers.Embedding(cfg.n_classes + 1, cfg.class_embed_dim)
        self.cond_proj = layers.Dense(cfg.time_embed_dim, activation="swish")

        # ---- stem ------------------------------------------------------------
        c0 = cfg.base_channels * cfg.channel_mults[0]
        self.stem = layers.Conv1D(c0, 5, padding="same")

        # ---- encoder ---------------------------------------------------------
        self.enc_blocks: List[List[layers.Layer]] = []
        self.enc_attn: List[List[layers.Layer | None]] = []
        self.downs: List[layers.Layer | None] = []

        T = cfg.audio_length
        prev_c = c0
        cond_dim = cfg.time_embed_dim
        for level, mult in enumerate(cfg.channel_mults):
            out_c = cfg.base_channels * mult
            level_blocks, level_attn = [], []
            for _ in range(cfg.res_blocks_per_level):
                level_blocks.append(
                    ResBlock1D(out_c, cond_dim, dropout=cfg.dropout))
                if T in cfg.attn_resolutions:
                    level_attn.append(
                        SelfAttention1D(out_c, n_heads=cfg.n_attn_heads))
                else:
                    level_attn.append(None)
                prev_c = out_c
            self.enc_blocks.append(level_blocks)
            self.enc_attn.append(level_attn)
            if level != len(cfg.channel_mults) - 1:
                self.downs.append(Downsample1D(out_c))
                T //= 2
            else:
                self.downs.append(None)

        # ---- middle ----------------------------------------------------------
        self.mid_res1 = ResBlock1D(prev_c, cond_dim, dropout=cfg.dropout)
        self.mid_attn = SelfAttention1D(prev_c, n_heads=cfg.n_attn_heads)
        self.mid_res2 = ResBlock1D(prev_c, cond_dim, dropout=cfg.dropout)

        # ---- decoder ---------------------------------------------------------
        self.dec_blocks: List[List[layers.Layer]] = []
        self.dec_attn: List[List[layers.Layer | None]] = []
        self.ups: List[layers.Layer | None] = []

        # Walk the encoder spec in reverse, applying N+1 ResBlocks per level
        # so we have one extra fusion-conv after each skip concat.
        for level, mult in reversed(list(enumerate(cfg.channel_mults))):
            out_c = cfg.base_channels * mult
            level_blocks, level_attn = [], []
            for _ in range(cfg.res_blocks_per_level + 1):
                level_blocks.append(
                    ResBlock1D(out_c, cond_dim, dropout=cfg.dropout))
                if T in cfg.attn_resolutions:
                    level_attn.append(
                        SelfAttention1D(out_c, n_heads=cfg.n_attn_heads))
                else:
                    level_attn.append(None)
            self.dec_blocks.append(level_blocks)
            self.dec_attn.append(level_attn)
            if level != 0:
                self.ups.append(Upsample1D(out_c))
                T *= 2
            else:
                self.ups.append(None)

        # ---- head ------------------------------------------------------------
        self.out_norm = GroupNorm1D(groups=8)
        self.out_conv = layers.Conv1D(1, 3, padding="same",
                                      kernel_initializer="zeros")

    # ------------------------------------------------------------------------
    def _cond(self, t: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        te = self.t_mlp(self.t_embed(t))                # (B, D)
        ce = self.class_embed(y)                        # (B, D)
        return self.cond_proj(tf.concat([te, ce], axis=-1))

    def call(self, x: tf.Tensor, t: tf.Tensor, y: tf.Tensor, training=False
             ) -> tf.Tensor:
        """x: (B, T, 1) noisy waveform; t: (B,) timesteps; y: (B,) class ids."""
        cond = self._cond(t, y)

        h = self.stem(x)

        # encoder
        skips: List[tf.Tensor] = [h]
        for level, (blocks, attns, down) in enumerate(
                zip(self.enc_blocks, self.enc_attn, self.downs)):
            for blk, attn in zip(blocks, attns):
                h = blk(h, cond, training=training)
                if attn is not None:
                    h = attn(h)
                skips.append(h)
            if down is not None:
                h = down(h)
                skips.append(h)

        # middle
        h = self.mid_res1(h, cond, training=training)
        h = self.mid_attn(h)
        h = self.mid_res2(h, cond, training=training)

        # decoder
        for blocks, attns, up in zip(self.dec_blocks, self.dec_attn, self.ups):
            for blk, attn in zip(blocks, attns):
                skip = skips.pop()
                h = tf.concat([h, skip], axis=-1)
                h = blk(h, cond, training=training)
                if attn is not None:
                    h = attn(h)
            if up is not None:
                h = up(h)

        h = self.out_norm(h)
        h = tf.nn.silu(h)
        return self.out_conv(h)        # predicts ε with shape (B, T, 1)


def build_model(cfg: DDPMConfig) -> DrumUNet1D:
    cfg.validate()
    m = DrumUNet1D(cfg)
    # touch the weights so .summary() works and shapes are validated
    dummy_x = tf.zeros((1, cfg.audio_length, 1))
    dummy_t = tf.zeros((1,), dtype=tf.int32)
    dummy_y = tf.zeros((1,), dtype=tf.int32)
    _ = m(dummy_x, dummy_t, dummy_y, training=False)
    return m
