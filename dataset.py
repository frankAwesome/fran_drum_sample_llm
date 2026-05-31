"""
dataset.py
----------
Turn `data/raw/{kick,snare,hat}/*.wav` into a sharded tf.data pipeline.

Preprocessing per clip:
  1. load with librosa (any sample rate, any channel count, any bit depth)
  2. resample → cfg.sample_rate, downmix to mono
  3. trim leading silence (-50 dB threshold)
  4. peak-normalize to -1 dBFS
  5. crop or zero-pad to cfg.audio_length samples
  6. write to tfrecord as float32 + int label

Augmentation at train time:
  * random gain ±cfg.augment_gain_db
  * polarity flip with 50% probability (drum hits are sign-symmetric)
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from config import DDPMConfig


# ---------------------------------------------------------------------------
# Loading & preprocessing (CPU side, one-time)
# ---------------------------------------------------------------------------
def _load_clip(path: Path, sr: int, length: int) -> np.ndarray | None:
    """Load → resample → mono → trim silence → peak-norm → fix length."""
    import librosa  # heavy import; keep lazy

    try:
        wav, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception:
        return None
    if wav.size == 0:
        return None

    # Trim leading silence so the transient aligns near t=0.
    nonzero = np.where(np.abs(wav) > 10 ** (-50 / 20))[0]
    if nonzero.size > 0:
        wav = wav[nonzero[0]:]

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return None
    wav = wav / peak * (10 ** (-1 / 20))  # -1 dBFS

    if wav.size >= length:
        wav = wav[:length]
    else:
        wav = np.pad(wav, (0, length - wav.size), mode="constant")

    return wav.astype(np.float32)


def _iter_raw(cfg: DDPMConfig) -> Iterator[Tuple[np.ndarray, int]]:
    raw = Path(cfg.raw_data_dir)
    for label, name in enumerate(cfg.class_names):
        for p in sorted((raw / name).glob("*.wav")):
            wav = _load_clip(p, cfg.sample_rate, cfg.audio_length)
            if wav is not None:
                yield wav, label


def _tf_example(wav: np.ndarray, label: int) -> tf.train.Example:
    return tf.train.Example(features=tf.train.Features(feature={
        "wav": tf.train.Feature(float_list=tf.train.FloatList(value=wav)),
        "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[label])),
    }))


def prepare(cfg: DDPMConfig) -> Tuple[int, int]:
    """One-time: load all raw WAVs, shard into tfrecord under cfg.proc_data_dir."""
    cfg.validate()
    proc = Path(cfg.proc_data_dir)
    proc.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "val"):
        (proc / sub).mkdir(exist_ok=True)

    rng = random.Random(cfg.seed)
    items: List[Tuple[np.ndarray, int]] = list(tqdm(_iter_raw(cfg), desc="prep"))
    if not items:
        raise RuntimeError(
            f"No usable WAVs under {cfg.raw_data_dir}. Run download.py first."
        )
    rng.shuffle(items)

    n_val = max(1, int(len(items) * cfg.val_frac))
    val_items, train_items = items[:n_val], items[n_val:]

    def _write(split: str, rows: List[Tuple[np.ndarray, int]]) -> None:
        for shard_idx in range(0, len(rows), cfg.shard_size):
            shard = rows[shard_idx: shard_idx + cfg.shard_size]
            out = proc / split / f"{split}_{shard_idx:06d}.tfrecord"
            with tf.io.TFRecordWriter(str(out)) as w:
                for wav, label in shard:
                    w.write(_tf_example(wav, label).SerializeToString())

    _write("train", train_items)
    _write("val", val_items)
    print(f"[dataset] train={len(train_items)}  val={len(val_items)}")
    return len(train_items), len(val_items)


# ---------------------------------------------------------------------------
# tf.data pipeline (training-time)
# ---------------------------------------------------------------------------
def _parse(example_proto: tf.Tensor, length: int) -> Tuple[tf.Tensor, tf.Tensor]:
    feats = tf.io.parse_single_example(example_proto, {
        "wav": tf.io.FixedLenFeature([length], tf.float32),
        "label": tf.io.FixedLenFeature([1], tf.int64),
    })
    return feats["wav"], tf.squeeze(feats["label"], axis=0)


def _augment(wav: tf.Tensor, label: tf.Tensor, cfg: DDPMConfig
             ) -> Tuple[tf.Tensor, tf.Tensor]:
    if cfg.augment_gain_db > 0:
        gain_db = tf.random.uniform([], -cfg.augment_gain_db, cfg.augment_gain_db)
        wav = wav * tf.pow(10.0, gain_db / 20.0)
    if cfg.augment_polarity:
        flip = tf.cast(tf.random.uniform([]) > 0.5, wav.dtype) * 2 - 1
        wav = wav * flip
    # Clip lightly so loud aug doesn't blow up the model
    wav = tf.clip_by_value(wav, -1.0, 1.0)
    return wav, label


def make_dataset(cfg: DDPMConfig, split: str, training: bool) -> tf.data.Dataset:
    pattern = str(Path(cfg.proc_data_dir) / split / "*.tfrecord")
    files = tf.io.gfile.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No tfrecord under {pattern}; run --mode prepare.")
    ds = tf.data.TFRecordDataset(files, num_parallel_reads=tf.data.AUTOTUNE)
    ds = ds.map(lambda x: _parse(x, cfg.audio_length),
                num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(buffer_size=4096, seed=cfg.seed, reshuffle_each_iteration=True)
        ds = ds.repeat()
        ds = ds.map(lambda w, y: _augment(w, y, cfg),
                    num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.per_device_batch_size, drop_remainder=training)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
