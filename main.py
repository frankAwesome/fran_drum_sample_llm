"""
main.py — CLI entrypoint.

Modes:
    download   pull a labelled drum-one-shot corpus into data/raw/
    prepare    preprocess + shard into data/proc/{train,val}/*.tfrecord
    train      DDPM training (writes outputs/checkpoints + samples/)
    inference  generate WAVs with the trained EMA weights
    all        download → prepare → train → inference
"""
from __future__ import annotations

import argparse
from pathlib import Path

from config import DDPMConfig, DEFAULT_CONFIG


def _load_cfg(args) -> DDPMConfig:
    if args.config:
        cfg = DDPMConfig.from_json(args.config)
    else:
        cfg = DEFAULT_CONFIG
    # CLI overrides
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.per_device_batch_size = args.batch_size
    if args.no_mixed_precision:
        cfg.mixed_precision = False
    return cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["download", "prepare", "train", "inference", "all"])
    p.add_argument("--config", type=str, default=None,
                   help="Path to a saved config.json.")
    p.add_argument("--src", type=Path, default=None,
                   help="(download) local dir of labelled WAVs.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--no-mixed-precision", action="store_true")
    p.add_argument("--n", type=int, default=8,
                   help="(inference) samples per class.")
    p.add_argument("--synth", type=int, default=0,
                   help="(download) N synthetic one-shots/class via DSP.")
    args = p.parse_args()
    cfg = _load_cfg(args)

    if args.mode in ("download", "all"):
        from download import download
        download(cfg, src=args.src, synth_per_class=args.synth)

    if args.mode in ("prepare", "all"):
        from dataset import prepare
        prepare(cfg)

    if args.mode in ("train", "all"):
        from train import train
        train(cfg)

    if args.mode in ("inference", "all"):
        from inference import generate
        generate(cfg, n_per_class=args.n)


if __name__ == "__main__":
    main()
