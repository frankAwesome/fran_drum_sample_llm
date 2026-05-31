"""
download.py
-----------
Pull a drum one-shot corpus into `data/raw/{kick,snare,hat}/*.wav`.

Sources (tried in order, may be combined):

1. **HF: crlandsc/tiny-audio-diffusion-drums** (CC-BY-NC 4.0, ~320 MB,
   pre-organised as kicks/ snares/ hihat/ percussion/). Pulled via
   `huggingface_hub.snapshot_download` — handles LFS automatically.

2. **GitHub: Boochi44/free-drum-samples** (CC0, ~57 WAVs across 3 packs).
   Tiny corpus, used as a top-up. Plain GitHub raw-content URLs.

3. **User-provided directory** — point `--src <dir>` at any folder of
   labelled WAVs and we skip downloading entirely.

Run:
    python download.py                     # both HF + GitHub
    python download.py --src C:/my_drums   # use local dir only
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

import requests
from tqdm import tqdm

from config import DEFAULT_CONFIG, DDPMConfig


# ---------------------------------------------------------------------------
# Source A: HF dataset, pulled via huggingface_hub for LFS-correctness
# ---------------------------------------------------------------------------
_HF_REPO = "crlandsc/tiny-audio-diffusion-drums"

# Source B: GitHub repo, plain raw URLs
_GH_API = "https://api.github.com/repos/Boochi44/free-drum-samples/git/trees/main?recursive=1"
_GH_RAW = "https://raw.githubusercontent.com/Boochi44/free-drum-samples/main/"

# Synonyms → canonical class name in cfg.class_names
_CLASS_SYNONYMS: Dict[str, str] = {
    "kick": "kick", "bd": "kick", "bassdrum": "kick", "bass_drum": "kick",
    "kick_drum": "kick",
    "snare": "snare", "sd": "snare", "snare_drum": "snare",
    "hat": "hat", "hihat": "hat", "hh": "hat", "hi-hat": "hat",
    "closed_hat": "hat", "open_hat": "hat", "ch": "hat", "oh": "hat",
}


def _classify(path: Path) -> str | None:
    """Map a wav path to a canonical class via parent dir / filename hints."""
    hay = (str(path.parent.name) + "_" + path.stem).lower()
    hay = hay.replace("-", "_").replace(" ", "_")
    for needle, klass in _CLASS_SYNONYMS.items():
        if needle in hay:
            return klass
    return None


def _stream_download(url: str, dst: Path) -> None:
    print(f"[download] GET {url}")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dst.name
    ) as pbar:
        for chunk in r.iter_content(chunk_size=1 << 16):
            f.write(chunk)
            pbar.update(len(chunk))


def _unpack_into(zip_path: Path, raw_dir: Path) -> Dict[str, int]:
    """Walk the zip, copy WAVs into raw_dir/<class>/."""
    counts: Dict[str, int] = {}
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".wav")]
        for member in tqdm(members, desc="unpack"):
            klass = _classify(Path(member))
            if klass is None:
                continue
            target = raw_dir / klass / Path(member).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[klass] = counts.get(klass, 0) + 1
    return counts


def _ingest_local(src: Path, raw_dir: Path) -> Dict[str, int]:
    """Walk a local directory and ingest WAVs into raw_dir/<class>/."""
    counts: Dict[str, int] = {}
    wavs = list(src.rglob("*.wav")) + list(src.rglob("*.WAV"))
    for p in tqdm(wavs, desc="ingest"):
        klass = _classify(p)
        if klass is None:
            continue
        target = raw_dir / klass / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(p, target)
        counts[klass] = counts.get(klass, 0) + 1
    return counts


def _from_hf(raw_dir: Path) -> Dict[str, int]:
    """Snapshot the HF drum dataset; classify + copy each WAV into raw_dir.

    Skips silently if anonymous; the HF Hub aggressively rate-limits
    unauthenticated traffic. Set HF_TOKEN in the environment to enable.
    """
    if not os.environ.get("HF_TOKEN"):
        print("[download] no HF_TOKEN set — skipping HF source. "
              "(Set HF_TOKEN to enable crlandsc/tiny-audio-diffusion-drums.)")
        return {}

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[download] huggingface_hub not installed; skipping HF source.",
              file=sys.stderr)
        return {}

    print(f"[download] snapshot_download → {_HF_REPO}")
    try:
        snap = snapshot_download(
            repo_id=_HF_REPO,
            repo_type="dataset",
            cache_dir=str(raw_dir / "_hf_cache"),
            allow_patterns=["*.wav", "*.WAV"],
            token=os.environ["HF_TOKEN"],
        )
    except Exception as e:
        print(f"[download] HF download failed: {e}", file=sys.stderr)
        return {}
    return _ingest_local(Path(snap), raw_dir)


# ---------------------------------------------------------------------------
# Source C: synthetic DSP generator — fallback so the pipeline has enough data
# ---------------------------------------------------------------------------
def _synth_kick(sr: int, length: int, rng) -> "np.ndarray":
    """Sine drop + exp envelope + small click."""
    import numpy as np
    n = length
    t = np.arange(n) / sr
    # pitch swept ~120 Hz → ~50 Hz over the first 60 ms
    sweep_time = rng.uniform(0.04, 0.12)
    f0 = rng.uniform(100.0, 180.0)
    f1 = rng.uniform(35.0, 55.0)
    freq = np.where(t < sweep_time,
                    f0 + (f1 - f0) * (t / sweep_time),
                    f1)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase)
    env = np.exp(-t * rng.uniform(7.0, 14.0))
    click = (rng.standard_normal(n) * np.exp(-t * 500.0)) * 0.25
    wav = (body * env + click).astype(np.float32)
    wav /= np.max(np.abs(wav)) + 1e-8
    return wav * 10 ** (-1 / 20)


def _synth_snare(sr: int, length: int, rng) -> "np.ndarray":
    """Tonal body (~180 Hz) + filtered noise burst."""
    import numpy as np
    n = length
    t = np.arange(n) / sr
    body_freq = rng.uniform(160.0, 220.0)
    body = np.sin(2 * np.pi * body_freq * t)
    body_env = np.exp(-t * rng.uniform(18.0, 28.0))
    noise = rng.standard_normal(n)
    # crude lowpass to make it less harsh
    noise = np.convolve(noise, np.ones(5) / 5, mode="same")
    noise_env = np.exp(-t * rng.uniform(8.0, 15.0))
    wav = 0.4 * body * body_env + 0.9 * noise * noise_env
    wav = wav.astype(np.float32)
    wav /= np.max(np.abs(wav)) + 1e-8
    return wav * 10 ** (-1 / 20)


def _synth_hat(sr: int, length: int, rng) -> "np.ndarray":
    """Bright noise + fast decay (closed hat)."""
    import numpy as np
    n = length
    t = np.arange(n) / sr
    noise = rng.standard_normal(n)
    # high-pass via first-difference
    noise = np.diff(noise, prepend=0.0)
    decay = rng.uniform(30.0, 80.0)
    env = np.exp(-t * decay)
    wav = (noise * env).astype(np.float32)
    wav /= np.max(np.abs(wav)) + 1e-8
    return wav * 10 ** (-1 / 20)


def _from_synth(cfg: DDPMConfig, raw_dir: Path, per_class: int) -> Dict[str, int]:
    """Render `per_class` synthetic one-shots per drum class into raw_dir."""
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(cfg.seed)
    gens = {"kick": _synth_kick, "snare": _synth_snare, "hat": _synth_hat}
    counts: Dict[str, int] = {}
    for klass in cfg.class_names:
        gen = gens.get(klass)
        if gen is None:
            continue
        (raw_dir / klass).mkdir(parents=True, exist_ok=True)
        for i in tqdm(range(per_class), desc=f"synth_{klass}"):
            wav = gen(cfg.sample_rate, cfg.audio_length, rng)
            sf.write(
                str(raw_dir / klass / f"synth_{i:05d}.wav"),
                wav, cfg.sample_rate, subtype="PCM_16",
            )
            counts[klass] = counts.get(klass, 0) + 1
    return counts


def _from_github(raw_dir: Path) -> Dict[str, int]:
    """Walk the GitHub repo tree, pull each WAV via raw.githubusercontent.com."""
    try:
        r = requests.get(_GH_API, timeout=30)
        r.raise_for_status()
        tree = r.json().get("tree", [])
    except Exception as e:
        print(f"[download] GitHub listing failed: {e}", file=sys.stderr)
        return {}

    counts: Dict[str, int] = {}
    wavs = [n["path"] for n in tree if n["path"].lower().endswith(".wav")]
    for path in tqdm(wavs, desc="github"):
        klass = _classify(Path(path))
        if klass is None:
            continue
        target = raw_dir / klass / Path(path).name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                rr = requests.get(_GH_RAW + path, timeout=60)
                rr.raise_for_status()
                target.write_bytes(rr.content)
            except Exception:
                continue
        counts[klass] = counts.get(klass, 0) + 1
    return counts


def download(cfg: DDPMConfig, src: Path | None = None,
             synth_per_class: int = 0) -> Dict[str, int]:
    raw_dir = Path(cfg.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for k in cfg.class_names:
        (raw_dir / k).mkdir(parents=True, exist_ok=True)

    if src is not None:
        print(f"[download] ingesting from local dir: {src}")
        counts = _ingest_local(src, raw_dir)
    else:
        counts = _from_hf(raw_dir)
        for k, v in _from_github(raw_dir).items():
            counts[k] = counts.get(k, 0) + v
        if synth_per_class > 0:
            for k, v in _from_synth(cfg, raw_dir, synth_per_class).items():
                counts[k] = counts.get(k, 0) + v

    if not counts:
        print(
            "[download] No usable WAVs found.\n"
            "  Re-run with --src <dir> pointing at any folder of WAVs, or "
            "add --synth N to render N synthetic samples per class.",
            file=sys.stderr,
        )
        return {}

    print("[download] per-class counts:")
    for k, v in sorted(counts.items()):
        print(f"  {k:6s}: {v}")
    return counts


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=Path,
        default=None,
        help="Local dir of labelled WAVs (skips network download).",
    )
    parser.add_argument(
        "--synth", type=int, default=0,
        help="Generate N synthetic one-shots per class via DSP fallback.",
    )
    args = parser.parse_args()
    cfg = DEFAULT_CONFIG
    download(cfg, src=args.src, synth_per_class=args.synth)


if __name__ == "__main__":
    main()
