# Drum One-Shot Diffusion — TensorFlow from scratch

A class-conditional **denoising diffusion** model that generates 1-second
drum one-shots (kick / snare / hat) at 16 kHz. Built from scratch in
TensorFlow — no off-the-shelf pretrained models, no Hugging Face Diffusers
pipelines, no PyTorch port.

The architecture mirrors **CRASH** (Sony CSL, ISMIR 2021), which is still
the SOTA for short percussive sounds, and uses the same family of
techniques (U-Net + diffusion) that **Suno** relies on for its
high-fidelity refinement stage.

## What's in the box

| Component                     | File                       |
|-------------------------------|----------------------------|
| Hyperparameter dataclass      | `config.py`                |
| Data downloader (HF + local)  | `download.py`              |
| Preprocess → tfrecord shards  | `dataset.py`               |
| 1D U-Net (ResBlock+attention) | `model.py`, `layers/`      |
| Cosine schedule + DDIM sampler| `diffusion.py`             |
| Training loop (EMA, AMP)      | `train.py`                 |
| Inference / WAV writer        | `inference.py`             |
| CLI entrypoint                | `main.py`                  |

## Why this is the right architecture

* **Diffusion U-Net** — modern audio generation (Stable Audio, CRASH,
  Suno's refinement stage) is dominated by diffusion. For 1-second drums
  we don't need a neural codec frontend — raw waveform fits in one tensor.
* **Class-conditional FiLM** — every ResBlock gets a per-class shift+scale
  derived from the timestep + class embedding. Cleanly extensible to
  text conditioning later.
* **Self-attention at low resolutions** — at 1024 and 512 samples deep in
  the U-Net, attention captures envelope-shape / spectral structure
  without quadratic blowup.
* **EMA + DDIM** — EMA-smoothed weights at inference, 50-step DDIM
  sampling for fast generation (vs. 1000-step DDPM).

## Hardware reality check

Same situation as `qa_transformer`:

1. **TensorFlow ≥ 2.11 has no GPU support on native Windows.** Use
   **WSL2 + Ubuntu + TF-GPU**. On CPU this trains, but slowly.
2. A class-conditional drum DDPM with the default config is ~25 M params.
   Trains in ~6–12 hours on a single 16 GB GPU on ~5 k samples.

## One-time setup (Windows → WSL2)

From an admin PowerShell:

```powershell
wsl --install -d Ubuntu-22.04
wsl --set-default Ubuntu-22.04
```

Inside Ubuntu:

```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3-pip libsndfile1
python3.11 -m venv ~/.venvs/drumddpm
source ~/.venvs/drumddpm/bin/activate

cd /mnt/c/path/to/llm_training_suno_v1  # adjust to wherever you cloned it
pip install -U pip
pip install -r requirements.txt

# GPU sanity
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## End-to-end run

```bash
# 1. Pull a labelled drum corpus into data/raw/{kick,snare,hat}/*.wav
python main.py --mode download
#   (or point at any local pack you already have:)
python main.py --mode download --src /path/to/your/drums

# 2. Preprocess + shard into tfrecord (data/proc/{train,val}/*.tfrecord)
python main.py --mode prepare

# 3. Train (writes outputs/checkpoints + periodic samples/epoch_*.wav)
python main.py --mode train

# 4. Generate fresh drum hits with the trained EMA weights
python main.py --mode inference --n 16
#   -> samples/inference/{kick,snare,hat}_NN.wav

# (Or run everything in one go)
python main.py --mode all
```

### Quick-iteration overrides

```bash
python main.py --mode train --epochs 5 --batch-size 8        # smoke test
python main.py --mode train --no-mixed-precision              # if AMP misbehaves
```

### Bring-your-own dataset

Any folder of `.wav` files works, as long as paths or names contain a
recognisable class word — `kick` / `bd`, `snare` / `sd`,
`hat` / `hihat` / `hh`. The downloader will copy them into the right
`data/raw/<class>/` bucket.

## Honest caveats

* **Drum one-shots only** — the model has no concept of pattern, song,
  or harmony. Outputs are single hits ~1 second long.
* **No text conditioning** — the conditioning vocabulary is the three
  drum classes. Adding CLAP-style text conditioning is a real change
  (encoder + cross-attention in the U-Net), not a config tweak.
* **No neural codec** — CRASH-style direct waveform diffusion. We do not
  reach the audio quality of MusicGen/Suno on long-context music, but for
  ~1-second percussive transients direct waveform is fine.
* **The HF source URL may shift.** If `--mode download` fails over the
  network, point `--src` at any local drum-pack directory.
* **Windows-native TF GPU is broken** above 2.10. Use WSL2 if you want
  GPU; otherwise the loop still runs on CPU.

## File layout after a full run

```
llm_training_suno_v1/
├── config.py / requirements.txt / README.md / main.py
├── download.py / dataset.py / model.py / diffusion.py
├── train.py / inference.py
├── layers/
│   ├── blocks.py        # ResBlock1D, SelfAttention1D, Up/Down, GroupNorm1D
│   └── embeddings.py    # SinusoidalTimestepEmbed, ConditionMLP
├── data/
│   ├── raw/{kick,snare,hat}/*.wav
│   └── proc/{train,val}/*.tfrecord
├── outputs/
│   ├── active_config.json
│   ├── history.json
│   └── checkpoints/{best,last,ema}.weights.h5
└── samples/
    ├── epoch005_kick_00.wav, ...
    └── inference/{kick,snare,hat}_NN.wav
```
