<!-- omit in toc -->
# Few-Shot Synthetic Accented Speech for ASR Fine-Tuning: What Helps and When?

> 🎉 **Accepted as an Oral at [Learning to Listen: ICML 2026 Workshop on Machine Learning for Audio](https://mlforaudioworkshop.github.io/).**

This repository contains the **text-to-speech (TTS) pipeline** used to generate few-shot
synthetic accented speech in the paper:

> **Few-Shot Synthetic Accented Speech for ASR Fine-Tuning: What Helps and When?**
> Yurii Halychanskyi, Nimet Beyza Bozdag, Mark Hasegawa-Johnson, Dilek Hakkani-Tür, Volodymyr Kindratenko.
>
> 📄 [Paper (arXiv)](https://arxiv.org/abs/2604.27273) &nbsp;·&nbsp; 🔊 [Audio samples & demo](https://claussss.github.io/few_shot_accent_synthesis_demo)

The TTS backbone builds on [Daft-Exprt](https://github.com/ubisoft/ubisoft-laforge-daft-exprt)
(Zaïdi et al., *Interspeech 2022*). Given a Standard American **source utterance**, its
**transcript**, and a small set of **target-accent reference utterances**, the pipeline:

1. **adapts** the TTS decoder to the target-accent speaker from fewer than ten references, and
2. **renders** speech from explicit phoneme + prosody (duration, pitch, energy) inputs.

Accent-conditioned phoneme edits (LLM-generated, random, or ground-truth) are applied to the
phoneme/prosody inputs **outside this repository**; the exact LLM prompt is available on the
[demo page](https://claussss.github.io/few_shot_accent_synthesis_demo). The resulting
synthetic speech is then used to fine-tune a wav2vec 2.0 ASR model (also outside this repo).

<!-- omit in toc -->
## Pipeline overview

```mermaid
flowchart LR
    A["Datasets<br/>LJSpeech + ESD"] --> B["pre_process<br/>MFA align, features, ECAPA, stats"]
    B --> C["train<br/>pretrain TTS backbone"]
    C --> D["adapt_accent<br/>few-shot decoder adaptation"]
    E["Source audio + transcripts"] --> F["extract_symbol_prosody<br/>symbol-level duration / pitch / energy"]
    F --> G["(external) phoneme edits:<br/>LLM / random / GT"]
    D --> H["synthesize<br/>render accented speech"]
    G --> H
    H --> I["compute_wer_and_accent_metrics<br/>WER, UTMOS, AccSim"]
```

<!-- omit in toc -->
## Table of Contents
- [Installation](#installation)
  - [Local Environment](#local-environment)
  - [Docker Image](#docker-image)
- [Quick Start](#-quick-start)
  - [Dataset format](#dataset-format)
  - [Format datasets (LJ / ESD)](#format-datasets-lj--esd)
  - [Pre-processing](#pre-processing)
  - [Training](#training)
  - [Vocoder fine-tuning dataset](#vocoder-fine-tuning-dataset)
  - [Few-shot accent adaptation](#few-shot-accent-adaptation)
  - [Symbol-level prosody and phoneme editing](#symbol-level-prosody-and-phoneme-editing)
  - [Synthesis](#synthesis)
  - [Evaluation](#evaluation)
- [Script reference](#-script-reference)
- [Settings used in the paper](#settings-used-in-the-paper)
- [Citation](#citation)
- [Credits and license](#credits-and-license)

## Installation

> **Platform:** this code is **Linux-only** (it ships a bundled Linux REAPER binary and requires
> `glibc >= 2.29`) and expects an **NVIDIA GPU with CUDA**. It was developed on Ubuntu 20.04 with
> Python 3.8 and CUDA 11.1.

### Local Environment

Requirements:
- Ubuntu >= 20.04
- Python >= 3.8
- [NVIDIA Driver](https://www.nvidia.com/Download/index.aspx?lang=en-us) >= 450.80.02
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) >= 11.1
- [CuDNN](https://developer.nvidia.com/rdp/cudnn-archive) >= v8.0.5

We recommend using conda. Create the environment and install dependencies:

1. `conda create -n daft_exprt python=3.8 -y`
2. `conda activate daft_exprt`
3. `cd environment`
4. `make`

The repository is installed as a pip package in editable mode. Scripts live in `scripts/`;
core code in `src/daft_exprt/`. Config defaults are in `src/daft_exprt/hparams.py`.

External tools used by parts of the pipeline (installed by `make`, or install manually):
- [Montreal Forced Aligner (MFA)](https://montreal-forced-aligner.readthedocs.io/) for
  text→phoneme conversion and alignment (`mfa` CLI + English acoustic/G2P models).
- [REAPER](https://github.com/google/REAPER) for pitch (F0) extraction (Linux binary bundled
  under `src/daft_exprt/bin/`).

### Docker Image

Requirements: [NVIDIA Docker](https://github.com/NVIDIA/nvidia-docker), NVIDIA Driver >= 450.80.02.

Build: `docker build -f environment/Dockerfile -t daft_exprt .`

---

## 🚀 Quick Start

The steps below go from raw data to evaluated synthetic accented speech. Steps 1–5 (pre-train the
backbone) only need to be run once; accent-specific work starts at [adaptation](#few-shot-accent-adaptation).

---

### Dataset format

Each speaker dataset must follow this layout:

```
/speaker_dir
    metadata.csv
    /wavs
        wav_file_name_1.wav
        ...
```

`metadata.csv` format (pipe `|` separator):

```
wav_file_name_1|text_1
wav_file_name_N|text_N
```

All speaker roots must sit under a single data root, e.g.:

```
/data_dir
    LJ_Speech
    ESD
        spk_1
        ...
```

### Format datasets (LJ / ESD)

Use `scripts/format_dataset.py` to produce the above structure for LJSpeech and ESD:

```bash
python scripts/format_dataset.py --data_set_dir /path/to/LJ_Speech LJ
python scripts/format_dataset.py --data_set_dir /path/to/ESD ESD --language english
```

### Pre-processing

Pre-processing runs MFA alignment, feature extraction, train/validation split, feature stats,
and **ECAPA speaker embeddings**.

```bash
python scripts/training.py \
    --experiment_name EXPERIMENT_NAME \
    --data_set_dir /path/to/data_dir \
    pre_process
```

**Where outputs go:**

- **Extracted features** (`.npy`, etc.) → features directory: by default
  `datasets/<language>/<sampling_rate>Hz/` (e.g. `datasets/english/22050Hz/`), or the path you
  pass to `--features_dir`.
- **Experiment bookkeeping** (train/validation file lists, `config.json`, `stats.json`, logs,
  checkpoints) → `trainings/EXPERIMENT_NAME/`.

To restrict to specific speakers:

```bash
python scripts/training.py \
    --experiment_name EXPERIMENT_NAME \
    --speakers ESD/spk_1 ESD/spk_2 \
    --data_set_dir /path/to/data_dir \
    pre_process
```

### Training

Pre-train the TTS backbone on all pre-processed speakers (Standard American English: LJSpeech +
the English subset of ESD):

```bash
python scripts/training.py \
    --experiment_name EXPERIMENT_NAME \
    --data_set_dir /path/to/data_dir \
    train
```

> **Note:** During training, `train.py` does **not** load data from `data_set_dir`.
> Instead, it reads training and validation file lists from:
>
> - `trainings/<experiment>/train_english.txt`
> - `trainings/<experiment>/validation_english.txt`

Resume from a checkpoint with `--checkpoint CHECKPOINT_PATH`. TensorBoard:
`tensorboard --logdir trainings/EXPERIMENT_NAME/logs`.

### Vocoder fine-tuning dataset

The `fine_tune` command **generates a mel + wav dataset** for training a vocoder (e.g. HiFi-GAN)
**outside this repository**. This repo does not include vocoder training code; it only produces
the paired data.

```bash
python scripts/training.py \
    --experiment_name EXPERIMENT_NAME \
    --data_set_dir /path/to/data_dir \
    fine_tune \
    --checkpoint CHECKPOINT_PATH
```

Output: `trainings/EXPERIMENT_NAME/fine_tuning_dataset/`.

### Few-shot accent adaptation

`scripts/adapt_accent.py` performs the paper's **target-speaker decoder adaptation**: it unfreezes
the frame decoder (whole decoder by default, or selected blocks) and fine-tunes it on a few
target-accent reference utterances using a **mel-reconstruction loss only**. The adapted checkpoint
stores `memorized_spk_emb` and `memorized_accent_emb` so synthesis can reuse them.

```bash
python scripts/adapt_accent.py \
    --checkpoint trainings/MY_EXP/checkpoints/checkpoint.pt \
    --config_file trainings/MY_EXP/config.json \
    --accent_dir /path/to/accent_data \
    --output_name accent_adapted \
    --stats_path trainings/MY_EXP/stats.json \
    --iterations 600 \
    --learning_rate 0.001
```

`--accent_dir` must contain a `speaker_adapt/` folder with the target-accent feature `.npy` files
(produced by pre-processing). The adapted checkpoint is written to
`<accent_dir>/<output_name>.pt`. See the [script reference](#-script-reference) for block-level
unfreezing and embedding-override options.

### Symbol-level prosody and phoneme editing

Synthesis is driven by a **symbol-prosody file**: one line per utterance, each a list of
`(symbol, duration, pitch, energy)` tuples. Extract it from source (Standard American) audio with:

```bash
python scripts/extract_symbol_prosody.py \
    --manifest /path/to/list.txt \
    --output /path/to/prosody.txt \
    --g2p_preset american_english \
    --nb_jobs 4
```

To produce **accented** speech, the source phoneme sequence in this file is edited toward the
target accent **before synthesis**. The paper compares three sources of edits — LLM-generated,
matched-rate random, and ground-truth (oracle) phonemes. That editing step is intentionally **not
part of this repository**; the LLM prompt used for the paper is published on the
[demo page](https://claussss.github.io/few_shot_accent_synthesis_demo). Synthesis simply
consumes whichever (edited or unedited) symbol-prosody file you provide.

If you need speaker stats for synthesis but do not have training-set stats, compute them from a
symbol-prosody file:

```bash
python scripts/compute_spk_stats_from_prosody.py prosody.txt --output stats.json
```

### Synthesis

Generate speech from a symbol-prosody file and speaker/accent conditioning (requires a HiFi-GAN
vocoder; a universal model is downloaded on demand if `--vocoder_checkpoint` is omitted):

```bash
python scripts/synthesize.py \
    --output_dir /path/to/outputs \
    --checkpoint /path/to/accent_data/accent_adapted.pt \
    --symbol_prosody_file /path/to/prosody.txt \
    --new_speaker_stats /path/to/stats.json
```

Speaker and accent embeddings come from `--spk_emb_audios_dir` / `--accent_emb_audios_dir` if
provided, otherwise from the `memorized_spk_emb` / `memorized_accent_emb` saved in the adapted
checkpoint. If neither source yields both embeddings, the script exits with an error.

### Evaluation

`scripts/evaluation/compute_wer_and_accent_metrics.py` compares pre- and post-conversion manifests
and reports the paper's acoustic metrics: Whisper WER (intelligibility), UTMOS (naturalness), and
SpeechBrain accent-embedding cosine similarity (AccSim). It has several options (Whisper model,
accent-classifier cache, optional NISQA, etc.); run with `--help` for the full list.

---

## 📋 Script reference

| Script | Purpose |
|--------|---------|
| `training.py` | Entry point for `pre_process`, `train`, and `fine_tune` (vocoder dataset). |
| `format_dataset.py` | Format LJSpeech / ESD into the required `speaker/wavs + metadata.csv` layout. |
| `extract_symbol_prosody.py` | Extract symbol-level `(symbol, duration, pitch, energy)` from audio (MFA + REAPER). |
| `compute_spk_stats_from_prosody.py` | Compute pitch/energy mean & std from a symbol-prosody file. |
| `adapt_accent.py` | Few-shot decoder adaptation to a target-accent speaker. |
| `synthesize.py` | Render speech from a symbol-prosody file + speaker/accent conditioning. |
| `precompute_ECAPA_spk_embeddings.py` | (Optional) (re)compute per-utterance ECAPA embeddings from a training `config.json`. |
| `evaluation/compute_wer_and_accent_metrics.py` | WER (Whisper) + accent metrics (SpeechBrain) + UTMOS. |

<!-- omit in toc -->
### training.py

All commands share:

| Argument | Default | Description |
|----------|---------|-------------|
| `-en, --experiment_name` | — | Name of the experiment directory under `trainings/`. |
| `-dd, --data_set_dir` | — | Root path containing speaker datasets. |
| `-spks, --speakers` | `[]` | Optional list of speaker subdirs; if empty, all speakers under `data_set_dir` are used. |
| `-lg, --language` | `'english'` | Language for MFA/text. |
| `-cfg, --config_file` | `''` | Optional config path; default is `trainings/<experiment_name>/config.json`. |

**pre_process**

| Argument | Default | Description |
|----------|---------|-------------|
| `-fd, --features_dir` | `PROJECT_ROOT/datasets` | Where to store pre-processed features (`datasets/<language>/<sampling_rate>Hz/`). |
| `-pv, --proportion_validation` | `0.1` | Proportion (e.g. 0.1 = 10%) of each speaker's data used for validation. |
| `-nj, --nb_jobs` | `'6'` | Number of jobs for multiprocessing; `'max'` uses all cores. |

**train**

| Argument | Default | Description |
|----------|---------|-------------|
| `-chk, --checkpoint` | `''` | Path to checkpoint to resume from. |
| `-nmpd, --no_multiprocessing_distributed` | `False` | Disable distributed training. |
| `-ws, --world_size` | `1` | Number of nodes. |
| `-r, --rank` | `0` | Node rank. |
| `-m, --master` | `'tcp://localhost:54321'` | Master URL for distributed training. |
| `--cpu` | `False` | Use CPU (e.g. for debugging). |

**fine_tune**

| Argument | Default | Description |
|----------|---------|-------------|
| `-chk, --checkpoint` | — | Checkpoint used to generate mel/wav pairs for external vocoder training. |

<!-- omit in toc -->
### adapt_accent.py

Few-shot accent adaptation by unfreezing (all or selected) decoder blocks and optimizing a
mel-reconstruction loss on accent data. Saves a checkpoint with `memorized_spk_emb` and
`memorized_accent_emb` for synthesis.

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | **required** | Base pre-trained checkpoint (must use ECAPA `spk_projection`). |
| `--config_file` | **required** | Config JSON path. |
| `--accent_dir` | **required** | Directory with a `speaker_adapt/` folder of accent feature `.npy` files. |
| `--recon_dir` | `''` | Directory for reconstruction targets; defaults to `accent_dir`. |
| `--output_name` | **required** | Name for the adapted checkpoint (written to `<accent_dir>/<output_name>.pt`). |
| `--learning_rate` | `0.01` | Learning rate (paper uses `0.001`). |
| `--iterations` | `100` | Adaptation steps (paper uses `600`). |
| `--unfreeze_decoder_blocks` | `''` | If set, freeze the decoder then unfreeze only these blocks (`all`, `none`, `0,1`, `2-3`). If unset, the entire decoder is unfrozen. |
| `--unfreeze_decoder_projection` | `False` | Unfreeze the decoder projection. |
| `--unfreeze_decoder_blocks_ff_only` | `False` | Within selected blocks, unfreeze only feed-forward. |
| `--unfreeze_decoder_blocks_att_only` | `False` | Within selected blocks, unfreeze only attention. |
| `--unfreeze_decoder_blocks_convs_only` | `False` | Within selected blocks, unfreeze only feed-forward convs. |
| `--seed` | `42` | Random seed. |
| `--lambda_delta_l1` | `0.0` | L1 penalty on parameter deltas from the pretrained weights. |
| `--stats_path` | **required** | Prosody stats JSON (from `compute_spk_stats_from_prosody.py` or `trainings/<exp>/stats.json`). |
| `--spk_emb_wav_dir` | `''` | Override the speaker embedding with the average ECAPA embedding of the wavs in this directory. |
| `--random_spk_emb` / `--mean_spk_emb` | `False` | Override the speaker embedding with zeros. |
| `--random_accent_emb` / `--mean_accent_emb` | `False` | Override the accent embedding with zeros. |
| `--embedding_stats_path` | `''` | Deprecated / ignored (embedding sampling is disabled). |

<!-- omit in toc -->
### extract_symbol_prosody.py

Extracts symbol-level duration, pitch, and energy from audio using a manifest, MFA alignment, and
REAPER pitch. Manifest format: one line per audio, `absolute_path_to_audio.wav|transcript`.
Output: one line per audio, a Python list of `(symbol, duration_frames, pitch, energy)` tuples,
e.g. `[('DH', 5, 3.512, 1.104), ('AH0', 4, 3.403, 1.089), ...]`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--manifest` | — | Text file with one `audio_path\|transcript` per line. |
| `--output` | — | Output txt path. |
| `--language` | `'english'` | Language for MFA and text cleaner. |
| `--g2p_preset` | `'american_english'` | G2P preset (`american_english` or `indian_english`). |
| `--g2p_model` | `''` | Explicit MFA G2P model zip (overrides preset). |
| `--dictionary` | `''` | MFA pronunciation dictionary; defaults to config default. |
| `--acoustic_model` | `''` | MFA acoustic model zip; defaults to config default. |
| `--nb_jobs` | `4` | Parallel jobs for MFA. |
| `--work_dir` | `PROJECT_ROOT/tmp_symbol_prosody` | Scratch directory. |
| `--keep_temps` | `False` | Keep intermediate files. |

**Dependencies:** `mfa` CLI + English models (`mfa download ...`), and `reaper` on `PATH`.

<!-- omit in toc -->
### compute_spk_stats_from_prosody.py

Computes pitch and energy mean/std from a symbol-prosody file. Output JSON has `pitch` and
`energy`, each with `mean` and `std` (population std). Only voiced pitch (`> 0`) and non-zero
energy are included.

| Argument | Default | Description |
|----------|---------|-------------|
| `input_txt` | — | File produced by `extract_symbol_prosody.py` (or same format). |
| `--output` | — | Optional JSON path; if omitted, stats are printed to stdout. |

<!-- omit in toc -->
### synthesize.py

| Argument | Default | Description |
|----------|---------|-------------|
| `-out, --output_dir` | — | Directory for output wavs and plots. |
| `-chk, --checkpoint` | — | Daft-Exprt checkpoint (may contain memorized embeddings). |
| `-spf, --symbol_prosody_file` | — | File with one line per utterance: list of `(symbol, duration, pitch, energy)` tuples. |
| `--vocoder_checkpoint` | `''` | HiFi-GAN generator path; if empty, a universal model is used. |
| `-bs, --batch_size` | `50` | Batch size for inference. |
| `--new_speaker_stats` | — | JSON stats path or directory of wavs to compute stats. |
| `--alpha_dur` / `--alpha_pitch` / `--alpha_energy` | `1.0` | Duration / pitch / energy scaling. |
| `--spk_emb_audios_dir` | `''` | Directory of wavs to compute the speaker embedding. |
| `--accent_emb_audios_dir` | `''` | Directory of wavs to compute the accent embedding. |

> Requires a CUDA GPU (the checkpoint is loaded onto `cuda:0`).

---

## Settings used in the paper

Experiments are driven by `trainings/<experiment>/config.json` (created during pre-processing);
defaults live in `src/daft_exprt/hparams.py`. The main hyperparameters reported in the paper
(see Appendix A.1) are:

- **Acoustic features:** 80 mel bins, 22,050 Hz, 1024-point FFT, hop 256, mel range 0–8 kHz.
- **Vocoder:** universal HiFi-GAN.
- **Backbone training:** 72k iterations, Adam, batch size 128; mel reconstruction loss = ℓ1 + ℓ2
  (each weight 1.0); pitch-consistency λ = 1.0, energy-consistency λ = 0.2; FiLM regularization
  10⁻³. Pitch consistency uses a 3-layer 1D conv (kernel 3, hidden 256) predicting frame-level
  log-F0 from mel-spectrograms. Dynamic speaker stats are sampled from M ∈ {1,…,15} utterances and
  refreshed every 2500 steps.
- **Few-shot adaptation:** fine-tune the entire decoder for 600 steps at lr 0.001 with
  mel-reconstruction loss only (`--iterations 600 --learning_rate 0.001`).
- **Alignment / prosody:** MFA (CMU dictionary + MFA English G2P fallback); pitch via REAPER;
  energy from mel-spectrogram magnitude.
- **Phoneme edits:** generated with an OpenAI GPT model via the prompt on the demo page (not
  included in this repo).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{halychanskyi2026fewshot,
  title   = {Few-Shot Synthetic Accented Speech for ASR Fine-Tuning: What Helps and When?},
  author  = {Halychanskyi, Yurii and Bozdag, Nimet Beyza and Hasegawa-Johnson, Mark and Hakkani-T\"ur, Dilek and Kindratenko, Volodymyr},
  journal = {arXiv preprint arXiv:2604.27273},
  year    = {2026}
}
```

Please also cite the TTS backbone this work builds on:

```bibtex
@inproceedings{zaidi2022daftexprt,
  title     = {Daft-Exprt: Cross-Speaker Prosody Transfer on Any Text for Expressive Speech Synthesis},
  author    = {Za\"idi, Julian and Seut\'e, Hugo and van Niekerk, Benjamin and Carbonneau, Marc-Andr\'e},
  booktitle = {Interspeech 2022},
  pages     = {4591--4595},
  year      = {2022},
  doi       = {10.21437/Interspeech.2022-10761}
}
```

## Credits and license

This project builds on the [Daft-Exprt](https://github.com/ubisoft/ubisoft-laforge-daft-exprt)
acoustic model by Ubisoft La Forge (Zaïdi et al., Interspeech 2022). Parts of the code under
`src/daft_exprt/` derive from the original Daft-Exprt implementation and remain subject to its
license; the original [`LICENSE.md`](LICENSE.md) is retained. If you use this work, please cite the
Daft-Exprt paper (see [Citation](#citation)).
