# AI Music Studio

A local-first AI music generation hub and multi-track browser DAW for Apple Silicon Macs — currently powered by **YuE2 (MLX)** with native **AR + NAR LoRA** support, **Demucs 4-Stem separation**, and a real-time **Web Audio DAW Editor**.

---

## Features

### 1. Create & Cover (AI Music Generation)
- **Modular AI Engine selector** (currently active: **YuE2 · MLX Local**, structured for future local music AI engines).
- **Native AR + NAR LoRA Adapters:** Select fine-tuned LoRAs (such as Indonesian Hipdut/Koplo `utabbatu/hipdut-yue2-lora`) with adjustable **LoRA Scale** (`0.00–1.50`), loaded natively via MLX without requiring PyTorch.
- **HuggingFace LoRA Installer:** Paste any HuggingFace repo URL in **Settings** to download `.safetensors` LoRA packs directly into `models/loras/`.
- **Song Metadata & Title-Based Exports:** Edit embedded ID3/Vorbis tags (`Title`, `Artist`, `Lyricist`, `Composer`, `Album`, `Genre`, `Year`) and export **FLAC (24-bit/48kHz)**, **WAV (16-bit/48kHz)**, **MP3 (320k)**, and **MP4 (720p waveform video)** automatically named after the song title.

### 2. Multi-Track Web Audio DAW (`/editor`)
- **Interactive HiDPI Retina Timeline:** Smart cursor (drag clip header to move with magnetic snap, drag edges to trim, drag top corners for Fade In/Out, double-click to split, `Cmd+Scroll` smooth zoom, drag & drop audio files from Finder).
- **Clip Editing & Safety:** Split (`S`), Cut Selection (`Delete`), Trim to Selection, Duplicate (`D`), Undo/Redo (`Cmd+Z` / `Cmd+Shift+Z`).
- **Auto-Split 4 Stems (`Demucs`):** Split any track into **Vocals · Drums · Bass · Instruments** locally on Apple Silicon MPS.
- **Live Mic Recording (`● Rec`):** Record vocals or acoustic instruments synchronized over the timeline.
- **Section & Chord Markers:** Automatically parses `score.abc` to display `INTRO · VERSE · CHORUS · BRIDGE · OUTRO` and chord progressions on the timeline ruler.
- **Live Real-Time Master & Per-Track FX:** 3-Band EQ (Low-Shelf 220Hz, Mid 2.5kHz, High-Shelf 6kHz), Compressor with makeup gain, Convolver Room Reverb, Pitch/Speed, **FX ON/BYPASS**, plus **Per-Track EQ/Reverb** and interactive **Volume Automation** curves.
- **Live Metering & WYSIWYG Mixdown:** Real-time FFT Spectrum Analyzer, VU Meter, and Short-Term **LUFS & Peak dB** meter. Save mixdowns as a **non-destructive Mirror** or **Overwrite** (with automatic `audio.original.flac` backup & 1-click Restore), plus **Save/Load Project** (`daw_project.json`).

---

## Requirements
- **macOS on Apple Silicon** (M1/M2/M3/M4/M5, 16 GB+ unified memory recommended)
- **Python 3.9+** and **FFmpeg** (`brew install ffmpeg`)
- Local **mlx-Yue** installation (configured in `config.json` or via `./install.sh`)
- Optional for 4-Stem splitting: isolated `.stems-venv` with `demucs` and `soundfile`

---

## Quick Start

```bash
# 1. Clone this repository
git clone https://github.com/ivannofick/ai-music-studio.git
cd ai-music-studio

# 2. Launch AI Music Studio
python3 server.py
# Open http://127.0.0.1:8787/settings
```

From **Settings → Engines & Dependencies (1-Click Setup)** in the browser, you can check and install any missing component in one click with live logs:
- **FFmpeg** (required for audio export & waveform)
- **YuE2 · MLX Engine** (for AI song generation & cover)
- **Native MLX LoRA Patch** (AR + NAR LoRA support without PyTorch)
- **Demucs (6-Stem / 4-Stem Splitter)** (optional, for splitting tracks in `/editor`)

You can also install LoRA packs directly from **Settings → LoRA Adapters (HuggingFace)** by pasting a HuggingFace repo URL (e.g. `https://huggingface.co/utabbatu/hipdut-yue2-lora`).

---

## Project Structure

```text
server.py                     # Local HTTP API, ffmpeg exports, Demucs stems, HF LoRA installer
ui/
  index.html                  # Studio SPA (Create, Cover, Library, Editor, Settings)
  editor.js                   # Multi-track Web Audio DAW engine
patches/
  mlx_yue_native_lora.patch   # Native MLX AR+NAR LoRA loader patch (no PyTorch required)
  apply_patches.py            # Memory guard helper patches
config.example.json           # Example runtime configuration
```

---

## License & Attribution

MIT License — see [LICENSE](LICENSE).
Originally built on top of [stavitian/yue2-studio](https://github.com/stavitian/yue2-studio) and expanded into **AI Music Studio** with multi-track DAW editing, Demucs 4-stem separation, live mic recording, and native MLX AR+NAR LoRA support.
