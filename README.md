# Music-AI — Local Audio Intelligence & Composition Laboratory

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![CI](https://github.com/srdanielalmeida/music-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/srdanielalmeida/music-ai/actions/workflows/ci.yml)

🇧🇷 Leia em Português: [README.pt-BR.md](README.pt-BR.md)

A modular, local-first Python laboratory for **Music Information Retrieval (MIR)**, multi-reference musical comparison, and **evidence-grounded Suno AI prompt generation**. Instead of relying on opaque platform uploads or generic style adjectives, `music-ai` extracts verifiable musical descriptors with explicit confidence scores, cross-algorithm divergence tracking, and strict copyright-safe sanitization.

<div align="center">
  <img src="assets/pytest-run.svg" alt="pytest run: 13 passed" width="760">
  <br><sub>Real <code>pytest -v</code> output (CPU-only, no audio files, no GPU).</sub>
</div>

> **Repository Template Notice:** Audio files, `.wav` stems, and individual analyses are intentionally excluded via `.gitignore`. The working folders (`01. musica-modelo/`, `02. analises/`, `biblioteca/`) are preserved as clean template directories via `.gitkeep`.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Audio Input<br/>(01. musica-modelo/)"] --> B["Preprocessing<br/>(DC trim, Active Window, HPSS)"]
    B --> C["Source Separation<br/>(Demucs htdemucs + Reconstruction QA)"]

    C --> D1["Rhythm<br/>(beat_track + Tempogram<br/>Half/Double BPM + Meter)"]
    C --> D2["Harmony & Bass<br/>(Multi-Source CQT + Viterbi HMM<br/>Chords + &lt;250 Hz Bass)"]
    C --> D3["Melody & Vocals<br/>(torchcrepe + pYIN Cross-Check<br/>Choral Polyphony Heuristic)"]
    C --> D4["Timbre & Arrangement<br/>(Per-Stem Spectral Profile<br/>5s Dynamic Curve)"]
    C --> D5["Structure<br/>(Dual SSM + Multi-Scale Foote Novelty<br/>Climax vs. Ending Decay)"]

    D1 --> E["Confidence Engine &amp; Telemetry<br/>(MetricResult, Divergences,<br/>RAM / VRAM Tracking)"]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E

    E --> F1["Individual Reports<br/>(JSON, MD, PNG, CSV, Optional MIDI)"]
    E --> F2["Multi-Reference Comparator<br/>(Confidence-Filtered Similarity,<br/>Clusters, Recurring vs. Individual)"]
    E --> F3["Sanitized Suno Prompt Engine<br/>(&lt;= 3,000 chars, &lt;= 200-char Style,<br/>Zero Author/Title Leaks, 7 Directions)"]
```

---

## From v1 to v2: Engineering Evolution

The legacy v1 script ([analisar_melodias.py](analisar_melodias.py)) is preserved intact for objective side-by-side benchmarking against the modular v2 architecture (`src/music_lab/` + [analisar_v2.py](analisar_v2.py)):

| Capability | v1 (Legacy Script) | v2 (Modular Laboratory) |
|---|---|---|
| **Source Separation** | Light HPSS only | **Demucs `htdemucs`** (CUDA + automatic CPU fallback), 4-stem reconstruction QA (correlation, SNR dB, residual energy), disk cache & cleanup policy |
| **Memory Safety** | No telemetry | Sequential stage execution with explicit `gc.collect()` / `torch.cuda.empty_cache()` and real **RAM (`psutil`) + VRAM (`torch.cuda`)** telemetry per stage (tested on 8 GB RAM / 6 GB VRAM) |
| **Rhythm & Tempo** | Single raw `beat_track` BPM | Active-window analysis (ignores trailing silence), **half/double-time BPM disambiguation** via tempogram, IBI stability, and beat-accent meter estimation |
| **Harmony & Bass** | Global chroma key average only | 4-way key consensus (Krumhansl-Schmuckler & Temperley across original + `other` stem), modulation windows, **beat-synchronous Viterbi HMM chord recognition** (`acordes.csv`), Roman numerals, progressions, and `< 250 Hz` bass extraction |
| **Melody & Rights** | Monophonic `pYIN` on full mix (boundary clamping) | Cross-validated **`torchcrepe` + `pYIN`** on `vocals` stem, edge-clamping audit, choral polyphony heuristic, and **per-track rights gating** in `metadados.json` (`autorizar_midi: false` by default) |
| **Structure** | None | Dual Self-Similarity Matrices (harmonic + timbral), **multi-scale Foote novelty** (`find_peaks`), neutral labels (`A`, `B`, `A'`), and explicit separation of **dynamic climax** vs. **ending decay** |
| **Multi-Reference & Suno** | None | Confidence-filtered **multi-reference comparator** (octave-aware BPM, circle-of-fifths, Roman functions) + **copyright-sanitized Suno prompts** (≤ 3,000 chars, ≤ 200-char Style tags, Exclude Styles, Lyrics metatag blueprint, 7 arrangement directions) |

---

## Project Structure

```text
music-ai/
├── .github/workflows/ci.yml    # Automated pytest CI on Python 3.12
├── 01. musica-modelo/          # Drop reference audio files (.mp3, .wav, .flac...) here
├── 02. analises/               # Legacy v1 output folder (preserved for v1 vs. v2 diff)
├── biblioteca/                 # Scalable v2 reference library (one folder per track)
├── src/music_lab/
│   ├── __init__.py
│   ├── config.py               # PipelineConfig & default per-track rights schema
│   ├── confidence.py           # MetricResult, StageTelemetry, MemoryTracker, release_memory()
│   ├── audio_io.py             # Audio loading, slugification, SHA-256, metadados.json
│   ├── preprocess.py           # DC offset removal, active window trimming, RMS, HPSS
│   ├── separation.py           # Demucs htdemucs, reconstruction validation, disk policy
│   ├── rhythm.py               # Multi-estimator tempo, half/double disambiguation, meter
│   ├── harmony.py              # Key consensus, Viterbi HMM chords, Roman numerals, <250 Hz bass
│   ├── melody.py               # torchcrepe + pYIN agreement, polyphony cap, rights gating
│   ├── timbre.py               # Global & per-stem spectral descriptors, 5s dynamic curve
│   ├── structure.py            # Dual SSM, multi-scale Foote novelty, climax vs. ending
│   ├── comparator.py           # Multi-reference similarity/clustering & v1 vs. v2 comparison
│   ├── reporting.py            # JSON, Markdown, CSV, 3-panel PNG, conditional MIDI
│   └── suno_prompt.py          # Anonymous technical Suno prompt engine (<= 3,000 chars)
├── tests/                      # Fast CPU-only pytest unit test suite
├── analisar_v2.py              # CLI entrypoint (`music-lab`)
├── analisar_melodias.py        # Legacy v1 pipeline
├── pyproject.toml              # PEP 621 packaging & CLI entrypoint configuration
├── requirements_v2.txt         # Pinned dependencies for Python 3.12
└── LICENSE                     # MIT License
```

---

## Installation (Python 3.12)

Requires `ffmpeg` available on your system `PATH` for `.mp3` / `.m4a` decoding.

```powershell
# 1. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv_v2
.\.venv_v2\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. Install PyTorch + torchaudio (CUDA 12.6 for NVIDIA GPUs, or replace cu126 with cpu)
pip install torch==2.8.0+cu126 torchaudio==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# 3. Install pinned audio/MIR dependencies and editable package (`music-lab` CLI)
pip install -r requirements_v2.txt
pip install --no-deps -e .
```

---

## CLI Usage

Once installed, run via `music-lab` (or `python analisar_v2.py`):

```powershell
# Analyze all new tracks in '01. musica-modelo/' (automatically skips already-analyzed tracks)
music-lab analisar

# Analyze a specific file and clean intermediate WAV stems afterwards to save disk space
music-lab analisar "01. musica-modelo\reference.mp3" --limpar-stems --preservar-vocals

# List all indexed references in the library
music-lab listar

# Compare multiple references (2+ tracks) and optionally generate a combined Suno prompt
music-lab comparar --gerar-prompt

# Generate or refresh sanitized Suno prompts (single track or combined, all or specific direction)
music-lab prompt <track-slug> --direcao todas
```

---

## Running Tests

The unit test suite runs completely on **CPU** in a few seconds with no external audio files or GPU required:

```powershell
pip install pytest
pytest -v
```

Tests cover:
* `tests/test_confidence.py`: `MetricResult`, confidence tiers, `StageTelemetry`, and `MemoryTracker` CPU telemetry.
* `tests/test_suno_prompt.py`: strict `<= 3,000` character limit, `<= 200` character `Style of Music` non-truncating tag assembly, all 7 arrangement directions, and zero author/title leakage.
* `tests/test_audio_io.py`: accent-safe slugification, safe default rights (`autorizar_transcricao_detalhada: false`, `autorizar_midi: false`), and preservation of user-edited rights metadata across re-runs.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
