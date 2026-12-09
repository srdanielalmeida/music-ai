"""Testes unitários para music_lab.audio_io e metadados de direitos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from music_lab.audio_io import prepare_track_workspace, slugify_filename
from music_lab.config import default_rights_metadata


def test_slugify_filename_normalizes_accents_and_symbols() -> None:
    path = Path("00 - Hinário Adventista 550 - MARCHANDO PARA SIÃO.mp3")
    assert slugify_filename(path) == "00-hinario-adventista-550-marchando-para-siao"


def test_slugify_filename_handles_symbols_only() -> None:
    assert slugify_filename(Path("!!!@@@.wav")) == "faixa-sem-nome"


def test_default_rights_metadata_blocks_transcription_and_midi() -> None:
    rights = default_rights_metadata()
    assert rights["status"] == "referencia_protegida"
    assert rights["autorizar_transcricao_detalhada"] is False
    assert rights["autorizar_midi"] is False


def test_prepare_track_workspace_creates_metadata_and_preserves_rights(tmp_path: Path) -> None:
    # Gera um WAV sintético mínimo (0,2 s) em diretório temporário
    audio_path = tmp_path / "Hino Teste (Amostra).wav"
    sr = 22050
    t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    y = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(str(audio_path), y, sr)

    lib_dir = tmp_path / "biblioteca"
    track_dir, meta = prepare_track_workspace(audio_path, lib_dir)

    assert track_dir == lib_dir / "hino-teste-amostra"
    assert (track_dir / "stems").is_dir()
    meta_file = track_dir / "metadados.json"
    assert meta_file.is_file()

    # Padrão seguro: transcrição detalhada e MIDI desabilitados
    rights = meta["direitos_e_transcricao"]
    assert rights["autorizar_transcricao_detalhada"] is False
    assert rights["autorizar_midi"] is False
    assert meta["audio_info"]["sample_rate_original"] == sr

    # Simula autorização explícita editada pelo usuário e verifica preservação
    saved = json.loads(meta_file.read_text(encoding="utf-8"))
    saved["direitos_e_transcricao"]["autorizar_transcricao_detalhada"] = True
    saved["direitos_e_transcricao"]["autorizar_midi"] = True
    saved["direitos_e_transcricao"]["status"] = "dominio_publico"
    meta_file.write_text(json.dumps(saved, indent=2), encoding="utf-8")

    _, meta_reloaded = prepare_track_workspace(audio_path, lib_dir)
    assert meta_reloaded["direitos_e_transcricao"]["autorizar_transcricao_detalhada"] is True
    assert meta_reloaded["direitos_e_transcricao"]["autorizar_midi"] is True
    assert meta_reloaded["direitos_e_transcricao"]["status"] == "dominio_publico"
