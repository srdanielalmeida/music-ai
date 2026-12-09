"""Carregamento de áudio, geração de slugs e gestão de metadados da biblioteca."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import default_rights_metadata


def slugify_filename(path: Path) -> str:
    """Converte o nome do arquivo em um slug ASCII seguro para diretórios."""
    normalized = unicodedata.normalize("NFKD", path.stem)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug or "faixa-sem-nome"


def compute_sha256(path: Path, chunk_size: int = 1048576) -> str:
    """Calcula o hash SHA-256 do arquivo de áudio."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_audio(
    path: Path, sr: int | None = 22050, mono: bool = True
) -> tuple[np.ndarray, int]:
    """Carrega áudio com librosa retornando sinal float32 e taxa de amostragem."""
    y, out_sr = librosa.load(path, sr=sr, mono=mono)
    return np.asarray(y, dtype=np.float32), int(out_sr)


def _inspect_audio_header(path: Path) -> dict[str, object]:
    """Obtém metadados técnicos básicos sem carregar todo o áudio na RAM quando possível."""
    try:
        info = sf.info(str(path))
        return {
            "duracao_s": round(float(info.duration), 3),
            "sample_rate_original": int(info.samplerate),
            "canais_originais": int(info.channels),
            "formato": info.format,
            "subtipo": info.subtype,
        }
    except Exception:
        dur = float(librosa.get_duration(path=path))
        return {
            "duracao_s": round(dur, 3),
            "sample_rate_original": None,
            "canais_originais": None,
            "formato": path.suffix.lstrip(".").upper(),
            "subtipo": None,
        }


def prepare_track_workspace(
    audio_path: Path, library_dir: Path
) -> tuple[Path, dict[str, object]]:
    """Prepara a pasta da música na biblioteca preservando autorizações existentes."""
    slug = slugify_filename(audio_path)
    track_dir = library_dir / slug
    stems_dir = track_dir / "stems"
    track_dir.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)

    meta_path = track_dir / "metadados.json"
    existing_rights = None
    existing_created = None
    if meta_path.exists():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_rights = old_meta.get("direitos_e_transcricao")
            existing_created = old_meta.get("criado_em")
        except (json.JSONDecodeError, OSError):
            pass

    now_iso = datetime.now(timezone.utc).isoformat()
    header = _inspect_audio_header(audio_path)

    metadados: dict[str, object] = {
        "slug": slug,
        "arquivo_nome": audio_path.name,
        "arquivo_origem": str(audio_path),
        "tamanho_bytes": audio_path.stat().st_size,
        "sha256": compute_sha256(audio_path),
        "audio_info": header,
        "direitos_e_transcricao": (
            existing_rights
            if isinstance(existing_rights, dict)
            else default_rights_metadata()
        ),
        "criado_em": existing_created or now_iso,
        "atualizado_em": now_iso,
    }

    meta_path.write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return track_dir, metadados
