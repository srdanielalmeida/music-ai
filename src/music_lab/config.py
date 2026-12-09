"""Configurações globais e metadados padrão de direitos/transcrição."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PASTA_ENTRADA = Path("01. musica-modelo")
PASTA_V1 = Path("02. analises")
PASTA_BIBLIOTECA = Path("biblioteca")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}


@dataclass(slots=True)
class PipelineConfig:
    """Parâmetros operacionais do pipeline v2."""

    sample_rate: int = 22050
    demucs_model: str = "htdemucs"
    demucs_segment: int = 7
    demucs_shifts: int = 1
    demucs_overlap: float = 0.25
    device_preferido: str = "cuda"
    salvar_stems_subtype: str = "PCM_16"
    forcar_separacao: bool = False
    crepe_model: str = "full"
    crepe_batch_size: int = 256
    limpar_stems_apos_analise: bool = False
    manter_stem_vocal_na_limpeza: bool = False


def default_rights_metadata() -> dict[str, object]:
    """Retorna o bloco padrão de autorização individual de transcrição."""
    return {
        "status": "referencia_protegida",
        "autorizar_transcricao_detalhada": False,
        "autorizar_midi": False,
        "observacao": (
            "Modo descritivo padrão. Altere para true apenas para músicas "
            "próprias, em domínio público ou com autorização explícita."
        ),
    }
