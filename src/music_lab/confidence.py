"""Avaliação de confiabilidade, telemetria de memória e liberação de recursos."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import psutil

ConfidenceLevel = Literal["alta", "media", "baixa"]


@dataclass(slots=True)
class MetricResult:
    """Representa uma métrica musical com rastreabilidade e confiança."""

    valor: object
    metodo: str
    confianca: ConfidenceLevel
    score: float
    divergencias: list[str] = field(default_factory=list)
    observacoes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Converte o resultado para dicionário serializável."""
        return asdict(self)


@dataclass(slots=True)
class StageTelemetry:
    """Telemetria real de tempo, RAM e VRAM de uma etapa do pipeline."""

    etapa: str
    dispositivo: str
    duracao_s: float
    ram_rss_antes_mb: float
    ram_rss_depois_mb: float
    ram_sistema_livre_mb: float
    vram_pico_alocada_mb: float
    vram_pico_reservada_mb: float
    fallback_acionado: bool = False
    observacoes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Converte a telemetria para dicionário serializável."""
        return asdict(self)


def release_memory() -> None:
    """Libera referências Python e cache CUDA entre etapas pesadas."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


class MemoryTracker:
    """Gerenciador de contexto para medir tempo, RAM e pico de VRAM por etapa."""

    def __init__(self, etapa: str, dispositivo: str = "cpu") -> None:
        self.etapa = etapa
        self.dispositivo = dispositivo
        self.fallback_acionado = False
        self.observacoes: list[str] = []
        self.telemetry: StageTelemetry | None = None
        self._proc = psutil.Process()
        self._t0 = 0.0
        self._rss_antes = 0.0
        self._use_cuda = False

    def __enter__(self) -> MemoryTracker:
        self._t0 = time.perf_counter()
        self._rss_antes = self._proc.memory_info().rss / 1048576.0
        self._use_cuda = self.dispositivo.startswith("cuda") and _cuda_available()
        if self._use_cuda:
            import torch

            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        vram_alloc = 0.0
        vram_res = 0.0
        if self._use_cuda:
            import torch

            torch.cuda.synchronize()
            vram_alloc = torch.cuda.max_memory_allocated() / 1048576.0
            vram_res = torch.cuda.max_memory_reserved() / 1048576.0

        dt = time.perf_counter() - self._t0
        rss_depois = self._proc.memory_info().rss / 1048576.0
        sys_free = psutil.virtual_memory().available / 1048576.0

        self.telemetry = StageTelemetry(
            etapa=self.etapa,
            dispositivo=self.dispositivo,
            duracao_s=round(dt, 2),
            ram_rss_antes_mb=round(self._rss_antes, 1),
            ram_rss_depois_mb=round(rss_depois, 1),
            ram_sistema_livre_mb=round(sys_free, 1),
            vram_pico_alocada_mb=round(vram_alloc, 1),
            vram_pico_reservada_mb=round(vram_res, 1),
            fallback_acionado=self.fallback_acionado,
            observacoes=list(self.observacoes),
        )
