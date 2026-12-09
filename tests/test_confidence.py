"""Testes unitários para music_lab.confidence."""

from __future__ import annotations

import json

import pytest

from music_lab.confidence import MemoryTracker, MetricResult, StageTelemetry


@pytest.mark.parametrize("nivel", ["alta", "media", "baixa"])
def test_metric_result_creation_and_serialization(nivel: str) -> None:
    res = MetricResult(
        valor="F Maior",
        metodo="consenso_krumhansl_temperley",
        confianca=nivel,  # type: ignore[arg-type]
        score=0.93,
        divergencias=[],
        observacoes=["Consenso 4/4."],
    )
    payload = res.to_dict()

    assert payload["valor"] == "F Maior"
    assert payload["confianca"] == nivel
    assert payload["score"] == 0.93
    assert payload["divergencias"] == []
    assert payload["observacoes"] == ["Consenso 4/4."]
    # Garante serialização JSON válida
    serialized = json.dumps(payload, ensure_ascii=False)
    assert json.loads(serialized)["valor"] == "F Maior"


def test_metric_result_default_lists_are_independent() -> None:
    m1 = MetricResult(valor=76.0, metodo="tempograma", confianca="media", score=0.8)
    m2 = MetricResult(valor=80.0, metodo="tempograma", confianca="alta", score=0.9)
    m1.divergencias.append("metade/dobro")

    assert m2.divergencias == []
    assert m2.observacoes == []


def test_stage_telemetry_serialization() -> None:
    tel = StageTelemetry(
        etapa="rhythm",
        dispositivo="cpu",
        duracao_s=1.25,
        ram_rss_antes_mb=500.0,
        ram_rss_depois_mb=520.5,
        ram_sistema_livre_mb=1200.0,
        vram_pico_alocada_mb=0.0,
        vram_pico_reservada_mb=0.0,
    )
    d = tel.to_dict()
    assert d["etapa"] == "rhythm"
    assert d["fallback_acionado"] is False
    assert d["vram_pico_reservada_mb"] == 0.0


def test_memory_tracker_cpu_context() -> None:
    with MemoryTracker(etapa="unit_test_cpu", dispositivo="cpu") as tracker:
        _ = sum(range(10_000))

    assert tracker.telemetry is not None
    assert tracker.telemetry.etapa == "unit_test_cpu"
    assert tracker.telemetry.dispositivo == "cpu"
    assert tracker.telemetry.duracao_s >= 0.0
    assert tracker.telemetry.ram_rss_depois_mb > 0.0
    assert tracker.telemetry.vram_pico_alocada_mb == 0.0
