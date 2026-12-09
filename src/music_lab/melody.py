"""Análise melódica cruzada (torchcrepe + pYIN) com travas de confiabilidade e direitos."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import median_filter

from .confidence import MemoryTracker, MetricResult, StageTelemetry, release_memory
from .config import PipelineConfig


def _run_torchcrepe(
    vocals_path: Path,
    offset_s: float,
    duracao_s: float,
    config: PipelineConfig,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StageTelemetry]:
    """Executa inferência torchcrepe em faixa ativa do stem vocal."""
    import torch
    import torchcrepe

    audio_t = None
    pitch_t = None
    period_t = None
    tracker = MemoryTracker(etapa=f"melody_torchcrepe_{config.crepe_model}", dispositivo=device)

    try:
        with tracker:
            y16, _ = librosa.load(
                vocals_path,
                sr=16000,
                mono=True,
                offset=offset_s,
                duration=duracao_s,
            )
            hop_length = 160
            audio_t = torch.from_numpy(y16.astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                pitch_t, period_t = torchcrepe.predict(
                    audio_t,
                    sample_rate=16000,
                    hop_length=hop_length,
                    fmin=65.0,
                    fmax=1047.0,
                    model=config.crepe_model,
                    batch_size=config.crepe_batch_size,
                    device=device,
                    return_periodicity=True,
                )
            pitch_np = pitch_t.squeeze(0).detach().cpu().numpy()
            period_np = period_t.squeeze(0).detach().cpu().numpy()
            times_np = np.arange(len(pitch_np), dtype=np.float64) * (hop_length / 16000.0) + offset_s
            del y16
    finally:
        del audio_t, pitch_t, period_t
        release_memory()

    assert tracker.telemetry is not None
    return pitch_np, period_np, times_np, tracker.telemetry


def _quantize_events(
    midi_series: np.ndarray,
    voiced_mask: np.ndarray,
    times: np.ndarray,
    bpm: float,
    min_duracao_s: float = 0.12,
) -> list[dict[str, object]]:
    """Quantiza contorno MIDI em eventos discretos (usado apenas quando autorizado)."""
    midi_int = np.full(len(times), -1, dtype=int)
    if np.any(voiced_mask):
        arred = np.round(midi_series[voiced_mask]).astype(int)
        midi_int[voiced_mask] = median_filter(arred, size=7, mode="nearest")

    eventos: list[dict[str, object]] = []
    nota_atual: int | None = None
    ini_idx = 0

    def fechar(fim_idx: int) -> None:
        if nota_atual is None or fim_idx <= ini_idx:
            return
        t0 = float(times[ini_idx])
        t1 = float(times[fim_idx])
        dur = t1 - t0
        if dur < min_duracao_s:
            return
        eventos.append(
            {
                "inicio_s": round(t0, 2),
                "fim_s": round(t1, 2),
                "duracao_s": round(dur, 2),
                "duracao_batidas": round(dur * (bpm / 60.0), 2) if bpm > 0 else 0.0,
                "nota": str(librosa.midi_to_note(nota_atual, unicode=False)),
                "midi": int(nota_atual),
            }
        )

    for i in range(len(times)):
        m = int(midi_int[i]) if midi_int[i] >= 0 else None
        if m != nota_atual:
            fechar(i)
            nota_atual = m
            ini_idx = i
    fechar(len(times) - 1)

    for idx, ev in enumerate(eventos):
        ev["intervalo_semitons"] = 0 if idx == 0 else int(ev["midi"]) - int(eventos[idx - 1]["midi"])
    return eventos


def analyze_melody(
    vocals_path: Path,
    inicio_ativo_s: float,
    fim_ativo_s: float,
    bpm_percebido: float,
    vocal_polyphony: dict[str, object],
    config: PipelineConfig,
    autorizar_transcricao_detalhada: bool = False,
) -> dict[str, object]:
    """Analisa perfil melódico cruzando torchcrepe e pYIN com respeito à polifonia e direitos."""
    import torch

    dur_ativa = max(1.0, fim_ativo_s - inicio_ativo_s)
    prefer_cuda = config.device_preferido == "cuda" and torch.cuda.is_available()
    device = "cuda" if prefer_cuda else "cpu"

    try:
        crepe_hz, crepe_period, crepe_times, tel_crepe = _run_torchcrepe(
            vocals_path, inicio_ativo_s, dur_ativa, config, device
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if device != "cuda":
            raise
        release_memory()
        crepe_hz, crepe_period, crepe_times, tel_crepe = _run_torchcrepe(
            vocals_path, inicio_ativo_s, dur_ativa, config, "cpu"
        )
        tel_crepe.fallback_acionado = True
        tel_crepe.observacoes.append(
            f"Fallback CUDA -> CPU acionado no torchcrepe: {type(exc).__name__}"
        )

    # Estimador 2: pYIN sobre o mesmo recorte do stem vocal
    tel_pyin = MemoryTracker(etapa="melody_pyin", dispositivo="cpu")
    with tel_pyin:
        y22, sr22 = librosa.load(
            vocals_path,
            sr=22050,
            mono=True,
            offset=inicio_ativo_s,
            duration=dur_ativa,
        )
        f0_pyin, voiced_pyin, _ = librosa.pyin(
            y22,
            fmin=float(librosa.note_to_hz("C3")),
            fmax=float(librosa.note_to_hz("C6")),
            sr=sr22,
            hop_length=512,
        )
        pyin_times = librosa.times_like(f0_pyin, sr=sr22, hop_length=512) + inicio_ativo_s
        del y22
    release_memory()
    assert tel_pyin.telemetry is not None

    # Conversão para MIDI
    crepe_midi = librosa.hz_to_midi(np.maximum(crepe_hz, 1e-3))
    crepe_valid = (crepe_period >= 0.45) & np.isfinite(crepe_midi)

    pyin_midi = librosa.hz_to_midi(np.where(voiced_pyin, f0_pyin, np.nan))
    pyin_valid = voiced_pyin & np.isfinite(pyin_midi)

    # Interpolação para comparação ponto a ponto
    pyin_interp = np.interp(
        crepe_times,
        pyin_times[pyin_valid] if np.any(pyin_valid) else np.array([inicio_ativo_s]),
        pyin_midi[pyin_valid] if np.any(pyin_valid) else np.array([np.nan]),
        left=np.nan,
        right=np.nan,
    )
    # Marca como inválido onde o frame mais próximo do pYIN não era vozeado
    if np.any(pyin_valid):
        nearest_idx = np.clip(
            np.searchsorted(pyin_times, crepe_times), 0, len(pyin_times) - 1
        )
        both_valid = crepe_valid & pyin_valid[nearest_idx] & np.isfinite(pyin_interp)
    else:
        both_valid = np.zeros_like(crepe_valid, dtype=bool)

    if int(np.sum(both_valid)) >= 10:
        diff_st = np.abs(crepe_midi[both_valid] - pyin_interp[both_valid])
        concordancia_1st = float(100.0 * np.mean(diff_st <= 1.0))
        diff_mediana = float(np.median(diff_st))
    else:
        concordancia_1st = 0.0
        diff_mediana = 99.0

    # Taxa de saturação nas bordas (para comprovar correção do bug C4 da v1)
    if np.any(crepe_valid):
        c_vals = crepe_midi[crepe_valid]
        sat_crepe = float(100.0 * np.mean((np.abs(c_vals - 36.0) <= 0.5) | (np.abs(c_vals - 84.0) <= 0.5)))
    else:
        sat_crepe = 0.0

    if np.any(pyin_valid):
        p_vals = pyin_midi[pyin_valid]
        sat_pyin = float(100.0 * np.mean((np.abs(p_vals - 48.0) <= 0.5) | (np.abs(p_vals - 84.0) <= 0.5)))
    else:
        sat_pyin = 0.0

    mean_period = float(np.mean(crepe_period)) if crepe_period.size else 0.0
    poly_status = str(vocal_polyphony.get("valor", ""))
    divergencias: list[str] = []
    obs_mel: list[str] = []

    if poly_status == "provavel_coral_ou_polifonia_vocal":
        divergencias.append(
            "Stem vocals sinalizou provável coral/polifonia vocal; estimadores monofônicos (torchcrepe e pYIN) podem alternar entre vozes harmônicas."
        )
    if concordancia_1st < 65.0:
        divergencias.append(
            f"Baixa concordância entre torchcrepe e pYIN ({concordancia_1st:.1f}% dentro de ±1 semitom; diferença mediana {diff_mediana:.2f} st)."
        )

    # Confiabilidade honesta
    if poly_status == "provavel_coral_ou_polifonia_vocal" or concordancia_1st < 55.0 or mean_period < 0.45:
        conf_lvl = "baixa"
        conf_score = round(min(0.49, 0.25 + 0.003 * concordancia_1st), 2)
    elif concordancia_1st >= 75.0 and mean_period >= 0.60:
        conf_lvl = "alta"
        conf_score = round(min(0.90, 0.55 + 0.004 * concordancia_1st), 2)
    else:
        conf_lvl = "media"
        conf_score = round(min(0.74, 0.40 + 0.004 * concordancia_1st), 2)

    # Estatísticas descritivas de extensão e contorno (sempre permitidas no modo descritivo)
    if int(np.sum(crepe_valid)) >= 10:
        m_valid = crepe_midi[crepe_valid]
        p5, p50, p95 = np.percentile(m_valid, [5, 50, 95])
        nota_p5 = str(librosa.midi_to_note(int(round(p5)), unicode=False))
        nota_med = str(librosa.midi_to_note(int(round(p50)), unicode=False))
        nota_p95 = str(librosa.midi_to_note(int(round(p95)), unicode=False))
        span_st = int(round(p95 - p5))

        # Contorno baseado em passos suavizados (apenas estatística agregada)
        m_smooth = median_filter(np.round(m_valid).astype(int), size=9, mode="nearest")
        diffs_nz = np.diff(m_smooth)
        mudancas = diffs_nz[diffs_nz != 0]
        if len(mudancas) >= 4:
            abs_m = np.abs(mudancas)
            pct_graus_conj = float(100.0 * np.mean(abs_m <= 2))
            pct_saltos_med = float(100.0 * np.mean((abs_m >= 3) & (abs_m <= 4)))
            pct_saltos_gd = float(100.0 * np.mean(abs_m >= 5))
            pct_asc = float(100.0 * np.mean(mudancas > 0))
            pct_desc = float(100.0 * np.mean(mudancas < 0))
            if pct_graus_conj >= 65.0 and span_st <= 14:
                carater = "melodia_cantavel_por_graus_conjuntos"
            elif pct_saltos_gd >= 25.0 or span_st >= 17:
                carater = "melodia_expansiva_ou_com_alternancia_de_vozes"
            else:
                carater = "melodia_equilibrada_graus_conjuntos_e_saltos_moderados"
        else:
            pct_graus_conj = pct_saltos_med = pct_saltos_gd = pct_asc = pct_desc = 0.0
            carater = "contorno_muito_estatico_ou_fragmentado"
    else:
        nota_p5 = nota_med = nota_p95 = "N/A"
        span_st = 0
        pct_graus_conj = pct_saltos_med = pct_saltos_gd = pct_asc = pct_desc = 0.0
        carater = "indeterminado"

    if np.any(pyin_valid):
        py_p5, py_p50, py_p95 = np.percentile(pyin_midi[pyin_valid], [5, 50, 95])
        pyin_reg = {
            "p5": str(librosa.midi_to_note(int(round(py_p5)), unicode=False)),
            "mediana": str(librosa.midi_to_note(int(round(py_p50)), unicode=False)),
            "p95": str(librosa.midi_to_note(int(round(py_p95)), unicode=False)),
        }
    else:
        pyin_reg = {"p5": "N/A", "mediana": "N/A", "p95": "N/A"}

    obs_mel.append(
        f"Periodicidade média torchcrepe={mean_period:.3f}; taxa de saturação nas bordas: torchcrepe={sat_crepe:.1f}%, pYIN={sat_pyin:.1f}%."
    )

    extensao_metric = MetricResult(
        valor={
            "regiao_p5_p95": f"{nota_p5} a {nota_p95}",
            "nota_central_mediana": nota_med,
            "amplitude_p5_p95_semitons": span_st,
            "referencia_pyin": pyin_reg,
        },
        metodo="torchcrepe_full_cruzado_com_pyin_em_stem_vocals",
        confianca=conf_lvl,
        score=conf_score,
        divergencias=divergencias,
        observacoes=obs_mel,
    )

    concordancia_metric = MetricResult(
        valor={
            "concordancia_1_semitom_pct": round(concordancia_1st, 1),
            "diferenca_mediana_semitons": round(diff_mediana, 2),
            "saturacao_borda_crepe_pct": round(sat_crepe, 1),
            "saturacao_borda_pyin_pct": round(sat_pyin, 1),
        },
        metodo="comparacao_temporal_torchcrepe_vs_pyin",
        confianca=conf_lvl,
        score=conf_score,
        divergencias=divergencias,
    )

    transcricao_autorizada = bool(autorizar_transcricao_detalhada)
    if transcricao_autorizada:
        eventos_melodicos = _quantize_events(
            crepe_midi, crepe_valid, crepe_times, bpm_percebido
        )
        nota_direitos = "Transcrição detalhada autorizada individualmente em metadados.json."
    else:
        eventos_melodicos = None
        nota_direitos = (
            "Modo descritivo ativo conforme metadados.json "
            "(autorizar_transcricao_detalhada=false); sequência nota-a-nota omitida."
        )

    return {
        "perfil_melodico": {
            "carater_contorno": carater,
            "graus_conjuntos_pct": round(pct_graus_conj, 1),
            "saltos_medios_3_4_st_pct": round(pct_saltos_med, 1),
            "saltos_grandes_5_mais_st_pct": round(pct_saltos_gd, 1),
            "movimento_ascendente_pct": round(pct_asc, 1),
            "movimento_descendente_pct": round(pct_desc, 1),
            "periodicidade_media_crepe": round(mean_period, 3),
            "cobertura_vozeada_crepe_pct": round(100.0 * float(np.mean(crepe_valid)), 1),
        },
        "extensao_vocal": extensao_metric.to_dict(),
        "concordancia_algoritmos": concordancia_metric.to_dict(),
        "transcricao_autorizada": transcricao_autorizada,
        "observacao_direitos": nota_direitos,
        "eventos_melodicos": eventos_melodicos,
        "telemetria": [tel_crepe.to_dict(), tel_pyin.telemetry.to_dict()],
    }
