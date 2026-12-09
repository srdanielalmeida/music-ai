"""Análise rítmica multi-estimador: andamento, metade/dobro, compasso e sensação."""

from __future__ import annotations

import librosa
import numpy as np

from .confidence import MemoryTracker, MetricResult, release_memory


def _nearest_tempogram_strength(
    mean_tg: np.ndarray, tempo_freqs: np.ndarray, target_bpm: float
) -> float:
    """Obtém a força média do tempograma próxima a um BPM alvo."""
    valid_mask = np.isfinite(tempo_freqs) & (tempo_freqs > 20.0) & (tempo_freqs <= 320.0)
    if not np.any(valid_mask) or target_bpm <= 0:
        return 0.0
    freqs_v = tempo_freqs[valid_mask]
    tg_v = mean_tg[valid_mask]
    idx = int(np.argmin(np.abs(freqs_v - target_bpm)))
    return float(tg_v[idx])


def _autocorr_at_lag(signal: np.ndarray, lag: int) -> float:
    """Correlação normalizada em um deslocamento (lag) específico."""
    if len(signal) <= lag + 2:
        return 0.0
    x = signal - float(np.mean(signal))
    denom = float(np.sum(x * x))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(x[:-lag] * x[lag:]) / denom)


def _estimate_meter(
    onset_env: np.ndarray,
    rms_frames: np.ndarray,
    beat_frames: np.ndarray,
    use_half_time_grid: bool,
) -> tuple[MetricResult, dict[str, float]]:
    """Estima métrica provável (2/4, 4/4, 3/4, 6/8) por autocorrelação de acentuação."""
    valid_beats = beat_frames[(beat_frames >= 0) & (beat_frames < len(onset_env))]
    if len(valid_beats) < 12:
        res = MetricResult(
            valor="indeterminado",
            metodo="autocorrelacao_acentuacao_por_batida",
            confianca="baixa",
            score=0.25,
            observacoes=["Número insuficiente de batidas para inferir compasso."],
        )
        return res, {"lag2": 0.0, "lag3": 0.0, "lag4": 0.0, "lag6": 0.0}

    rms_beats = rms_frames[np.minimum(valid_beats, len(rms_frames) - 1)]
    rms_norm = rms_beats / (float(np.max(rms_beats)) + 1e-9)
    onset_beats = onset_env[valid_beats]
    onset_norm = onset_beats / (float(np.max(onset_beats)) + 1e-9)
    accents = 0.6 * onset_norm + 0.4 * rms_norm

    # Se o andamento percebido é metade do beat_track, avaliamos acentuação no pulso principal
    if use_half_time_grid and len(accents) >= 16:
        even_energy = float(np.mean(accents[0::2]))
        odd_energy = float(np.mean(accents[1::2]))
        grid = accents[0::2] if even_energy >= odd_energy else accents[1::2]
    else:
        grid = accents

    r2 = _autocorr_at_lag(grid, 2)
    r3 = _autocorr_at_lag(grid, 3)
    r4 = _autocorr_at_lag(grid, 4)
    r6 = _autocorr_at_lag(grid, 6)
    corrs = {
        "lag2": round(r2, 3),
        "lag3": round(r3, 3),
        "lag4": round(r4, 3),
        "lag6": round(r6, 3),
    }

    bin_quat = max(r2, r4)
    tern = max(r3, r6)
    diff = bin_quat - tern

    if max(bin_quat, tern) < 0.08:
        compasso = "binario_ou_quaternario_fraco (provavel 4/4 ou 2/4)"
        conf = "baixa"
        score = 0.40
        obs = [
            "Acentuação rítmica uniforme sem picos periódicos fortes; comum em música coral/legato.",
            f"Autocorrelações por pulso: lag2={r2:.3f}, lag3={r3:.3f}, lag4={r4:.3f}, lag6={r6:.3f}.",
        ]
    elif bin_quat >= tern:
        if r4 > r2 + 0.05:
            compasso = "4/4 (quaternario)"
        elif r2 > r4 + 0.05:
            compasso = "2/4 ou 4/4 (binario/marcha)"
        else:
            compasso = "2/4 ou 4/4"
        conf = "alta" if diff >= 0.15 and bin_quat >= 0.25 else "media"
        score = round(min(0.88, max(0.45, 0.50 + diff + 0.3 * bin_quat)), 2)
        obs = [
            f"Predomínio de agrupamento binário/quaternário (max={bin_quat:.3f} vs ternário={tern:.3f}).",
            f"Autocorrelações por pulso: lag2={r2:.3f}, lag3={r3:.3f}, lag4={r4:.3f}, lag6={r6:.3f}.",
        ]
    else:
        compasso = "6/8 (composto)" if r6 > r3 + 0.04 else "3/4 (ternario)"
        conf = "alta" if (-diff) >= 0.15 and tern >= 0.25 else "media"
        score = round(min(0.88, max(0.45, 0.50 + (-diff) + 0.3 * tern)), 2)
        obs = [
            f"Predomínio de agrupamento ternário/composto (max={tern:.3f} vs binário={bin_quat:.3f}).",
            f"Autocorrelações por pulso: lag2={r2:.3f}, lag3={r3:.3f}, lag4={r4:.3f}, lag6={r6:.3f}.",
        ]

    return (
        MetricResult(
            valor=compasso,
            metodo="autocorrelacao_acentuacao_por_batida",
            confianca=conf,
            score=score,
            observacoes=obs,
        ),
        corrs,
    )


def analyze_rhythm(
    y_active: np.ndarray, sr: int, offset_s: float = 0.0
) -> dict[str, object]:
    """Analisa andamento, candidatos metade/dobro, compasso e sensação rítmica."""
    hop_length = 512
    tracker = MemoryTracker(etapa="rhythm", dispositivo="cpu")

    with tracker:
        dur_ativa = float(len(y_active) / sr)
        onset_env = librosa.onset.onset_strength(
            y=y_active, sr=sr, hop_length=hop_length
        )
        rms_frames = librosa.feature.rms(y=y_active, hop_length=hop_length)[0]

        tempo_bt_arr, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length
        )
        bpm_bt = float(np.atleast_1d(tempo_bt_arr)[0])
        beat_times_local = librosa.frames_to_time(
            beat_frames, sr=sr, hop_length=hop_length
        )

        # Série temporal de andamento para medir estabilidade / rubato
        tempo_series = librosa.feature.tempo(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length, aggregate=None
        )
        tempo_med = float(np.median(tempo_series))
        tempo_p10 = float(np.percentile(tempo_series, 10))
        tempo_p90 = float(np.percentile(tempo_series, 90))
        tempo_std = float(np.std(tempo_series))

        # Tempograma para avaliar força relativa entre metade / base / dobro
        tg = librosa.feature.tempogram(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length
        )
        mean_tg = np.mean(tg, axis=1)
        tempo_freqs = librosa.tempo_frequencies(
            tg.shape[0], sr=sr, hop_length=hop_length
        )

        strength_bt = _nearest_tempogram_strength(mean_tg, tempo_freqs, bpm_bt)
        strength_half = _nearest_tempogram_strength(mean_tg, tempo_freqs, bpm_bt / 2.0)
        strength_double = _nearest_tempogram_strength(
            mean_tg, tempo_freqs, bpm_bt * 2.0
        )

        # Regularidade dos intervalos entre batidas (IBI)
        if len(beat_times_local) >= 4:
            ibis = np.diff(beat_times_local)
            ibi_cv = float(np.std(ibis) / max(float(np.mean(ibis)), 1e-6))
        else:
            ibi_cv = 1.0

        # Densidade de ataques ativos
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length, units="time"
        )
        densidade_ataques = float(len(onsets) / max(dur_ativa, 1e-6))

        # Desambiguação metade / dobro do BPM
        divergencias: list[str] = []
        obs_bpm: list[str] = []
        use_half_time = False

        if bpm_bt > 135.0 and 55.0 <= (bpm_bt / 2.0) <= 125.0:
            ratio_half = strength_half / max(strength_bt, 1e-9)
            if ratio_half >= 0.45:
                bpm_percebido = round(bpm_bt / 2.0, 1)
                use_half_time = True
                divergencias.append(
                    f"beat_track retornou {bpm_bt:.1f} BPM (dobro métrico); metade {bpm_percebido:.1f} BPM tem força relativa {ratio_half:.2f} no tempograma."
                )
                obs_bpm.append(
                    f"Interpretação recomendada: {bpm_percebido:.1f} BPM (pulso principal) com subdivisão em {bpm_bt:.1f} BPM."
                )
            else:
                bpm_percebido = round(bpm_bt, 1)
                obs_bpm.append(
                    f"Pulso rápido confirmado em {bpm_percebido:.1f} BPM (força metade={ratio_half:.2f})."
                )
        elif bpm_bt < 55.0 and (bpm_bt * 2.0) <= 140.0:
            ratio_double = strength_double / max(strength_bt, 1e-9)
            if ratio_double >= 0.65:
                bpm_percebido = round(bpm_bt * 2.0, 1)
                divergencias.append(
                    f"beat_track retornou {bpm_bt:.1f} BPM (metade); dobro {bpm_percebido:.1f} BPM tem força relativa {ratio_double:.2f}."
                )
            else:
                bpm_percebido = round(bpm_bt, 1)
        else:
            bpm_percebido = round(bpm_bt, 1)
            obs_bpm.append(
                f"Andamento direto dentro da faixa principal ({bpm_percebido:.1f} BPM)."
            )

        if abs(tempo_med - bpm_bt) > 8.0:
            divergencias.append(
                f"Mediana local do tempo ({tempo_med:.1f} BPM) difere de beat_track ({bpm_bt:.1f} BPM), sugerindo oitava métrica mista ou rubato."
            )

        clareza_pulso = float(np.max(mean_tg[1:]) / max(float(np.mean(mean_tg[1:])), 1e-9))
        conf_bpm_score = round(
            min(0.92, max(0.35, 0.75 - 0.8 * ibi_cv + 0.05 * min(clareza_pulso, 4.0))),
            2,
        )
        conf_bpm = "alta" if conf_bpm_score >= 0.75 and not divergencias else "media"

        bpm_metric = MetricResult(
            valor=bpm_percebido,
            metodo="multi_estimador_beat_track_e_tempograma",
            confianca=conf_bpm,
            score=conf_bpm_score,
            divergencias=divergencias,
            observacoes=obs_bpm,
        )

        compasso_metric, autocorr_compasso = _estimate_meter(
            onset_env, rms_frames, beat_frames, use_half_time
        )

        # Sensação rítmica baseada em evidências acústicas
        regularidade = "pulsacao_estavel" if ibi_cv <= 0.06 else "pulsacao_flexivel_rubato"
        if 68.0 <= bpm_percebido <= 108.0 and "4" in str(compasso_metric.valor) and ibi_cv <= 0.08:
            sensacao = "marcha_cadenciada_ou_andamento_solene"
        elif bpm_percebido < 68.0 or densidade_ataques < 0.8:
            sensacao = "contemplativa_ou_sustentada"
        elif bpm_percebido >= 115.0 and densidade_ataques >= 2.0:
            sensacao = "movimentada_ou_dancante"
        else:
            sensacao = "moderada_fluida"

        sensacao_metric = MetricResult(
            valor=sensacao,
            metodo="heuristica_bpm_ibi_densidade_ataques",
            confianca="media",
            score=0.72,
            observacoes=[
                f"BPM percebido={bpm_percebido:.1f}, regularidade={regularidade} (CV IBI={ibi_cv:.3f}), densidade={densidade_ataques:.2f} ataques/s, clareza de pulso={clareza_pulso:.2f}."
            ],
        )

        beat_times_global = [round(float(t + offset_s), 3) for t in beat_times_local]

    del onset_env, rms_frames, tg
    release_memory()
    assert tracker.telemetry is not None

    return {
        "bpm_percebido": bpm_metric.to_dict(),
        "bpm_bruto_beat_track": round(bpm_bt, 1),
        "candidatos_bpm": {
            "metade": {"bpm": round(bpm_bt / 2.0, 1), "forca_tempograma": round(strength_half, 4)},
            "base_beat_track": {"bpm": round(bpm_bt, 1), "forca_tempograma": round(strength_bt, 4)},
            "dobro": {"bpm": round(bpm_bt * 2.0, 1), "forca_tempograma": round(strength_double, 4)},
        },
        "estabilidade_andamento": {
            "mediana_local_bpm": round(tempo_med, 1),
            "p10_bpm": round(tempo_p10, 1),
            "p90_bpm": round(tempo_p90, 1),
            "desvio_padrao_bpm": round(tempo_std, 2),
            "cv_intervalo_batidas": round(ibi_cv, 4),
            "clareza_pulso": round(clareza_pulso, 2),
        },
        "compasso": compasso_metric.to_dict(),
        "autocorrelacao_compasso": autocorr_compasso,
        "sensacao_ritmica": sensacao_metric.to_dict(),
        "densidade_ataques_ativa_por_s": round(densidade_ataques, 2),
        "total_batidas_detectadas": len(beat_times_global),
        "beat_times_local": beat_times_local,
        "beat_times_s": beat_times_global,
        "telemetria": tracker.telemetry.to_dict(),
    }
