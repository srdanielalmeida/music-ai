"""Pré-processamento acústico e separação harmônico-percussiva leve."""

from __future__ import annotations

import librosa
import numpy as np


def preprocess_audio(y: np.ndarray, sr: int) -> dict[str, object]:
    """Remove offset DC, mede dinâmica/silêncios e calcula componentes HPSS."""
    if y.size == 0:
        raise ValueError("Sinal de áudio vazio recebido para pré-processamento.")

    y_clean = (y - float(np.mean(y))).astype(np.float32)

    peak = float(np.max(np.abs(y_clean)))
    rms_frames = librosa.feature.rms(y=y_clean)[0]
    rms_global = float(np.sqrt(np.mean(np.square(y_clean))))
    rms_dbfs = float(20.0 * np.log10(max(rms_global, 1e-9)))

    rms_db_frames = librosa.amplitude_to_db(rms_frames, ref=max(peak, 1e-9))
    faixa_dinamica_db = float(
        np.percentile(rms_db_frames, 95) - np.percentile(rms_db_frames, 10)
    )
    silencio_ratio = float(np.mean(rms_db_frames < -45.0))

    y_trimmed, idx = librosa.effects.trim(y_clean, top_db=40)
    dur_total = float(len(y_clean) / sr)
    dur_ativa = float(len(y_trimmed) / sr)

    y_harm, y_perc = librosa.effects.hpss(y_clean, margin=2.0)
    harm_e = float(np.sum(np.square(y_harm)))
    perc_e = float(np.sum(np.square(y_perc)))
    razao_hp = float(harm_e / max(perc_e, 1e-9))

    return {
        "y_clean": y_clean,
        "y_harm": y_harm.astype(np.float32),
        "y_perc": y_perc.astype(np.float32),
        "stats": {
            "duracao_total_s": round(dur_total, 2),
            "duracao_ativa_s": round(dur_ativa, 2),
            "inicio_ativo_s": round(float(idx[0] / sr), 2),
            "fim_ativo_s": round(float(idx[1] / sr), 2),
            "pico_linear": round(peak, 4),
            "rms_dbfs": round(rms_dbfs, 2),
            "faixa_dinamica_db": round(faixa_dinamica_db, 2),
            "proporcao_silencio": round(silencio_ratio, 3),
            "razao_harmonico_percussivo": round(razao_hp, 2),
        },
    }
