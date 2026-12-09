"""Análise tímbrica, dinâmica temporal e inferência de arranjo por evidências."""

from __future__ import annotations

import gc
from pathlib import Path

import librosa
import numpy as np

from .confidence import MemoryTracker, MetricResult, release_memory


def _stem_timbre_snapshot(
    stem_path: Path, offset_s: float, duracao_s: float
) -> dict[str, float]:
    """Carrega um único stem por vez para medir brilho, flatness e dinâmica."""
    y_s, sr = librosa.load(
        stem_path, sr=22050, mono=True, offset=offset_s, duration=duracao_s
    )
    centroid = librosa.feature.spectral_centroid(y=y_s, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(y=y_s, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(y=y_s)[0]
    rms = librosa.feature.rms(y=y_s)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=max(float(np.max(rms)), 1e-9))

    snap = {
        "centroide_hz": round(float(np.mean(centroid)), 1),
        "largura_banda_hz": round(float(np.mean(bw)), 1),
        "flatness_media": round(float(np.mean(flat)), 4),
        "faixa_dinamica_db": round(
            float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1
        ),
    }
    del y_s, centroid, bw, flat, rms, rms_db
    gc.collect()
    return snap


def analyze_timbre(
    y_orig_active: np.ndarray,
    sr: int,
    stems_paths: dict[str, Path],
    stem_energies: dict[str, float],
    vocal_assessment: dict[str, object],
    inicio_ativo_s: float,
    fim_ativo_s: float,
    razao_hp: float,
) -> dict[str, object]:
    """Extrai perfil tímbrico global, por stem e papéis prováveis de arranjo."""
    dur_ativa = max(1.0, fim_ativo_s - inicio_ativo_s)
    tracker = MemoryTracker(etapa="timbre", dispositivo="cpu")

    with tracker:
        centroid = librosa.feature.spectral_centroid(y=y_orig_active, sr=sr)[0]
        bw = librosa.feature.spectral_bandwidth(y=y_orig_active, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y_orig_active, sr=sr, roll_percent=0.85)[0]
        flatness = librosa.feature.spectral_flatness(y=y_orig_active)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y_orig_active)[0]
        mfcc = librosa.feature.mfcc(y=y_orig_active, sr=sr, n_mfcc=13)
        rms = librosa.feature.rms(y=y_orig_active)[0]
        rms_db = librosa.amplitude_to_db(rms, ref=max(float(np.max(rms)), 1e-9))

        # Curva dinâmica em janelas de 5 s
        win_s = 5.0
        curva_dinamica: list[dict[str, float]] = []
        n_win = max(1, int(np.ceil(dur_ativa / win_s)))
        samples_per_win = int(win_s * sr)
        global_rms_ref = max(float(np.sqrt(np.mean(np.square(y_orig_active)))), 1e-9)

        for w in range(n_win):
            s0 = w * samples_per_win
            s1 = min(len(y_orig_active), (w + 1) * samples_per_win)
            if s1 <= s0:
                continue
            seg = y_orig_active[s0:s1]
            seg_rms = float(np.sqrt(np.mean(np.square(seg))))
            rel_db = float(20.0 * np.log10(max(seg_rms, 1e-9) / global_rms_ref))
            curva_dinamica.append(
                {
                    "inicio_s": round(inicio_ativo_s + s0 / sr, 1),
                    "fim_s": round(inicio_ativo_s + s1 / sr, 1),
                    "rms_relativo_db": round(rel_db, 2),
                }
            )

        # Análise sequencial dos stems com energia relevante (>= 1%)
        stems_timbre: dict[str, dict[str, float]] = {}
        for name in ("vocals", "other", "bass", "drums"):
            pct = float(stem_energies.get(name, 0.0))
            if pct >= 1.0 and name in stems_paths and stems_paths[name].exists():
                stems_timbre[name] = _stem_timbre_snapshot(
                    stems_paths[name], inicio_ativo_s, dur_ativa
                )

        # Inferência de papéis e instrumentação baseada estritamente nas medições
        c_mean = float(np.mean(centroid))
        drums_pct = float(stem_energies.get("drums", 0.0))
        vocals_pct = float(stem_energies.get("vocals", 0.0))
        other_pct = float(stem_energies.get("other", 0.0))
        bass_pct = float(stem_energies.get("bass", 0.0))
        poly_val = str(vocal_assessment.get("valor", ""))

        if drums_pct >= 12.0:
            base_ritmica = "bateria_ou_percussao_explicita"
        elif razao_hp >= 10.0:
            base_ritmica = "pulsacao_conduzida_por_harmonia_e_vozes (sem bateria destacada)"
        else:
            base_ritmica = "percussao_leve_ou_ataques_instrumentais"

        if other_pct >= 45.0 and razao_hp >= 8.0:
            sustentacao = "massa_instrumental_sustentada (orgao/teclado/cordas/metais)"
        else:
            sustentacao = "acompanhamento_harmonico_misto"

        if vocals_pct >= 20.0:
            if poly_val == "provavel_coral_ou_polifonia_vocal":
                conducao = "coral_ou_conjunto_vocal_harmonizado"
            else:
                conducao = "voz_principal_cantada"
        else:
            conducao = "melodia_instrumental_predominante"

        instrumentos_provaveis: list[str] = []
        if vocals_pct >= 15.0:
            instrumentos_provaveis.append(
                "Coro / vozes em conjunto" if poly_val == "provavel_coral_ou_polifonia_vocal" else "Voz cantada"
            )
        if other_pct >= 30.0:
            if c_mean < 1300.0:
                instrumentos_provaveis.append("Órgão / piano / cordas graves-médias ou metais encorpados")
            else:
                instrumentos_provaveis.append("Piano / cordas / sopros brilhantes ou teclados")
        if bass_pct >= 8.0:
            instrumentos_provaveis.append("Baixo dedicado (elétrico/acústico)")
        elif other_pct >= 30.0:
            instrumentos_provaveis.append("Graves integrados ao acompanhamento harmônico (ex.: pedaleira/mão esquerda)")
        if drums_pct >= 8.0:
            instrumentos_provaveis.append("Bateria / percussão")

        if c_mean < 1100.0 and razao_hp >= 10.0:
            brilho_desc = "som_encorpado_quente_e_aveludado"
        elif c_mean < 2000.0:
            brilho_desc = "equilibrio_medio_classico"
        else:
            brilho_desc = "timbre_brilhante_e_agudo"

        arranjo_metric = MetricResult(
            valor={
                "base_ritmica": base_ritmica,
                "sustentacao_harmonica": sustentacao,
                "conducao_melodica": conducao,
                "instrumentos_provaveis": instrumentos_provaveis,
                "perfil_brilho": brilho_desc,
            },
            metodo="energia_stems_demucs_hpss_e_descritores_espectrais",
            confianca="media",
            score=0.65,
            observacoes=[
                f"Inferência baseada em energia dos stems (other={other_pct:.1f}%, vocals={vocals_pct:.1f}%, bass={bass_pct:.1f}%, drums={drums_pct:.1f}%), razão H/P={razao_hp:.2f} e centroide={c_mean:.1f} Hz.",
                "Sem classificador de instrumentos específico (como CLAP/PANNs), a família instrumental é uma inferência acústica de confiança média, não identificação exata de timbre.",
            ],
        )

        timbre_global = {
            "centroide_espectral_media_hz": round(c_mean, 1),
            "centroide_espectral_std_hz": round(float(np.std(centroid)), 1),
            "largura_banda_media_hz": round(float(np.mean(bw)), 1),
            "rolloff_85_medio_hz": round(float(np.mean(rolloff)), 1),
            "flatness_media": round(float(np.mean(flatness)), 4),
            "zcr_medio": round(float(np.mean(zcr)), 4),
            "faixa_dinamica_ativa_db": round(
                float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1
            ),
            "mfcc_medios": [round(float(x), 2) for x in np.mean(mfcc, axis=1)],
        }

    del centroid, bw, rolloff, flatness, zcr, mfcc, rms, rms_db
    release_memory()
    assert tracker.telemetry is not None

    return {
        "timbre_global": timbre_global,
        "timbre_por_stem": stems_timbre,
        "curva_dinamica_5s": curva_dinamica,
        "arranjo_e_instrumentacao": arranjo_metric.to_dict(),
        "telemetria": tracker.telemetry.to_dict(),
    }
