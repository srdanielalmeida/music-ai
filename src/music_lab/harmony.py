"""Análise harmônica multi-fonte: tonalidade, acordes (Viterbi), progressões e baixo."""

from __future__ import annotations

from collections import Counter

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .confidence import MemoryTracker, MetricResult, release_memory

NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Perfis tonais (Krumhansl-Schmuckler e Temperley)
KRUMHANSL_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KRUMHANSL_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TEMPERLEY_MAJ = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
TEMPERLEY_MIN = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])


def _best_key_for_profile(
    chroma_mean: np.ndarray, prof_maj: np.ndarray, prof_min: np.ndarray
) -> tuple[str, int, str, float]:
    """Encontra a tonalidade de maior correlação para um perfil dado."""
    best_corr = -1.0
    best_root = 0
    best_mode = "Maior"
    for shift in range(12):
        c_maj = float(np.corrcoef(chroma_mean, np.roll(prof_maj, shift))[0, 1])
        if c_maj > best_corr:
            best_corr, best_root, best_mode = c_maj, shift, "Maior"
        c_min = float(np.corrcoef(chroma_mean, np.roll(prof_min, shift))[0, 1])
        if c_min > best_corr:
            best_corr, best_root, best_mode = c_min, shift, "Menor"
    return f"{NOTAS[best_root]} {best_mode}", best_root, best_mode, best_corr


def _build_chord_templates() -> tuple[list[str], list[int | None], np.ndarray]:
    """Constrói 37 templates L2-normalizados: N + 12 Maj + 12 Min + 12 Dom7."""
    names: list[str] = ["N"]
    roots: list[int | None] = [None]
    vecs: list[np.ndarray] = [np.ones(12, dtype=np.float64) / np.sqrt(12.0)]

    for r in range(12):
        # Maior (1, 3, 5)
        v_maj = np.zeros(12, dtype=np.float64)
        v_maj[[r, (r + 4) % 12, (r + 7) % 12]] = [1.0, 0.85, 0.9]
        names.append(NOTAS[r])
        roots.append(r)
        vecs.append(v_maj / np.linalg.norm(v_maj))

        # Menor (1, b3, 5)
        v_min = np.zeros(12, dtype=np.float64)
        v_min[[r, (r + 3) % 12, (r + 7) % 12]] = [1.0, 0.85, 0.9]
        names.append(f"{NOTAS[r]}m")
        roots.append(r)
        vecs.append(v_min / np.linalg.norm(v_min))

        # Dominante com 7a (1, 3, 5, b7)
        v_dom = np.zeros(12, dtype=np.float64)
        v_dom[[r, (r + 4) % 12, (r + 7) % 12, (r + 10) % 12]] = [1.0, 0.8, 0.85, 0.7]
        names.append(f"{NOTAS[r]}7")
        roots.append(r)
        vecs.append(v_dom / np.linalg.norm(v_dom))

    return names, roots, np.vstack(vecs)


def _chord_to_roman(chord_name: str, key_root: int, key_mode: str) -> str:
    """Converte nome do acorde em grau romano aproximado na tonalidade estimada."""
    if chord_name == "N":
        return "N"

    is_min = chord_name.endswith("m")
    is_dom7 = chord_name.endswith("7")
    root_str = chord_name[:-1] if (is_min or is_dom7) else chord_name
    if root_str not in NOTAS:
        return "?"

    semis = (NOTAS.index(root_str) - key_root) % 12
    if key_mode == "Maior":
        mapa_graus = {
            0: "I",
            1: "bII",
            2: "II",
            3: "bIII",
            4: "III",
            5: "IV",
            6: "#IV",
            7: "V",
            8: "bVI",
            9: "VI",
            10: "bVII",
            11: "VII",
        }
    else:
        mapa_graus = {
            0: "I",
            1: "bII",
            2: "II",
            3: "III",
            4: "#III",
            5: "IV",
            6: "#IV",
            7: "V",
            8: "VI",
            9: "#VI",
            10: "VII",
            11: "#VII",
        }

    base = mapa_graus[semis]
    if is_min:
        return base.lower()
    if is_dom7:
        return f"{base}7"
    return base


def analyze_harmony(
    y_orig_active: np.ndarray,
    y_other_active: np.ndarray,
    y_bass_active: np.ndarray | None,
    sr: int,
    beat_times_local: np.ndarray,
    offset_s: float = 0.0,
) -> dict[str, object]:
    """Analisa tonalidade, modulações, acordes sincronizados ao pulso e linha de baixo."""
    hop_length = 512
    tracker = MemoryTracker(etapa="harmony", dispositivo="cpu")

    with tracker:
        y_orig_harm = librosa.effects.harmonic(y_orig_active, margin=2.0)
        chroma_orig = librosa.feature.chroma_cqt(
            y=y_orig_harm, sr=sr, hop_length=hop_length, bins_per_octave=36
        )
        chroma_other = librosa.feature.chroma_cqt(
            y=y_other_active, sr=sr, hop_length=hop_length, bins_per_octave=36
        )

        min_frames = min(chroma_orig.shape[1], chroma_other.shape[1])
        chroma_orig = chroma_orig[:, :min_frames]
        chroma_other = chroma_other[:, :min_frames]
        chroma_comb = 0.5 * chroma_orig + 0.5 * chroma_other

        # Extração de graves (< 250 Hz) combinando original + other + bass (quando útil)
        n_sig = min(len(y_orig_active), len(y_other_active))
        y_mix_harm = 0.5 * y_orig_active[:n_sig] + 0.5 * y_other_active[:n_sig]
        bass_rms = 0.0
        if y_bass_active is not None and len(y_bass_active) >= n_sig:
            bass_rms = float(np.sqrt(np.mean(np.square(y_bass_active[:n_sig]))))
            if bass_rms > 1e-3:
                y_mix_harm = y_mix_harm + 0.5 * y_bass_active[:n_sig]

        sos = butter(4, 250.0, btype="low", fs=sr, output="sos")
        y_low = sosfiltfilt(sos, y_mix_harm).astype(np.float32)
        chroma_bass = librosa.feature.chroma_cqt(
            y=y_low,
            sr=sr,
            hop_length=hop_length,
            fmin=float(librosa.note_to_hz("C1")),
            n_octaves=3,
            bins_per_octave=36,
        )[:, :min_frames]

        # Tonalidade: 2 perfis x 2 fontes
        c_mean_orig = np.mean(chroma_orig, axis=1)
        c_mean_other = np.mean(chroma_other, axis=1)
        c_mean_comb = np.mean(chroma_comb, axis=1)

        k_orig, r_ko, m_ko, corr_ko = _best_key_for_profile(c_mean_orig, KRUMHANSL_MAJ, KRUMHANSL_MIN)
        k_other, _, _, corr_koth = _best_key_for_profile(c_mean_other, KRUMHANSL_MAJ, KRUMHANSL_MIN)
        t_orig, _, _, corr_to = _best_key_for_profile(c_mean_orig, TEMPERLEY_MAJ, TEMPERLEY_MIN)
        t_other, _, _, corr_toth = _best_key_for_profile(c_mean_other, TEMPERLEY_MAJ, TEMPERLEY_MIN)
        k_comb, key_root, key_mode, corr_comb = _best_key_for_profile(
            c_mean_comb, KRUMHANSL_MAJ, KRUMHANSL_MIN
        )

        votos = [k_orig, k_other, t_orig, t_other]
        tom_vencedor, n_votos = Counter(votos).most_common(1)[0]
        if tom_vencedor != k_comb:
            parts = tom_vencedor.split()
            key_root = NOTAS.index(parts[0])
            key_mode = parts[1]

        diverg_tom: list[str] = []
        if n_votos < 4:
            diverg_tom.append(
                f"Divergência parcial entre fontes/perfis: K-S(orig)={k_orig} ({corr_ko:.3f}), K-S(other)={k_other} ({corr_koth:.3f}), Temperley(orig)={t_orig} ({corr_to:.3f}), Temperley(other)={t_other} ({corr_toth:.3f})."
            )

        mean_corr = float(np.mean([corr_ko, corr_koth, corr_to, corr_toth]))
        conf_tom = "alta" if n_votos >= 3 and mean_corr >= 0.78 else ("media" if n_votos >= 2 else "baixa")
        tonalidade_metric = MetricResult(
            valor=tom_vencedor,
            metodo="consenso_krumhansl_temperley_em_original_e_other",
            confianca=conf_tom,
            score=round(min(0.95, max(0.3, 0.5 * mean_corr + 0.125 * n_votos)), 2),
            divergencias=diverg_tom,
            observacoes=[f"Consenso: {n_votos}/4 estimadores apontaram {tom_vencedor}."],
        )

        # Modulações por janelas (~25 s)
        frames_per_win = max(1, int(round(25.0 * sr / hop_length)))
        janelas_tom: list[dict[str, object]] = []
        for start_f in range(0, min_frames, frames_per_win):
            end_f = min(min_frames, start_f + frames_per_win)
            if (end_f - start_f) < max(10, frames_per_win // 3):
                continue
            c_win = np.mean(chroma_comb[:, start_f:end_f], axis=1)
            kw, _, _, cw = _best_key_for_profile(c_win, KRUMHANSL_MAJ, KRUMHANSL_MIN)
            janelas_tom.append(
                {
                    "inicio_s": round(float(start_f * hop_length / sr + offset_s), 2),
                    "fim_s": round(float(end_f * hop_length / sr + offset_s), 2),
                    "tonalidade_local": kw,
                    "correlacao": round(cw, 3),
                }
            )
        tons_locais_distintos = [j["tonalidade_local"] for j in janelas_tom]
        contagem_tons = Counter(tons_locais_distintos)
        mudancas_relevantes = [t for t, cnt in contagem_tons.items() if t != tom_vencedor and cnt >= 1]
        modulacoes = {
            "modulacao_provavel": len(mudancas_relevantes) > 0 and any(
                j["correlacao"] >= 0.72 and j["tonalidade_local"] != tom_vencedor for j in janelas_tom
            ),
            "janelas": janelas_tom,
        }

        # Sincronização de cromas por batida para reconhecimento de acordes
        if len(beat_times_local) >= 4:
            beat_frames = librosa.time_to_frames(
                beat_times_local, sr=sr, hop_length=hop_length
            )
            beat_frames = np.unique(np.clip(beat_frames, 0, min_frames - 1))
        else:
            step = max(1, int(round(0.5 * sr / hop_length)))
            beat_frames = np.arange(0, min_frames, step)

        if beat_frames[0] > 0:
            beat_frames = np.insert(beat_frames, 0, 0)
        if beat_frames[-1] < min_frames - 1:
            beat_frames = np.append(beat_frames, min_frames - 1)

        c_sync = librosa.util.sync(chroma_comb, beat_frames, aggregate=np.median)
        b_sync = librosa.util.sync(chroma_bass, beat_frames, aggregate=np.median)
        frame_bounds_s = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length) + offset_s

        n_beats_sync = min(c_sync.shape[1], len(frame_bounds_s) - 1)
        c_sync = c_sync[:, :n_beats_sync]
        b_sync = b_sync[:, :n_beats_sync]

        chord_names, chord_roots, templates = _build_chord_templates()
        n_states = len(chord_names)

        # Matriz de transição Viterbi (favorece continuidade harmônica)
        self_prob = 0.78
        off_prob = (1.0 - self_prob) / (n_states - 1)
        trans = np.full((n_states, n_states), off_prob, dtype=np.float64)
        np.fill_diagonal(trans, self_prob)

        beat_norms = np.linalg.norm(c_sync, axis=0)
        med_norm = float(np.median(beat_norms)) if beat_norms.size else 1.0
        probs = np.zeros((n_states, n_beats_sync), dtype=np.float64)
        raw_top_scores = np.zeros(n_beats_sync, dtype=np.float64)

        for t in range(n_beats_sync):
            if beat_norms[t] < 0.10 * med_norm:
                probs[0, t] = 0.90
                probs[1:, t] = 0.10 / (n_states - 1)
                raw_top_scores[t] = 0.5
                continue

            v = c_sync[:, t] / max(float(beat_norms[t]), 1e-9)
            sim = templates @ v
            b_vec = b_sync[:, t] / (float(np.sum(b_sync[:, t])) + 1e-9)

            scores_t = np.zeros(n_states, dtype=np.float64)
            scores_t[0] = 0.30
            for s_idx in range(1, n_states):
                root_pc = chord_roots[s_idx]
                bass_bonus = float(b_vec[root_pc]) if root_pc is not None else 0.0
                scores_t[s_idx] = 0.80 * float(sim[s_idx]) + 0.20 * bass_bonus

            raw_top_scores[t] = float(np.max(scores_t[1:]))
            scaled = (scores_t - float(np.max(scores_t))) / 0.15
            exp_s = np.exp(scaled)
            probs[:, t] = exp_s / np.sum(exp_s)

        path = librosa.sequence.viterbi(probs, trans)

        # Agrupamento de acordes consecutivos iguais
        acordes_cronologicos: list[dict[str, object]] = []
        idx_atual = int(path[0])
        inicio_b = 0

        def fechar_acorde(fim_b: int) -> None:
            t_ini = float(frame_bounds_s[inicio_b])
            t_fim = float(frame_bounds_s[fim_b])
            nome = chord_names[idx_atual]
            bass_slice = np.mean(b_sync[:, inicio_b:fim_b], axis=1)
            baixo_pc = NOTAS[int(np.argmax(bass_slice))]
            conf_seg = float(np.mean(raw_top_scores[inicio_b:fim_b]))
            acordes_cronologicos.append(
                {
                    "inicio_s": round(t_ini, 2),
                    "fim_s": round(t_fim, 2),
                    "duracao_s": round(t_fim - t_ini, 2),
                    "acorde": nome,
                    "grau_romano": _chord_to_roman(nome, key_root, key_mode),
                    "baixo_provavel": baixo_pc,
                    "score_similaridade": round(conf_seg, 3),
                }
            )

        for b in range(1, n_beats_sync):
            if int(path[b]) != idx_atual:
                fechar_acorde(b)
                idx_atual = int(path[b])
                inicio_b = b
        fechar_acorde(n_beats_sync)

        # Distribuição de acordes por duração e progressões frequentes
        dur_por_acorde: Counter[str] = Counter()
        for a in acordes_cronologicos:
            if a["acorde"] != "N":
                dur_por_acorde[str(a["acorde"])] += float(a["duracao_s"])

        total_dur_acordes = sum(dur_por_acorde.values()) or 1.0
        distribuicao = [
            {
                "acorde": ac,
                "grau_romano": _chord_to_roman(ac, key_root, key_mode),
                "duracao_total_s": round(dur, 2),
                "participacao_pct": round(100.0 * dur / total_dur_acordes, 1),
            }
            for ac, dur in dur_por_acorde.most_common()
        ]

        seq_limpa = [
            (str(a["acorde"]), str(a["grau_romano"]))
            for a in acordes_cronologicos
            if a["acorde"] != "N"
        ]
        prog3: Counter[str] = Counter()
        prog4: Counter[str] = Counter()
        for i in range(len(seq_limpa) - 2):
            ac3 = " → ".join(x[0] for x in seq_limpa[i : i + 3])
            gr3 = " → ".join(x[1] for x in seq_limpa[i : i + 3])
            prog3[f"{ac3} ({gr3})"] += 1
        for i in range(len(seq_limpa) - 3):
            ac4 = " → ".join(x[0] for x in seq_limpa[i : i + 4])
            gr4 = " → ".join(x[1] for x in seq_limpa[i : i + 4])
            prog4[f"{ac4} ({gr4})"] += 1

        durs_validas = [float(a["duracao_s"]) for a in acordes_cronologicos if a["acorde"] != "N"]
        dur_media_acorde = float(np.mean(durs_validas)) if durs_validas else 0.0
        mean_chord_sim = float(np.mean(raw_top_scores)) if raw_top_scores.size else 0.0

        conf_acordes_lvl = "alta" if mean_chord_sim >= 0.72 else ("media" if mean_chord_sim >= 0.56 else "baixa")
        conf_acordes = MetricResult(
            valor=len(acordes_cronologicos),
            metodo="cqt_multifonte_sincronizado_ao_pulso_viterbi",
            confianca=conf_acordes_lvl,
            score=round(min(0.9, max(0.25, mean_chord_sim)), 2),
            observacoes=[
                f"Similaridade média com templates de acordes={mean_chord_sim:.3f}.",
                "Vocabulário atual cobre tríades maiores, menores e dominantes com 7a; inversões complexas e suspensões podem ser aproximadas pela tríade mais próxima.",
            ],
        )

        # Análise da região grave (< 250 Hz)
        bass_energy_mean = np.mean(chroma_bass, axis=1)
        top_bass_idx = np.argsort(bass_energy_mean)[::-1][:4]
        top_bass_notes = [NOTAS[int(i)] for i in top_bass_idx]
        analise_baixo = MetricResult(
            valor={"notas_graves_predominantes": top_bass_notes},
            metodo="filtro_passa_baixa_250hz_em_original_e_other",
            confianca="media",
            score=0.72,
            observacoes=[
                f"Como o stem bass teve RMS={bass_rms:.5f}, a linha grave foi extraída prioritariamente da banda <250 Hz do áudio original + stem other.",
                f"Fundamentais graves mais presentes: {', '.join(top_bass_notes)}.",
            ],
        )

    del y_orig_harm, chroma_orig, chroma_other, chroma_comb, y_mix_harm, y_low, chroma_bass
    release_memory()
    assert tracker.telemetry is not None

    return {
        "tonalidade": tonalidade_metric.to_dict(),
        "modulacoes": modulacoes,
        "acordes_cronologicos": acordes_cronologicos,
        "distribuicao_acordes": distribuicao,
        "progressoes_frequentes": {
            "tricordes": [{"progressao": k, "ocorrencias": v} for k, v in prog3.most_common(6)],
            "tetracordes": [{"progressao": k, "ocorrencias": v} for k, v in prog4.most_common(6)],
        },
        "ritmo_harmonico": {
            "duracao_media_acorde_s": round(dur_media_acorde, 2),
            "total_mudancas_acorde": len(acordes_cronologicos),
        },
        "analise_baixo": analise_baixo.to_dict(),
        "confianca_acordes": conf_acordes.to_dict(),
        "telemetria": tracker.telemetry.to_dict(),
    }
