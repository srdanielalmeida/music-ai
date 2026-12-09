"""Análise estrutural multiescala: SSM dupla, novidade de Foote, repetições e clímax."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import find_peaks

from .confidence import MemoryTracker, MetricResult, release_memory


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _foote_novelty(ssm: np.ndarray, half_width: int) -> np.ndarray:
    """Calcula curva de novidade de Foote sobre a diagonal de uma SSM."""
    n = ssm.shape[0]
    if n < 4 or half_width < 2:
        return np.zeros(n, dtype=np.float64)

    l_w = min(half_width, max(2, n // 3))
    size = 2 * l_w + 1
    coords = np.arange(-l_w, l_w + 1, dtype=np.float64)
    sigma = max(1.0, l_w / 2.0)
    gx, gy = np.meshgrid(coords, coords)
    gauss = np.exp(-(gx**2 + gy**2) / (2.0 * sigma**2))

    # Kernel xadrez (+1 nos quadrantes da diagonal, -1 nos cruzados)
    sign = np.sign(gx) * np.sign(gy)
    kernel = gauss * sign
    pos_sum = float(np.sum(kernel[kernel > 0]))
    if pos_sum > 1e-12:
        kernel /= pos_sum

    padded = np.pad(ssm, pad_width=l_w, mode="reflect")
    novelty = np.zeros(n, dtype=np.float64)
    for i in range(n):
        patch = padded[i : i + size, i : i + size]
        novelty[i] = float(np.sum(patch * kernel))

    novelty = np.maximum(novelty, 0.0)
    max_val = float(np.max(novelty))
    if max_val > 1e-12:
        novelty = novelty / max_val
    return novelty


def analyze_structure(
    y_orig_active: np.ndarray,
    sr: int,
    beat_times_local: np.ndarray,
    offset_s: float = 0.0,
    curva_dinamica_5s: list[dict[str, float]] | None = None,
    min_distance_s: float = 10.0,
) -> dict[str, object]:
    """Detecta fronteiras por novidade de Foote multiescala, repetições neutras e clímax."""
    hop_length = 512
    tracker = MemoryTracker(etapa="structure", dispositivo="cpu")

    with tracker:
        dur_ativa = float(len(y_orig_active) / sr)
        chroma = librosa.feature.chroma_cqt(y=y_orig_active, sr=sr, hop_length=hop_length)
        mfcc = librosa.feature.mfcc(y=y_orig_active, sr=sr, n_mfcc=13, hop_length=hop_length)[1:, :]
        onset_env = librosa.onset.onset_strength(y=y_orig_active, sr=sr, hop_length=hop_length)[np.newaxis, :]
        rms = librosa.feature.rms(y=y_orig_active, hop_length=hop_length)

        n_frames = min(chroma.shape[1], mfcc.shape[1], onset_env.shape[1], rms.shape[1])
        chroma = chroma[:, :n_frames]
        mfcc = mfcc[:, :n_frames]
        onset_env = onset_env[:, :n_frames]
        rms = rms[:, :n_frames]

        if len(beat_times_local) >= 8:
            beat_frames = librosa.time_to_frames(beat_times_local, sr=sr, hop_length=hop_length)
            beat_frames = np.unique(np.clip(beat_frames, 0, n_frames - 1))
        else:
            step = max(1, int(round(0.5 * sr / hop_length)))
            beat_frames = np.arange(0, n_frames, step)

        if beat_frames[0] > 0:
            beat_frames = np.insert(beat_frames, 0, 0)
        if beat_frames[-1] < n_frames - 1:
            beat_frames = np.append(beat_frames, n_frames - 1)

        c_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
        m_sync = librosa.util.sync(mfcc, beat_frames, aggregate=np.mean)
        o_sync = librosa.util.sync(onset_env, beat_frames, aggregate=np.mean)
        r_sync = librosa.util.sync(rms, beat_frames, aggregate=np.mean)
        bound_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length) + offset_s

        n_beats = min(c_sync.shape[1], m_sync.shape[1], o_sync.shape[1], len(bound_times) - 1)
        c_sync = librosa.util.normalize(c_sync[:, :n_beats], axis=0)
        m_sync = librosa.util.normalize(m_sync[:, :n_beats], axis=0)
        o_sync = o_sync[:, :n_beats]
        r_sync = r_sync[:, :n_beats]

        # Matrizes de auto-similaridade (SSM) dupla: harmônica e tímbrica
        c_stack = librosa.feature.stack_memory(c_sync, n_steps=4, delay=2)
        m_stack = librosa.feature.stack_memory(m_sync, n_steps=4, delay=2)

        r_harm = librosa.segment.recurrence_matrix(
            c_stack, metric="cosine", mode="affinity", sym=True, self=True, sparse=False
        )
        r_timb = librosa.segment.recurrence_matrix(
            m_stack, metric="cosine", mode="affinity", sym=True, self=True, sparse=False
        )
        r_comb = 0.55 * r_harm + 0.45 * r_timb

        # Novidade de Foote em duas escalas (~8 s e ~18 s)
        bps = n_beats / max(dur_ativa, 1.0)
        l_short = max(4, min(20, int(round(8.0 * bps))))
        l_long = max(8, min(36, int(round(18.0 * bps))))

        nov_harm = _foote_novelty(r_harm, l_long)
        nov_timb = _foote_novelty(r_timb, l_long)
        nov_short = _foote_novelty(r_comb, l_short)
        nov_long = _foote_novelty(r_comb, l_long)
        nov_multi = 0.40 * nov_short + 0.60 * nov_long
        if float(np.max(nov_multi)) > 1e-12:
            nov_multi = nov_multi / float(np.max(nov_multi))

        # Peak picking sem impor quantidade fixa de seções
        min_dist_beats = max(4, int(round(min_distance_s * bps)))
        peaks_multi, props_multi = find_peaks(
            nov_multi, distance=min_dist_beats, prominence=0.14
        )
        peaks_short, props_short = find_peaks(
            nov_short, distance=max(4, int(round(7.0 * bps))), prominence=0.35
        )
        peaks_long, _ = find_peaks(
            nov_long, distance=min_dist_beats, prominence=0.14
        )

        # Filtra bordas muito próximas do início/fim (< 5 s)
        t_start = float(bound_times[0])
        t_end = float(bound_times[n_beats])

        def valid_time(b_idx: int) -> bool:
            tb = float(bound_times[b_idx])
            return (tb - t_start) >= 5.0 and (t_end - tb) >= 5.0

        selected_map: dict[int, float] = {}
        for idx_p, b_idx in enumerate(peaks_multi):
            if valid_time(int(b_idx)):
                selected_map[int(b_idx)] = float(props_multi["prominences"][idx_p])

        # Preserva picos fortes na escala curta caso estejam a >= 6 s dos picos multiescala
        for idx_p, b_idx in enumerate(peaks_short):
            b_int = int(b_idx)
            if not valid_time(b_int):
                continue
            tb = float(bound_times[b_int])
            if all(abs(tb - float(bound_times[eb])) >= 6.0 for eb in selected_map):
                selected_map[b_int] = float(props_short["prominences"][idx_p]) * 0.85

        boundary_beats = sorted(selected_map.keys())

        # Método independente para verificação cruzada (agglomerative)
        x_comb_stack = np.vstack([0.55 * c_stack, 0.45 * m_stack])
        k_check = max(3, min(12, len(boundary_beats) + 1))
        agg_bounds = librosa.segment.agglomerative(x_comb_stack, k=k_check)
        agg_times = [float(bound_times[int(b)]) for b in agg_bounds if int(b) > 0]

        # Constrói intervalos e diagnóstico de cada fronteira
        cuts = [0] + boundary_beats + [n_beats]
        intervals = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]

        global_rms_med = max(float(np.median(r_sync)), 1e-9)
        fronteiras: list[dict[str, object]] = []
        win_rms_beats = max(3, int(round(4.0 * bps)))

        for b_idx in boundary_beats:
            tb = float(bound_times[b_idx])
            prom = selected_map[b_idx]
            n_m = float(nov_multi[b_idx])
            n_h = float(nov_harm[b_idx])
            n_t = float(nov_timb[b_idx])

            pre_r = float(np.mean(r_sync[:, max(0, b_idx - win_rms_beats) : b_idx]))
            post_r = float(np.mean(r_sync[:, b_idx : min(n_beats, b_idx + win_rms_beats)]))
            delta_db = float(20.0 * np.log10(max(post_r, 1e-9) / max(pre_r, 1e-9)))

            confirm_agg = any(abs(tb - at) <= 4.0 for at in agg_times)
            evidencias: list[str] = []
            if n_h >= 0.35:
                evidencias.append(f"mudança harmônica relevante (novidade={n_h:.2f})")
            if n_t >= 0.35:
                evidencias.append(f"mudança tímbrica/textura (novidade={n_t:.2f})")
            if abs(delta_db) >= 1.5:
                evidencias.append(f"degrau dinâmico ({delta_db:+.1f} dB)")
            if confirm_agg:
                evidencias.append("confirmada por agglomerative (±4s)")
            if not evidencias:
                evidencias.append(f"pico de novidade multiescala (prominência={prom:.2f})")

            b_score = min(0.92, 0.30 + 0.55 * prom + (0.15 if confirm_agg else 0.0) + (0.08 if abs(delta_db) >= 1.5 else 0.0))
            b_conf = "alta" if b_score >= 0.70 else ("media" if b_score >= 0.48 else "baixa")

            fronteiras.append(
                {
                    "tempo_s": round(tb, 2),
                    "novidade_multiescala": round(n_m, 3),
                    "prominencia": round(prom, 3),
                    "novidade_harmonica": round(n_h, 3),
                    "novidade_timbrica": round(n_t, 3),
                    "variacao_dinamica_db": round(delta_db, 2),
                    "confirmada_por_agglomerative": confirm_agg,
                    "confianca": b_conf,
                    "score": round(b_score, 2),
                    "evidencias": evidencias,
                }
            )

        # Vetores nos 3 eixos (harmônico, tímbrico, rítmico) para similaridade entre seções
        sec_chroma: list[np.ndarray] = []
        sec_mfcc: list[np.ndarray] = []
        sec_rhythm: list[np.ndarray] = []
        sec_mean_db: list[float] = []
        sec_peak_db: list[float] = []

        o_mean_global = max(float(np.mean(o_sync)), 1e-9)
        for b0, b1 in intervals:
            sec_chroma.append(np.mean(c_sync[:, b0:b1], axis=1))
            sec_mfcc.append(np.mean(m_sync[:, b0:b1], axis=1))
            o_seg = o_sync[0, b0:b1]
            r_vec = np.array(
                [
                    float(np.mean(o_seg)) / o_mean_global,
                    float(np.std(o_seg)) / o_mean_global,
                    float(np.percentile(o_seg, 90)) / o_mean_global,
                ],
                dtype=np.float64,
            )
            sec_rhythm.append(r_vec)

            r_seg = r_sync[0, b0:b1]
            mean_r = max(float(np.mean(r_seg)), 1e-9)
            peak_r = max(float(np.percentile(r_seg, 95)), 1e-9)
            sec_mean_db.append(float(20.0 * np.log10(mean_r / global_rms_med)))
            sec_peak_db.append(float(20.0 * np.log10(peak_r / global_rms_med)))

        n_sec = len(intervals)
        sim_matrix = np.eye(n_sec, dtype=np.float64)
        for i in range(n_sec):
            for j in range(i + 1, n_sec):
                s_c = _cosine_sim(sec_chroma[i], sec_chroma[j])
                s_m = _cosine_sim(sec_mfcc[i], sec_mfcc[j])
                s_r = _cosine_sim(sec_rhythm[i], sec_rhythm[j])
                sim_ij = 0.50 * s_c + 0.35 * s_m + 0.15 * s_r
                sim_matrix[i, j] = sim_ij
                sim_matrix[j, i] = sim_ij

        # Rotulação estritamente neutra (A, B, A', etc.; Intro só com evidência clara)
        letras = ["A", "B", "C", "D", "E", "F", "G", "H"]
        clusters: list[tuple[str, int]] = []
        rotulos: list[str] = [""] * n_sec

        for i in range(n_sec):
            dur_i = float(bound_times[intervals[i][1]] - bound_times[intervals[i][0]])
            if i == 0 and n_sec >= 3 and dur_i <= 18.0 and sim_matrix[0, 1] < 0.90:
                rotulos[i] = "Intro"
                continue

            melhor_c = -1
            melhor_sim = -1.0
            for c_idx, (_, rep_i) in enumerate(clusters):
                if sim_matrix[i, rep_i] > melhor_sim:
                    melhor_sim = sim_matrix[i, rep_i]
                    melhor_c = c_idx

            if melhor_c >= 0 and melhor_sim >= 0.86:
                rotulos[i] = f"{clusters[melhor_c][0]}'"
            else:
                letra = letras[min(len(clusters), len(letras) - 1)]
                clusters.append((letra, i))
                rotulos[i] = letra

        # Integração com a curva dinâmica 5s para clímax vs encerramento
        pico_dinamico_global: dict[str, object] | None = None
        encerramento_dinamico: dict[str, object] | None = None
        if curva_dinamica_5s:
            max_win = max(curva_dinamica_5s, key=lambda w: float(w["rms_relativo_db"]))
            pico_dinamico_global = {
                "inicio_s": max_win["inicio_s"],
                "fim_s": max_win["fim_s"],
                "rms_relativo_db": max_win["rms_relativo_db"],
            }
            last_win = curva_dinamica_5s[-1]
            med_curva = float(np.median([float(w["rms_relativo_db"]) for w in curva_dinamica_5s]))
            encerramento_dinamico = {
                "inicio_s": last_win["inicio_s"],
                "fim_s": last_win["fim_s"],
                "rms_relativo_db": last_win["rms_relativo_db"],
                "queda_em_relacao_mediana_db": round(float(last_win["rms_relativo_db"]) - med_curva, 2),
            }

        # Determina seção de clímax combinando energia média e o pico da curva dinâmica 5s
        climax_sec_idx = int(np.argmax(sec_mean_db)) if sec_mean_db else 0
        if pico_dinamico_global is not None and intervals:
            t_mid_peak = 0.5 * (float(pico_dinamico_global["inicio_s"]) + float(pico_dinamico_global["fim_s"]))
            for idx_s, (b0, b1) in enumerate(intervals):
                if float(bound_times[b0]) <= t_mid_peak <= float(bound_times[b1]):
                    climax_sec_idx = idx_s
                    break

        max_db = max(sec_mean_db) if sec_mean_db else 0.0
        min_db = min(sec_mean_db) if sec_mean_db else 0.0

        secoes: list[dict[str, object]] = []
        for i, (b0, b1) in enumerate(intervals):
            t0 = float(bound_times[b0])
            t1 = float(bound_times[b1])
            m_db = sec_mean_db[i]
            p_db = sec_peak_db[i]
            if i == climax_sec_idx and (max_db - min_db) >= 1.0:
                nivel = "climax"
            elif m_db >= 0.7:
                nivel = "forte"
            elif m_db <= -1.2:
                nivel = "suave"
            else:
                nivel = "moderada"

            similares = [
                {"secao": j + 1, "rotulo": rotulos[j], "similaridade": round(float(sim_matrix[i, j]), 3)}
                for j in range(n_sec)
                if j != i and sim_matrix[i, j] >= 0.86
            ]

            just_parts = [f"energia média {m_db:+.2f} dB (pico {p_db:+.2f} dB)"]
            if similares:
                s_txt = ", ".join(f"seção {s['secao']} ({s['similaridade']:.2f})" for s in similares)
                just_parts.append(f"similaridade multi-eixo >=0.86 com {s_txt}")
            else:
                just_parts.append("perfil harmônico/tímbrico próprio sem repetição forte >=0.86")

            if i == 0 and rotulos[i] == "Intro":
                just_parts.append(f"abertura curta ({t1 - t0:.1f}s) distinta da seção seguinte")
            if i == climax_sec_idx and pico_dinamico_global is not None:
                just_parts.append(
                    f"contém o pico dinâmico global ({pico_dinamico_global['inicio_s']}s–{pico_dinamico_global['fim_s']}s, {pico_dinamico_global['rms_relativo_db']:+.2f} dB)"
                )

            secoes.append(
                {
                    "indice": i + 1,
                    "rotulo": rotulos[i],
                    "inicio_s": round(t0, 2),
                    "fim_s": round(t1, 2),
                    "duracao_s": round(t1 - t0, 2),
                    "energia_media_db": round(m_db, 2),
                    "energia_pico_db": round(p_db, 2),
                    "nivel_intensidade": nivel,
                    "secoes_similares": similares,
                    "justificativa": "; ".join(just_parts),
                }
            )

        forma_estimada = " → ".join(str(s["rotulo"]) for s in secoes)
        climax_info = {
            "secao": secoes[climax_sec_idx] if secoes else None,
            "pico_dinamico_5s": pico_dinamico_global,
        }
        encerramento_sec = secoes[-1] if secoes else None
        encerramento_distinto = bool(secoes and climax_sec_idx != (len(secoes) - 1)) or bool(
            encerramento_dinamico and float(encerramento_dinamico["queda_em_relacao_mediana_db"]) <= -2.0
        )
        encerramento_info = {
            "secao_final": encerramento_sec,
            "decadencia_final_5s": encerramento_dinamico,
            "distinto_do_climax": encerramento_distinto,
        }

        if secoes:
            arco = (
                f"Inicia em {secoes[0]['rotulo']} ({secoes[0]['nivel_intensidade']}, {secoes[0]['energia_media_db']:+.2f} dB), "
                f"atinge clímax em {secoes[climax_sec_idx]['rotulo']} "
                + (
                    f"(pico {pico_dinamico_global['inicio_s']}s–{pico_dinamico_global['fim_s']}s, {pico_dinamico_global['rms_relativo_db']:+.2f} dB) "
                    if pico_dinamico_global
                    else ""
                )
                + f"e encerra na seção {secoes[-1]['rotulo']} ({secoes[-1]['nivel_intensidade']})."
            )
        else:
            arco = "Indeterminado"

        # Diagnóstico honesto entre escalas e métodos
        off_diag_sim = float(np.mean(r_comb))
        confirm_rate = (
            float(np.mean([1.0 if f["confirmada_por_agglomerative"] else 0.0 for f in fronteiras]))
            if fronteiras
            else 0.0
        )
        mean_prom = float(np.mean([float(f["prominencia"]) for f in fronteiras])) if fronteiras else 0.0

        divergencias: list[str] = []
        if abs(len(peaks_short) - len(peaks_long)) >= 2:
            divergencias.append(
                f"Escala curta (~8s) detectou {len(peaks_short)} picos vs {len(peaks_long)} na escala longa (~18s), indicando sub-frases internas dentro de blocos maiores."
            )
        if fronteiras and confirm_rate < 0.65:
            divergencias.append(
                f"Apenas {100.0 * confirm_rate:.0f}% das fronteiras de Foote coincidiram (±4s) com o agrupamento agglomerative."
            )

        score_est = round(min(0.85, max(0.35, 0.30 + 0.45 * mean_prom + 0.25 * confirm_rate)), 2)
        conf_lvl = "alta" if score_est >= 0.75 else ("media" if score_est >= 0.50 else "baixa")

        conf_est = MetricResult(
            valor=forma_estimada,
            metodo="foote_novelty_multiescala_ssm_dupla_e_similaridade_3_eixos",
            confianca=conf_lvl,
            score=score_est,
            divergencias=divergencias,
            observacoes=[
                f"Detectadas {len(secoes)} seções a partir de {len(fronteiras)} fronteiras por novidade de Foote (taxa de concordância com agglomerative={100.0 * confirm_rate:.0f}%).",
                "Rótulos neutros (A, B, A'...) refletem similaridade acústica (harmônica + tímbrica + rítmica) e não inferem função lírica sem letra.",
            ],
        )

        diagnostico_escalas = {
            "picos_escala_curta_8s": len(peaks_short),
            "picos_escala_longa_18s": len(peaks_long),
            "fronteiras_selecionadas": len(fronteiras),
            "taxa_confirmacao_agglomerative_pct": round(100.0 * confirm_rate, 1),
        }

    del chroma, mfcc, onset_env, rms, c_sync, m_sync, o_sync, r_sync, c_stack, m_stack, r_harm, r_timb, r_comb
    release_memory()
    assert tracker.telemetry is not None

    return {
        "secoes": secoes,
        "fronteiras": fronteiras,
        "forma_estimada": forma_estimada,
        "climax": climax_info,
        "encerramento": encerramento_info,
        "arco_dinamico": arco,
        "diagnostico_escalas": diagnostico_escalas,
        "afinidade_recorrencia_media": round(off_diag_sim, 3),
        "confianca_estrutura": conf_est.to_dict(),
        "telemetria": tracker.telemetry.to_dict(),
    }
