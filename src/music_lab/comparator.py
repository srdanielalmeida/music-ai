"""Comparador multi-referência e comparação objetiva v1 vs v2."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
GRAUS_CANONICOS = ["I", "ii", "II", "iii", "III", "IV", "V", "V7", "vi", "VI", "bVII", "VII"]


def list_library_tracks(library_dir: Path) -> list[dict[str, object]]:
    """Lista todas as músicas já analisadas (analise_v2.json) na biblioteca."""
    if not library_dir.exists():
        return []

    tracks: list[dict[str, object]] = []
    for sub in sorted(library_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith(("_", ".")):
            continue
        analise_path = sub / "analise_v2.json"
        if not analise_path.exists():
            continue
        try:
            data = json.loads(analise_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        meta = data.get("metadados", {})
        rights = meta.get("direitos_e_transcricao", {})
        tracks.append(
            {
                "slug": meta.get("slug", sub.name),
                "arquivo_nome": meta.get("arquivo_nome", sub.name),
                "data_execucao_utc": data.get("data_execucao_utc", "N/A"),
                "versao_algoritmo": data.get("versao_algoritmo", "N/A"),
                "bpm_percebido": data.get("ritmo", {}).get("bpm_percebido", {}).get("valor", "N/A"),
                "tonalidade": data.get("harmonia", {}).get("tonalidade", {}).get("valor", "N/A"),
                "forma_estimada": data.get("estrutura", {}).get("forma_estimada", "N/A"),
                "autorizar_midi": bool(rights.get("autorizar_midi", False)),
                "track_dir": str(sub),
            }
        )
    return tracks


def load_track_analysis(track_dir: Path) -> dict[str, object]:
    """Carrega analise_v2.json de uma pasta específica da biblioteca."""
    analise_path = track_dir / "analise_v2.json"
    if not analise_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {analise_path}")
    return json.loads(analise_path.read_text(encoding="utf-8"))


def compare_v1_vs_v2(
    analise_v2: dict[str, object], pasta_v1: Path
) -> dict[str, object] | None:
    """Compara objetivamente os resultados da v2 com o JSON legado da v1, se existir."""
    nome_arq = str(analise_v2.get("metadados", {}).get("arquivo_nome", ""))
    if not nome_arq:
        return None
    v1_path = pasta_v1 / f"{Path(nome_arq).stem}.json"
    if not v1_path.exists():
        return None

    try:
        v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    evs_v1 = v1.get("melodia", {}).get("eventos", []) or []
    c4_count = sum(1 for e in evs_v1 if e.get("nota") == "C4")
    c4_pct_v1 = round(100.0 * c4_count / len(evs_v1), 1) if evs_v1 else 0.0

    prep_v2 = analise_v2.get("preprocess", {})
    ritmo_v2 = analise_v2.get("ritmo", {})
    harm_v2 = analise_v2.get("harmonia", {})
    mel_v2 = analise_v2.get("melodia", {})
    sep_v2 = analise_v2.get("separacao", {})
    est_v2 = analise_v2.get("estrutura", {})

    conc_v2 = mel_v2.get("concordancia_algoritmos", {}).get("valor", {})
    ext_v2 = mel_v2.get("extensao_vocal", {})

    return {
        "arquivo_v1": str(v1_path),
        "comparacao_direta": [
            {
                "dimensao": "Duração analisada",
                "v1": f"{v1.get('duracao_s', 'N/A')} s (incluindo silêncio final)",
                "v2": f"{prep_v2.get('duracao_ativa_s', 'N/A')} s ativos (de {prep_v2.get('duracao_total_s', 'N/A')} s totais)",
                "melhoria_objetiva": "Isola a janela ativa real e evita distorcer médias com cauda silenciosa.",
            },
            {
                "dimensao": "Andamento e métrica",
                "v1": f"{v1.get('bpm_estimado', 'N/A')} BPM (sem metade/dobro nem compasso)",
                "v2": (
                    f"{ritmo_v2.get('bpm_percebido', {}).get('valor', 'N/A')} BPM percebido "
                    f"(bruto={ritmo_v2.get('bpm_bruto_beat_track', 'N/A')} BPM; "
                    f"compasso={ritmo_v2.get('compasso', {}).get('valor', 'N/A')}, conf. {ritmo_v2.get('compasso', {}).get('confianca', 'N/A')})"
                ),
                "melhoria_objetiva": "Resolve ambiguidade de oitava métrica via tempograma e documenta divergências.",
            },
            {
                "dimensao": "Harmonia e acordes",
                "v1": f"{v1.get('tonalidade_estimada', {}).get('tonalidade', 'N/A')} (apenas média global, 0 acordes)",
                "v2": (
                    f"{harm_v2.get('tonalidade', {}).get('valor', 'N/A')} (consenso 4/4, "
                    f"{len(harm_v2.get('acordes_cronologicos', []))} segmentos de acordes, análise <250 Hz)"
                ),
                "melhoria_objetiva": "Entrega acordes cronológicos, graus romanos, progressões e linha de baixo.",
            },
            {
                "dimensao": "Melodia e honestidade",
                "v1": f"{len(evs_v1)} eventos via pYIN direto na mixagem; {c4_pct_v1}% travados em C4",
                "v2": (
                    f"torchcrepe + pYIN no stem vocal; saturação de borda torchcrepe="
                    f"{conc_v2.get('saturacao_borda_crepe_pct', 'N/A')}%; confiança="
                    f"{ext_v2.get('confianca', 'N/A')} ({ext_v2.get('score', 'N/A')})"
                ),
                "melhoria_objetiva": "Elimina travamento em C4, detecta polifonia coral e omite transcrição não confiável/não autorizada.",
            },
            {
                "dimensao": "Separação e estrutura",
                "v1": "Sem separação neural nem segmentação estrutural",
                "v2": (
                    f"Demucs 4 stems (correlação reconstrução={sep_v2.get('validacao_stems', {}).get('correlacao_reconstrucao', 'N/A')}); "
                    f"{len(est_v2.get('secoes', []))} seções ({est_v2.get('forma_estimada', 'N/A')})"
                ),
                "melhoria_objetiva": "Mapeia papéis do arranjo, fronteiras com evidências e clímax separado do encerramento.",
            },
        ],
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _parse_key(key_str: str) -> tuple[int | None, str | None]:
    parts = key_str.strip().split()
    if len(parts) != 2 or parts[0] not in NOTAS:
        return None, None
    return NOTAS.index(parts[0]), parts[1]


def _fifths_distance(root_a: int, root_b: int) -> int:
    """Distância mínima no ciclo das quintas (0 a 6 passos)."""
    pos = [(i * 7) % 12 for i in range(12)]
    ia = pos.index(root_a)
    ib = pos.index(root_b)
    diff = abs(ia - ib)
    return min(diff, 12 - diff)


def _metric_reliable(metric_dict: dict[str, object], min_score: float) -> bool:
    if not isinstance(metric_dict, dict):
        return False
    score = metric_dict.get("score")
    if score is None:
        return False
    return float(score) >= min_score


def _extract_roman_vector(harm: dict[str, object]) -> np.ndarray:
    counts = Counter()
    for item in harm.get("distribuicao_acordes", []):
        gr = str(item.get("grau_romano", ""))
        pct = float(item.get("participacao_pct", 0.0))
        counts[gr] += pct
    vec = np.array([counts.get(g, 0.0) for g in GRAUS_CANONICOS], dtype=np.float64)
    # Soma outros graus não listados em uma última dimensão
    outros = sum(v for k, v in counts.items() if k not in GRAUS_CANONICOS)
    return np.append(vec, outros)


def _pair_similarity(
    a: dict[str, object], b: dict[str, object], min_conf: float
) -> dict[str, object]:
    """Calcula similaridade contextual entre duas análises ignorando métricas não confiáveis."""
    ignored: list[str] = []
    semelhancas: list[str] = []
    diferencas: list[str] = []

    dim_scores: dict[str, float] = {}
    dim_weights = {"ritmo": 0.25, "harmonia": 0.35, "timbre": 0.25, "melodia": 0.15}

    # --- 1. Ritmo ---
    r_a, r_b = a.get("ritmo", {}), b.get("ritmo", {})
    bpm_a_m, bpm_b_m = r_a.get("bpm_percebido", {}), r_b.get("bpm_percebido", {})
    if _metric_reliable(bpm_a_m, min_conf) and _metric_reliable(bpm_b_m, min_conf):
        b1 = float(bpm_a_m["valor"])
        b2 = float(bpm_b_m["valor"])
        oct_dist = min(
            abs(math.log2(max(b1, 1e-3) / max(b2, 1e-3))),
            abs(math.log2(max(b1, 1e-3) / max(2.0 * b2, 1e-3))),
            abs(math.log2(max(2.0 * b1, 1e-3) / max(b2, 1e-3))),
        )
        bpm_sim = max(0.0, 1.0 - oct_dist / 0.5)
        d1 = float(r_a.get("densidade_ataques_ativa_por_s", 0.0))
        d2 = float(r_b.get("densidade_ataques_ativa_por_s", 0.0))
        dens_sim = max(0.0, 1.0 - abs(d1 - d2) / 3.0)
        sens_match = 1.0 if r_a.get("sensacao_ritmica", {}).get("valor") == r_b.get("sensacao_ritmica", {}).get("valor") else 0.4
        dim_scores["ritmo"] = 0.55 * bpm_sim + 0.25 * dens_sim + 0.20 * sens_match

        if bpm_sim >= 0.85:
            semelhancas.append(f"Andamento compatível ({b1:.1f} vs {b2:.1f} BPM)")
        else:
            diferencas.append(f"Andamento distinto ({b1:.1f} vs {b2:.1f} BPM)")
    else:
        ignored.append("ritmo.bpm_percebido (abaixo do limiar de confiança)")

    # --- 2. Harmonia ---
    h_a, h_b = a.get("harmonia", {}), b.get("harmonia", {})
    k_a_m, k_b_m = h_a.get("tonalidade", {}), h_b.get("tonalidade", {})
    c_a_m, c_b_m = h_a.get("confianca_acordes", {}), h_b.get("confianca_acordes", {})
    harm_parts: list[float] = []

    if _metric_reliable(k_a_m, min_conf) and _metric_reliable(k_b_m, min_conf):
        ra, ma = _parse_key(str(k_a_m["valor"]))
        rb, mb = _parse_key(str(k_b_m["valor"]))
        mode_sim = 1.0 if (ma and mb and ma == mb) else 0.2
        if ra is not None and rb is not None:
            fifths_sim = 1.0 - (_fifths_distance(ra, rb) / 6.0)
        else:
            fifths_sim = 0.5
        harm_parts.append(0.6 * mode_sim + 0.4 * fifths_sim)
        if ma == mb:
            semelhancas.append(f"Mesmo modo tonal ({ma}: {k_a_m['valor']} vs {k_b_m['valor']})")
        else:
            diferencas.append(f"Modos distintos ({k_a_m['valor']} vs {k_b_m['valor']})")
    else:
        ignored.append("harmonia.tonalidade (baixa confiança)")

    if _metric_reliable(c_a_m, min_conf) and _metric_reliable(c_b_m, min_conf):
        va = _extract_roman_vector(h_a)
        vb = _extract_roman_vector(h_b)
        roman_sim = _cosine_sim(va, vb)
        da = float(h_a.get("ritmo_harmonico", {}).get("duracao_media_acorde_s", 1.0))
        db = float(h_b.get("ritmo_harmonico", {}).get("duracao_media_acorde_s", 1.0))
        hr_sim = max(0.0, 1.0 - abs(da - db) / max(da, db, 1.0))
        harm_parts.append(0.75 * roman_sim + 0.25 * hr_sim)
        if roman_sim >= 0.80:
            semelhancas.append(f"Funções harmônicas semelhantes (similaridade={roman_sim:.2f})")
        elif roman_sim < 0.55:
            diferencas.append(f"Vocabulário funcional diferente (similaridade={roman_sim:.2f})")
    else:
        ignored.append("harmonia.acordes (baixa confiança)")

    if harm_parts:
        dim_scores["harmonia"] = float(np.mean(harm_parts))

    # --- 3. Timbre e Arranjo ---
    s_a = a.get("separacao", {}).get("energias_percentuais", {})
    s_b = b.get("separacao", {}).get("energias_percentuais", {})
    stems_vec_a = np.array([float(s_a.get(k, 0.0)) for k in ("vocals", "other", "bass", "drums")])
    stems_vec_b = np.array([float(s_b.get(k, 0.0)) for k in ("vocals", "other", "bass", "drums")])
    stem_sim = _cosine_sim(stems_vec_a, stems_vec_b)

    t_a = a.get("timbre", {}).get("timbre_global", {})
    t_b = b.get("timbre", {}).get("timbre_global", {})
    ca = float(t_a.get("centroide_espectral_media_hz", 1500.0))
    cb = float(t_b.get("centroide_espectral_media_hz", 1500.0))
    cent_sim = max(0.0, 1.0 - abs(ca - cb) / 2500.0)
    hpa = float(a.get("preprocess", {}).get("razao_harmonico_percussivo", 1.0))
    hpb = float(b.get("preprocess", {}).get("razao_harmonico_percussivo", 1.0))
    hp_sim = max(0.0, 1.0 - abs(math.log10(max(hpa, 0.1)) - math.log10(max(hpb, 0.1))) / 2.0)

    dim_scores["timbre"] = 0.50 * stem_sim + 0.30 * cent_sim + 0.20 * hp_sim
    if stem_sim >= 0.85:
        semelhancas.append(f"Distribuição instrumental próxima (stems={stem_sim:.2f})")
    elif stem_sim < 0.60:
        diferencas.append(f"Arquitetura instrumental distinta (stems={stem_sim:.2f})")

    # --- 4. Melodia (somente se ambas tiverem confiança >= min_conf) ---
    m_a, m_b = a.get("melodia", {}), b.get("melodia", {})
    ext_a, ext_b = m_a.get("extensao_vocal", {}), m_b.get("extensao_vocal", {})
    if _metric_reliable(ext_a, min_conf) and _metric_reliable(ext_b, min_conf):
        pa = m_a.get("perfil_melodico", {})
        pb = m_b.get("perfil_melodico", {})
        gc_sim = max(0.0, 1.0 - abs(float(pa.get("graus_conjuntos_pct", 50.0)) - float(pb.get("graus_conjuntos_pct", 50.0))) / 50.0)
        sp_a = float(ext_a.get("valor", {}).get("amplitude_p5_p95_semitons", 12))
        sp_b = float(ext_b.get("valor", {}).get("amplitude_p5_p95_semitons", 12))
        sp_sim = max(0.0, 1.0 - abs(sp_a - sp_b) / 24.0)
        dim_scores["melodia"] = 0.6 * gc_sim + 0.4 * sp_sim
    else:
        ignored.append("melodia (ao menos uma faixa com confiança < limiar — não tratada como diferença musical)")

    # Redistribui pesos apenas entre dimensões confiáveis
    peso_total = sum(dim_weights[d] for d in dim_scores)
    sim_global = (
        sum(dim_weights[d] * val for d, val in dim_scores.items()) / peso_total
        if peso_total > 0
        else 0.0
    )

    return {
        "faixa_a": a.get("metadados", {}).get("slug"),
        "faixa_b": b.get("metadados", {}).get("slug"),
        "similaridade_global": round(sim_global, 3),
        "dimensoes": {k: round(v, 3) for k, v in dim_scores.items()},
        "semelhancas": semelhancas,
        "diferencas": diferencas,
        "metricas_ignoradas_baixa_confianca": ignored,
    }


def compare_references(
    track_dirs: list[Path], min_confidence_score: float = 0.50
) -> dict[str, object]:
    """Compara múltiplas referências da biblioteca com filtragem de confiabilidade."""
    analyses: list[dict[str, object]] = []
    for td in track_dirs:
        analise_file = td / "analise_v2.json"
        if analise_file.exists():
            analyses.append(load_track_analysis(td))

    if len(analyses) < 2:
        disp = [
            {
                "slug": a.get("metadados", {}).get("slug"),
                "arquivo": a.get("metadados", {}).get("arquivo_nome"),
                "tonalidade": a.get("harmonia", {}).get("tonalidade", {}).get("valor"),
                "bpm_percebido": a.get("ritmo", {}).get("bpm_percebido", {}).get("valor"),
            }
            for a in analyses
        ]
        return {
            "status": "insuficiente_para_comparacao_multipla",
            "total_referencias": len(analyses),
            "limiar_confianca": min_confidence_score,
            "observacao": (
                "São necessárias pelo menos 2 músicas analisadas na biblioteca para comparação "
                "multi-referência. Adicione novos áudios em '01. musica-modelo' e execute "
                "'python analisar_v2.py analisar'."
            ),
            "referencias_disponiveis": disp,
        }

    n = len(analyses)
    slugs = [str(a.get("metadados", {}).get("slug")) for a in analyses]
    sim_matrix = np.ones((n, n), dtype=np.float64)
    pares: list[dict[str, object]] = []

    for i in range(n):
        for j in range(i + 1, n):
            pair = _pair_similarity(analyses[i], analyses[j], min_confidence_score)
            pares.append(pair)
            sim = float(pair["similaridade_global"])
            sim_matrix[i, j] = sim
            sim_matrix[j, i] = sim

    # Agrupamento por componentes conectados (similaridade >= 0.72)
    visited = [False] * n
    grupos: list[list[str]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp: list[str] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(slugs[cur])
            for nxt in range(n):
                if not visited[nxt] and sim_matrix[cur, nxt] >= 0.72:
                    visited[nxt] = True
                    stack.append(nxt)
        grupos.append(sorted(comp))

    # Distingue características recorrentes no conjunto vs individuais marcantes
    modos: Counter[str] = Counter()
    sensacoes: Counter[str] = Counter()
    bpms_conf: list[float] = []
    graus_top: Counter[str] = Counter()
    stem_means: dict[str, list[float]] = defaultdict(list)

    for a in analyses:
        k_m = a.get("harmonia", {}).get("tonalidade", {})
        if _metric_reliable(k_m, min_confidence_score):
            _, modo = _parse_key(str(k_m["valor"]))
            if modo:
                modos[modo] += 1

        r_m = a.get("ritmo", {}).get("bpm_percebido", {})
        if _metric_reliable(r_m, min_confidence_score):
            bpms_conf.append(float(r_m["valor"]))

        s_m = a.get("ritmo", {}).get("sensacao_ritmica", {})
        if _metric_reliable(s_m, min_confidence_score):
            sensacoes[str(s_m["valor"])] += 1

        if _metric_reliable(a.get("harmonia", {}).get("confianca_acordes", {}), min_confidence_score):
            for item in a.get("harmonia", {}).get("distribuicao_acordes", [])[:2]:
                graus_top[str(item.get("grau_romano"))] += 1

        for k, v in a.get("separacao", {}).get("energias_percentuais", {}).items():
            stem_means[k].append(float(v))

    recorrentes: list[str] = []
    if modos:
        m_top, m_cnt = modos.most_common(1)[0]
        if m_cnt / n >= 0.6:
            recorrentes.append(f"Modo predominante '{m_top}' presente em {m_cnt}/{n} referências.")
    if bpms_conf:
        med_bpm = float(np.median(bpms_conf))
        recorrentes.append(
            f"Faixa de andamento confiável entre {min(bpms_conf):.1f} e {max(bpms_conf):.1f} BPM (mediana {med_bpm:.1f} BPM)."
        )
    if sensacoes:
        s_top, s_cnt = sensacoes.most_common(1)[0]
        if s_cnt / n >= 0.6:
            recorrentes.append(f"Sensação rítmica recorrente: '{s_top}' ({s_cnt}/{n}).")
    if graus_top:
        top_g = ", ".join(f"{g} ({c}x)" for g, c in graus_top.most_common(3))
        recorrentes.append(f"Funções harmônicas mais recorrentes: {top_g}.")
    if stem_means:
        resumo_stems = ", ".join(
            f"{k}={np.mean(v):.1f}%" for k, v in stem_means.items()
        )
        recorrentes.append(f"Perfil médio de energia por stem: {resumo_stems}.")

    # Características individuais marcantes por faixa
    med_other = float(np.median(stem_means["other"])) if stem_means["other"] else 0.0
    med_drums = float(np.median(stem_means["drums"])) if stem_means["drums"] else 0.0
    individuais: list[dict[str, object]] = []
    for a in analyses:
        slug = str(a.get("metadados", {}).get("slug"))
        marcas: list[str] = []
        en = a.get("separacao", {}).get("energias_percentuais", {})
        if abs(float(en.get("drums", 0.0)) - med_drums) >= 12.0:
            marcas.append(f"Bateria muito distinta da mediana do grupo ({en.get('drums', 0.0):.1f}% vs mediana {med_drums:.1f}%)")
        if abs(float(en.get("other", 0.0)) - med_other) >= 15.0:
            marcas.append(f"Base harmônica 'other' distinta ({en.get('other', 0.0):.1f}% vs mediana {med_other:.1f}%)")
        r_m = a.get("ritmo", {}).get("bpm_percebido", {})
        if bpms_conf and _metric_reliable(r_m, min_confidence_score):
            b_val = float(r_m["valor"])
            if abs(b_val - float(np.median(bpms_conf))) >= 18.0:
                marcas.append(f"Andamento fora do centro do conjunto ({b_val:.1f} BPM)")
        individuais.append({"slug": slug, "tracos_distintivos": marcas or ["Alinhada ao perfil central do conjunto."]})

    return {
        "status": "comparacao_concluida",
        "total_referencias": n,
        "limiar_confianca": min_confidence_score,
        "slugs": slugs,
        "matriz_similaridade": [[round(float(sim_matrix[i, j]), 3) for j in range(n)] for i in range(n)],
        "grupos_afinidade": grupos,
        "caracteristicas_recorrentes_no_conjunto": recorrentes,
        "caracteristicas_individuais_marcantes": individuais,
        "pares_comparados": pares,
    }
