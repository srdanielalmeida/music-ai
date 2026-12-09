"""Geração de prompts fundamentados para Suno focados em DNA melódico e arranjo."""

from __future__ import annotations

from collections import Counter

import numpy as np

DIRECOES_DISPONIVEIS = (
    "tradicional",
    "coral",
    "orquestral",
    "piano",
    "acustica",
    "cinematografica",
    "contemporanea",
)

_KEY_EN_MAP = {
    "Maior": "Major",
    "Menor": "Minor",
}


def _to_en_key(tonalidade: str) -> str:
    parts = tonalidade.split()
    if len(parts) == 2:
        return f"{parts[0]} {_KEY_EN_MAP.get(parts[1], parts[1])}"
    return tonalidade


def _join_tags_limit(tags: list[str], max_len: int = 200) -> str:
    """Concatena tags separadas por vírgula respeitando o limite do Suno sem truncar palavras."""
    result: list[str] = []
    current_len = 0
    for tag in tags:
        clean = tag.strip().strip(",")
        if not clean:
            continue
        sep = 2 if result else 0
        if current_len + sep + len(clean) <= max_len:
            result.append(clean)
            current_len += sep + len(clean)
    return ", ".join(result)


def _summarize_evidence(analyses: list[dict[str, object]]) -> dict[str, object]:
    """Agrega evidências reais (ritmo, harmonia, melodia e timbre) sem inventar atributos."""
    bpms: list[float] = []
    keys: Counter[str] = Counter()
    sensacoes: Counter[str] = Counter()
    stem_avg: dict[str, list[float]] = {"vocals": [], "other": [], "bass": [], "drums": []}
    centroids: list[float] = []
    hp_ratios: list[float] = []
    chord_durs: list[float] = []
    stepwise_vals: list[float] = []
    leaps_vals: list[float] = []
    prog_counter: Counter[str] = Counter()
    poly_flags: list[str] = []
    mel_confs: list[str] = []
    regioes: list[str] = []
    evidencias: list[str] = []

    for idx_ref, a in enumerate(analyses, start=1):
        ref_tag = f"Perfil #{idx_ref}" if len(analyses) > 1 else "Base acústica"
        r = a.get("ritmo", {})
        bpm_m = r.get("bpm_percebido", {})
        if bpm_m.get("valor") is not None and float(bpm_m.get("score", 0.0)) >= 0.45:
            bpms.append(float(bpm_m["valor"]))
            evidencias.append(
                f"[{ref_tag}] Andamento {bpm_m['valor']} BPM (conf. {bpm_m.get('confianca')}, score={bpm_m.get('score')})"
            )

        sens = r.get("sensacao_ritmica", {})
        if sens.get("valor"):
            sensacoes[str(sens["valor"])] += 1

        h = a.get("harmonia", {})
        k_m = h.get("tonalidade", {})
        if k_m.get("valor") and float(k_m.get("score", 0.0)) >= 0.50:
            keys[str(k_m["valor"])] += 1
            evidencias.append(
                f"[{ref_tag}] Tonalidade {k_m['valor']} (conf. {k_m.get('confianca')}, score={k_m.get('score')})"
            )

        dur_ac = h.get("ritmo_harmonico", {}).get("duracao_media_acorde_s")
        if dur_ac is not None and float(dur_ac) > 0:
            chord_durs.append(float(dur_ac))

        if float(h.get("confianca_acordes", {}).get("score", 0.0)) >= 0.50:
            for item in h.get("progressoes_frequentes", {}).get("tetracordes", [])[:2]:
                prog_counter[str(item.get("progressao"))] += int(item.get("ocorrencias", 1))
            top_ac = ", ".join(
                f"{d.get('acorde')} ({d.get('grau_romano')}: {d.get('participacao_pct')}%)"
                for d in h.get("distribuicao_acordes", [])[:4]
            )
            if top_ac:
                evidencias.append(
                    f"[{ref_tag}] Harmonia ({dur_ac}s/acorde): {top_ac}"
                )

        m = a.get("melodia", {})
        pm = m.get("perfil_melodico", {})
        ext = m.get("extensao_vocal", {})
        if pm.get("graus_conjuntos_pct") is not None:
            stepwise_vals.append(float(pm["graus_conjuntos_pct"]))
        if pm.get("saltos_grandes_5_mais_st_pct") is not None:
            leaps_vals.append(float(pm["saltos_grandes_5_mais_st_pct"]))
        if ext.get("confianca"):
            mel_confs.append(str(ext["confianca"]))
        reg = ext.get("valor", {}).get("regiao_p5_p95")
        if reg and reg != "N/A a N/A":
            regioes.append(str(reg))
            evidencias.append(
                f"[{ref_tag}] Perfil melódico: região {reg}, graus conjuntos={pm.get('graus_conjuntos_pct')}%, "
                f"saltos>=5st={pm.get('saltos_grandes_5_mais_st_pct')}% (conf. {ext.get('confianca')}, score={ext.get('score')})"
            )

        sep = a.get("separacao", {})
        for k, val in sep.get("energias_percentuais", {}).items():
            if k in stem_avg:
                stem_avg[k].append(float(val))
        poly = sep.get("avaliacao_stem_vocal", {}).get("valor")
        if poly:
            poly_flags.append(str(poly))

        t_glob = a.get("timbre", {}).get("timbre_global", {})
        if t_glob.get("centroide_espectral_media_hz"):
            centroids.append(float(t_glob["centroide_espectral_media_hz"]))
        hp = a.get("preprocess", {}).get("razao_harmonico_percussivo")
        if hp is not None:
            hp_ratios.append(float(hp))

    bpm_med = round(float(np.median(bpms)), 1) if bpms else 80.0
    key_top = keys.most_common(1)[0][0] if keys else "F Maior"
    sens_top = sensacoes.most_common(1)[0][0] if sensacoes else "moderada_fluida"
    stems_pct = {k: round(float(np.mean(v)), 1) if v else 0.0 for k, v in stem_avg.items()}
    cent_med = round(float(np.mean(centroids)), 1) if centroids else 1500.0
    hp_med = round(float(np.mean(hp_ratios)), 1) if hp_ratios else 10.0
    chord_dur_med = round(float(np.mean(chord_durs)), 2) if chord_durs else 3.0
    stepwise_med = round(float(np.mean(stepwise_vals)), 1) if stepwise_vals else 60.0
    leaps_med = round(float(np.mean(leaps_vals)), 1) if leaps_vals else 15.0

    choral = any(p == "provavel_coral_ou_polifonia_vocal" for p in poly_flags)
    sem_bateria = stems_pct["drums"] < 5.0
    mel_baixa_conf = any(c == "baixa" for c in mel_confs)

    # Tradução do DNA melódico e ritmo harmônico para tags que o Suno interpreta bem
    if stepwise_med >= 55.0 and leaps_med >= 20.0:
        melody_tag_en = "singable stepwise melody with triumphant leaps"
        melody_desc_pt = (
            f"contorno cantável predominantemente por graus conjuntos (~{stepwise_med}%) "
            f"combinado a saltos expressivos (~{leaps_med}%)"
        )
    elif stepwise_med >= 60.0:
        melody_tag_en = "smooth stepwise singable melody"
        melody_desc_pt = f"melodia fluida e cantável por graus conjuntos (~{stepwise_med}%)"
    else:
        melody_tag_en = "wide expressive melodic phrasing"
        melody_desc_pt = f"melodia expansiva com saltos frequentes (~{leaps_med}%)"

    if chord_dur_med >= 3.0:
        harm_rhythm_en = "slow harmonic rhythm"
        harm_rhythm_pt = f"ritmo harmônico amplo (~{chord_dur_med:.1f}s por acorde, favorecendo frases longas e memorizáveis)"
    elif chord_dur_med >= 1.5:
        harm_rhythm_en = "steady chord changes"
        harm_rhythm_pt = f"trocas harmônicas regulares (~{chord_dur_med:.1f}s por acorde)"
    else:
        harm_rhythm_en = "active harmonic movement"
        harm_rhythm_pt = f"ritmo harmônico ágil (~{chord_dur_med:.1f}s por acorde)"

    exclude_tags = ["vocal runs", "excessive melisma", "rap", "spoken word"]
    if sem_bateria:
        exclude_tags = ["drum kit", "trap beat", "heavy percussion"] + exclude_tags
    if hp_med >= 10.0:
        exclude_tags.append("distorted electric guitar")
        exclude_tags.append("EDM drop")

    return {
        "bpm_med": bpm_med,
        "bpm_min": min(bpms) if bpms else bpm_med,
        "bpm_max": max(bpms) if bpms else bpm_med,
        "key_top": key_top,
        "key_en": _to_en_key(key_top),
        "sensacao": sens_top,
        "stems_pct": stems_pct,
        "cent_med": cent_med,
        "hp_med": hp_med,
        "chord_dur_med": chord_dur_med,
        "stepwise_med": stepwise_med,
        "leaps_med": leaps_med,
        "regiao_vocal": regioes[0] if regioes else "C4 a D5",
        "mel_baixa_conf": mel_baixa_conf,
        "melody_tag_en": melody_tag_en,
        "melody_desc_pt": melody_desc_pt,
        "harm_rhythm_en": harm_rhythm_en,
        "harm_rhythm_pt": harm_rhythm_pt,
        "exclude_styles_en": _join_tags_limit(exclude_tags, max_len=160),
        "choral": choral,
        "sem_bateria": sem_bateria,
        "progressoes_top": [p for p, _ in prog_counter.most_common(3)],
        "evidencias": evidencias,
    }


def _build_lyrics_blueprint(ev: dict[str, object]) -> str:
    """Cria molde compacto de metatags estruturais para colar no campo Lyrics do Suno."""
    bpm = int(round(float(ev["bpm_med"])))
    key_en = str(ev["key_en"])
    vocal_cue = "SATB choir, clear soprano lead" if ev["choral"] else "Clear lead vocal"
    return "\n".join(
        [
            f"[Intro - Instrumental, {bpm} BPM, {key_en}, I-V-I solemn march pulse]",
            f"[Verse 1 - {vocal_cue}, syllabic, {ev['melody_tag_en']}, moderate volume]",
            "(1ª estrofe fiel em português)",
            "[Chorus - Full harmony, I-IV-V7-I resolving cadence, memorable repeat]",
            "(Refrão / 2ª parte fiel em português)",
            "[Verse 2 - Steady measured phrasing, sustained harmonic base]",
            "(Próxima estrofe fiel em português)",
            "[Final Chorus - Dynamic climax, soaring clear melody, full choir]",
            "(Clímax final do texto em português)",
            "[Outro - Gradual decrescendo, soft sustained tonic chord]",
        ]
    )


def _build_arrangement_directions(
    ev: dict[str, object], selecionadas: list[str]
) -> dict[str, dict[str, str]]:
    bpm = f"{int(round(float(ev['bpm_med'])))} BPM"
    key_en = str(ev["key_en"])
    rhythm_tag = "solemn march pulse" if "marcha" in str(ev["sensacao"]) else "steady pulse"
    harm_tag = "diatonic I-IV-V7-I"
    syllabic = "syllabic Portuguese vocal"

    raw_templates = {
        "tradicional": (
            "Hino tradicional fiel à pulsação cadenciada e à arquitetura harmônica.",
            [bpm, key_en, "sacred hymn", "pipe organ", "SATB choir", rhythm_tag, harm_tag, syllabic],
        ),
        "coral": (
            "Vozes SATB com soprano nítido conduzindo a melodia.",
            [bpm, key_en, "four-part SATB choir", "clear soprano lead", "subtle organ pad", rhythm_tag, harm_tag, syllabic],
        ),
        "orquestral": (
            "Arranjo orquestral clássico com clímax tardio.",
            [bpm, key_en, "classical orchestral hymn", "warm strings", "noble brass", rhythm_tag, harm_tag, syllabic],
        ),
        "piano": (
            "Piano acústico e voz solo de alta inteligibilidade.",
            [bpm, key_en, "solo grand piano", "clear lead vocal", rhythm_tag, harm_tag, syllabic, "intimate acoustic"],
        ),
        "acustica": (
            "Textura acústica orgânica sem bateria pesada.",
            [bpm, key_en, "acoustic guitar", "cello sustain", "upright bass", rhythm_tag, harm_tag, syllabic],
        ),
        "cinematografica": (
            "Construção épica progressiva até o clímax final.",
            [bpm, key_en, "cinematic sacred score", "low cellos", "brass crescendo", "choir finale", rhythm_tag, syllabic],
        ),
        "contemporanea": (
            "Leitura moderna congregacional com dicção clara.",
            [bpm, key_en, "modern worship hymn", "warm piano", "ambient pad", "deep bass", harm_tag, syllabic],
        ),
    }
    return {
        k: {
            "foco_pt": foco,
            "suno_style_en": _join_tags_limit(tags, max_len=145),
        }
        for k, (foco, tags) in raw_templates.items()
        if k in selecionadas
    }


def generate_suno_prompts(
    analyses: list[dict[str, object]],
    comp_data: dict[str, object] | None = None,
    direcoes: list[str] | None = None,
) -> dict[str, object]:
    """Gera prompts musicais fundamentados em 1 ou múltiplas referências analisadas."""
    if not analyses:
        raise ValueError("Nenhuma análise fornecida para geração de prompt.")

    sel = (
        list(DIRECOES_DISPONIVEIS)
        if not direcoes or "todas" in direcoes
        else [d for d in direcoes if d in DIRECOES_DISPONIVEIS]
    )
    if not sel:
        sel = list(DIRECOES_DISPONIVEIS)

    ev = _summarize_evidence(analyses)
    bpm = float(ev["bpm_med"])
    stems = ev["stems_pct"]

    vocal_desc_pt = (
        "conjunto coral/polifônico com várias vozes harmonizadas"
        if ev["choral"]
        else "voz principal definida sobre base harmônica"
    )
    vocal_en = "SATB choir with clear soprano lead" if ev["choral"] else "clear lead vocal"
    perc_pt = (
        f"ausência de bateria destacada (stem drums={stems['drums']}%, razão H/P={ev['hp_med']}), com pulso conduzido pelas mudanças harmônicas e articulação vocal"
        if ev["sem_bateria"]
        else f"base percussiva ativa (stem drums={stems['drums']}%)"
    )
    perc_en = "no drums" if ev["sem_bateria"] else "measured percussion"

    ref0 = analyses[0]
    est0 = ref0.get("estrutura", {})
    climax0 = est0.get("climax", {}).get("pico_dinamico_5s") or {}
    enc0 = est0.get("encerramento", {}).get("decadencia_final_5s") or {}

    if len(analyses) == 1:
        dinamica_pt = (
            f"Arco dinâmico com abertura moderada, sustentação contínua, clímax tardio "
            f"({climax0.get('inicio_s', 'terço final')}s–{climax0.get('fim_s', '')}s, "
            f"{climax0.get('rms_relativo_db', '')} dB) e encerramento em decadência controlada "
            f"({enc0.get('rms_relativo_db', '')} dB)."
        )
    else:
        dinamica_pt = (
            f"Síntese de {len(analyses)} referências: manter estabilidade rítmica ({ev['bpm_min']}–{ev['bpm_max']} BPM) "
            f"e crescimento gradual até o terço final com resolução cadenciada."
        )

    main_tags = [
        f"{int(round(bpm))} BPM",
        str(ev["key_en"]),
        "solemn march feel" if "marcha" in str(ev["sensacao"]) else "steady measured pulse",
        str(ev["melody_tag_en"]),
        "clear syllabic Portuguese vocal",
        vocal_en,
        "sustained organ",
        perc_en,
        "diatonic I-IV-V7-I",
        str(ev["harm_rhythm_en"]),
        "late climax",
    ]
    prompt_principal_en = _join_tags_limit(main_tags, max_len=200)

    aviso_melodia = (
        " (Obs.: devido à textura coral polifônica da referência, os indicadores melódicos têm confiança baixa e orientam o perfil geral da melodia, sem reproduzir notas exatas.)"
        if ev["mel_baixa_conf"]
        else ""
    )

    descricao_completa = (
        f"Composição original com DNA melódico e estrutural inspirado em {len(analyses)} referência(s): "
        f"andamento central de {bpm:.1f} BPM ({ev['sensacao']}), tonalidade {ev['key_top']} com "
        f"vocabulário diatônico funcional (I–IV–V7–I) e {ev['harm_rhythm_pt']}. "
        f"Perfil melódico orientado para {ev['melody_desc_pt']}, com fraseado silábico claro para memorização{aviso_melodia}. "
        f"Textura fortemente harmônica (razão H/P={ev['hp_med']}, stem other={stems['other']}%, "
        f"vocals={stems['vocals']}%) com {vocal_desc_pt} e {perc_pt}. {dinamica_pt}"
    )

    recorrencias_conj = (
        comp_data.get("caracteristicas_recorrentes_no_conjunto", [])
        if comp_data and comp_data.get("status") == "comparacao_concluida"
        else []
    )

    return {
        "total_referencias": len(analyses),
        "referencias_utilizadas": [a.get("metadados", {}).get("slug") for a in analyses],
        "descricao_musical_completa": descricao_completa,
        "prompt_estilo_suno_principal": prompt_principal_en,
        "exclude_styles_suno": ev["exclude_styles_en"],
        "molde_estrutura_suno": _build_lyrics_blueprint(ev),
        "detalhamento": {
            "dna_melodico": (
                f"{ev['melody_desc_pt'].capitalize()}; região estimada {ev['regiao_vocal']}; "
                f"{ev['harm_rhythm_pt']}; fraseado silábico nítido sem melismas excessivos."
            ),
            "instrumentacao": (
                f"Base harmônica sustentada (~{stems['other']}% da energia em instrumento harmônico contínuo, "
                f"centroide médio {ev['cent_med']} Hz), condução por {vocal_desc_pt} (~{stems['vocals']}%), "
                f"graves integrados à base harmônica e {perc_pt}."
            ),
            "andamento_e_ritmo": (
                f"Andamento principal de {bpm:.1f} BPM, caráter '{ev['sensacao']}', "
                f"pulsação estável sem agitação percussiva."
            ),
            "atmosfera_e_dinamica": dinamica_pt,
            "estrutura_recomendada": (
                "[Intro instrumental curta estabelecendo I–V–I] → [Estrofe 1 em intensidade moderada] → "
                "[Refrão / Estrofe 2 com entrada plena das vozes] → [Clímax no terço final com resolução em V7→I] → "
                "[Encerramento com redução dinâmica controlada]."
            ),
        },
        "direcoes_criativas": _build_arrangement_directions(ev, sel),
        "padroes_recorrentes_do_conjunto": recorrencias_conj,
        "evidencias_utilizadas": ev["evidencias"],
        "nota_originalidade": (
            "As instruções acima traduzem andamento, harmonia funcional, ritmo harmônico, contorno melódico geral, "
            "textura e dinâmica para gerar uma composição ORIGINAL no Suno com sensação melódica semelhante e letra fiel."
        ),
    }


def format_prompt_txt(prompt_data: dict[str, object], max_chars: int = 3000) -> str:
    """Formata prompt_suno.txt de forma concisa, anônima e estritamente <= max_chars."""
    det = prompt_data["detalhamento"]
    linhas = [
        "=== PROMPT MUSICAL TÉCNICO PARA SUNO (SEM AUTORIA) ===",
        "",
        "1. STYLE OF MUSIC:",
        str(prompt_data["prompt_estilo_suno_principal"]),
        "",
        "2. EXCLUDE STYLES:",
        str(prompt_data["exclude_styles_suno"]),
        "",
        "3. DNA TÉCNICO:",
        f"- Melodia: {det['dna_melodico']}",
        f"- Ritmo/Dinâmica: {det['andamento_e_ritmo']} {det['atmosfera_e_dinamica']}",
        "",
        "4. MOLDE DE METATAGS (Lyrics):",
        str(prompt_data["molde_estrutura_suno"]),
        "",
        "5. DIREÇÕES CRIATIVAS (mesmo DNA):",
    ]
    for nome, info in prompt_data["direcoes_criativas"].items():
        linhas.append(f"- [{nome.upper()}] {info['suno_style_en']}")

    if prompt_data.get("padroes_recorrentes_do_conjunto"):
        linhas.append("")
        linhas.append("6. PADRÕES RECORRENTES: " + " | ".join(str(p) for p in prompt_data["padroes_recorrentes_do_conjunto"]))

    linhas.append("")
    linhas.append("EVIDÊNCIAS: " + " | ".join(str(e) for e in prompt_data["evidencias_utilizadas"]))

    texto = "\n".join(linhas) + "\n"
    if len(texto) <= max_chars:
        return texto

    cortado = texto[: max_chars - 1]
    ultimo_nl = cortado.rfind("\n")
    if ultimo_nl > int(max_chars * 0.75):
        cortado = cortado[:ultimo_nl]
    return cortado.rstrip() + "\n"
