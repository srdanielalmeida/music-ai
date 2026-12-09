"""Testes unitários para geração e sanitização de prompts Suno."""

from __future__ import annotations

from music_lab.suno_prompt import (
    DIRECOES_DISPONIVEIS,
    _join_tags_limit,
    format_prompt_txt,
    generate_suno_prompts,
)


def _mock_analysis(slug: str, filename: str) -> dict[str, object]:
    return {
        "metadados": {
            "slug": slug,
            "arquivo_nome": filename,
        },
        "preprocess": {
            "razao_harmonico_percussivo": 25.75,
        },
        "separacao": {
            "energias_percentuais": {
                "drums": 0.0,
                "bass": 0.08,
                "other": 68.26,
                "vocals": 31.66,
            },
            "avaliacao_stem_vocal": {
                "valor": "provavel_coral_ou_polifonia_vocal",
                "confianca": "baixa",
                "score": 0.55,
            },
        },
        "ritmo": {
            "bpm_percebido": {"valor": 76.0, "confianca": "media", "score": 0.89},
            "sensacao_ritmica": {"valor": "marcha_cadenciada_ou_andamento_solene", "confianca": "media", "score": 0.72},
        },
        "harmonia": {
            "tonalidade": {"valor": "F Maior", "confianca": "alta", "score": 0.93},
            "confianca_acordes": {"valor": 35, "confianca": "alta", "score": 0.76},
            "ritmo_harmonico": {"duracao_media_acorde_s": 4.37},
            "distribuicao_acordes": [
                {"acorde": "F", "grau_romano": "I", "participacao_pct": 63.5},
                {"acorde": "C", "grau_romano": "V", "participacao_pct": 15.5},
                {"acorde": "C7", "grau_romano": "V7", "participacao_pct": 12.3},
                {"acorde": "A#", "grau_romano": "IV", "participacao_pct": 8.7},
            ],
            "progressoes_frequentes": {
                "tetracordes": [
                    {"progressao": "F → C → F → A# (I → V → I → IV)", "ocorrencias": 7}
                ]
            },
        },
        "melodia": {
            "perfil_melodico": {
                "graus_conjuntos_pct": 56.1,
                "saltos_grandes_5_mais_st_pct": 29.4,
            },
            "extensao_vocal": {
                "valor": {"regiao_p5_p95": "C3 a A4"},
                "confianca": "baixa",
                "score": 0.45,
            },
        },
        "timbre": {
            "timbre_global": {"centroide_espectral_media_hz": 1915.3},
        },
        "estrutura": {
            "climax": {"pico_dinamico_5s": {"inicio_s": 140.5, "fim_s": 145.5, "rms_relativo_db": 2.28}},
            "encerramento": {"decadencia_final_5s": {"inicio_s": 150.5, "fim_s": 153.5, "rms_relativo_db": -2.87}},
        },
    }


def test_join_tags_limit_never_truncates_words() -> None:
    tags = ["76 BPM", "F Major", "solemn march feel", "clear syllabic vocal", "pipe organ"]
    joined = _join_tags_limit(tags, max_len=35)
    assert len(joined) <= 35
    assert not joined.endswith("...")
    assert joined == "76 BPM, F Major, solemn march feel"


def test_suno_prompt_limits_and_sanitization() -> None:
    mock = _mock_analysis(
        slug="00-hinario-adventista-550-marchando-para-siao",
        filename="00 - Hinário Adventista 550 - MARCHANDO PARA SIÃO.mp3",
    )
    prompt_data = generate_suno_prompts([mock])
    formatted = format_prompt_txt(prompt_data, max_chars=3000)

    # Limites rígidos do Suno
    style_main = str(prompt_data["prompt_estilo_suno_principal"])
    assert 0 < len(style_main) <= 200
    assert not style_main.endswith("...")
    assert len(formatted) <= 3000

    # Todas as 7 direções criativas dentro do limite
    direcoes = prompt_data["direcoes_criativas"]
    assert isinstance(direcoes, dict)
    assert set(direcoes.keys()) == set(DIRECOES_DISPONIVEIS)
    for info in direcoes.values():
        assert 0 < len(info["suno_style_en"]) <= 200

    # Sanitização: nenhuma menção ao título, hinário ou número da faixa
    lowered = formatted.lower()
    for termo_proibido in ("marchando", "siao", "sião", "hinario", "hinário", "adventista", "550"):
        assert termo_proibido not in lowered


def test_suno_prompt_multi_reference_respects_3000_chars() -> None:
    m1 = _mock_analysis("autor-famoso-cancao-1", "Autor Famoso - Canção 1.mp3")
    m2 = _mock_analysis("banda-protegida-cancao-2", "Banda Protegida - Canção 2.mp3")
    prompt_data = generate_suno_prompts([m1, m2])
    formatted = format_prompt_txt(prompt_data, max_chars=3000)

    assert len(formatted) <= 3000
    lowered = formatted.lower()
    for termo in ("autor-famoso", "cancao-1", "banda-protegida", "cancao-2"):
        assert termo not in lowered
