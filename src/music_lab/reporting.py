"""Geração de relatórios individuais/comparativos, CSV, gráficos PNG e MIDI opcional."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .suno_prompt import format_prompt_txt


def build_reliability_diagnostic(analise_v2: dict[str, object]) -> dict[str, object]:
    """Consolida métricas de confiança, divergências, limitações e telemetria de hardware."""
    sep = analise_v2.get("separacao", {})
    ritmo = analise_v2.get("ritmo", {})
    harm = analise_v2.get("harmonia", {})
    mel = analise_v2.get("melodia", {})
    timb = analise_v2.get("timbre", {})
    est = analise_v2.get("estrutura", {})

    candidatas: list[tuple[str, str, dict[str, object]]] = [
        ("separacao", "reconstrucao_stems", sep.get("validacao_stems", {}).get("avaliacao", {})),
        ("separacao", "avaliacao_stem_vocal", sep.get("avaliacao_stem_vocal", {})),
        ("ritmo", "bpm_percebido", ritmo.get("bpm_percebido", {})),
        ("ritmo", "compasso", ritmo.get("compasso", {})),
        ("ritmo", "sensacao_ritmica", ritmo.get("sensacao_ritmica", {})),
        ("harmonia", "tonalidade", harm.get("tonalidade", {})),
        ("harmonia", "analise_baixo", harm.get("analise_baixo", {})),
        ("harmonia", "confianca_acordes", harm.get("confianca_acordes", {})),
        ("melodia", "extensao_vocal", mel.get("extensao_vocal", {})),
        ("melodia", "concordancia_algoritmos", mel.get("concordancia_algoritmos", {})),
        ("timbre", "arranjo_e_instrumentacao", timb.get("arranjo_e_instrumentacao", {})),
        ("estrutura", "confianca_estrutura", est.get("confianca_estrutura", {})),
    ]

    metricas_auditadas: list[dict[str, object]] = []
    contagem = Counter({"alta": 0, "media": 0, "baixa": 0})
    todas_divergencias: list[str] = []
    todas_limitacoes: list[str] = []

    for mod, nome, m in candidatas:
        if not isinstance(m, dict) or not m:
            continue
        conf = str(m.get("confianca", "baixa"))
        contagem[conf] += 1
        divs = list(m.get("divergencias", []) or [])
        obs = list(m.get("observacoes", []) or [])
        for d in divs:
            todas_divergencias.append(f"[{mod}.{nome}] {d}")
        if conf == "baixa":
            todas_limitacoes.append(
                f"[{mod}.{nome}] Confiança baixa (score={m.get('score')}): "
                + (divs[0] if divs else (obs[0] if obs else "dados insuficientes"))
            )
        metricas_auditadas.append(
            {
                "modulo": mod,
                "metrica": nome,
                "valor": m.get("valor"),
                "metodo": m.get("metodo"),
                "confianca": conf,
                "score": m.get("score"),
                "divergencias": divs,
                "observacoes": obs,
            }
        )

    telemetrias: list[dict[str, object]] = []
    for bloco in (sep, ritmo, harm, timb, est):
        if isinstance(bloco.get("telemetria"), dict):
            telemetrias.append(bloco["telemetria"])
    if isinstance(mel.get("telemetria"), list):
        telemetrias.extend(mel["telemetria"])

    scores_validos = [float(m["score"]) for m in metricas_auditadas if m.get("score") is not None]
    score_geral = round(float(np.mean(scores_validos)), 3) if scores_validos else 0.0

    return {
        "arquivo": analise_v2.get("metadados", {}).get("arquivo_nome"),
        "versao_algoritmo": analise_v2.get("versao_algoritmo"),
        "data_execucao_utc": analise_v2.get("data_execucao_utc"),
        "resumo_confianca": {
            "score_medio_global": score_geral,
            "contagem_por_nivel": dict(contagem),
            "total_metricas_auditadas": len(metricas_auditadas),
        },
        "metricas_auditadas": metricas_auditadas,
        "divergencias_ativas": todas_divergencias,
        "limitacoes_identificadas": todas_limitacoes,
        "telemetria_etapas": telemetrias,
        "uso_disco_stems": sep.get("uso_disco", {}),
    }


def export_chords_csv(acordes: list[dict[str, object]], csv_path: Path) -> None:
    """Exporta a sequência cronológica de acordes para CSV UTF-8."""
    fields = [
        "inicio_s",
        "fim_s",
        "duracao_s",
        "acorde",
        "grau_romano",
        "baixo_provavel",
        "score_similaridade",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for item in acordes:
            writer.writerow({k: item.get(k, "") for k in fields})


def export_melody_midi(
    eventos: list[dict[str, object]], bpm: float, midi_path: Path
) -> None:
    """Exporta eventos melódicos para MIDI (somente quando autorizado nos metadados)."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    bpm_safe = max(30.0, min(240.0, float(bpm or 80.0)))
    tempo_us = mido.bpm2tempo(bpm_safe)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))

    last_tick = 0
    for ev in eventos:
        t_ini = float(ev.get("inicio_s", 0.0))
        t_fim = float(ev.get("fim_s", t_ini + 0.2))
        note = int(ev.get("midi", 60))
        note = max(0, min(127, note))

        start_tick = max(last_tick, int(round(mido.second2tick(t_ini, mid.ticks_per_beat, tempo_us))))
        end_tick = max(start_tick + 24, int(round(mido.second2tick(t_fim, mid.ticks_per_beat, tempo_us))))

        track.append(mido.Message("note_on", note=note, velocity=80, time=start_tick - last_tick))
        track.append(mido.Message("note_off", note=note, velocity=0, time=end_tick - start_tick))
        last_tick = end_tick

    mid.save(str(midi_path))


def generate_analysis_plot(analise_v2: dict[str, object], png_path: Path) -> None:
    """Gera painel visual 3-em-1: dinâmica/seções, stems/acordes e linha temporal harmônica."""
    fig, axes = plt.subplots(nrows=3, figsize=(13, 10), gridspec_kw={"height_ratios": [1.2, 1.0, 1.0]})

    # --- Painel 1: Curva dinâmica + fronteiras estruturais + clímax/encerramento ---
    ax0 = axes[0]
    curva = analise_v2.get("timbre", {}).get("curva_dinamica_5s", [])
    if curva:
        xs = [0.5 * (float(w["inicio_s"]) + float(w["fim_s"])) for w in curva]
        ys = [float(w["rms_relativo_db"]) for w in curva]
        ax0.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.8, color="#1f77b4", label="RMS relativo (dB)")
        ax0.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)

    est = analise_v2.get("estrutura", {})
    for fr in est.get("fronteiras", []):
        t_fr = float(fr["tempo_s"])
        ax0.axvline(t_fr, color="#d62728", linestyle="--", alpha=0.75, linewidth=1.2)
        ax0.text(t_fr + 0.6, ax0.get_ylim()[1] * 0.85 if curva else 1.0, f"{t_fr:.1f}s", color="#d62728", fontsize=8)

    pico = est.get("climax", {}).get("pico_dinamico_5s")
    if pico:
        ax0.axvspan(float(pico["inicio_s"]), float(pico["fim_s"]), color="#ff7f0e", alpha=0.25, label="Clímax dinâmico")
    dec = est.get("encerramento", {}).get("decadencia_final_5s")
    if dec:
        ax0.axvspan(float(dec["inicio_s"]), float(dec["fim_s"]), color="#7f7f7f", alpha=0.20, label="Decadência final")

    ax0.set_title(f"Evolução Dinâmica e Fronteiras Estruturais — {analise_v2.get('metadados', {}).get('arquivo_nome', '')}")
    ax0.set_ylabel("RMS rel. (dB)")
    ax0.set_xlabel("Tempo (s)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="lower left", fontsize=8)

    # --- Painel 2: Energia por stem & Distribuição de acordes ---
    ax1 = axes[1]
    energias = analise_v2.get("separacao", {}).get("energias_percentuais", {})
    dist_ac = analise_v2.get("harmonia", {}).get("distribuicao_acordes", [])[:6]
    labels = [f"Stem: {k}" for k in energias.keys()] + [f"Acorde: {d['acorde']} ({d['grau_romano']})" for d in dist_ac]
    vals = [float(v) for v in energias.values()] + [float(d["participacao_pct"]) for d in dist_ac]
    colors = ["#2ca02c"] * len(energias) + ["#4c78a8"] * len(dist_ac)
    if labels:
        y_pos = np.arange(len(labels))
        ax1.barh(y_pos, vals, color=colors, alpha=0.85)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.invert_yaxis()
    ax1.set_xlabel("Participação (%)")
    ax1.set_title("Distribuição de Energia por Stem (verde) e Participação Harmônica (azul)")
    ax1.grid(True, axis="x", alpha=0.3)

    # --- Painel 3: Linha temporal de acordes ---
    ax2 = axes[2]
    acordes = analise_v2.get("harmonia", {}).get("acordes_cronologicos", [])
    palette = {}
    cmap = plt.get_cmap("tab10")
    for idx, ac in enumerate(acordes):
        nome = str(ac.get("acorde", "N"))
        if nome not in palette:
            palette[nome] = cmap(len(palette) % 10)
        t0 = float(ac["inicio_s"])
        dur = max(0.1, float(ac["duracao_s"]))
        ax2.broken_barh([(t0, dur)], (0.15, 0.7), facecolors=palette[nome], edgecolors="white", linewidth=0.8)
        if dur >= 2.2:
            ax2.text(t0 + dur / 2.0, 0.5, f"{nome}\n({ac.get('grau_romano', '')})", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.set_xlabel("Tempo (s)")
    ax2.set_title("Linha Temporal de Acordes e Graus Romanos (sincronizada ao pulso)")
    ax2.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def generate_individual_markdown(
    analise_v2: dict[str, object],
    diag: dict[str, object],
    prompt_data: dict[str, object] | None = None,
) -> str:
    """Gera relatório técnico e musical completo em Markdown (Português do Brasil)."""
    meta = analise_v2.get("metadados", {})
    rights = meta.get("direitos_e_transcricao", {})
    prep = analise_v2.get("preprocess", {})
    sep = analise_v2.get("separacao", {})
    ritmo = analise_v2.get("ritmo", {})
    harm = analise_v2.get("harmonia", {})
    mel = analise_v2.get("melodia", {})
    timb = analise_v2.get("timbre", {})
    est = analise_v2.get("estrutura", {})
    comp_v1 = analise_v2.get("comparacao_v1_vs_v2")

    bpm_m = ritmo.get("bpm_percebido", {})
    comp_m = ritmo.get("compasso", {})
    sens_m = ritmo.get("sensacao_ritmica", {})
    tom_m = harm.get("tonalidade", {})
    baixo_m = harm.get("analise_baixo", {})
    arr_m = timb.get("arranjo_e_instrumentacao", {})
    ext_m = mel.get("extensao_vocal", {})
    perfil_m = mel.get("perfil_melodico", {})

    # Tabelas formatadas
    linhas_conf = "\n".join(
        f"| `{m['modulo']}.{m['metrica']}` | `{m['confianca']}` ({m['score']}) | {m['metodo']} | "
        + (m["divergencias"][0] if m["divergencias"] else (m["observacoes"][0] if m["observacoes"] else "—"))
        + " |"
        for m in diag.get("metricas_auditadas", [])
    )

    linhas_ac = "\n".join(
        f"| **{d['acorde']}** | `{d['grau_romano']}` | {d['duracao_total_s']} s | {d['participacao_pct']}% |"
        for d in harm.get("distribuicao_acordes", [])
    )

    progs_4 = "\n".join(
        f"- `{p['progressao']}` ({p['ocorrencias']}×)"
        for p in harm.get("progressoes_frequentes", {}).get("tetracordes", [])
    ) or "- Sem progressões recorrentes de 4 acordes detectadas."

    linhas_sec = "\n".join(
        f"| {s['indice']} | **{s['rotulo']}** | {s['inicio_s']}s – {s['fim_s']}s | {s['duracao_s']} s | "
        f"{s['energia_media_db']:+.2f} dB | {s['nivel_intensidade']} | {s['justificativa']} |"
        for s in est.get("secoes", [])
    )

    linhas_v1_v2 = ""
    if comp_v1 and comp_v1.get("comparacao_direta"):
        rows = "\n".join(
            f"| **{r['dimensao']}** | {r['v1']} | {r['v2']} | {r['melhoria_objetiva']} |"
            for r in comp_v1["comparacao_direta"]
        )
        linhas_v1_v2 = f"""
## 5. Comparação Objetiva: v1 vs. v2

| Dimensão | Versão 1 (`analisar_melodias.py`) | Versão 2 (Modular) | Avanço Objetivo |
|---|---|---|---|
{rows}
"""

    linhas_tel = "\n".join(
        f"| `{t['etapa']}` | {t['dispositivo']} | {t['duracao_s']} s | "
        f"{t['ram_rss_antes_mb']} → {t['ram_rss_depois_mb']} MB | {t['ram_sistema_livre_mb']} MB | "
        f"{t['vram_pico_reservada_mb']} MB | {'Sim' if t.get('fallback_acionado') else 'Não'} |"
        for t in diag.get("telemetria_etapas", [])
    )

    limitacoes = "\n".join(f"- {l}" for l in diag.get("limitacoes_identificadas", [])) or "- Nenhuma limitação crítica de baixa confiança registrada."
    divergencias = "\n".join(f"- {d}" for d in diag.get("divergencias_ativas", [])) or "- Sem divergências relevantes entre estimadores."

    climax_p = est.get("climax", {}).get("pico_dinamico_5s") or {}
    enc_p = est.get("encerramento", {}).get("decadencia_final_5s") or {}

    prompt_preview = ""
    if prompt_data:
        prompt_preview = f"""
## 6. Direção Criativa e Prompt Suno (Composição Original)

* **Prompt principal (EN):** `{prompt_data.get('prompt_estilo_suno_principal')}`
* **Descrição completa:** {prompt_data.get('descricao_musical_completa')}
* Arquivo completo com 7 variações de arranjo salvo em `prompt_suno.txt`.
"""

    return f"""# Análise Musical v2: {meta.get('arquivo_nome')}

* **Versão do algoritmo:** `{analise_v2.get('versao_algoritmo')}`
* **Execução (UTC):** `{analise_v2.get('data_execucao_utc')}`
* **Duração:** `{prep.get('duracao_ativa_s')} s` ativos (de `{prep.get('duracao_total_s')} s` totais; `{prep.get('inicio_ativo_s')}s – {prep.get('fim_ativo_s')}s`)
* **Direitos / Transcrição:** status=`{rights.get('status')}`, transcrição detalhada=`{rights.get('autorizar_transcricao_detalhada')}`, MIDI=`{rights.get('autorizar_midi')}`

---

## 1. Resumo Musical para Composição

* **Ritmo e Andamento:** Pulso principal estimado em **{bpm_m.get('valor')} BPM** (candidato bruto do `beat_track`: `{ritmo.get('bpm_bruto_beat_track')} BPM`; sensação `{sens_m.get('valor')}`). Compasso sugerido `{comp_m.get('valor')}` com confiança `{comp_m.get('confianca')}` (`{comp_m.get('score')}` — não conclusivo sozinho).
* **Harmonia e Baixo:** Tonalidade **{tom_m.get('valor')}** (confiança `{tom_m.get('confianca')}`, `{tom_m.get('score')}`). Baixo (< 250 Hz) concentrado nas fundamentais `{', '.join(baixo_m.get('valor', {}).get('notas_graves_predominantes', []))}`.
* **Melodia e Voz:** Avaliação do stem vocal: `{sep.get('avaliacao_stem_vocal', {}).get('valor')}`. Região `p5–p95` estimada em `{ext_m.get('valor', {}).get('regiao_p5_p95')}` (confiança `{ext_m.get('confianca')}`, `{ext_m.get('score')}`), caráter `{perfil_m.get('carater_contorno')}`. {mel.get('observacao_direitos')}
* **Instrumentação e Arranjo:** Condução `{arr_m.get('valor', {}).get('conducao_melodica')}`; sustentação `{arr_m.get('valor', {}).get('sustentacao_harmonica')}`; base rítmica `{arr_m.get('valor', {}).get('base_ritmica')}`.
* **Estrutura e Dinâmica:** Forma neutra `{est.get('forma_estimada')}` (`{len(est.get('secoes', []))} seções`). Clímax dinâmico entre `{climax_p.get('inicio_s')}s–{climax_p.get('fim_s')}s` (`{climax_p.get('rms_relativo_db')} dB`) e decadência final em `{enc_p.get('inicio_s')}s–{enc_p.get('fim_s')}s` (`{enc_p.get('rms_relativo_db')} dB`).

---

## 2. Diagnóstico de Confiabilidade e Evidências

Score médio global de confiabilidade: **`{diag['resumo_confianca']['score_medio_global']}`** (Alta: `{diag['resumo_confianca']['contagem_por_nivel'].get('alta', 0)}`, Média: `{diag['resumo_confianca']['contagem_por_nivel'].get('media', 0)}`, Baixa: `{diag['resumo_confianca']['contagem_por_nivel'].get('baixa', 0)}`).

| Métrica | Confiança (Score) | Método | Evidência / Observação principal |
|---|---|---|---|
{linhas_conf}

### Divergências registradas
{divergencias}

### Limitações identificadas
{limitacoes}

---

## 3. Harmonia, Acordes e Progressões

* Tabela cronológica completa exportada em `acordes.csv` (`{len(harm.get('acordes_cronologicos', []))} segmentos`, duração média `{harm.get('ritmo_harmonico', {}).get('duracao_media_acorde_s')} s`).

| Acorde | Grau Romano | Duração Total | Participação |
|---|---|---:|---:|
{linhas_ac}

### Progressões recorrentes (4 acordes)
{progs_4}

---

## 4. Estrutura, Dinâmica e Visualização

![Análise v2](analise_v2.png)

| # | Rótulo | Intervalo | Duração | Energia Média | Intensidade | Justificativa |
|---:|:---:|---|---:|---:|:---:|---|
{linhas_sec}
{linhas_v1_v2}
{prompt_preview}
---

## 7. Telemetria de Hardware (RAM, VRAM e Disco)

* Stems em disco: `{sep.get('uso_disco', {}).get('stems_total_mb')} MB` | Disco livre: `{sep.get('uso_disco', {}).get('disco_livre_gb')} GB`

| Etapa | Dispositivo | Duração | RAM RSS | RAM Livre Sist. | VRAM Reservada | Fallback |
|---|---|---:|---:|---:|---:|:---:|
{linhas_tel}
"""


def save_individual_outputs(
    track_dir: Path,
    analise_v2: dict[str, object],
    prompt_data: dict[str, object],
) -> dict[str, str]:
    """Salva todos os entregáveis individuais da v2 na pasta da música."""
    track_dir.mkdir(parents=True, exist_ok=True)
    diag = build_reliability_diagnostic(analise_v2)

    p_json = track_dir / "analise_v2.json"
    p_diag = track_dir / "diagnostico_confiabilidade.json"
    p_csv = track_dir / "acordes.csv"
    p_png = track_dir / "analise_v2.png"
    p_md = track_dir / "analise_v2.md"
    p_prompt = track_dir / "prompt_suno.txt"

    p_json.write_text(json.dumps(analise_v2, indent=2, ensure_ascii=False), encoding="utf-8")
    p_diag.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    export_chords_csv(analise_v2.get("harmonia", {}).get("acordes_cronologicos", []), p_csv)
    generate_analysis_plot(analise_v2, p_png)
    p_prompt.write_text(format_prompt_txt(prompt_data), encoding="utf-8")
    p_md.write_text(generate_individual_markdown(analise_v2, diag, prompt_data), encoding="utf-8")

    gerados = {
        "analise_v2.json": str(p_json),
        "diagnostico_confiabilidade.json": str(p_diag),
        "acordes.csv": str(p_csv),
        "analise_v2.png": str(p_png),
        "analise_v2.md": str(p_md),
        "prompt_suno.txt": str(p_prompt),
    }

    rights = analise_v2.get("metadados", {}).get("direitos_e_transcricao", {})
    eventos = analise_v2.get("melodia", {}).get("eventos_melodicos")
    if bool(rights.get("autorizar_midi", False)) and eventos:
        p_midi = track_dir / "melodia.mid"
        bpm = float(analise_v2.get("ritmo", {}).get("bpm_percebido", {}).get("valor", 80.0))
        export_melody_midi(eventos, bpm, p_midi)
        gerados["melodia.mid"] = str(p_midi)

    return gerados


def save_comparative_report(comp_data: dict[str, object], out_dir: Path) -> dict[str, str]:
    """Salva o relatório comparativo multi-referência em JSON e Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p_json = out_dir / "comparacao_referencias.json"
    p_md = out_dir / "comparacao_referencias.md"
    p_json.write_text(json.dumps(comp_data, indent=2, ensure_ascii=False), encoding="utf-8")

    if comp_data.get("status") != "comparacao_concluida":
        md = f"""# Comparação Multi-Referência

**Status:** `{comp_data.get('status')}`
**Total de referências:** {comp_data.get('total_referencias', 0)}

{comp_data.get('observacao', '')}
"""
    else:
        slugs = comp_data.get("slugs", [])
        mat = comp_data.get("matriz_similaridade", [])
        header = "| Faixa | " + " | ".join(slugs) + " |"
        sep_line = "|---|" + "|".join(["---:"] * len(slugs)) + "|"
        rows = "\n".join(
            f"| **{slugs[i]}** | " + " | ".join(f"{mat[i][j]:.3f}" for j in range(len(slugs))) + " |"
            for i in range(len(slugs))
        )
        rec_txt = "\n".join(f"- {r}" for r in comp_data.get("caracteristicas_recorrentes_no_conjunto", [])) or "- Sem padrões recorrentes fortes."
        ind_txt = "\n".join(
            f"- **{item['slug']}:** {'; '.join(item['tracos_distintivos'])}"
            for item in comp_data.get("caracteristicas_individuais_marcantes", [])
        )
        pares_txt = "\n".join(
            f"### {p['faixa_a']} ↔ {p['faixa_b']} (similaridade global: `{p['similaridade_global']}`)\n"
            f"- **Semelhanças:** {', '.join(p['semelhancas']) or 'Nenhuma destacada'}\n"
            f"- **Diferenças:** {', '.join(p['diferencas']) or 'Nenhuma destacada'}\n"
            f"- **Ignoradas por baixa confiança:** {', '.join(p['metricas_ignoradas_baixa_confianca']) or 'Nenhuma'}"
            for p in comp_data.get("pares_comparados", [])
        )
        md = f"""# Comparação Multi-Referência ({comp_data.get('total_referencias')} músicas)

Limiar mínimo de confiança aplicado: `{comp_data.get('limiar_confianca')}`

## 1. Matriz de Similaridade Contextual

{header}
{sep_line}
{rows}

## 2. Agrupamentos por Afinidade (>= 0,72)
{chr(10).join(f"- Grupo {idx + 1}: {', '.join(g)}" for idx, g in enumerate(comp_data.get('grupos_afinidade', [])))}

## 3. Características Recorrentes no Conjunto
{rec_txt}

## 4. Características Individuais Marcantes
{ind_txt}

## 5. Detalhamento por Par
{pares_txt}
"""
    p_md.write_text(md, encoding="utf-8")
    return {"comparacao_referencias.json": str(p_json), "comparacao_referencias.md": str(p_md)}
