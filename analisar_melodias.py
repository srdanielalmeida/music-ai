"""
Analisador sistemático de melodias com librosa.

Lê todos os arquivos de áudio em '01. musica-modelo' e gera:
- Relatório técnico em Markdown (.md) com ficha musical e sequência de notas/intervalos
- Dados estruturados em JSON (.json)
- Gráfico do contorno melódico e cromagrama (.png)

Os resultados são salvos na pasta '02. analises'.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
PASTA_ENTRADA = Path("01. musica-modelo")
PASTA_SAIDA = Path("02. analises")

# Perfis tonais de Krumhansl-Schmuckler (C, C#, D, ..., B)
KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
NOTAS_CROMATICAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimar_tonalidade(chroma_mean: np.ndarray) -> dict[str, object]:
    """Estima a tonalidade provável por correlação com perfis de Krumhansl-Schmuckler."""
    melhor_corr = -1.0
    melhor_tom = "Indefinido"
    melhor_modo = ""

    for shift in range(12):
        perfil_maj = np.roll(KRUMHANSL_MAJOR, shift)
        corr_maj = float(np.corrcoef(chroma_mean, perfil_maj)[0, 1])
        if corr_maj > melhor_corr:
            melhor_corr = corr_maj
            melhor_tom = f"{NOTAS_CROMATICAS[shift]} Maior"
            melhor_modo = "Maior"

        perfil_min = np.roll(KRUMHANSL_MINOR, shift)
        corr_min = float(np.corrcoef(chroma_mean, perfil_min)[0, 1])
        if corr_min > melhor_corr:
            melhor_corr = corr_min
            melhor_tom = f"{NOTAS_CROMATICAS[shift]} Menor"
            melhor_modo = "Menor"

    return {
        "tonalidade": melhor_tom,
        "modo": melhor_modo,
        "correlacao": round(melhor_corr, 3),
    }


def extrair_eventos_melodicos(
    f0: np.ndarray,
    voiced_flag: np.ndarray,
    times: np.ndarray,
    bpm: float,
    min_duracao_s: float = 0.10,
) -> list[dict[str, object]]:
    """Agrupa frames contíguos da mesma nota MIDI em eventos melódicos limpos."""
    from scipy.ndimage import median_filter

    eventos: list[dict[str, object]] = []
    midi_raw = librosa.hz_to_midi(f0)

    # Suaviza oscilações de 1-2 frames (vibrato/ruído) mantendo apenas notas estáveis
    valido_mask = voiced_flag & np.isfinite(midi_raw)
    midi_int_arr = np.full(len(times), -1, dtype=int)
    if np.any(valido_mask):
        midi_arred = np.round(midi_raw[valido_mask]).astype(int)
        midi_suave = median_filter(midi_arred, size=5, mode="nearest")
        midi_int_arr[valido_mask] = midi_suave

    nota_atual: int | None = None
    inicio_idx = 0

    def fechar_evento(fim_idx: int) -> None:
        if nota_atual is None or fim_idx <= inicio_idx:
            return
        t_ini = float(times[inicio_idx])
        t_fim = float(times[fim_idx])
        dur = t_fim - t_ini
        if dur < min_duracao_s:
            return
        nome = str(librosa.midi_to_note(nota_atual, unicode=False))
        batidas = dur * (bpm / 60.0) if bpm > 0 else 0.0
        eventos.append(
            {
                "inicio_s": round(t_ini, 2),
                "fim_s": round(t_fim, 2),
                "duracao_s": round(dur, 2),
                "duracao_batidas": round(batidas, 2),
                "nota": nome,
                "midi": int(nota_atual),
            }
        )

    for i in range(len(times)):
        midi_int = int(midi_int_arr[i]) if midi_int_arr[i] >= 0 else None

        if midi_int != nota_atual:
            fechar_evento(i)
            nota_atual = midi_int
            inicio_idx = i

    fechar_evento(len(times) - 1)

    # Calcula intervalos em semitons em relação à nota anterior
    for idx, ev in enumerate(eventos):
        if idx == 0:
            ev["intervalo_semitons"] = 0
        else:
            ev["intervalo_semitons"] = int(ev["midi"]) - int(eventos[idx - 1]["midi"])

    return eventos


def gerar_grafico(
    caminho_png: Path,
    titulo: str,
    times: np.ndarray,
    f0: np.ndarray,
    voiced_flag: np.ndarray,
    chroma: np.ndarray,
    sr: int,
    hop_length: int,
) -> None:
    """Salva gráfico com contorno melódico (f0) e cromagrama."""
    fig, ax = plt.subplots(nrows=2, figsize=(13, 7), sharex=True)

    f0_visivel = np.where(voiced_flag, f0, np.nan)
    ax[0].plot(times, f0_visivel, color="#1f77b4", linewidth=1.6, label="Melodia (f0)")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Frequência (Hz)")
    ax[0].set_title(f"Contorno Melódico — {titulo}")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(loc="upper right")

    img = librosa.display.specshow(
        chroma,
        y_axis="chroma",
        x_axis="time",
        sr=sr,
        hop_length=hop_length,
        ax=ax[1],
    )
    ax[1].set_title("Cromagrama (distribuição das 12 notas ao longo do tempo)")
    fig.colorbar(img, ax=ax[1])

    plt.tight_layout()
    fig.savefig(caminho_png, dpi=150)
    plt.close(fig)


def analisar_arquivo(caminho: Path, pasta_saida: Path) -> dict[str, object]:
    """Executa análise completa de um arquivo de áudio."""
    print(f"\nAnalisando: {caminho.name} ...")
    y, sr = librosa.load(caminho, sr=22050, mono=True)
    duracao = float(librosa.get_duration(y=y, sr=sr))

    # Separa camada harmônica para reduzir interferência percussiva
    y_harm = librosa.effects.harmonic(y, margin=2.0)

    # Ritmo e andamento
    tempo_arr, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo_arr)[0])
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    densidade_onsets = float(len(onsets) / duracao) if duracao > 0 else 0.0

    # Harmonia e tonalidade
    hop_length = 512
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length)
    chroma_mean = np.mean(chroma, axis=1)
    tonalidade_info = estimar_tonalidade(chroma_mean)

    top3_idx = np.argsort(chroma_mean)[::-1][:3]
    notas_predominantes = [NOTAS_CROMATICAS[int(i)] for i in top3_idx]

    # Melodia (f0 via pYIN na faixa da melodia principal/soprano: C4 a C6, evitando o baixo)
    f0, voiced_flag, _ = librosa.pyin(
        y_harm,
        fmin=float(librosa.note_to_hz("C4")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    eventos = extrair_eventos_melodicos(f0, voiced_flag, times, bpm)

    if eventos:
        midis = [int(e["midi"]) for e in eventos]
        midi_min, midi_max = min(midis), max(midis)
        midi_med = int(np.round(np.median(midis)))
        nota_min = str(librosa.midi_to_note(midi_min, unicode=False))
        nota_max = str(librosa.midi_to_note(midi_max, unicode=False))
        nota_med = str(librosa.midi_to_note(midi_med, unicode=False))
        tessitura_semitons = midi_max - midi_min
    else:
        nota_min = nota_max = nota_med = "N/A"
        tessitura_semitons = 0

    # Dinâmica e timbre (apenas para referência técnica)
    rms = librosa.feature.rms(y=y)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    faixa_dinamica_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))
    centroide = float(np.mean(librosa.feature.spectral_centroid(y=y_harm, sr=sr)))

    resultado = {
        "arquivo": caminho.name,
        "duracao_s": round(duracao, 2),
        "bpm_estimado": round(bpm, 1),
        "batidas_detectadas": int(len(beat_frames)),
        "densidade_ataques_por_s": round(densidade_onsets, 2),
        "tonalidade_estimada": tonalidade_info,
        "notas_predominantes": notas_predominantes,
        "melodia": {
            "nota_mais_grave": nota_min,
            "nota_mais_aguda": nota_max,
            "nota_mediana": nota_med,
            "tessitura_semitons": tessitura_semitons,
            "total_eventos_notas": len(eventos),
            "eventos": eventos,
        },
        "timbre_e_dinamica": {
            "faixa_dinamica_db": round(faixa_dinamica_db, 1),
            "centroide_espectral_hz": round(centroide, 1),
        },
    }

    stem = caminho.stem
    caminho_json = pasta_saida / f"{stem}.json"
    caminho_md = pasta_saida / f"{stem}.md"
    caminho_png = pasta_saida / f"{stem}.png"

    caminho_json.write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    gerar_grafico(
        caminho_png, stem, times, f0, voiced_flag, chroma, sr, hop_length
    )

    # Gera relatório Markdown focado em descrever a melodia para recriação
    sequencia_compacta = " → ".join(
        f"{e['nota']} ({e['duracao_batidas']}t)" for e in eventos[:40]
    )
    linhas_tabela = "\n".join(
        f"| {i + 1} | {e['inicio_s']:.2f}s | {e['duracao_s']:.2f}s | {e['duracao_batidas']:.2f} | **{e['nota']}** | {e['midi']} | {e['intervalo_semitons']:+d} |"
        for i, e in enumerate(eventos)
    )

    md_texto = f"""# Análise Melódica: {caminho.name}

> **Nota técnica:** Em faixas com voz e acompanhamento, o algoritmo `pYIN` rastreia a frequência fundamental predominante após separação harmônica (`HPSS`). Use a sequência de notas e intervalos abaixo como guia estrutural da melodia para recriá-la com outros instrumentos.

## 1. Ficha Técnica da Melodia

| Parâmetro | Valor |
|---|---|
| **Duração** | {resultado['duracao_s']} s |
| **Andamento (BPM)** | {resultado['bpm_estimado']} BPM |
| **Tonalidade estimada** | {tonalidade_info['tonalidade']} (correlação: {tonalidade_info['correlacao']}) |
| **Notas predominantes (croma)** | {', '.join(notas_predominantes)} |
| **Tessitura melódica** | {nota_min} até {nota_max} ({tessitura_semitons} semitons) |
| **Nota central (mediana)** | {nota_med} |
| **Densidade rítmica** | {resultado['densidade_ataques_por_s']} ataques/s |
| **Faixa dinâmica (RMS)** | {resultado['timbre_e_dinamica']['faixa_dinamica_db']} dB |
| **Brilho médio (centroide)** | {resultado['timbre_e_dinamica']['centroide_espectral_hz']} Hz |

## 2. Primeiros 40 Eventos Melódicos (Nota + Duração em Tempos)

```text
{sequencia_compacta}
```

## 3. Gráfico de Contorno Melódico e Cromagrama

![Contorno Melódico]({caminho_png.name})

## 4. Tabela Completa de Eventos Melódicos ({len(eventos)} notas detectadas)

| # | Início | Duração (s) | Tempos (no BPM) | Nota | MIDI | Intervalo (semitons) |
|---:|---:|---:|---:|:---:|---:|---:|
{linhas_tabela}
"""
    caminho_md.write_text(md_texto, encoding="utf-8")

    print(f"  -> BPM: {resultado['bpm_estimado']} | Tom: {tonalidade_info['tonalidade']} | Tessitura: {nota_min}..{nota_max}")
    print(f"  -> Salvo em: {caminho_md}")
    return resultado


def main() -> None:
    if not PASTA_ENTRADA.exists():
        print(f"Pasta de entrada não encontrada: {PASTA_ENTRADA.resolve()}")
        return

    arquivos = sorted(
        p for p in PASTA_ENTRADA.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not arquivos:
        print(f"Nenhum áudio encontrado em {PASTA_ENTRADA.resolve()}")
        return

    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    for arq in arquivos:
        analisar_arquivo(arq, PASTA_SAIDA)


if __name__ == "__main__":
    main()
