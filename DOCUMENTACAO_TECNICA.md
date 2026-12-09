# Documentação Técnica — Sistema de Análise Melódica (`music-ai`)

Este documento explica tecnicamente a arquitetura, os algoritmos de processamento de sinal e cada função do código gerado neste projeto.

---

## 1. Visão Geral da Arquitetura

O projeto utiliza Python **3.14** (em `.venv`) com o repositório local do **librosa** instalado em modo editável (`librosa-repo`).

Fluxo de dados:

```text
01. musica-modelo/          analisar_melodias.py           02. analises/
┌──────────────────┐       ┌─────────────────────┐       ┌──────────────────┐
│ .mp3, .wav, ...  │ ────► │ Pipeline de Áudio   │ ────► │ <nome>.md        │
│                  │       │ (librosa + scipy +  │       │ <nome>.json      │
│                  │       │  numpy + matplotlib)│       │ <nome>.png       │
└──────────────────┘       └─────────────────────┘       └──────────────────┘
```

### Arquivos do projeto
* `analisar_melodias.py`: script principal de extração melódica, harmônica, rítmica e geração de relatórios.
* `teste_librosa.py`: script mínimo de validação do ambiente (gera um tom puro de 440 Hz e extrai espectrograma Mel, MFCCs e cromagrama).

---

## 2. Explicação Detalhada de `analisar_melodias.py`

### 2.1. Configurações e Constantes Globais
* `AUDIO_EXTS`: conjunto de extensões aceitas (`{".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}`).
* `PASTA_ENTRADA` (`01. musica-modelo`) e `PASTA_SAIDA` (`02. analises`): objetos `pathlib.Path` que definem entrada e saída.
* `KRUMHANSL_MAJOR` e `KRUMHANSL_MINOR`: vetores de 12 posições com os pesos cognitivos de estabilidade tonal (perfis de *Krumhansl-Schmuckler*) para as 12 classes de altura (`C, C#, D, ..., B`).
* `NOTAS_CROMATICAS`: lista com os nomes das 12 notas da escala cromática.

---

### 2.2. `estimar_tonalidade(chroma_mean)`
**Objetivo:** identificar a tonalidade e o modo (Maior ou Menor) mais prováveis da faixa.

**Como funciona:**
1. Recebe `chroma_mean`, um vetor de 12 posições com a energia média de cada nota ao longo da música.
2. Para cada um dos 12 deslocamentos possíveis (`shift` de `0` a `11`, correspondendo às 12 tônicas):
   * Rotaciona (`np.roll`) o perfil `KRUMHANSL_MAJOR` e calcula a correlação de Pearson (`np.corrcoef`) com `chroma_mean`.
   * Faz o mesmo para `KRUMHANSL_MINOR`.
3. Seleciona a combinação `(nota, modo)` com maior correlação (valor entre `-1` e `1`).

---

### 2.3. `extrair_eventos_melodicos(f0, voiced_flag, times, bpm, min_duracao_s=0.10)`
**Objetivo:** converter a curva contínua de frequência fundamental $f_0$ (frame a frame) em uma lista discreta e limpa de **eventos de notas musicais**.

**Etapas internas:**
1. **Conversão para MIDI:** `librosa.hz_to_midi(f0)` transforma frequências em Hz na escala MIDI contínua (onde cada unidade equivale a 1 semitom; por exemplo, `60 = C4`, `69 = A4`).
2. **Máscara de voz (`valido_mask`):** combina `voiced_flag` (decisão booleana do modelo HMM/Viterbi do `pYIN`) com `np.isfinite(midi_raw)` para descartar silêncios e trechos não tonais.
3. **Suavização temporal (`median_filter`):** arredonda os valores MIDI válidos para inteiros e aplica um filtro de mediana de janela `size=5` (`scipy.ndimage.median_filter`). Isso elimina oscilações curtas de 1–2 frames (como vibratos rápidos ou ruídos de ataque) sem distorcer as mudanças reais de nota.
4. **Agrupamento em eventos:** percorre os frames em ordem cronológica; sempre que a nota MIDI muda, fecha o evento anterior (`fechar_evento`) calculando:
   * `inicio_s`, `fim_s` e `duracao_s`.
   * Filtro de duração mínima (`dur < min_duracao_s`, padrão `0.10 s`) para remover micro-artefatos.
   * `duracao_batidas`: conversão da duração em segundos para tempos musicais usando `dur * (bpm / 60.0)`.
   * `nota`: nome legível via `librosa.midi_to_note(..., unicode=False)` (ex.: `A#4`, `C4`).
5. **Cálculo de intervalos (`intervalo_semitons`):** para cada nota a partir da segunda, calcula `midi_atual - midi_anterior`. Os intervalos + durações em tempos representam a estrutura pura da melodia, permitindo recriá-la em qualquer instrumento ou até transpô-la para outra tonalidade.

---

### 2.4. `gerar_grafico(...)`
**Objetivo:** gerar uma visualização `.png` com dois painéis alinhados no eixo do tempo (`sharex=True`):
1. **Painel superior:** contorno melódico $f_0$ em escala logarítmica (`ax[0].set_yscale("log")`), exibindo apenas os frames onde `voiced_flag` é verdadeiro. A escala logarítmica faz com que intervalos musicais iguais tenham a mesma distância visual.
2. **Painel inferior:** cromagrama (`librosa.display.specshow`), mostrando a intensidade relativa das 12 classes de altura (`C` a `B`) ao longo do tempo.

---

### 2.5. `analisar_arquivo(caminho, pasta_saida)`
**Objetivo:** orquestrar todo o pipeline de extração para um único arquivo de áudio.

1. **Carregamento (`librosa.load`):** lê o áudio convertido para mono e reamostrado em `sr=22050` Hz. Calcula a duração total com `librosa.get_duration`.
2. **Separação Harmônico-Percussiva (`librosa.effects.harmonic`):** isola a componente harmônica (`y_harm`, com `margin=2.0`), reduzindo interferência de bateria, palmas ou ataques percussivos na detecção de notas e acordes.
3. **Análise Rítmica:**
   * `librosa.beat.beat_track`: estima o andamento em **BPM** e os frames das batidas.
   * `librosa.onset.onset_detect`: detecta ataques/inícios de eventos sonoros para calcular a densidade rítmica (`ataques/s`).
4. **Análise Harmônica:**
   * `librosa.feature.chroma_cqt`: calcula o cromagrama via *Constant-Q Transform* sobre `y_harm` (`hop_length=512`).
   * Extrai a tonalidade estimada e as 3 notas mais presentes na música (`notas_predominantes`).
5. **Extração Melódica (`librosa.pyin`):**
   * Rastreia a frequência fundamental $f_0$ probabilística na faixa **`C4` até `C6`** (`~261.6 Hz` a `~1046.5 Hz`).
   * **Por que `C4..C6`?** Em gravações polifônicas (voz + acompanhamento), usar um limite inferior mais grave (como `C2`) faz o rastreador monofônico capturar a linha do baixo/órgão. Restringir a `C4..C6` direciona o `pYIN` para a região típica da melodia principal/soprano.
   * Calcula a tessitura (`nota_mais_grave`, `nota_mais_aguda`, `nota_mediana` e extensão em semitons).
6. **Dinâmica e Timbre:**
   * **Faixa dinâmica (`rms_db`):** diferença entre os percentis 95 e 10 da energia RMS em decibéis.
   * **Centroide espectral (`spectral_centroid`):** centro de massa do espectro em Hz (indica o "brilho" médio do som).
7. **Exportação:** grava `<nome>.json`, `<nome>.png` e `<nome>.md` dentro de `02. analises/`.

---

### 2.6. `main()`
Verifica a existência de `01. musica-modelo`, lista os arquivos com extensão em `AUDIO_EXTS` em ordem alfabética, cria `02. analises` se necessário e chama `analisar_arquivo` para cada faixa.

---

## 3. Explicação de `teste_librosa.py`

Script simples de diagnóstico criado para validar o ambiente virtual:
1. Gera 2 segundos de onda senoidal pura em `440 Hz` (`librosa.tone(440, sr=22050, duration=2.0)`).
2. Calcula três matrizes de características padrão para IA musical:
   * `melspectrogram` + `power_to_db`: matriz `(128, 87)` (128 bandas Mel por 87 frames temporais).
   * `mfcc`: matriz `(13, 87)` (13 coeficientes cepstrais por 87 frames).
   * `chroma_stft`: matriz `(12, 87)` (12 classes de notas por 87 frames).
3. Imprime a versão instalada do `librosa` e as dimensões (*shapes*) obtidas.

---

## 4. Guia Rápido de Ajustes no Código

Caso precise adaptar o comportamento para outros estilos musicais:

| O que ajustar | Onde alterar em `analisar_melodias.py` | Efeito |
|---|---|---|
| Faixa de altura da melodia | `fmin` / `fmax` em `librosa.pyin(...)` | Trocar `C4` por `G3` se a voz/melodia for masculina (tenor/barítono). |
| Sensibilidade a notas curtas | `min_duracao_s=0.10` em `extrair_eventos_melodicos` | Diminuir (ex.: `0.06`) captura notas mais rápidas; aumentar (ex.: `0.18`) limpa mais o ruído. |
| Suavização de vibrato | `size=5` em `median_filter(...)` | Valores maiores (`7`, `9`) deixam as notas mais estáveis; `3` preserva ornamentos rápidos. |
