# Music-AI — Laboratório Local de Análise e Criação Musical

Template reutilizável em Python para analisar músicas de referência localmente, extrair fundamentos musicais com avaliação explícita de confiabilidade, comparar múltiplas referências e gerar prompts técnicos anônimos (sem menção a obras ou autores) para orientar composições originais no **Suno AI**.

> **Nota sobre este repositório (Template):** os arquivos de áudio, stems `.wav` e análises individuais ficam ignorados via `.gitignore`. As pastas `01. musica-modelo/`, `02. analises/` e `biblioteca/` são mantidas vazias (`.gitkeep`) prontas para receber suas próprias referências localmente.

---

## O que o projeto era (v1)

A primeira versão ([analisar_melodias.py](analisar_melodias.py)) nasceu como um script monolítico em Python usando `librosa` diretamente sobre a mixagem completa:

* Carregava o áudio inteiro (incluindo eventuais trechos longos de silêncio) e aplicava apenas separação harmônico-percussiva leve (`HPSS`).
* Estimava um único BPM bruto (`beat_track`), sem analisar metade/dobro do andamento nem compasso.
* Calculava tonalidade apenas pela média global do cromagrama, sem reconhecer acordes ao longo do tempo, progressões ou linha de baixo.
* Tentava transcrever a melodia diretamente sobre a mixagem polifônica usando `pYIN` (monofônico), o que causava saturação artificial na borda inferior de frequência (ex.: travamento em `C4`) e saltos incoerentes em gravações corais/instrumentais.
* Não possuía segmentação estrutural, diagnóstico de confiabilidade, biblioteca escalável, comparador multi-referência nem gerador de prompts para IA generativa.

---

## O que fizemos para evoluir (v2 — Laboratório Modular)

Preservando a v1 intacta para comparação, construímos uma arquitetura modular em `src/music_lab/` acionada pelo CLI [analisar_v2.py](analisar_v2.py):

1. **Separação de fontes e validação de integridade (`separation.py`):**
   * Usa **Demucs (`htdemucs`)** com suporte a GPU NVIDIA (CUDA) e *fallback* automático para CPU, separando `vocals`, `bass`, `drums` e `other` com cache em disco e controle de memória (execução sequencial + telemetria real de RAM/VRAM via `psutil` e `torch.cuda`).
   * Valida a soma dos 4 stems contra o áudio original (correlação, SNR em dB e energia residual) e aplica uma heurística acústica no stem vocal para alertar quando há provável coral/polifonia.
2. **Ritmo multi-estimador (`rhythm.py`):**
   * Analisa apenas a janela ativa (descartando silêncios iniciais/finais), cruza `beat_track`, série temporal de tempo e tempograma para desambiguar metade/dobro do BPM, estima regularidade (CV dos intervalos) e sugere compasso com nível de confiança honesto.
3. **Harmonia multi-fonte, acordes e baixo (`harmony.py`):**
   * Combina áudio original + stem `other` + banda grave `< 250 Hz` (não dependendo exclusivamente do stem `bass`).
   * Estima tonalidade por consenso entre 4 combinações (Krumhansl-Schmuckler e Temperley em 2 fontes), verifica modulações por janelas, reconhece acordes sincronizados ao pulso via **Viterbi HMM** (exportando `acordes.csv`), mapeia graus romanos (`I`, `IV`, `V`, `V7`, etc.) e extrai progressões recorrentes.
4. **Melodia cruzada com travas de confiabilidade e direitos (`melody.py`):**
   * Cruza **`torchcrepe`** (GPU/CPU) e **`pYIN`** sobre o stem `vocals`, medindo concordância (±1 semitom) e taxa de saturação nas bordas.
   * Rebaixa automaticamente a confiança em gravações corais/polifônicas em vez de fingir precisão.
   * Controla transcrição detalhada e exportação de `melodia.mid` **individualmente por música** no arquivo `biblioteca/<slug>/metadados.json` (`autorizar_transcricao_detalhada` e `autorizar_midi` são `false` por padrão).
5. **Timbre, arranjo e estrutura multiescala (`timbre.py` e `structure.py`):**
   * Mede perfil espectral global e por stem, curva dinâmica em janelas de 5 s e papéis prováveis de arranjo.
   * Segmenta a música com matriz de auto-similaridade dupla (harmônica + tímbrica), **novidade de Foote multiescala** (`find_peaks`), rótulos neutros (`A`, `B`, `A'`...) e separação explícita entre **clímax dinâmico** e **decadência final**.
6. **Comparador multi-referência (`comparator.py`):**
   * Compara 2 ou mais músicas da biblioteca com normalização contextual (BPM ciente de oitava métrica, ciclo das quintas, funções harmônicas, perfil de stems), **ignorando métricas ausentes ou de baixa confiabilidade** sem tratá-las como diferenças musicais.
   * Também realiza comparação objetiva **v1 vs. v2** quando há análise legada em `02. analises/`.
7. **Relatórios e Prompts Suno sanitizados (`reporting.py` e `suno_prompt.py`):**
   * Gera `analise_v2.json`, `analise_v2.md`, `analise_v2.png`, `acordes.csv`, `diagnostico_confiabilidade.json` e `prompt_suno.txt`.
   * O `prompt_suno.txt` é limitado a **até 3.000 caracteres**, completamente livre de nomes de músicas ou autores (evitando bloqueios autorais no Suno), contendo `Style of Music` (≤ 200 caracteres), `Exclude Styles`, DNA melódico/harmônico, molde de *metatags* para `Lyrics` e **7 direções criativas** (`tradicional`, `coral`, `orquestral`, `piano`, `acustica`, `cinematografica`, `contemporanea`).

---

## Estrutura do Template

```text
music-ai/
├── 01. musica-modelo/          # Coloque seus áudios (.mp3, .wav, .flac...) aqui
├── 02. analises/               # Saída legada da v1 (preservada para comparação)
├── biblioteca/                 # Biblioteca escalável da v2 (1 pasta por música)
├── src/
│   └── music_lab/
│       ├── __init__.py
│       ├── config.py           # Configurações e padrão de direitos/transcrição
│       ├── confidence.py       # MetricResult, telemetria RAM/VRAM e liberação
│       ├── audio_io.py         # Carregamento, slugs, SHA-256 e metadados.json
│       ├── preprocess.py       # Janela ativa, RMS, dinâmica e HPSS
│       ├── separation.py       # Demucs + validação de reconstrução + cache/limpeza
│       ├── rhythm.py           # Andamento, metade/dobro, compasso e sensação
│       ├── harmony.py          # Tonalidade, acordes (Viterbi), progressões e baixo
│       ├── melody.py           # torchcrepe + pYIN, concordância e trava de direitos
│       ├── timbre.py           # Perfil espectral, dinâmica 5s e papéis de arranjo
│       ├── structure.py        # SSM dupla, novidade de Foote e clímax vs. final
│       ├── comparator.py       # Comparação multi-referência e v1 vs. v2
│       ├── reporting.py        # JSON, Markdown, CSV, PNG e MIDI condicional
│       └── suno_prompt.py      # Prompts técnicos anônimos (<= 3.000 caracteres)
├── analisar_v2.py              # CLI principal da v2
├── analisar_melodias.py        # Pipeline legado v1 (preservado)
├── requirements_v2.txt         # Dependências validadas para Python 3.12
├── DOCUMENTACAO_TECNICA.md     # Documentação técnica da v1
└── teste_librosa.py            # Teste mínimo do librosa
```

---

## Como Instalar (Python 3.12 + Windows)

```powershell
# 1. Criar e ativar ambiente virtual Python 3.12
py -3.12 -m venv .venv_v2
.\.venv_v2\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. Instalar PyTorch + torchaudio (CUDA 12.6 para GPU NVIDIA; ou troque cu126 por cpu)
pip install torch==2.8.0+cu126 torchaudio==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# 3. Instalar dependências do laboratório v2
pip install -r requirements_v2.txt
```

*(Requer `ffmpeg` instalado no sistema para leitura de arquivos `.mp3`/`.m4a`.)*

---

## Como Usar

```powershell
# 1. Coloque suas músicas em '01. musica-modelo/' e analise (pula músicas já analisadas)
python analisar_v2.py analisar

# 2. Analisar um arquivo específico ou limpar stems WAV após a análise para poupar disco
python analisar_v2.py analisar "01. musica-modelo\minha_referencia.mp3" --limpar-stems

# 3. Listar todas as referências indexadas na biblioteca
python analisar_v2.py listar

# 4. Comparar múltiplas referências (2+ músicas) e gerar prompt combinado
python analisar_v2.py comparar --gerar-prompt

# 5. Gerar ou atualizar apenas o prompt Suno de uma referência (ou direção específica)
python analisar_v2.py prompt <slug-da-musica> --direcao todas
```
