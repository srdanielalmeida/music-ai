"""Interface CLI do Laboratório de Análise e Criação Musical (v2)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from music_lab import __version__  # noqa: E402
from music_lab.audio_io import load_audio, prepare_track_workspace, slugify_filename  # noqa: E402
from music_lab.comparator import (  # noqa: E402
    compare_references,
    compare_v1_vs_v2,
    list_library_tracks,
    load_track_analysis,
)
from music_lab.confidence import release_memory  # noqa: E402
from music_lab.config import (  # noqa: E402
    AUDIO_EXTS,
    PASTA_BIBLIOTECA,
    PASTA_ENTRADA,
    PASTA_V1,
    PipelineConfig,
)
from music_lab.harmony import analyze_harmony  # noqa: E402
from music_lab.melody import analyze_melody  # noqa: E402
from music_lab.preprocess import preprocess_audio  # noqa: E402
from music_lab.reporting import save_comparative_report, save_individual_outputs  # noqa: E402
from music_lab.rhythm import analyze_rhythm  # noqa: E402
from music_lab.separation import cleanup_stems, separate_sources  # noqa: E402
from music_lab.structure import analyze_structure  # noqa: E402
from music_lab.suno_prompt import (  # noqa: E402
    DIRECOES_DISPONIVEIS,
    format_prompt_txt,
    generate_suno_prompts,
)
from music_lab.timbre import analyze_timbre  # noqa: E402


def _collect_audio_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix.lower() in AUDIO_EXTS else []
    if target.is_dir():
        return sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
    return []


def _run_track_pipeline(
    audio_path: Path, library_dir: Path, config: PipelineConfig, forcar: bool
) -> None:
    slug = slugify_filename(audio_path)
    existing_json = library_dir / slug / "analise_v2.json"
    if existing_json.exists() and not forcar:
        print(f"[SKIP] '{audio_path.name}' já analisada em {existing_json} (use --forcar para reprocessar).")
        return

    print(f"\n=== Analisando (v2): {audio_path.name} ===")
    track_dir, metadados = prepare_track_workspace(audio_path, library_dir)
    rights = metadados.get("direitos_e_transcricao", {})
    autorizar_melodia = bool(rights.get("autorizar_transcricao_detalhada", False))

    # 1. Carregamento e pré-processamento
    y, sr = load_audio(audio_path, sr=config.sample_rate, mono=True)
    prep = preprocess_audio(y, sr)
    stats = prep["stats"]
    ini_s = float(stats["inicio_ativo_s"])
    fim_s = float(stats["fim_ativo_s"])
    s0 = int(ini_s * sr)
    s1 = int(fim_s * sr)
    y_active = prep["y_clean"][s0:s1]
    del y, prep["y_clean"], prep["y_harm"], prep["y_perc"]
    release_memory()

    # 2. Separação de fontes e validação
    sep = separate_sources(audio_path, track_dir / "stems", config)

    # 3. Ritmo
    rhythm_full = analyze_rhythm(y_active, sr, offset_s=ini_s)
    beat_times_local = rhythm_full["beat_times_local"]
    rhythm = {k: v for k, v in rhythm_full.items() if k != "beat_times_local"}

    # 4. Harmonia (stems carregados apenas para o trecho ativo e liberados em seguida)
    y_other, _ = load_audio(Path(sep["stems"]["other"]), sr=sr, mono=True)
    y_other_act = y_other[s0:s1]
    del y_other
    y_bass, _ = load_audio(Path(sep["stems"]["bass"]), sr=sr, mono=True)
    y_bass_act = y_bass[s0:s1]
    del y_bass
    release_memory()

    harmony = analyze_harmony(
        y_active,
        y_other_act,
        y_bass_act,
        sr=sr,
        beat_times_local=beat_times_local,
        offset_s=ini_s,
    )
    del y_other_act, y_bass_act
    release_memory()

    # 5. Melodia (respeita autorização individual em metadados.json)
    bpm_val = float(rhythm["bpm_percebido"]["valor"])
    melody = analyze_melody(
        Path(sep["stems"]["vocals"]),
        inicio_ativo_s=ini_s,
        fim_ativo_s=fim_s,
        bpm_percebido=bpm_val,
        vocal_polyphony=sep["avaliacao_stem_vocal"],
        config=config,
        autorizar_transcricao_detalhada=autorizar_melodia,
    )

    # 6. Timbre e arranjo
    timbre = analyze_timbre(
        y_active,
        sr=sr,
        stems_paths={k: Path(v) for k, v in sep["stems"].items()},
        stem_energies=sep["energias_percentuais"],
        vocal_assessment=sep["avaliacao_stem_vocal"],
        inicio_ativo_s=ini_s,
        fim_ativo_s=fim_s,
        razao_hp=float(stats["razao_harmonico_percussivo"]),
    )

    # 7. Estrutura multiescala
    structure = analyze_structure(
        y_active,
        sr=sr,
        beat_times_local=beat_times_local,
        offset_s=ini_s,
        curva_dinamica_5s=timbre["curva_dinamica_5s"],
    )
    del y_active, beat_times_local
    release_memory()

    analise_v2: dict[str, object] = {
        "versao_algoritmo": __version__,
        "data_execucao_utc": datetime.now(timezone.utc).isoformat(),
        "configuracao": {
            "sample_rate": config.sample_rate,
            "demucs_model": config.demucs_model,
            "demucs_segment": config.demucs_segment,
            "crepe_model": config.crepe_model,
            "crepe_batch_size": config.crepe_batch_size,
            "device_preferido": config.device_preferido,
        },
        "metadados": metadados,
        "preprocess": stats,
        "separacao": sep,
        "ritmo": rhythm,
        "harmonia": harmony,
        "melodia": melody,
        "timbre": timbre,
        "estrutura": structure,
    }

    comp_v1 = compare_v1_vs_v2(analise_v2, PASTA_V1)
    if comp_v1 is not None:
        analise_v2["comparacao_v1_vs_v2"] = comp_v1

    prompt_data = generate_suno_prompts([analise_v2])
    gerados = save_individual_outputs(track_dir, analise_v2, prompt_data)

    if config.limpar_stems_apos_analise:
        limpeza = cleanup_stems(track_dir / "stems", preserve_vocals=config.manter_stem_vocal_na_limpeza)
        print(f"  -> Limpeza de stems: removidos={limpeza['removidos']} ({limpeza['espaco_liberado_mb']} MB liberados)")

    print(f"  -> Concluído! Pasta: {track_dir}")
    print(f"  -> Arquivos gerados: {', '.join(gerados.keys())}")


def _cmd_analisar(args: argparse.Namespace) -> int:
    target = Path(args.caminho)
    arquivos = _collect_audio_files(target)
    if not arquivos:
        print(f"Nenhum arquivo de áudio suportado encontrado em: {target}")
        return 1

    cfg = PipelineConfig(
        device_preferido="cpu" if args.cpu else "cuda",
        forcar_separacao=bool(args.forcar_separacao),
        limpar_stems_apos_analise=bool(args.limpar_stems),
        manter_stem_vocal_na_limpeza=bool(args.preservar_vocals),
    )
    lib_dir = Path(args.biblioteca)
    for arq in arquivos:
        _run_track_pipeline(arq, lib_dir, cfg, forcar=bool(args.forcar))
    return 0


def _cmd_listar(args: argparse.Namespace) -> int:
    tracks = list_library_tracks(Path(args.biblioteca))
    if not tracks:
        print(f"Nenhuma música analisada na biblioteca '{args.biblioteca}'.")
        return 0

    print(f"Referências na biblioteca ({len(tracks)}):")
    for t in tracks:
        print(
            f" - {t['slug']} | {t['bpm_percebido']} BPM | {t['tonalidade']} | "
            f"Forma: {t['forma_estimada']} | MIDI autorizado: {t['autorizar_midi']} | "
            f"v={t['versao_algoritmo']}"
        )
    return 0


def _resolve_track_dirs(library_dir: Path, slugs: list[str]) -> list[Path]:
    if slugs:
        return [library_dir / s for s in slugs]
    return [Path(t["track_dir"]) for t in list_library_tracks(library_dir)]


def _cmd_comparar(args: argparse.Namespace) -> int:
    lib_dir = Path(args.biblioteca)
    track_dirs = _resolve_track_dirs(lib_dir, args.slugs)
    comp = compare_references(track_dirs, min_confidence_score=args.limiar_confianca)

    if comp.get("status") != "comparacao_concluida":
        print(f"[AVISO] {comp.get('observacao')}")
        print(f"Referências disponíveis ({comp.get('total_referencias', 0)}):")
        for r in comp.get("referencias_disponiveis", []):
            print(f" - {r['slug']} ({r['tonalidade']}, {r['bpm_percebido']} BPM)")
        return 0

    out_dir = lib_dir / "_comparacoes"
    salvos = save_comparative_report(comp, out_dir)
    print(f"Comparação concluída ({comp['total_referencias']} referências):")
    for k, v in salvos.items():
        print(f" - {k}: {v}")

    if args.gerar_prompt:
        analyses = [load_track_analysis(d) for d in track_dirs if (d / "analise_v2.json").exists()]
        prompt_data = generate_suno_prompts(analyses, comp_data=comp)
        p_txt = out_dir / "prompt_suno_combinado.txt"
        p_txt.write_text(format_prompt_txt(prompt_data), encoding="utf-8")
        print(f" - prompt_suno_combinado.txt: {p_txt}")
    return 0


def _cmd_prompt(args: argparse.Namespace) -> int:
    lib_dir = Path(args.biblioteca)
    track_dirs = _resolve_track_dirs(lib_dir, args.slugs)
    analyses = [load_track_analysis(d) for d in track_dirs if (d / "analise_v2.json").exists()]
    if not analyses:
        print("Nenhuma análise v2 encontrada para os slugs informados.")
        return 1

    comp = compare_references(track_dirs) if len(analyses) >= 2 else None
    direcoes = [args.direcao] if args.direcao != "todas" else None
    prompt_data = generate_suno_prompts(analyses, comp_data=comp, direcoes=direcoes)
    texto = format_prompt_txt(prompt_data)

    if len(analyses) == 1:
        dest = Path(track_dirs[0]) / "prompt_suno.txt"
    else:
        out_dir = lib_dir / "_comparacoes"
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "prompt_suno_combinado.txt"
    dest.write_text(texto, encoding="utf-8")
    print(f"Prompt salvo em: {dest}")
    print("\n" + texto)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser CLI principal."""
    parser = argparse.ArgumentParser(
        prog="analisar_v2.py",
        description="Laboratório Local de Análise e Criação Musical (v2)",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    p_ana = sub.add_parser("analisar", help="Analisa um áudio ou pasta inteira (pula faixas já processadas).")
    p_ana.add_argument("caminho", nargs="?", default=str(PASTA_ENTRADA), help="Arquivo ou pasta de áudios.")
    p_ana.add_argument("--biblioteca", default=str(PASTA_BIBLIOTECA), help="Diretório da biblioteca.")
    p_ana.add_argument("--forcar", action="store_true", help="Reanalisa mesmo se analise_v2.json já existir.")
    p_ana.add_argument("--forcar-separacao", action="store_true", help="Refaz a separação do Demucs ignorando cache.")
    p_ana.add_argument("--limpar-stems", action="store_true", help="Remove stems WAV após concluir para poupar disco.")
    p_ana.add_argument("--preservar-vocals", action="store_true", help="Mantém vocals.wav quando usar --limpar-stems.")
    p_ana.add_argument("--cpu", action="store_true", help="Força execução em CPU em vez de CUDA.")
    p_ana.set_defaults(func=_cmd_analisar)

    p_list = sub.add_parser("listar", help="Lista referências analisadas na biblioteca.")
    p_list.add_argument("--biblioteca", default=str(PASTA_BIBLIOTECA))
    p_list.set_defaults(func=_cmd_listar)

    p_comp = sub.add_parser("comparar", help="Compara múltiplas referências analisadas na biblioteca.")
    p_comp.add_argument("slugs", nargs="*", help="Slugs específicos (padrão: todas as músicas da biblioteca).")
    p_comp.add_argument("--biblioteca", default=str(PASTA_BIBLIOTECA))
    p_comp.add_argument("--limiar-confianca", type=float, default=0.50, help="Score mínimo para incluir métrica na comparação.")
    p_comp.add_argument("--gerar-prompt", action="store_true", help="Gera também um prompt combinado para o Suno.")
    p_comp.set_defaults(func=_cmd_comparar)

    p_prm = sub.add_parser("prompt", help="Gera ou atualiza prompts Suno para 1 ou mais referências.")
    p_prm.add_argument("slugs", nargs="*", help="Slugs específicos (padrão: todas as músicas da biblioteca).")
    p_prm.add_argument("--biblioteca", default=str(PASTA_BIBLIOTECA))
    p_prm.add_argument(
        "--direcao",
        default="todas",
        choices=("todas", *DIRECOES_DISPONIVEIS),
        help="Direção criativa específica ou 'todas'.",
    )
    p_prm.set_defaults(func=_cmd_prompt)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
