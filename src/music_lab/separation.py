"""Separação de fontes sonoras com Demucs, fallback para CPU e auditoria do stem vocal."""

from __future__ import annotations

import gc
from pathlib import Path

import librosa
import numpy as np
import psutil
import soundfile as sf

from .confidence import MemoryTracker, MetricResult, StageTelemetry, release_memory
from .config import PipelineConfig

STEM_NAMES = ("drums", "bass", "other", "vocals")


def _compute_stem_energies(stems_paths: dict[str, Path]) -> dict[str, float]:
    """Calcula a participação percentual de energia RMS de cada stem."""
    rms_sq: dict[str, float] = {}
    for name, path in stems_paths.items():
        data, _ = sf.read(str(path), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        rms_sq[name] = float(np.mean(np.square(data)))

    total = sum(rms_sq.values())
    if total <= 1e-12:
        return {name: 0.0 for name in stems_paths}
    return {name: round(100.0 * val / total, 2) for name, val in rms_sq.items()}


def _assess_vocal_polyphony(vocals_path: Path, vocal_share_pct: float) -> MetricResult:
    """Avalia se o stem vocal sugere voz solo ou coral/polifonia/vazamento harmônico."""
    y_v, sr = librosa.load(vocals_path, sr=22050, mono=True)
    rms = librosa.feature.rms(y=y_v)[0]
    active_mask = rms > (0.12 * float(np.max(rms)) if np.max(rms) > 0 else 1e-6)

    if vocal_share_pct < 2.0 or int(np.sum(active_mask)) < 10:
        return MetricResult(
            valor="vocal_ausente_ou_residual",
            metodo="energia_stem_e_entropia_cromatica",
            confianca="alta",
            score=0.85,
            observacoes=[
                f"Energia do stem vocals muito baixa ({vocal_share_pct:.1f}%): faixa provavelmente instrumental."
            ],
        )

    chroma = librosa.feature.chroma_cqt(y=y_v, sr=sr, hop_length=512)
    chroma_act = chroma[:, active_mask]
    col_sums = np.sum(chroma_act, axis=0, keepdims=True) + 1e-9
    probs = chroma_act / col_sums

    # Entropia normalizada de Shannon por frame (0 = nota única pura, 1 = energia difusa)
    entropy = -np.sum(probs * np.log2(probs + 1e-9), axis=0) / np.log2(12.0)
    mean_entropy = float(np.mean(entropy))

    # Quantas classes de altura simultâneas possuem energia >= 45% da nota mais forte no frame
    max_per_frame = np.max(chroma_act, axis=0, keepdims=True) + 1e-9
    simultaneous_pitches = np.sum((chroma_act / max_per_frame) >= 0.45, axis=0)
    mean_simultaneous = float(np.mean(simultaneous_pitches))

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y_v)[0, active_mask]))

    if mean_simultaneous >= 2.6 or mean_entropy >= 0.72:
        valor = "provavel_coral_ou_polifonia_vocal"
        confianca = "baixa"
        score = 0.55
        obs = [
            f"Heurística acústica: stem vocals apresenta média de {mean_simultaneous:.2f} alturas ativas simultâneas e entropia cromática {mean_entropy:.2f}.",
            "Este indicador NÃO comprova a quantidade exata de vozes humanas, mas sinaliza provável polifonia coral ou reverb harmônico denso.",
            "Rastreadores monofônicos (pYIN/CREPE) não são confiáveis para transcrição fechada de melodia solo neste cenário.",
        ]
    elif mean_simultaneous >= 1.9 or mean_entropy >= 0.62:
        valor = "voz_com_dobramentos_ou_vazamento"
        confianca = "media"
        score = 0.68
        obs = [
            f"Heurística acústica: {mean_simultaneous:.2f} alturas simultâneas em média (entropia {mean_entropy:.2f}); possível presença de dobramentos, backing vocals ou vazamento harmônico."
        ]
    else:
        valor = "provavel_voz_solo_predominante"
        confianca = "alta"
        score = 0.80
        obs = [
            f"Heurística acústica: stem vocals relativamente limpo ({mean_simultaneous:.2f} alturas simultâneas, entropia {mean_entropy:.2f}, flatness {flatness:.4f})."
        ]

    return MetricResult(
        valor=valor,
        metodo="energia_stem_e_entropia_cromatica",
        confianca=confianca,
        score=score,
        observacoes=obs,
    )


def _run_demucs(audio_path: Path, stems_dir: Path, config: PipelineConfig, device: str) -> StageTelemetry:
    """Carrega o modelo Demucs, separa os 4 stems e grava em disco liberando memória."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = None
    wav = None
    sources = None
    tracker = MemoryTracker(etapa=f"demucs_{config.demucs_model}", dispositivo=device)

    try:
        with tracker:
            model = get_model(config.demucs_model)
            sr_model = int(model.samplerate)
            y, _ = librosa.load(audio_path, sr=sr_model, mono=False)
            if y.ndim == 1:
                y = np.stack([y, y], axis=0)
            elif y.shape[0] > 2:
                y = y[:2, :]

            wav = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
            model = model.to(device)
            model.eval()

            with torch.no_grad():
                sources = apply_model(
                    model,
                    wav,
                    device=device,
                    shifts=config.demucs_shifts,
                    split=True,
                    segment=config.demucs_segment,
                    overlap=config.demucs_overlap,
                    progress=False,
                )

            sources_np = sources.squeeze(0).cpu().numpy()
            for idx, name in enumerate(model.sources):
                stem_audio = np.clip(sources_np[idx].T, -1.0, 1.0)
                sf.write(
                    str(stems_dir / f"{name}.wav"),
                    stem_audio,
                    sr_model,
                    subtype=config.salvar_stems_subtype,
                )
    finally:
        del sources, wav, model
        release_memory()

    assert tracker.telemetry is not None
    return tracker.telemetry


def _validate_stems_reconstruction(
    audio_path: Path, stems_paths: dict[str, Path]
) -> dict[str, object]:
    """Valida integridade dos stems individuais e mede qualidade da reconstrução por soma."""
    y_orig, _ = librosa.load(audio_path, sr=22050, mono=True)
    y_orig = y_orig.astype(np.float32)

    stems_info: dict[str, dict[str, object]] = {}
    y_sum: np.ndarray | None = None

    for name, path in stems_paths.items():
        if not path.exists() or path.stat().st_size == 0:
            stems_info[name] = {
                "valido": False,
                "pico_linear": 0.0,
                "rms": 0.0,
                "quase_vazio": True,
            }
            continue

        y_s, _ = librosa.load(path, sr=22050, mono=True)
        y_s = y_s.astype(np.float32)
        finite = bool(np.isfinite(y_s).all())
        peak = float(np.max(np.abs(y_s))) if y_s.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(y_s)))) if y_s.size else 0.0
        stems_info[name] = {
            "valido": finite and y_s.size > 0,
            "pico_linear": round(peak, 4),
            "rms": round(rms, 6),
            "quase_vazio": rms < 1e-4,
        }

        if y_sum is None:
            y_sum = y_s.copy()
        else:
            n = min(len(y_sum), len(y_s))
            y_sum[:n] += y_s[:n]
        del y_s
        gc.collect()

    if y_sum is None or y_orig.size == 0:
        metric = MetricResult(
            valor="falha_reconstrucao",
            metodo="soma_stems_vs_original_22khz",
            confianca="baixa",
            score=0.0,
            observacoes=["Não foi possível reconstruir o sinal a partir dos stems."],
        )
        return {
            "stems_individuais": stems_info,
            "correlacao_reconstrucao": 0.0,
            "snr_reconstrucao_db": 0.0,
            "energia_residual_pct": 100.0,
            "avaliacao": metric.to_dict(),
        }

    min_len = min(len(y_orig), len(y_sum))
    orig_seg = y_orig[:min_len]
    sum_seg = y_sum[:min_len]
    diff = orig_seg - sum_seg

    orig_energy = float(np.sum(np.square(orig_seg)))
    err_energy = float(np.sum(np.square(diff)))
    corr = float(np.corrcoef(orig_seg, sum_seg)[0, 1]) if orig_energy > 1e-12 else 0.0
    snr_db = float(10.0 * np.log10(max(orig_energy, 1e-12) / max(err_energy, 1e-12)))
    residual_pct = float(100.0 * err_energy / max(orig_energy, 1e-12))

    del y_orig, y_sum, orig_seg, sum_seg, diff
    release_memory()

    obs: list[str] = []
    quase_vazios = [k for k, v in stems_info.items() if v["quase_vazio"]]
    if quase_vazios:
        obs.append(
            f"Stems com energia residual mínima (quase vazios): {', '.join(quase_vazios)}."
        )

    if corr >= 0.95 and snr_db >= 12.0:
        conf = "alta"
        score = 0.92
        val = "reconstrucao_fiel"
        obs.append(
            f"Soma dos 4 stems preserva bem o áudio original (correlação {corr:.4f}, SNR {snr_db:.1f} dB, perda {residual_pct:.2f}%)."
        )
    elif corr >= 0.85:
        conf = "media"
        score = 0.72
        val = "reconstrucao_aceitavel_com_perdas"
        obs.append(
            f"Reconstrução moderada (correlação {corr:.4f}, SNR {snr_db:.1f} dB, residual {residual_pct:.2f}%); possíveis artefatos de fase/MP3."
        )
    else:
        conf = "baixa"
        score = 0.35
        val = "reconstrucao_degradada"
        obs.append(
            f"Divergência alta entre soma dos stems e original (correlação {corr:.4f}, SNR {snr_db:.1f} dB)."
        )

    metric = MetricResult(
        valor=val,
        metodo="soma_stems_vs_original_22khz",
        confianca=conf,
        score=score,
        observacoes=obs,
    )
    return {
        "stems_individuais": stems_info,
        "correlacao_reconstrucao": round(corr, 4),
        "snr_reconstrucao_db": round(snr_db, 2),
        "energia_residual_pct": round(residual_pct, 2),
        "avaliacao": metric.to_dict(),
    }


def get_stems_disk_usage(stems_dir: Path) -> dict[str, float]:
    """Mede espaço ocupado pelos stems e espaço livre em disco."""
    total_bytes = sum(
        p.stat().st_size for p in stems_dir.glob("*.wav") if p.is_file()
    )
    drive_root = str(stems_dir.resolve().anchor or stems_dir.resolve())
    free_gb = psutil.disk_usage(drive_root).free / (1024**3)
    return {
        "stems_total_mb": round(total_bytes / 1048576.0, 2),
        "disco_livre_gb": round(free_gb, 2),
    }


def cleanup_stems(stems_dir: Path, preserve_vocals: bool = False) -> dict[str, object]:
    """Remove arquivos WAV intermediários para preservar espaço em disco."""
    removidos: list[str] = []
    bytes_liberados = 0
    for p in sorted(stems_dir.glob("*.wav")):
        if preserve_vocals and p.stem == "vocals":
            continue
        size = p.stat().st_size
        p.unlink()
        removidos.append(p.name)
        bytes_liberados += size
    return {
        "removidos": removidos,
        "espaco_liberado_mb": round(bytes_liberados / 1048576.0, 2),
        "preservou_vocals": preserve_vocals,
    }


def separate_sources(
    audio_path: Path, stems_dir: Path, config: PipelineConfig
) -> dict[str, object]:
    """Executa separação de fontes com cache em disco e fallback automático para CPU."""
    import torch

    stems_dir.mkdir(parents=True, exist_ok=True)
    stems_paths = {name: stems_dir / f"{name}.wav" for name in STEM_NAMES}
    cache_ok = all(p.exists() and p.stat().st_size > 0 for p in stems_paths.values())

    if cache_ok and not config.forcar_separacao:
        telemetry = StageTelemetry(
            etapa=f"demucs_{config.demucs_model}",
            dispositivo="cache_disco",
            duracao_s=0.0,
            ram_rss_antes_mb=0.0,
            ram_rss_depois_mb=0.0,
            ram_sistema_livre_mb=0.0,
            vram_pico_alocada_mb=0.0,
            vram_pico_reservada_mb=0.0,
            fallback_acionado=False,
            observacoes=["Stems reutilizados do cache em disco."],
        )
        reutilizado = True
    else:
        reutilizado = False
        prefer_cuda = config.device_preferido == "cuda" and torch.cuda.is_available()
        device = "cuda" if prefer_cuda else "cpu"
        try:
            telemetry = _run_demucs(audio_path, stems_dir, config, device)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if device != "cuda":
                raise
            release_memory()
            telemetry = _run_demucs(audio_path, stems_dir, config, "cpu")
            telemetry.fallback_acionado = True
            telemetry.observacoes.append(
                f"Fallback automático CUDA -> CPU acionado após erro: {type(exc).__name__}"
            )

    energias_pct = _compute_stem_energies(stems_paths)
    validacao_stems = _validate_stems_reconstruction(audio_path, stems_paths)
    vocal_assessment = _assess_vocal_polyphony(
        stems_paths["vocals"], energias_pct.get("vocals", 0.0)
    )
    uso_disco = get_stems_disk_usage(stems_dir)

    return {
        "stems": {name: str(p) for name, p in stems_paths.items()},
        "reutilizado_cache": reutilizado,
        "energias_percentuais": energias_pct,
        "validacao_stems": validacao_stems,
        "avaliacao_stem_vocal": vocal_assessment.to_dict(),
        "uso_disco": uso_disco,
        "telemetria": telemetry.to_dict(),
    }
