"""Audio I/O, preflight validation, normalization, and hardware-safe WAV export."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
from scipy import signal

from acoustic_ir.dsp_filters import gcc_phat_lag
from acoustic_ir.models import (
    AudioTrack,
    AuditionBuffers,
    Diagnostic,
    GenerationRequest,
    GenerationResult,
    PreflightReport,
)

MAX_DURATION_SEC: float = 600.0
MAX_RESAMPLE_RATIO: int = 512

_EPS: float = 1e-12
_CLIP_THRESHOLD: float = 0.999
_CLIP_WARN_RATIO: float = 0.001
_SILENCE_PEAK_THRESHOLD: float = 1e-9
_SILENCE_RMS_DBFS_THRESHOLD: float = -60.0
_LOW_CORR_THRESHOLD: float = 0.15
_LOW_HEADROOM_PCM16_DBFS: float = -18.0
_STANDARD_RATES: tuple[int, ...] = (44100, 48000)

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_KNOWN_RATE_TOKENS: dict[int, str] = {
    44100: "44k1",
    48000: "48k",
    88200: "88k2",
    96000: "96k",
    192000: "192k",
}

_BIT_DEPTH_TOKENS: dict[str, str] = {
    "PCM_16": "16b",
    "PCM_24": "24b",
    "FLOAT": "32f",
}


def _resample_ratio(orig_fs: int, target_fs: int) -> tuple[int, int]:
    divisor = math.gcd(int(orig_fs), int(target_fs))
    return int(target_fs) // divisor, int(orig_fs) // divisor


def _track_stats(samples: np.ndarray, fs: int) -> tuple[float, float, int]:
    duration_sec = float(len(samples)) / float(fs) if fs > 0 else 0.0
    peak_abs = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
    peak_dbfs = float(20.0 * np.log10(peak_abs + _EPS))
    clipped_samples = int(np.sum(np.abs(samples) >= _CLIP_THRESHOLD)) if samples.size > 0 else 0
    return duration_sec, peak_dbfs, clipped_samples


def _inspect_audio_info(
    path: Path,
    role: str,
    max_duration_sec: float,
    target_sample_rate: int | None,
    errors: list[Diagnostic],
) -> sf.SoundFile | Any | None:
    try:
        info = sf.info(str(path))
    except Exception as exc:  # pragma: no cover - format errors vary by libsndfile
        errors.append(
            Diagnostic(
                level="error",
                code="file_unreadable",
                params={"role": role, "path": str(path), "reason": str(exc)},
            )
        )
        return None

    if info.samplerate <= 0 or info.channels <= 0:
        errors.append(
            Diagnostic(
                level="error",
                code="file_unreadable",
                params={"role": role, "path": str(path), "reason": "invalid_metadata"},
            )
        )
        return None

    duration = float(info.duration)
    if duration > max_duration_sec:
        errors.append(
            Diagnostic(
                level="error",
                code="duration_exceeds_limit",
                params={
                    "role": role,
                    "duration_sec": duration,
                    "max_duration_sec": max_duration_sec,
                },
            )
        )

    if target_sample_rate is not None and info.samplerate != target_sample_rate:
        up, down = _resample_ratio(info.samplerate, target_sample_rate)
        if max(up, down) > MAX_RESAMPLE_RATIO:
            errors.append(
                Diagnostic(
                    level="error",
                    code="unsupported_resample_ratio",
                    params={
                        "role": role,
                        "orig_sample_rate": int(info.samplerate),
                        "target_sample_rate": int(target_sample_rate),
                        "up": up,
                        "down": down,
                        "max_ratio": MAX_RESAMPLE_RATIO,
                    },
                )
            )

    return info


def _read_and_validate_track(
    path: Path,
    role: str,
    info: Any,
    warnings: list[Diagnostic],
    errors: list[Diagnostic],
) -> tuple[np.ndarray | None, int, int]:
    orig_fs = int(info.samplerate)
    orig_channels = int(info.channels)
    try:
        raw, _ = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception as exc:  # pragma: no cover - format errors vary by libsndfile
        errors.append(
            Diagnostic(
                level="error",
                code="file_unreadable",
                params={"role": role, "path": str(path), "reason": str(exc)},
            )
        )
        return None, orig_fs, orig_channels

    samples = raw[:, 0].copy()
    if orig_channels > 1:
        warnings.append(
            Diagnostic(
                level="warning",
                code="multichannel_extracted",
                params={"role": role, "channels": orig_channels},
            )
        )

    if samples.size == 0:
        errors.append(
            Diagnostic(
                level="error",
                code="silent_audio",
                params={"role": role, "peak": 0.0, "rms_dbfs": -240.0},
            )
        )
        return None, orig_fs, orig_channels

    if not np.all(np.isfinite(samples)):
        errors.append(
            Diagnostic(
                level="error",
                code="non_finite_audio",
                params={"role": role},
            )
        )
        return None, orig_fs, orig_channels

    peak_abs = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    rms_dbfs = float(20.0 * np.log10(rms + _EPS))
    if peak_abs < _SILENCE_PEAK_THRESHOLD or rms_dbfs < _SILENCE_RMS_DBFS_THRESHOLD:
        errors.append(
            Diagnostic(
                level="error",
                code="silent_audio",
                params={"role": role, "peak": peak_abs, "rms_dbfs": rms_dbfs},
            )
        )
        return None, orig_fs, orig_channels

    clipped_samples = int(np.sum(np.abs(samples) >= _CLIP_THRESHOLD))
    clip_ratio = float(clipped_samples) / float(samples.size)
    if clip_ratio > _CLIP_WARN_RATIO:
        warnings.append(
            Diagnostic(
                level="warning",
                code="clipping_detected",
                params={
                    "role": role,
                    "clipped_samples": clipped_samples,
                    "clip_ratio": clip_ratio,
                },
            )
        )

    return samples, orig_fs, orig_channels


def load_and_validate_pair(
    piezo_path: Path,
    mic_path: Path,
    target_sample_rate: int | None = None,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> tuple[AudioTrack | None, AudioTrack | None, PreflightReport]:
    """Load, validate, optionally resample, and align-check a piezo/mic WAV pair."""
    warnings: list[Diagnostic] = []
    errors: list[Diagnostic] = []

    if target_sample_rate is not None and int(target_sample_rate) <= 0:
        errors.append(
            Diagnostic(
                level="error",
                code="unsupported_resample_ratio",
                params={
                    "role": "request",
                    "orig_sample_rate": 0,
                    "target_sample_rate": int(target_sample_rate),
                    "up": 0,
                    "down": 1,
                    "max_ratio": MAX_RESAMPLE_RATIO,
                },
            )
        )
        return None, None, PreflightReport(ok=False, warnings=warnings, errors=errors)

    p_path = Path(piezo_path)
    m_path = Path(mic_path)

    p_info = _inspect_audio_info(p_path, "piezo", max_duration_sec, target_sample_rate, errors)
    m_info = _inspect_audio_info(m_path, "mic", max_duration_sec, target_sample_rate, errors)

    if (
        target_sample_rate is None
        and p_info is not None
        and m_info is not None
        and int(p_info.samplerate) != int(m_info.samplerate)
    ):
        errors.append(
            Diagnostic(
                level="error",
                code="sample_rate_mismatch",
                params={
                    "piezo_sample_rate": int(p_info.samplerate),
                    "mic_sample_rate": int(m_info.samplerate),
                },
            )
        )

    if errors or p_info is None or m_info is None:
        return None, None, PreflightReport(ok=False, warnings=warnings, errors=errors)

    p_samples, p_orig_fs, p_orig_ch = _read_and_validate_track(p_path, "piezo", p_info, warnings, errors)
    m_samples, m_orig_fs, m_orig_ch = _read_and_validate_track(m_path, "mic", m_info, warnings, errors)

    if errors or p_samples is None or m_samples is None:
        return None, None, PreflightReport(ok=False, warnings=warnings, errors=errors)

    out_fs = int(target_sample_rate) if target_sample_rate is not None else p_orig_fs

    if p_orig_fs != out_fs:
        up, down = _resample_ratio(p_orig_fs, out_fs)
        p_samples = np.asarray(signal.resample_poly(p_samples, up, down), dtype=np.float64)

    if m_orig_fs != out_fs:
        up, down = _resample_ratio(m_orig_fs, out_fs)
        m_samples = np.asarray(signal.resample_poly(m_samples, up, down), dtype=np.float64)

    n_common = min(len(p_samples), len(m_samples))
    p_samples = np.array(p_samples[:n_common], dtype=np.float64, copy=True)
    m_samples = np.array(m_samples[:n_common], dtype=np.float64, copy=True)

    p_dur, p_peak_dbfs, p_clipped = _track_stats(p_samples, out_fs)
    m_dur, m_peak_dbfs, m_clipped = _track_stats(m_samples, out_fs)

    piezo_track = AudioTrack(
        samples=p_samples,
        sample_rate=out_fs,
        orig_sample_rate=p_orig_fs,
        orig_channels=p_orig_ch,
        duration_sec=p_dur,
        peak_dbfs=p_peak_dbfs,
        clipped_samples=p_clipped,
    )
    mic_track = AudioTrack(
        samples=m_samples,
        sample_rate=out_fs,
        orig_sample_rate=m_orig_fs,
        orig_channels=m_orig_ch,
        duration_sec=m_dur,
        peak_dbfs=m_peak_dbfs,
        clipped_samples=m_clipped,
    )

    if target_sample_rate is None and out_fs not in _STANDARD_RATES:
        warnings.append(
            Diagnostic(
                level="warning",
                code="nonstandard_hardware_rate",
                params={"sample_rate": out_fs},
            )
        )

    lag_samples, corr_score, polarity_sign = gcc_phat_lag(
        piezo_track.samples,
        mic_track.samples,
        out_fs,
    )
    if corr_score < _LOW_CORR_THRESHOLD:
        warnings.append(
            Diagnostic(
                level="warning",
                code="low_correlation",
                params={"correlation_score": float(corr_score)},
            )
        )

    report = PreflightReport(
        ok=True,
        warnings=warnings,
        errors=[],
        estimated_lag_samples=int(lag_samples),
        correlation_score=float(corr_score),
        polarity_sign=int(polarity_sign),
    )
    return piezo_track, mic_track, report


def normalize_ir(
    ir: np.ndarray,
    mode: Literal["peak_095", "unity_rms"],
    p_ref: np.ndarray | None = None,
    bit_depth: str = "PCM_24",
) -> tuple[np.ndarray, list[Diagnostic]]:
    """Normalize an impulse response using peak scaling or unity-RMS matching."""
    ir_arr = np.asarray(ir, dtype=np.float64)
    diagnostics: list[Diagnostic] = []

    if mode == "peak_095":
        peak_ir = float(np.max(np.abs(ir_arr))) if ir_arr.size > 0 else 0.0
        scale = 0.95 / (peak_ir + _EPS)
        return ir_arr * scale, diagnostics

    if mode == "unity_rms":
        if p_ref is None or np.asarray(p_ref).size == 0:
            raise ValueError("p_ref must be provided for unity_rms normalization")
        p_arr = np.asarray(p_ref, dtype=np.float64).ravel()
        conv = signal.fftconvolve(p_arr, ir_arr, mode="full")
        rms_p = float(np.sqrt(np.mean(p_arr * p_arr)))
        rms_c = float(np.sqrt(np.mean(conv * conv)))
        peak_ir = float(np.max(np.abs(ir_arr))) if ir_arr.size > 0 else 0.0
        peak_c = float(np.max(np.abs(conv))) if conv.size > 0 else 0.0
        scale = min(
            rms_p / (rms_c + _EPS),
            0.95 / (peak_ir + _EPS),
            0.98 / (peak_c + _EPS),
        )
        ir_out = ir_arr * scale
        out_peak_dbfs = float(20.0 * np.log10((float(np.max(np.abs(ir_out))) if ir_out.size else 0.0) + _EPS))
        if bit_depth == "PCM_16" and out_peak_dbfs < _LOW_HEADROOM_PCM16_DBFS:
            diagnostics.append(
                Diagnostic(
                    level="warning",
                    code="low_headroom_pcm16",
                    params={"peak_dbfs": out_peak_dbfs},
                )
            )
        return ir_out, diagnostics

    raise ValueError(f"Unsupported normalization mode: {mode!r}")


def format_sample_rate_token(fs: int) -> str:
    """Format a sample rate integer into a compact filename token."""
    rate = int(fs)
    if rate in _KNOWN_RATE_TOKENS:
        return _KNOWN_RATE_TOKENS[rate]
    if rate % 1000 == 0:
        return f"{rate // 1000}k"
    if rate % 100 == 0:
        return f"{rate // 1000}k{(rate % 1000) // 100}"
    return f"{rate}Hz"


def sanitize_stem(raw_stem: str, max_len: int = 16) -> str:
    """Sanitize a filename stem to ASCII-safe characters with Windows guards."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(raw_stem)).strip("_")
    if max_len > 0:
        cleaned = cleaned[:max_len]
    if not cleaned:
        cleaned = "guitar"
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"ir_{cleaned}"
    return cleaned


def format_ir_filename(
    stem: str,
    token: str,
    fs: int,
    ir_length: int,
    bit_depth: str,
    normalization: str,
) -> str:
    """Format an exported IR WAV filename from generation parameters."""
    clean_stem = sanitize_stem(stem)
    rate_token = format_sample_rate_token(fs)
    depth_token = _BIT_DEPTH_TOKENS.get(bit_depth, bit_depth)
    norm_suffix = "_uni" if normalization == "unity_rms" else ""
    return f"{clean_stem}_{token}_{rate_token}_{int(ir_length)}_{depth_token}{norm_suffix}.wav"


def create_output_dir(base_dir: Path, timestamp: datetime | None = None) -> Path:
    """Create a collision-safe timestamped output directory under ``base_dir``."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    ts = timestamp or datetime.now()
    stem = f"IR_Output_{ts.strftime('%Y%m%d_%H%M%S')}"
    candidate = base / stem
    suffix = 1
    while candidate.exists():
        candidate = base / f"{stem}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def write_wav_safe(
    path: Path,
    ir: np.ndarray,
    fs: int,
    subtype: Literal["PCM_16", "PCM_24", "FLOAT"],
    expected_length: int | None = None,
) -> None:
    """Validate and write a mono WAV impulse response file safely."""
    arr = np.asarray(ir, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D IR array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("IR array contains NaN or Inf values")
    if expected_length is not None and len(arr) != expected_length:
        raise ValueError(f"Expected IR length {expected_length}, got {len(arr)}")
    if arr.size > 0 and float(np.max(np.abs(arr))) > 1.0:
        raise ValueError("IR peak exceeds 1.0 full scale")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, int(fs), format="WAV", subtype=subtype)


def export_run_artifacts(
    result: GenerationResult,
    request: GenerationRequest,
    figure: Any | None = None,
) -> Path:
    """Export variant WAV files, optional comparison plot, and JSON run summary."""
    if result.output_dir is not None:
        out_dir = Path(result.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        base_dir = Path(request.output_dir) if request.output_dir is not None else Path(request.piezo_path).parent
        out_dir = create_output_dir(base_dir)

    stem = sanitize_stem(Path(request.piezo_path).stem)
    fs = int(result.sample_rate)

    variant_entries: list[dict[str, Any]] = []
    for outcome in result.outcomes:
        filename: str | None = None
        if outcome.status == "ok" and outcome.ir_exported is not None:
            filename = format_ir_filename(
                stem=stem,
                token=outcome.spec.filename_token,
                fs=fs,
                ir_length=len(outcome.ir_exported),
                bit_depth=request.bit_depth,
                normalization=request.normalization,
            )
            wav_path = out_dir / filename
            write_wav_safe(
                wav_path,
                outcome.ir_exported,
                fs,
                request.bit_depth,
                expected_length=request.ir_length,
            )
            outcome.exported_path = wav_path

        metrics_dict = (
            {
                "rmse_guitar_db": float(outcome.metrics.rmse_guitar_db),
                "max_dev_guitar_db": float(outcome.metrics.max_dev_guitar_db),
                "raw_gain_offset_db": float(outcome.metrics.raw_gain_offset_db),
            }
            if outcome.metrics is not None
            else None
        )
        diagnostics_dict = (
            {
                "elapsed_sec": float(outcome.diagnostics.elapsed_sec),
                "active_frames": int(outcome.diagnostics.active_frames),
                "clamped_bands": int(outcome.diagnostics.clamped_bands),
                "extra": outcome.diagnostics.extra,
            }
            if outcome.diagnostics is not None
            else None
        )
        variant_entries.append(
            {
                "id": outcome.spec.id,
                "group": outcome.spec.group,
                "status": outcome.status,
                "filename": filename,
                "metrics": metrics_dict,
                "diagnostics": diagnostics_dict,
                "message": outcome.message,
            }
        )

    if figure is not None:
        if getattr(figure, "canvas", None) is None:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            FigureCanvasAgg(figure)
        figure.savefig(out_dir / "comparison_plot.png", dpi=300, bbox_inches="tight")

    summary = {
        "request": {
            "piezo_path": str(request.piezo_path),
            "mic_path": str(request.mic_path),
            "output_dir": str(request.output_dir) if request.output_dir is not None else None,
            "selected_variants": list(request.selected_variants),
            "ir_length": int(request.ir_length),
            "target_sample_rate": request.target_sample_rate,
            "bit_depth": request.bit_depth,
            "smoothing": float(request.smoothing),
            "normalization": request.normalization,
            "export_previews": bool(request.export_previews),
        },
        "sample_rate": fs,
        "preflight": {
            "ok": bool(result.preflight.ok),
            "warnings": [
                {"level": d.level, "code": d.code, "params": d.params}
                for d in result.preflight.warnings
            ],
            "errors": [
                {"level": d.level, "code": d.code, "params": d.params}
                for d in result.preflight.errors
            ],
            "estimated_lag_samples": int(result.preflight.estimated_lag_samples),
            "correlation_score": float(result.preflight.correlation_score),
            "polarity_sign": int(result.preflight.polarity_sign),
        },
        "recommended_variant_id": result.recommended_variant_id,
        "cancelled": bool(result.cancelled),
        "variants": variant_entries,
    }
    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    result.output_dir = out_dir
    return out_dir


def export_preview_wavs(audition: AuditionBuffers, output_dir: Path) -> Path:
    """Export audition clip tracks as WAV files under ``<output_dir>/previews``."""
    previews_dir = Path(output_dir) / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    fs = int(audition.sample_rate)

    for name, track in audition.tracks.items():
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_") or "track"
        arr = np.asarray(track, dtype=np.float64).ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Preview track {name!r} contains NaN or Inf values")
        peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        out_path = previews_dir / f"{safe_name}.wav"
        if peak <= 1.0:
            write_wav_safe(out_path, arr, fs, "PCM_16")
        else:
            sf.write(str(out_path), arr, fs, format="WAV", subtype="FLOAT")

    return previews_dir
