"""Headless domain models for acoustic impulse response generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np


class VariantSkipError(ValueError):
    """Raised when an input signal cannot satisfy a variant's duration/segment rules."""


@dataclass
class AudioTrack:
    """Loaded and normalized mono audio track with source metadata."""

    samples: np.ndarray
    sample_rate: int
    orig_sample_rate: int
    orig_channels: int
    duration_sec: float
    peak_dbfs: float
    clipped_samples: int


@dataclass
class Diagnostic:
    """Structured preflight warning or error code with formatting parameters."""

    level: Literal["warning", "error"]
    code: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightReport:
    """Result of validating and aligning the piezo and microphone tracks."""

    ok: bool
    warnings: list[Diagnostic]
    errors: list[Diagnostic]
    estimated_lag_samples: int = 0
    correlation_score: float = 0.0
    polarity_sign: int = 1


@dataclass(frozen=True)
class VariantSpec:
    """Immutable metadata describing a supported IR generation algorithm."""

    id: str
    group: str
    filename_token: str
    uses_smoothing: bool
    min_duration_sec: float


@dataclass
class GenerationRequest:
    """Parameters specifying an IR generation run."""

    piezo_path: Path
    mic_path: Path
    output_dir: Path | None
    selected_variants: list[str]
    ir_length: int = 2048
    target_sample_rate: int | None = None
    bit_depth: Literal["PCM_16", "PCM_24", "FLOAT"] = "PCM_24"
    smoothing: float = 1 / 3
    normalization: Literal["peak_095", "unity_rms"] = "peak_095"
    export_previews: bool = False


@dataclass
class VariantMetrics:
    """Hold-out spectral accuracy and level metrics for a generated IR."""

    rmse_guitar_db: float
    max_dev_guitar_db: float
    raw_gain_offset_db: float


@dataclass
class VariantDiagnostics:
    """Runtime execution diagnostics for a single variant run."""

    elapsed_sec: float
    active_frames: int = 0
    clamped_bands: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VariantOutcome:
    """Execution outcome for one requested IR variant."""

    spec: VariantSpec
    status: Literal["ok", "skipped", "error"]
    ir_raw: np.ndarray | None = None
    ir_exported: np.ndarray | None = None
    exported_path: Path | None = None
    metrics: VariantMetrics | None = None
    welch_db: np.ndarray | None = None
    diagnostics: VariantDiagnostics | None = None
    message: str = ""


@dataclass
class AuditionBuffers:
    """In-memory audition clips for piezo, mic, and convolved IR previews."""

    sample_rate: int
    clip_start_sec: float
    clip_duration_sec: float
    tracks: dict[str, np.ndarray]


@dataclass
class GenerationResult:
    """Aggregate result of a complete IR generation job."""

    request: GenerationRequest
    preflight: PreflightReport
    sample_rate: int = 0
    outcomes: list[VariantOutcome] = field(default_factory=list)
    recommended_variant_id: str | None = None
    output_dir: Path | None = None
    ref_welch_freqs: np.ndarray | None = None
    ref_mic_welch_db: np.ndarray | None = None
    audition: AuditionBuffers | None = None
    cancelled: bool = False
