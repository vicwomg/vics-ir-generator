"""Headless batch orchestrator service for acoustic IR generation jobs."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from acoustic_ir.analysis import (
    build_comparison_figure,
    build_reference_analysis,
    evaluate_variant,
)
from acoustic_ir.audition import prepare_audition_buffers
from acoustic_ir.dsp_legacy import (
    _compute_cuki_bld,
    _compute_cuki_stage1,
    _compute_cuki_stage2_m,
    compute_vic_original_ir,
)
from acoustic_ir.dsp_merged import compute_merged_ir
from acoustic_ir.dsp_octave import (
    _compute_irgeq,
    _compute_octave_itp,
    _compute_octave_mph,
    compute_octave_variants,
)
from acoustic_ir.io import (
    create_output_dir,
    export_preview_wavs,
    export_run_artifacts,
    load_and_validate_pair,
    normalize_ir,
)
from acoustic_ir.models import (
    GenerationRequest,
    GenerationResult,
    VariantDiagnostics,
    VariantOutcome,
    VariantSkipError,
    VariantSpec,
)
from acoustic_ir.registry import get_variant_spec, min_required_samples

_CUKI_FAMILY = ("cuki_py_std", "cuki_py_m", "cuki_py_bld")
_OCTAVE_FAMILY = ("octave_geq", "octave_mph", "octave_itp", "octave_jf45")

_DEFAULT_PLOT_LABELS: dict[str, str] = {
    "mic_label": "Target Mic",
    "title_top": "Frequency Response (Smoothed, Loudness-Aligned)",
    "ylabel_top": "Level (dB)",
    "title_bottom": "Residual vs Target Mic (0 dB = exact match)",
    "xlabel": "Frequency (Hz)",
    "ylabel_bottom": "Error (dB)",
}


def _emit(
    progress_cb: Callable[[str, float], None] | None,
    stage: str,
    fraction: float,
) -> None:
    if progress_cb is not None:
        progress_cb(stage, max(0.0, min(1.0, float(fraction))))


def _is_cancelled(cancel_event: threading.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _validate_ir(ir: np.ndarray, expected_len: int) -> np.ndarray:
    arr = np.asarray(ir, dtype=np.float64).ravel()
    if arr.size != expected_len:
        raise RuntimeError(f"Expected IR length {expected_len}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Generated IR contains NaN or Inf values.")
    return arr


def _resolve_output_dir(request: GenerationRequest) -> Path:
    if request.output_dir is None:
        return create_output_dir(Path(request.piezo_path).parent)
    out_dir = Path(request.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _run_derived_family(
    family_specs: list[VariantSpec],
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int,
    stage1_fn: Callable[[], Any],
    derived_fns: dict[str, Callable[[Any], np.ndarray]],
    outcomes_by_id: dict[str, VariantOutcome],
) -> None:
    """Run a shared Stage-1 helper once, isolating each derived variant."""
    eligible: list[VariantSpec] = []
    n_samples = min(len(piezo), len(mic))
    for spec in family_specs:
        required = min_required_samples(spec, fs)
        if n_samples < required:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                message=(
                    f"Audio too short: {n_samples / fs:.2f}s available, "
                    f"{required / fs:.2f}s required."
                ),
            )
        else:
            eligible.append(spec)

    if not eligible:
        return

    t0 = time.perf_counter()
    try:
        shared = stage1_fn()
        stage1_elapsed = time.perf_counter() - t0
    except VariantSkipError as exc:
        elapsed = time.perf_counter() - t0
        for spec in eligible:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                diagnostics=VariantDiagnostics(elapsed_sec=elapsed),
                message=str(exc),
            )
        return
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        for spec in eligible:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="error",
                diagnostics=VariantDiagnostics(elapsed_sec=elapsed),
                message=str(exc),
            )
        return

    shared_per_variant = stage1_elapsed / float(max(1, len(eligible)))
    for spec in eligible:
        vt0 = time.perf_counter()
        try:
            ir_raw = _validate_ir(derived_fns[spec.id](shared), ir_length)
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="ok",
                ir_raw=ir_raw,
                diagnostics=VariantDiagnostics(
                    elapsed_sec=shared_per_variant + (time.perf_counter() - vt0)
                ),
            )
        except VariantSkipError as exc:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                diagnostics=VariantDiagnostics(
                    elapsed_sec=shared_per_variant + (time.perf_counter() - vt0)
                ),
                message=str(exc),
            )
        except Exception as exc:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="error",
                diagnostics=VariantDiagnostics(
                    elapsed_sec=shared_per_variant + (time.perf_counter() - vt0)
                ),
                message=str(exc),
            )


def _run_batch_family(
    family_specs: list[VariantSpec],
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int,
    runner: Callable[[list[str]], dict[str, np.ndarray]],
    outcomes_by_id: dict[str, VariantOutcome],
) -> None:
    eligible: list[VariantSpec] = []
    n_samples = min(len(piezo), len(mic))
    for spec in family_specs:
        required = min_required_samples(spec, fs)
        if n_samples < required:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                message=(
                    f"Audio too short: {n_samples / fs:.2f}s available, "
                    f"{required / fs:.2f}s required."
                ),
            )
        else:
            eligible.append(spec)

    if not eligible:
        return

    t0 = time.perf_counter()
    try:
        generated = runner([spec.id for spec in eligible])
        elapsed = time.perf_counter() - t0
    except VariantSkipError as exc:
        elapsed = time.perf_counter() - t0
        for spec in eligible:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                diagnostics=VariantDiagnostics(elapsed_sec=elapsed),
                message=str(exc),
            )
        return
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        for spec in eligible:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="error",
                diagnostics=VariantDiagnostics(elapsed_sec=elapsed),
                message=str(exc),
            )
        return

    per_variant_elapsed = elapsed / float(max(1, len(eligible)))
    for spec in eligible:
        if spec.id not in generated:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="error",
                diagnostics=VariantDiagnostics(elapsed_sec=per_variant_elapsed),
                message=f"Family runner did not return variant {spec.id!r}.",
            )
            continue
        try:
            ir_raw = _validate_ir(generated[spec.id], ir_length)
        except Exception as exc:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="error",
                diagnostics=VariantDiagnostics(elapsed_sec=per_variant_elapsed),
                message=str(exc),
            )
            continue
        outcomes_by_id[spec.id] = VariantOutcome(
            spec=spec,
            status="ok",
            ir_raw=ir_raw,
            diagnostics=VariantDiagnostics(elapsed_sec=per_variant_elapsed),
        )


def run_generation_job(
    request: GenerationRequest,
    progress_cb: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
    plot_labels: dict[str, str] | None = None,
) -> GenerationResult:
    """Execute a complete headless IR generation, evaluation, and export job."""
    if _is_cancelled(cancel_event):
        from acoustic_ir.models import PreflightReport

        return GenerationResult(
            request=request,
            preflight=PreflightReport(ok=False, warnings=[], errors=[]),
            cancelled=True,
        )

    _emit(progress_cb, "loading", 0.05)
    piezo_track, mic_track, preflight = load_and_validate_pair(
        request.piezo_path,
        request.mic_path,
        target_sample_rate=request.target_sample_rate,
    )
    if not preflight.ok or piezo_track is None or mic_track is None:
        return GenerationResult(
            request=request,
            preflight=preflight,
            cancelled=False,
        )

    if _is_cancelled(cancel_event):
        return GenerationResult(
            request=request,
            preflight=preflight,
            sample_rate=piezo_track.sample_rate,
            cancelled=True,
        )

    fs = piezo_track.sample_rate
    piezo = piezo_track.samples
    mic = mic_track.samples
    n_samples = min(len(piezo), len(mic))

    # Deduplicate requested variants while preserving user order for final list.
    ordered_specs: list[VariantSpec] = []
    seen_ids: set[str] = set()
    for vid in request.selected_variants:
        spec = get_variant_spec(vid)
        if spec.id not in seen_ids:
            seen_ids.add(spec.id)
            ordered_specs.append(spec)

    outcomes_by_id: dict[str, VariantOutcome] = {}
    spec_by_id = {s.id: s for s in ordered_specs}

    def _cancelled_result() -> GenerationResult:
        return GenerationResult(
            request=request,
            preflight=preflight,
            sample_rate=fs,
            outcomes=[outcomes_by_id[s.id] for s in ordered_specs if s.id in outcomes_by_id],
            cancelled=True,
        )

    # 1. merged
    if "merged" in spec_by_id:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        _emit(progress_cb, "variant:merged", 0.15)
        spec = spec_by_id["merged"]
        required = min_required_samples(spec, fs)
        if n_samples < required:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                message=(
                    f"Audio too short: {n_samples / fs:.2f}s available, "
                    f"{required / fs:.2f}s required."
                ),
            )
        else:
            t0 = time.perf_counter()
            try:
                ir_raw, diag = compute_merged_ir(
                    piezo, mic, fs, ir_length=request.ir_length, smoothing=request.smoothing
                )
                ir_raw = _validate_ir(ir_raw, request.ir_length)
                outcomes_by_id[spec.id] = VariantOutcome(
                    spec=spec,
                    status="ok",
                    ir_raw=ir_raw,
                    diagnostics=diag,
                )
            except VariantSkipError as exc:
                outcomes_by_id[spec.id] = VariantOutcome(
                    spec=spec,
                    status="skipped",
                    diagnostics=VariantDiagnostics(elapsed_sec=time.perf_counter() - t0),
                    message=str(exc),
                )
            except Exception as exc:
                outcomes_by_id[spec.id] = VariantOutcome(
                    spec=spec,
                    status="error",
                    diagnostics=VariantDiagnostics(elapsed_sec=time.perf_counter() - t0),
                    message=str(exc),
                )

    # 2. vic_orig
    if "vic_orig" in spec_by_id:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        _emit(progress_cb, "variant:vic_orig", 0.30)
        spec = spec_by_id["vic_orig"]
        required = min_required_samples(spec, fs)
        if n_samples < required:
            outcomes_by_id[spec.id] = VariantOutcome(
                spec=spec,
                status="skipped",
                message=(
                    f"Audio too short: {n_samples / fs:.2f}s available, "
                    f"{required / fs:.2f}s required."
                ),
            )
        else:
            t0 = time.perf_counter()
            try:
                ir_raw = compute_vic_original_ir(
                    piezo, mic, fs, ir_length=request.ir_length, smoothing=request.smoothing
                )
                ir_raw = _validate_ir(ir_raw, request.ir_length)
                outcomes_by_id[spec.id] = VariantOutcome(
                    spec=spec,
                    status="ok",
                    ir_raw=ir_raw,
                    diagnostics=VariantDiagnostics(elapsed_sec=time.perf_counter() - t0),
                )
            except VariantSkipError as exc:
                outcomes_by_id[spec.id] = VariantOutcome(
                    spec=spec,
                    status="skipped",
                    diagnostics=VariantDiagnostics(elapsed_sec=time.perf_counter() - t0),
                    message=str(exc),
                )
            except Exception as exc:
                outcomes_by_id[spec.id] = VariantOutcome(
                    spec=spec,
                    status="error",
                    diagnostics=VariantDiagnostics(elapsed_sec=time.perf_counter() - t0),
                    message=str(exc),
                )

    # 3. cuki_py_* family (isolated per derived variant)
    cuki_specs = [spec_by_id[vid] for vid in _CUKI_FAMILY if vid in spec_by_id]
    if cuki_specs:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        _emit(progress_cb, "family:cuki_py", 0.45)
        _run_derived_family(
            cuki_specs,
            piezo,
            mic,
            fs,
            request.ir_length,
            lambda: _compute_cuki_stage1(piezo, mic, fs, request.ir_length),
            {
                "cuki_py_std": lambda s: s[0].copy(),
                "cuki_py_bld": lambda s: _compute_cuki_bld(s[0]),
                "cuki_py_m": lambda s: _compute_cuki_stage2_m(s[1], s[2], fs, s[0]),
            },
            outcomes_by_id,
        )

    # 4. octave_* family (run shared GEQ/MPh/itp group with per-variant isolation
    #    and separately from jf45 so a failure in one variant never discards others).
    octave_shared_specs = [
        spec_by_id[vid]
        for vid in ("octave_geq", "octave_mph", "octave_itp")
        if vid in spec_by_id
    ]
    if octave_shared_specs:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        _emit(progress_cb, "family:octave_geq", 0.60)
        _run_derived_family(
            octave_shared_specs,
            piezo,
            mic,
            fs,
            request.ir_length,
            lambda: _compute_irgeq(
                np.asarray(piezo, dtype=np.float64).ravel(),
                np.asarray(mic, dtype=np.float64).ravel(),
                fs,
                request.ir_length,
            ),
            {
                "octave_geq": lambda ir_geq: ir_geq,
                "octave_mph": lambda ir_geq: _compute_octave_mph(ir_geq),
                "octave_itp": lambda ir_geq: _compute_octave_itp(ir_geq, fs),
            },
            outcomes_by_id,
        )

    if "octave_jf45" in spec_by_id:
        if _is_cancelled(cancel_event):
            return _cancelled_result()
        _emit(progress_cb, "variant:octave_jf45", 0.70)
        _run_batch_family(
            [spec_by_id["octave_jf45"]],
            piezo,
            mic,
            fs,
            request.ir_length,
            lambda vids: compute_octave_variants(
                piezo, mic, fs, ir_length=request.ir_length, variant_ids=vids
            ),
            outcomes_by_id,
        )

    if _is_cancelled(cancel_event):
        return _cancelled_result()

    # Evaluate all ok variants on the same full signal via ReferenceAnalysis.
    _emit(progress_cb, "evaluating", 0.80)
    ref = build_reference_analysis(mic, fs)
    outcomes: list[VariantOutcome] = [outcomes_by_id[s.id] for s in ordered_specs]
    ir_map: dict[str, np.ndarray] = {}
    variant_curves: list[tuple[str, str, np.ndarray, float]] = []

    best_id: str | None = None
    best_rmse = math.inf

    for outcome in outcomes:
        if outcome.status != "ok" or outcome.ir_raw is None:
            continue
        metrics, welch_db = evaluate_variant(outcome.ir_raw, piezo, ref)
        ir_exported, norm_diags = normalize_ir(
            outcome.ir_raw,
            request.normalization,
            p_ref=piezo,
            bit_depth=request.bit_depth,
        )
        for diag in norm_diags:
            if diag.code == "low_headroom_pcm16" and any(
                w.code == "low_headroom_pcm16" for w in preflight.warnings
            ):
                continue
            preflight.warnings.append(diag)
        outcome.metrics = metrics
        outcome.welch_db = welch_db
        outcome.ir_exported = ir_exported
        ir_map[outcome.spec.id] = outcome.ir_raw
        label = f"{outcome.spec.filename_token} (RMSE {metrics.rmse_guitar_db:.2f} dB)"
        variant_curves.append((outcome.spec.id, label, welch_db, metrics.rmse_guitar_db))

        if math.isfinite(metrics.rmse_guitar_db) and metrics.rmse_guitar_db < best_rmse:
            best_rmse = metrics.rmse_guitar_db
            best_id = outcome.spec.id

    _emit(progress_cb, "audition", 0.88)
    audition = prepare_audition_buffers(piezo, mic, ir_map, fs)

    labels = dict(_DEFAULT_PLOT_LABELS)
    if plot_labels:
        labels.update(plot_labels)
    figure = build_comparison_figure(ref.welch_freqs, ref.mic_welch_db, variant_curves, labels)

    out_dir = _resolve_output_dir(request)
    result = GenerationResult(
        request=request,
        preflight=preflight,
        sample_rate=fs,
        outcomes=outcomes,
        recommended_variant_id=best_id,
        output_dir=out_dir,
        ref_welch_freqs=ref.welch_freqs,
        ref_mic_welch_db=ref.mic_welch_db,
        audition=audition,
        cancelled=False,
    )

    _emit(progress_cb, "exporting", 0.94)
    export_run_artifacts(result, request, figure=figure)
    if request.export_previews:
        export_preview_wavs(audition, out_dir)

    _emit(progress_cb, "done", 1.0)
    return result
