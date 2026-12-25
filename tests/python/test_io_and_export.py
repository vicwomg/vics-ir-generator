from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from matplotlib.figure import Figure

from acoustic_ir.io import (
    create_output_dir,
    export_preview_wavs,
    export_run_artifacts,
    format_ir_filename,
    format_sample_rate_token,
    load_and_validate_pair,
    normalize_ir,
    sanitize_stem,
    write_wav_safe,
)
from acoustic_ir.models import (
    AuditionBuffers,
    GenerationRequest,
    GenerationResult,
    PreflightReport,
    VariantDiagnostics,
    VariantMetrics,
    VariantOutcome,
    VariantSpec,
)
from conftest import make_synth_guitar_pair


def test_preflight_blocks_nan_silence_and_mismatched_rate(tmp_path: Path) -> None:
    # Review Focus #3: NaN & all-zero blocking
    p_nan = np.zeros(48000)
    p_nan[10] = np.nan
    m_ok = np.ones(48000) * 0.1
    sf.write(tmp_path / "nan.wav", p_nan, 48000, subtype="FLOAT")
    sf.write(tmp_path / "zero.wav", np.zeros(48000), 48000, subtype="PCM_24")
    sf.write(tmp_path / "ok48.wav", m_ok, 48000, subtype="PCM_24")
    sf.write(tmp_path / "ok44.wav", m_ok, 44100, subtype="PCM_24")

    _, _, rep_nan = load_and_validate_pair(tmp_path / "nan.wav", tmp_path / "ok48.wav")
    assert not rep_nan.ok and any(e.code == "non_finite_audio" for e in rep_nan.errors)
    _, _, rep_zero = load_and_validate_pair(tmp_path / "zero.wav", tmp_path / "ok48.wav")
    assert not rep_zero.ok and any(e.code == "silent_audio" for e in rep_zero.errors)
    _, _, rep_sr = load_and_validate_pair(
        tmp_path / "ok44.wav",
        tmp_path / "ok48.wav",
        target_sample_rate=None,
    )
    assert not rep_sr.ok and any(e.code == "sample_rate_mismatch" for e in rep_sr.errors)


def test_stereo_extraction_warning_and_pre_resampling(tmp_path: Path) -> None:
    p, m, _, _ = make_synth_guitar_pair(fs=44100, duration_sec=6.0)
    stereo_p = np.column_stack([p, np.zeros_like(p)])
    sf.write(tmp_path / "p_st.wav", stereo_p, 44100, subtype="PCM_24")
    sf.write(tmp_path / "m.wav", m, 44100, subtype="PCM_24")
    tp, tm, rep = load_and_validate_pair(
        tmp_path / "p_st.wav",
        tmp_path / "m.wav",
        target_sample_rate=48000,
    )
    assert rep.ok and tp is not None and tm is not None
    assert tp.sample_rate == 48000 and tm.sample_rate == 48000
    assert tp.samples.base is None  # copied, not holding channel 1 view
    assert any(w.code == "multichannel_extracted" for w in rep.warnings)


def test_coprime_resample_guard_blocks_oom(tmp_path: Path) -> None:
    x = np.sin(2 * np.pi * 440 * np.arange(44099) / 44099.0)
    sf.write(tmp_path / "odd.wav", x, 44099, subtype="PCM_24")
    _, _, rep = load_and_validate_pair(
        tmp_path / "odd.wav",
        tmp_path / "odd.wav",
        target_sample_rate=48000,
    )
    assert not rep.ok and any(e.code == "unsupported_resample_ratio" for e in rep.errors)


def test_filename_sanitization_and_rate_tokens() -> None:
    # Review Focus #2: CJK fallback & Windows reserved names
    assert sanitize_stem("木吉他拾音器") == "guitar"
    assert sanitize_stem("CON") == "ir_CON"
    assert sanitize_stem("My Martin D-28 Take #1!!!") == "My_Martin_D_28_T"
    assert format_sample_rate_token(44100) == "44k1"
    assert format_sample_rate_token(48000) == "48k"
    assert format_sample_rate_token(96000) == "96k"
    assert (
        format_ir_filename("guitar", "Merged", 48000, 2048, "PCM_24", "peak_095")
        == "guitar_Merged_48k_2048_24b.wav"
    )
    assert (
        format_ir_filename("guitar", "Octave_GEQ", 44100, 1024, "PCM_24", "unity_rms")
        == "guitar_Octave_GEQ_44k1_1024_24b_uni.wav"
    )


def test_wav_subtypes_unity_rms_and_dir_collision(tmp_path: Path) -> None:
    ir = np.zeros(2048)
    ir[0] = 0.8
    for subtype in ("PCM_16", "PCM_24", "FLOAT"):
        p = tmp_path / f"test_{subtype}.wav"
        write_wav_safe(p, ir, 48000, subtype, expected_length=2048)
        info = sf.info(p)
        assert (
            info.format == "WAV"
            and info.subtype == subtype
            and info.frames == 2048
            and info.channels == 1
        )
    p_ref = np.sin(2 * np.pi * 220 * np.arange(48000) / 48000.0) * 0.2
    ir_uni, diags = normalize_ir(ir * 0.01, "unity_rms", p_ref=p_ref, bit_depth="PCM_16")
    assert np.max(np.abs(ir_uni)) <= 0.95 and np.all(np.isfinite(ir_uni))
    assert any(d.code == "low_headroom_pcm16" for d in diags) or np.max(np.abs(ir_uni)) >= 10 ** (-18 / 20)
    ts = datetime(2026, 12, 26, 10, 0, 0)
    d1 = create_output_dir(tmp_path, ts)
    d2 = create_output_dir(tmp_path, ts)
    assert d1.name == "IR_Output_20261226_100000" and d2.name == "IR_Output_20261226_100000_01"


def test_export_run_artifacts_and_previews(tmp_path: Path) -> None:
    piezo_path = tmp_path / "My_Guitar.wav"
    mic_path = tmp_path / "My_Mic.wav"
    spec = VariantSpec(
        id="merged",
        group="merged",
        filename_token="Merged",
        uses_smoothing=True,
        min_duration_sec=1.0,
    )
    ir = np.zeros(2048, dtype=np.float64)
    ir[0] = 0.95
    outcome = VariantOutcome(
        spec=spec,
        status="ok",
        ir_raw=ir,
        ir_exported=ir,
        metrics=VariantMetrics(
            rmse_guitar_db=1.2,
            max_dev_guitar_db=3.4,
            raw_gain_offset_db=-0.5,
        ),
        diagnostics=VariantDiagnostics(elapsed_sec=0.25, active_frames=12),
    )
    req = GenerationRequest(
        piezo_path=piezo_path,
        mic_path=mic_path,
        output_dir=tmp_path / "out",
        selected_variants=["merged"],
        ir_length=2048,
        target_sample_rate=48000,
        bit_depth="PCM_24",
        normalization="peak_095",
        export_previews=True,
    )
    result = GenerationResult(
        request=req,
        preflight=PreflightReport(ok=True, warnings=[], errors=[]),
        sample_rate=48000,
        outcomes=[outcome],
        recommended_variant_id="merged",
    )

    fig = Figure(figsize=(4, 2))
    ax = fig.add_subplot(111)
    ax.plot([0, 1, 2], [0, 1, 0])

    out_dir = export_run_artifacts(result, req, figure=fig)
    assert out_dir.exists()
    assert (out_dir / "comparison_plot.png").exists()
    summary_path = out_dir / "run_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["recommended_variant_id"] == "merged"
    assert summary["sample_rate"] == 48000
    assert summary["variants"][0]["status"] == "ok"
    assert outcome.exported_path is not None and outcome.exported_path.exists()

    audition = AuditionBuffers(
        sample_rate=48000,
        clip_start_sec=0.0,
        clip_duration_sec=0.1,
        tracks={
            "piezo": np.zeros(4800, dtype=np.float64),
            "merged": np.full(4800, 0.25, dtype=np.float64),
        },
    )
    previews_dir = export_preview_wavs(audition, out_dir)
    assert (previews_dir / "piezo.wav").exists()
    assert (previews_dir / "merged.wav").exists()
    assert sf.info(previews_dir / "merged.wav").subtype == "PCM_16"


def test_preflight_extra_warnings_and_errors(tmp_path: Path) -> None:
    fs = 48000
    t = np.arange(fs) / fs
    clipped = np.full(fs, 1.0, dtype=np.float64)
    ok = 0.2 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "clipped.wav", clipped, fs, subtype="FLOAT")
    sf.write(tmp_path / "ok.wav", ok, fs, subtype="PCM_24")

    _, _, rep_missing = load_and_validate_pair(tmp_path / "missing.wav", tmp_path / "ok.wav")
    assert not rep_missing.ok and any(e.code == "file_unreadable" for e in rep_missing.errors)

    _, _, rep_dur = load_and_validate_pair(
        tmp_path / "ok.wav",
        tmp_path / "ok.wav",
        max_duration_sec=0.5,
    )
    assert not rep_dur.ok and any(e.code == "duration_exceeds_limit" for e in rep_dur.errors)

    _, _, rep_clip = load_and_validate_pair(tmp_path / "clipped.wav", tmp_path / "ok.wav")
    assert rep_clip.ok and any(w.code == "clipping_detected" for w in rep_clip.warnings)

    sf.write(tmp_path / "fs96.wav", ok[:fs], 96000, subtype="PCM_24")
    _, _, rep_ns = load_and_validate_pair(tmp_path / "fs96.wav", tmp_path / "fs96.wav")
    assert rep_ns.ok and any(w.code == "nonstandard_hardware_rate" for w in rep_ns.warnings)

    _, _, rep_bad_sr = load_and_validate_pair(
        tmp_path / "ok.wav",
        tmp_path / "ok.wav",
        target_sample_rate=0,
    )
    assert not rep_bad_sr.ok and any(
        e.code == "unsupported_resample_ratio" for e in rep_bad_sr.errors
    )
