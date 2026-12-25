from __future__ import annotations

import sys

import numpy as np

from acoustic_ir.analysis import (
    build_comparison_figure,
    build_reference_analysis,
    evaluate_variant,
)
from conftest import make_synth_guitar_pair


def test_reference_analysis_and_identity_zero_rmse():
    p, m, true_ir, fs = make_synth_guitar_pair(fs=48000, duration_sec=10.0, lag_samples=0)
    ref = build_reference_analysis(m, fs)
    np.testing.assert_array_equal(ref.guitar_mask, (ref.fm >= 70.0) & (ref.fm <= 16000.0))
    np.testing.assert_array_equal(ref.align_mask, (ref.fm >= 80.0) & (ref.fm <= 12000.0))
    assert np.any(ref.guitar_mask) and np.any(ref.align_mask)
    metrics, curve = evaluate_variant(true_ir * 0.25, p, ref)  # scaled IR still aligns to ~0 dB RMSE
    assert metrics.rmse_guitar_db < 0.25
    assert metrics.max_dev_guitar_db < 0.5
    assert curve.shape == ref.welch_freqs.shape


def test_comparison_figure_is_pure_oo_and_saves_png(tmp_path):
    freqs = np.linspace(0, 24000, 4097)
    mic_db = -20.0 - 0.0005 * freqs
    curves = [
        ("merged", "Merged (0.42 dB)", mic_db + 0.3, 0.42),
        ("vic_orig", "VicOrig (1.85 dB)", mic_db - 1.5, 1.85),
    ]
    labels = {
        "title_top": "Frequency Response (Smoothed, Loudness-Aligned)",
        "title_bottom": "Residual vs Target Mic (0 dB = exact match)",
        "xlabel": "Frequency (Hz)",
        "ylabel_top": "Level (dB)",
        "ylabel_bottom": "Error (dB)",
        "mic_label": "Target Mic",
    }
    fig = build_comparison_figure(freqs, mic_db, curves, labels)
    assert len(fig.axes) == 2
    out_png = tmp_path / "plot.png"
    fig.savefig(out_png, dpi=150)
    assert out_png.stat().st_size > 1000
    assert "matplotlib.pyplot" not in sys.modules


def test_comparison_figure_handles_empty_variant_curves(tmp_path):
    freqs = np.linspace(0, 24000, 4097)
    mic_db = -25.0 - 0.0004 * freqs
    labels = {
        "title_top": "Frequency Response (Smoothed, Loudness-Aligned)",
        "title_bottom": "Residual vs Target Mic (0 dB = exact match)",
        "xlabel": "Frequency (Hz)",
        "ylabel_top": "Level (dB)",
        "ylabel_bottom": "Error (dB)",
        "mic_label": "Target Mic",
    }
    fig = build_comparison_figure(freqs, mic_db, [], labels)
    assert len(fig.axes) == 2
    out_png = tmp_path / "empty_plot.png"
    fig.savefig(out_png, dpi=150)
    assert out_png.stat().st_size > 1000
    assert "matplotlib.pyplot" not in sys.modules
