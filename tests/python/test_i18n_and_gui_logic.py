import sys
from pathlib import Path

from acoustic_ir.i18n import STRINGS, plot_labels_for, t
from acoustic_ir.registry import VARIANT_IDS


def test_i18n_en_and_zh_keys_match_exactly():
    assert set(STRINGS["en"].keys()) == set(STRINGS["zh"].keys())
    for vid in VARIANT_IDS:
        assert f"variant_{vid}_name" in STRINGS["en"]
        assert f"variant_{vid}_desc" in STRINGS["en"]
    for lang in ("en", "zh"):
        labels = plot_labels_for(lang)
        assert all(
            k in labels and labels[k]
            for k in (
                "title_top",
                "title_bottom",
                "xlabel",
                "ylabel_top",
                "ylabel_bottom",
                "mic_label",
            )
        )
    assert t("app_title", "en") != t("app_title", "zh")


def test_i18n_format_and_fallback():
    assert t("status_progress", "en", stage="loading", pct=50) != "status_progress"
    assert t("nonexistent_key_xyz", "en") == "nonexistent_key_xyz"
    assert t("app_title", "unknown_lang") == t("app_title", "en")


def test_gui_module_metadata_and_safe_folder_open(monkeypatch, tmp_path):
    from acoustic_ir import gui

    assert gui.DEFAULT_CHECKED_VARIANTS == (
        "merged",
        "vic_orig",
        "cuki_py_m",
        "octave_mph",
    )
    assert set(gui.GEAR_PRESETS.keys()) == {
        "keep_original",
        "universal_pedal",
        "classic_pedal",
        "compact_slot",
    }
    calls = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        gui.subprocess, "Popen", lambda args, **kw: calls.append((args, kw))
    )
    assert gui.open_folder_safe(tmp_path) is True
    assert calls == [(["xdg-open", str(tmp_path)], {})]


def test_format_diagnostic_matches_all_io_codes_in_en_and_zh():
    from acoustic_ir.gui import _format_diagnostic
    from acoustic_ir.models import Diagnostic

    emitted = [
        Diagnostic("error", "file_unreadable", {"role": "piezo", "path": "a.wav", "reason": "boom"}),
        Diagnostic("error", "duration_exceeds_limit", {"role": "mic", "duration_sec": 700.5, "max_duration_sec": 600.0}),
        Diagnostic(
            "error",
            "unsupported_resample_ratio",
            {
                "role": "piezo",
                "orig_sample_rate": 44100,
                "target_sample_rate": 48001,
                "up": 48001,
                "down": 44100,
                "max_ratio": 512,
            },
        ),
        Diagnostic("warning", "multichannel_extracted", {"role": "mic", "channels": 2}),
        Diagnostic("error", "silent_audio", {"role": "piezo", "peak": 0.0, "rms_dbfs": -240.0}),
        Diagnostic("error", "non_finite_audio", {"role": "mic"}),
        Diagnostic(
            "warning",
            "clipping_detected",
            {"role": "piezo", "clipped_samples": 120, "clip_ratio": 0.025},
        ),
        Diagnostic(
            "error",
            "sample_rate_mismatch",
            {"piezo_sample_rate": 44100, "mic_sample_rate": 48000},
        ),
        Diagnostic("warning", "nonstandard_hardware_rate", {"sample_rate": 96000}),
        Diagnostic("warning", "low_correlation", {"correlation_score": 0.08}),
        Diagnostic("warning", "low_headroom_pcm16", {"peak_dbfs": -24.5}),
    ]

    for lang in ("en", "zh"):
        for diag in emitted:
            rendered = _format_diagnostic(diag, lang)
            assert rendered != f"diag_{diag.code}"
            assert "{" not in rendered and "}" not in rendered
            if diag.code == "clipping_detected":
                assert "2.50%" in rendered
