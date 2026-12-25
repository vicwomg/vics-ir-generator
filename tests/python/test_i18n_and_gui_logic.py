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
