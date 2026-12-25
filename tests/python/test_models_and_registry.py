import sys
from pathlib import Path

import numpy as np
import pytest

from acoustic_ir.models import GenerationRequest, VariantSpec
from acoustic_ir.registry import (
    VARIANT_IDS,
    get_variant_spec,
    list_variants_by_group,
    min_required_samples,
)
from conftest import make_synth_guitar_pair


def test_registry_contains_all_nine_variants_in_expected_groups():
    assert VARIANT_IDS == (
        "merged",
        "vic_orig",
        "cuki_py_std",
        "cuki_py_m",
        "cuki_py_bld",
        "octave_geq",
        "octave_mph",
        "octave_itp",
        "octave_jf45",
    )
    grouped = list_variants_by_group()
    assert list(grouped.keys()) == ["recommended", "repo_baselines", "octave_pure_py"]
    assert get_variant_spec("merged").uses_smoothing is True
    assert get_variant_spec("vic_orig").uses_smoothing is True
    assert get_variant_spec("octave_geq").uses_smoothing is False


def test_min_required_samples_scales_for_jf45():
    jf45 = get_variant_spec("octave_jf45")
    assert min_required_samples(jf45, 44100) == 17 * 131072
    assert min_required_samples(jf45, 48000) == 17 * 131072
    assert min_required_samples(get_variant_spec("cuki_py_std"), 48000) == 20 * 48000
    assert min_required_samples(get_variant_spec("merged"), 48000) == 4 * 48000


def test_models_and_registry_stay_headless_and_ui_free():
    spec = get_variant_spec("merged")
    assert not hasattr(spec, "i18n_name_key")
    assert "tkinter" not in sys.modules
    assert "matplotlib.pyplot" not in sys.modules


def test_generation_request_defaults():
    req = GenerationRequest(
        piezo_path=Path("p.wav"),
        mic_path=Path("m.wav"),
        output_dir=None,
        selected_variants=["merged"],
    )
    assert req.ir_length == 2048
    assert req.bit_depth == "PCM_24"
    assert req.normalization == "peak_095"
    assert req.target_sample_rate is None
    assert pytest.approx(req.smoothing, rel=1e-6) == 1 / 3


def test_synth_guitar_pair_meets_band_amplitude_and_minphase_properties():
    piezo, mic, true_ir, fs = make_synth_guitar_pair(
        fs=48000,
        duration_sec=12.0,
        lag_samples=28,
        add_bumps=False,
        polarity=1,
        gain=1.0,
        seed=42,
    )
    assert fs == 48000
    assert len(piezo) == 12 * 48000
    assert len(mic) == 12 * 48000
    assert len(true_ir) == 2048
    assert np.argmax(np.abs(true_ir)) <= 2
    assert 0.35 <= float(np.max(np.abs(piezo))) <= 0.75
    assert 0.35 <= float(np.max(np.abs(mic))) <= 0.75
    # Verify 0.5 s silence gap at [7.5, 8.0) s
    assert np.max(np.abs(piezo[int(7.5 * fs) : int(8.0 * fs)])) == 0.0


def test_synth_guitar_pair_polarity_bumps_and_write_wav_pair(write_wav_pair):
    p1, m1, _, fs = make_synth_guitar_pair(
        fs=44100, duration_sec=6.0, lag_samples=28, add_bumps=False, polarity=1, gain=1.0, seed=7
    )
    p2, m2, _, _ = make_synth_guitar_pair(
        fs=44100, duration_sec=6.0, lag_samples=28, add_bumps=False, polarity=-1, gain=1.0, seed=7
    )
    assert np.allclose(p1, p2)
    assert np.allclose(m1, -m2)

    _, m_bumps, _, _ = make_synth_guitar_pair(
        fs=44100, duration_sec=6.0, lag_samples=28, add_bumps=True, polarity=1, gain=1.0, seed=7
    )
    diff = m_bumps - m1
    assert np.max(np.abs(diff)) > 0.5

    p_path, m_path = write_wav_pair(p1, m1, fs=fs)
    assert p_path.exists() and m_path.exists()
