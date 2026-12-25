"""Tests for shared DSP primitives in acoustic_ir.dsp_filters."""

from __future__ import annotations

import sys

import numpy as np
from scipy import signal

from acoustic_ir.dsp_filters import (
    cepstral_minimum_phase,
    gcc_phat_lag,
    half_blackman_window,
    iso_third_octave_bands,
    peaking_eq_octave_coeffs,
    smooth_log_magnitude_onesided,
    sos_bandpass_bank,
)
from conftest import make_synth_guitar_pair


def test_iso_bands_cover_20khz_at_48k_and_stay_below_nyquist():
    fm, f1, f2 = iso_third_octave_bands(48000)
    assert np.all(f2 >= 20.0)
    assert np.all(f2 < 0.99 * 24000)
    assert fm[-1] > 18000.0  # includes 20 kHz band at 48 kHz
    bank = sos_bandpass_bank(f1, f2, 48000)
    assert len(bank) == len(fm)
    # SOS remains finite at 192 kHz low band
    _, f1_192, f2_192 = iso_third_octave_bands(192000)
    sos_low = sos_bandpass_bank(f1_192[:1], f2_192[:1], 192000)[0]
    imp = np.zeros(4096)
    imp[0] = 1.0
    assert np.all(np.isfinite(signal.sosfilt(sos_low, imp)))


def test_peaking_eq_matches_gain_at_center_and_unity_at_dc_nyquist():
    for gain_db in (-9.0, 0.0, 6.0):
        b, a = peaking_eq_octave_coeffs(1000.0, gain_db, 4.0, 48000)
        _, h = signal.freqz(b, a, worN=[10.0, 1000.0, 23990.0], fs=48000)
        db = 20 * np.log10(np.abs(h))
        assert np.isclose(db[1], gain_db, atol=0.15)
        assert np.isclose(db[0], 0.0, atol=0.15)
        assert np.isclose(db[2], 0.0, atol=0.15)


def test_gcc_phat_handles_normal_inverted_and_negative_lag():
    rng = np.random.default_rng(7)
    ref = rng.standard_normal(48000)
    target = np.roll(ref, 37)
    lag, score, sign = gcc_phat_lag(ref, target, 48000)
    assert lag == 37 and score > 0.5 and sign == 1

    # 180-degree inverted polarity
    lag_inv, score_inv, sign_inv = gcc_phat_lag(ref, -target, 48000)
    assert lag_inv == 37 and score_inv > 0.5 and sign_inv == -1

    # Negative lag (target leads ref)
    target_early = np.roll(ref, -23)
    lag_neg, score_neg, sign_neg = gcc_phat_lag(ref, target_early, 48000)
    assert lag_neg == -23 and score_neg > 0.5 and sign_neg == 1


def test_gcc_phat_long_signal_and_silence_edge_cases():
    # Long signal (> 10 s) with silent edges and active middle
    fs = 48000
    rng = np.random.default_rng(11)
    ref = np.zeros(16 * fs, dtype=np.float64)
    ref[3 * fs : 13 * fs] = rng.standard_normal(10 * fs)
    target = np.zeros_like(ref)
    target[42:] = ref[:-42]
    lag, score, sign = gcc_phat_lag(ref, -target, fs)
    assert lag == 42 and score > 0.8 and sign == -1

    # Silent signal edge case returns safe defaults
    zeros = np.zeros(4096, dtype=np.float64)
    z_lag, z_score, z_sign = gcc_phat_lag(zeros, zeros, fs)
    assert z_lag == 0 and z_score == 0.0 and z_sign == 1

    # Realistic convolved guitar pair with inverted polarity
    piezo, mic, _, fs_g = make_synth_guitar_pair(
        fs=48000, duration_sec=12.0, lag_samples=28, polarity=-1, seed=42
    )
    g_lag, g_score, g_sign = gcc_phat_lag(piezo, mic, fs_g)
    assert abs(g_lag - 28) <= 2
    assert g_score > 0.1
    assert g_sign == -1


def test_onesided_smoothing_and_minphase_front_loads_energy():
    mag = np.ones(4097)
    mag[500] = 10.0
    sm = smooth_log_magnitude_onesided(mag, 1 / 3)
    assert sm.shape == mag.shape and sm[0] == 1.0 and sm[500] < 3.0
    assert np.allclose(smooth_log_magnitude_onesided(mag, 0.0), mag)

    ir = cepstral_minimum_phase(sm, n_cep=8192, is_magnitude=True)[:2048]
    assert np.all(np.isfinite(ir))
    assert np.argmax(np.abs(ir)) < 16  # minimum-phase energy near sample 0
    assert len(half_blackman_window(2048)) == 2048


def test_half_blackman_window_matches_legacy_formula():
    n = 2048
    nn2 = np.arange(0, 2 * n)
    expected = (
        0.42
        - 0.5 * np.cos(2 * np.pi * nn2 / (2 * n - 1))
        + 0.08 * np.cos(4 * np.pi * nn2 / (2 * n - 1))
    )[n - 1 : 2 * n - 1]
    actual = half_blackman_window(n)
    assert np.allclose(actual, expected, atol=1e-12)


def test_cepstral_minimum_phase_time_domain_mode():
    # Maximum-phase / delayed impulse should become minimum-phase (energy near sample 0)
    # while preserving magnitude spectrum and matching vics_ir_generator.to_minimum_phase
    n = 512
    ir_delayed = np.zeros(n, dtype=np.float64)
    b, a = signal.butter(2, 0.25)
    imp = np.zeros(256, dtype=np.float64)
    imp[0] = 1.0
    body = signal.lfilter(b, a, imp)
    ir_delayed[120 : 120 + len(body)] = body

    # Unpadded mode (n_cep=None): exact match to legacy vics_ir_generator.to_minimum_phase
    S = np.fft.fft(ir_delayed)
    real_cep = np.fft.ifft(np.log(np.abs(S) + 1e-10)).real
    w = np.zeros(n)
    w[0] = 1.0
    w[1 : n // 2] = 2.0
    w[n // 2] = 1.0
    legacy_min = np.fft.ifft(np.exp(np.fft.fft(real_cep * w))).real

    min_unpadded = cepstral_minimum_phase(ir_delayed, n_cep=None, is_magnitude=False)
    assert min_unpadded.shape == (n,)
    assert np.allclose(min_unpadded, legacy_min, atol=1e-12)
    assert np.argmax(np.abs(min_unpadded)) < 8

    # Zero-padded mode (n_cep=4*n): returns len(ir) samples with preserved magnitude
    min_padded = cepstral_minimum_phase(ir_delayed, n_cep=4 * n, is_magnitude=False)
    assert min_padded.shape == (n,)
    assert np.all(np.isfinite(min_padded))
    assert np.argmax(np.abs(min_padded)) < 8
    mag_orig = np.abs(np.fft.rfft(ir_delayed))
    mag_min = np.abs(np.fft.rfft(min_padded))
    assert np.allclose(mag_min, mag_orig, rtol=1e-2, atol=1e-3)


def test_dsp_filters_module_is_headless():
    assert "tkinter" not in sys.modules
    assert "matplotlib.pyplot" not in sys.modules
    assert "api" not in sys.modules
