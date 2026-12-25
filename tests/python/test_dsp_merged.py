from __future__ import annotations

import numpy as np
import pytest
from conftest import make_synth_guitar_pair
from scipy import signal

from acoustic_ir.dsp_filters import gcc_phat_lag, iso_third_octave_bands, sos_bandpass_bank
from acoustic_ir.dsp_merged import compute_merged_ir


def _holdout_rmse_db(
    piezo_eval: np.ndarray,
    mic_eval: np.ndarray,
    ir: np.ndarray,
    fs: int,
) -> float:
    """Compute 1/3-octave loudness-aligned RMSE (dB) over 70 Hz–16 kHz."""
    p = np.asarray(piezo_eval, dtype=np.float64) - float(np.mean(piezo_eval))
    m = np.asarray(mic_eval, dtype=np.float64) - float(np.mean(mic_eval))
    lag, corr, _ = gcc_phat_lag(p, m, fs, max_lag_sec=0.05)
    if corr >= 0.15 and lag != 0:
        if lag > 0:
            p = p[:-lag]
            m = m[lag:]
        else:
            p = p[-lag:]
            m = m[:lag]

    proc = signal.oaconvolve(p, ir, mode="full")[: len(p)]
    fm, f1, f2 = iso_third_octave_bands(fs, max_band_index=44)
    guitar_mask = (fm >= 70.0) & (fm <= 16000.0)
    sos_bank = sos_bandpass_bank(f1[guitar_mask], f2[guitar_mask], fs)

    diffs = np.empty(len(sos_bank), dtype=np.float64)
    for i, sos in enumerate(sos_bank):
        ym = signal.sosfilt(sos, m)
        yp = signal.sosfilt(sos, proc)
        pm = float(np.mean(ym * ym))
        pp = float(np.mean(yp * yp))
        diffs[i] = 10.0 * np.log10(pm + 1e-12) - 10.0 * np.log10(pp + 1e-12)

    diffs -= float(np.mean(diffs))
    return float(np.sqrt(np.mean(diffs * diffs)))


@pytest.mark.parametrize("ir_length", [512, 1024, 2048, 4096])
def test_merged_holdout_rmse_under_1db_across_all_ir_lengths(ir_length: int) -> None:
    piezo, mic, _true_ir, fs = make_synth_guitar_pair(fs=48000, duration_sec=60.0)
    split = int(48.0 * fs)
    ir, diag = compute_merged_ir(piezo[:split], mic[:split], fs, ir_length=ir_length)

    assert len(ir) == ir_length
    assert np.all(np.isfinite(ir))
    assert int(np.argmax(np.abs(ir))) < 32
    assert abs(float(ir[-1])) < 1e-3
    assert diag.elapsed_sec >= 0.0
    assert diag.active_frames > 0
    assert diag.extra["stage2_regressed"] is False
    assert isinstance(diag.extra["stage2_improved"], bool)

    rmse = _holdout_rmse_db(piezo[split:], mic[split:], ir, fs)
    assert rmse < 1.0, f"ir_length={ir_length}: hold-out RMSE {rmse:.3f} dB >= 1.0 dB"


def test_merged_resists_bumps_and_beats_uncorrected_baseline() -> None:
    piezo, mic, _true_ir, fs = make_synth_guitar_pair(
        fs=48000, duration_sec=60.0, add_bumps=True
    )
    split = int(48.0 * fs)
    ir, diag = compute_merged_ir(piezo[:split], mic[:split], fs, ir_length=2048)

    assert np.all(np.isfinite(ir))
    assert diag.extra["stage2_regressed"] is False

    rmse_merged = _holdout_rmse_db(piezo[split:], mic[split:], ir, fs)
    baseline_ir = np.zeros(2048, dtype=np.float64)
    baseline_ir[0] = 1.0
    rmse_baseline = _holdout_rmse_db(piezo[split:], mic[split:], baseline_ir, fs)

    assert rmse_merged < 1.0, f"bump hold-out RMSE {rmse_merged:.3f} dB >= 1.0 dB"
    assert rmse_merged < rmse_baseline


def test_merged_handles_inverted_polarity_and_quiet_minus_30dbfs() -> None:
    gain = 10.0 ** (-30.0 / 20.0)
    piezo, mic, _true_ir, fs = make_synth_guitar_pair(
        fs=48000, duration_sec=60.0, polarity=-1, gain=gain
    )
    split = int(48.0 * fs)
    ir, diag = compute_merged_ir(piezo[:split], mic[:split], fs, ir_length=2048)

    assert np.all(np.isfinite(ir))
    assert diag.extra["stage2_regressed"] is False

    rmse = _holdout_rmse_db(piezo[split:], mic[split:], ir, fs)
    assert rmse < 1.0, f"quiet/inverted hold-out RMSE {rmse:.3f} dB >= 1.0 dB"


def test_merged_short_ir_96khz_no_lf_windup_and_band_boost_limits() -> None:
    piezo, mic, _true_ir, fs = make_synth_guitar_pair(fs=96000, duration_sec=60.0)
    split = int(48.0 * fs)
    ir, diag = compute_merged_ir(piezo[:split], mic[:split], fs, ir_length=512)

    assert len(ir) == 512
    assert np.all(np.isfinite(ir))
    assert diag.extra["stage2_regressed"] is False

    freqs, h = signal.freqz(ir, [1.0], worN=4096, fs=fs)
    mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
    ref_mask = (freqs >= 200.0) & (freqs <= 4000.0)
    ref_level = float(np.median(mag_db[ref_mask]))

    sub60_mask = freqs < 60.0
    hi18k_mask = freqs > 18000.0
    assert float(np.max(mag_db[sub60_mask]) - ref_level) < 12.0
    assert float(np.max(mag_db[hi18k_mask]) - ref_level) < 12.0
