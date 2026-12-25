"""Two-stage merged acoustic impulse response DSP pipeline."""

from __future__ import annotations

import time

import numpy as np
from scipy import signal

from acoustic_ir.dsp_filters import (
    cepstral_minimum_phase,
    gcc_phat_lag,
    iso_third_octave_bands,
    peaking_eq_octave_coeffs,
    smooth_log_magnitude_onesided,
    sos_bandpass_bank,
)
from acoustic_ir.models import VariantDiagnostics


def _align_pair(
    p: np.ndarray,
    m: np.ndarray,
    p_orig: np.ndarray,
    m_orig: np.ndarray,
    lag: int,
    corr_score: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trim-align scaled and original track pairs when correlation passes threshold."""
    if corr_score >= 0.15 and lag != 0:
        if lag > 0:
            return p[:-lag], m[lag:], p_orig[:-lag], m_orig[lag:]
        shift = -lag
        return p[shift:], m[:-shift], p_orig[shift:], m_orig[:-shift]
    return p, m, p_orig, m_orig


def _stage1_welch_minphase(
    p: np.ndarray,
    m: np.ndarray,
    p_orig: np.ndarray,
    m_orig: np.ndarray,
    fs: int,
    ir_length: int,
    smoothing: float,
) -> tuple[np.ndarray, int]:
    """Incremental clipped-safe band-regularized Welch + min-phase IR estimate."""
    nfft = max(8192, 4 * ir_length)
    hop = nfft // 2
    n_samples = len(p)

    if n_samples < nfft:
        # Short-signal fallback: single zero-padded frame.
        win = np.hanning(n_samples)
        s_pp = np.abs(np.fft.rfft(p * win, n=nfft)) ** 2
        s_mm = np.abs(np.fft.rfft(m * win, n=nfft)) ** 2
        active_frames = 1 if (np.any(p != 0.0) and np.any(m != 0.0)) else 0
    else:
        starts = np.arange(0, n_samples - nfft + 1, hop, dtype=np.intp)
        n_frames = len(starts)

        # Pass 1: lightweight per-frame RMS & original peak scan (no 2D FFT matrix).
        rms_p = np.empty(n_frames, dtype=np.float64)
        rms_m = np.empty(n_frames, dtype=np.float64)
        peak_p = np.empty(n_frames, dtype=np.float64)
        peak_m = np.empty(n_frames, dtype=np.float64)

        for i, s in enumerate(starts):
            e = s + nfft
            fp = p[s:e]
            fm_seg = m[s:e]
            rms_p[i] = float(np.sqrt(np.mean(fp * fp)))
            rms_m[i] = float(np.sqrt(np.mean(fm_seg * fm_seg)))
            peak_p[i] = float(np.max(np.abs(p_orig[s:e])))
            peak_m[i] = float(np.max(np.abs(m_orig[s:e])))

        thr_p = 0.1 * float(np.percentile(rms_p, 90))
        thr_m = 0.1 * float(np.percentile(rms_m, 90))
        active_mask = (rms_p >= thr_p) & (rms_m >= thr_m)
        unclipped_mask = (peak_p < 0.999) & (peak_m < 0.999)

        selected = np.flatnonzero(active_mask & unclipped_mask)
        if len(selected) < 4:
            selected = np.flatnonzero(active_mask)
        if len(selected) < 4:
            selected = np.flatnonzero((rms_p > 0.0) & (rms_m > 0.0))
        if len(selected) == 0:
            selected = np.arange(n_frames, dtype=np.intp)

        # Pass 2: incremental Welch spectrum accumulation.
        win = np.hanning(nfft)
        n_bins = nfft // 2 + 1
        s_pp = np.zeros(n_bins, dtype=np.float64)
        s_mm = np.zeros(n_bins, dtype=np.float64)

        for idx in selected:
            s = int(starts[idx])
            e = s + nfft
            spec_p = np.fft.rfft(p[s:e] * win)
            spec_m = np.fft.rfft(m[s:e] * win)
            s_pp += spec_p.real * spec_p.real + spec_p.imag * spec_p.imag
            s_mm += spec_m.real * spec_m.real + spec_m.imag * spec_m.imag

        inv_n = 1.0 / float(len(selected))
        s_pp *= inv_n
        s_mm *= inv_n
        active_frames = int(len(selected))

    # 1/3-octave band mean powers over 70 Hz – 16 kHz to avoid linear-bin skew.
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    fm_b, f1_b, f2_b = iso_third_octave_bands(fs, max_band_index=44)
    guitar_b = (fm_b >= 70.0) & (fm_b <= 16000.0)
    band_pp_list: list[float] = []
    for lo, hi in zip(f1_b[guitar_b], f2_b[guitar_b]):
        in_band = (freqs >= lo) & (freqs <= hi)
        if np.any(in_band):
            band_pp_list.append(float(np.mean(s_pp[in_band])))

    max_spp = float(np.max(s_pp))
    if band_pp_list:
        lam = 0.5 * float(np.percentile(band_pp_list, 10)) + 1e-12 * max_spp
    else:
        lam = 1e-12 * max_spp

    mag = np.sqrt(s_mm / (s_pp + lam))
    mag_smooth = smooth_log_magnitude_onesided(mag, smoothing)
    ir_s1 = cepstral_minimum_phase(mag_smooth, n_cep=nfft, is_magnitude=True)[:ir_length].copy()

    fade_len = max(1, int(ir_length * 0.10))
    if fade_len > 1:
        ir_s1[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float64)

    peak = float(np.max(np.abs(ir_s1)))
    if peak > 0.0:
        ir_s1 = ir_s1 / (peak + 1e-12) * 0.95
    return ir_s1, active_frames


def _clamp_gains(
    gains: np.ndarray,
    fm: np.ndarray,
    active_eq_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Clamp EQ gains to [-24, +24] dB, prevent extreme-band boosts, zero sub-period bands."""
    clamped = np.clip(gains, -24.0, 24.0)
    extreme_mask = (fm < 60.0) | (fm > 18000.0)
    clamped[extreme_mask] = np.minimum(clamped[extreme_mask], 0.0)
    clamped[~active_eq_mask] = 0.0
    n_clamped = int(np.sum(np.abs(clamped - gains) > 1e-9))
    return clamped, n_clamped


def _stage2_closed_loop_eq(
    p: np.ndarray,
    m: np.ndarray,
    ir_stage1: np.ndarray,
    fs: int,
    ir_length: int,
) -> tuple[np.ndarray, int, float, float]:
    """Fixed 1/3-octave Q=4 closed-loop actual-FIR cascaded peaking EQ refinement."""
    proc = signal.oaconvolve(p, ir_stage1, mode="full")[: len(p)]
    fm, f1, f2 = iso_third_octave_bands(fs, max_band_index=44)
    sos_bank = sos_bandpass_bank(f1, f2, fs)
    n_bands = len(fm)

    n_samples = len(p)
    frame_len = max(1, int(fs))
    n_sec = n_samples // frame_len

    if n_sec >= 1:
        usable = n_sec * frame_len
        m_frames = m[:usable].reshape(n_sec, frame_len)
        p_frames = proc[:usable].reshape(n_sec, frame_len)
        rms_m = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        rms_p = np.sqrt(np.mean(p_frames * p_frames, axis=1))
        bb_active = (rms_m >= 0.1 * float(np.percentile(rms_m, 90))) & (
            rms_p >= 0.1 * float(np.percentile(rms_p, 90))
        )
        if not np.any(bb_active):
            bb_active = np.ones(n_sec, dtype=bool)
    else:
        usable = n_samples
        bb_active = np.ones(1, dtype=bool)

    g0 = np.zeros(n_bands, dtype=np.float64)
    for k, sos in enumerate(sos_bank):
        ym = signal.sosfilt(sos, m[:usable])
        yp = signal.sosfilt(sos, proc[:usable])
        if n_sec >= 1:
            pm = np.mean(ym.reshape(n_sec, frame_len) ** 2, axis=1)
            pp = np.mean(yp.reshape(n_sec, frame_len) ** 2, axis=1)
        else:
            pm = np.array([float(np.mean(ym * ym))], dtype=np.float64)
            pp = np.array([float(np.mean(yp * yp))], dtype=np.float64)

        pm_act = pm[bb_active]
        pp_act = pp[bb_active]
        p10_m = float(np.percentile(pm_act, 10))
        snr_mask = pm_act >= 4.0 * p10_m

        if int(np.sum(snr_mask)) >= 3:
            pm_use = pm_act[snr_mask]
            pp_use = pp_act[snr_mask]
        elif len(pm_act) > 0:
            pm_use = pm_act
            pp_use = pp_act
        else:
            g0[k] = 0.0
            continue

        if float(np.max(pm_use)) <= 1e-12 and float(np.max(pp_use)) <= 1e-12:
            g0[k] = 0.0
        else:
            diffs = 10.0 * np.log10(pm_use + 1e-12) - 10.0 * np.log10(pp_use + 1e-12)
            g0[k] = float(np.median(diffs))

    center_mask = (fm >= 80.0) & (fm <= 12000.0)
    if np.any(center_mask):
        g0 -= float(np.mean(g0[center_mask]))

    guitar_mask = (fm >= 70.0) & (fm <= 16000.0)
    active_eq_mask = fm >= (1.5 / (ir_length / float(fs)))
    eval_mask = guitar_mask & active_eq_mask

    g0, initial_clamped = _clamp_gains(g0, fm, active_eq_mask)

    _, h_stage1 = signal.freqz(ir_stage1, [1.0], worN=fm, fs=fs)
    abs_h_stage1 = np.abs(h_stage1)
    fade_len = max(16, int(ir_length * 0.05))
    fade_win = np.linspace(1.0, 0.0, fade_len, dtype=np.float64)

    dgain = np.zeros_like(g0)
    best_ir = ir_stage1.copy()
    initial_err = float(np.sqrt(np.mean(g0[eval_mask] ** 2))) if np.any(eval_mask) else 0.0
    best_err = initial_err
    clamped_bands = initial_clamped

    for _ in range(5):
        clamped_gain, iter_clamped = _clamp_gains(g0 + dgain, fm, active_eq_mask)
        ir_cand = ir_stage1.copy()
        for k in range(n_bands):
            if not active_eq_mask[k] or abs(clamped_gain[k]) < 1e-6:
                continue
            b, a = peaking_eq_octave_coeffs(float(fm[k]), float(clamped_gain[k]), 4.0, fs)
            ir_cand = signal.lfilter(b, a, ir_cand)

        if fade_len <= len(ir_cand):
            ir_cand[-fade_len:] *= fade_win

        _, h_cand = signal.freqz(ir_cand, [1.0], worN=fm, fs=fs)
        gain_actual = 20.0 * np.log10((np.abs(h_cand) + 1e-12) / (abs_h_stage1 + 1e-12))
        if np.any(center_mask):
            gain_actual -= float(np.mean(gain_actual[center_mask]))

        residual = gain_actual - g0
        err = float(np.sqrt(np.mean(residual[eval_mask] ** 2))) if np.any(eval_mask) else 0.0
        if err < best_err:
            best_err = err
            best_ir = ir_cand.copy()
            clamped_bands = iter_clamped

        dgain[active_eq_mask] -= 0.5 * residual[active_eq_mask]

    peak = float(np.max(np.abs(best_ir)))
    if peak > 0.0:
        best_ir = best_ir / (peak + 1e-12) * 0.95
    return best_ir, clamped_bands, initial_err, best_err


def compute_merged_ir(
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int = 2048,
    smoothing: float = 1 / 3,
) -> tuple[np.ndarray, VariantDiagnostics]:
    """Compute a two-stage merged acoustic IR from paired piezo and mic recordings."""
    t0 = time.perf_counter()

    p_orig = np.asarray(piezo, dtype=np.float64).ravel().copy()
    m_orig = np.asarray(mic, dtype=np.float64).ravel().copy()
    n = min(len(p_orig), len(m_orig))
    p_orig = p_orig[:n]
    m_orig = m_orig[:n]

    p = p_orig - float(np.mean(p_orig))
    m = m_orig - float(np.mean(m_orig))

    rms_piezo = float(np.sqrt(np.mean(p * p)))
    inv_rms = 1.0 / (rms_piezo + 1e-12)
    p *= inv_rms
    m *= inv_rms

    lag, corr_score, _ = gcc_phat_lag(p, m, fs, max_lag_sec=0.05)
    p, m, p_orig, m_orig = _align_pair(p, m, p_orig, m_orig, lag, corr_score)

    ir_stage1, active_frames = _stage1_welch_minphase(
        p, m, p_orig, m_orig, fs, ir_length=ir_length, smoothing=smoothing
    )
    best_ir, clamped_bands, initial_err, best_err = _stage2_closed_loop_eq(
        p, m, ir_stage1, fs, ir_length=ir_length
    )

    elapsed = time.perf_counter() - t0
    diagnostics = VariantDiagnostics(
        elapsed_sec=elapsed,
        active_frames=active_frames,
        clamped_bands=clamped_bands,
        extra={
            "lag_samples": int(lag),
            "corr_score": float(corr_score),
            "stage2_initial_err_db": initial_err,
            "stage2_best_err_db": best_err,
            "stage2_regressed": bool(best_err > initial_err + 1e-12),
            "stage2_improved": bool(best_err < initial_err - 1e-12),
        },
    )
    return best_ir, diagnostics
