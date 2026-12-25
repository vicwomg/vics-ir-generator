"""Shared pure-NumPy/SciPy DSP primitives for acoustic IR generation."""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.fft import next_fast_len


def iso_third_octave_bands(
    fs: int,
    max_band_index: int = 44,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ISO 1/3-octave center and edge frequencies valid for ``fs``.

    Bands are filtered strictly to ``(f2 >= 20.0) & (f2 < 0.99 * (fs / 2))`` so
    all bandpass edges stay safely inside ``(0, Nyquist)``.
    """
    g = 10.0 ** (3.0 / 10.0)
    x = np.arange(1, max_band_index + 1, dtype=np.float64)
    fm = 1000.0 * np.power(g, (x - 30.0) / 3.0)
    f1 = fm * np.power(g, -1.0 / 6.0)
    f2 = fm * np.power(g, 1.0 / 6.0)
    mask = (f2 >= 20.0) & (f2 < 0.99 * (fs / 2.0))
    return fm[mask], f1[mask], f2[mask]


def sos_bandpass_bank(
    f1: np.ndarray,
    f2: np.ndarray,
    fs: int,
    order: int = 2,
) -> list[np.ndarray]:
    """Build a bank of second-order-section Butterworth bandpass filters."""
    return [
        signal.butter(order, [float(lo), float(hi)], btype="bandpass", fs=fs, output="sos")
        for lo, hi in zip(f1, f2)
    ]


def peaking_eq_octave_coeffs(
    fc: float,
    gain_db: float,
    q: float,
    fs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute second-order peaking EQ IIR coefficients matching Cuki_IR_gen1t.m."""
    g = 10.0 ** (gain_db / 20.0)
    t0 = 2.0 * np.pi * fc / fs
    beta = t0 / (2.0 * q) if g >= 1.0 else t0 / (2.0 * g * q)
    a2 = -0.5 * (1.0 - beta) / (1.0 + beta)
    a1 = (0.5 - a2) * np.cos(t0)
    b0 = (g - 1.0) * (0.25 + 0.5 * a2) + 0.5
    b1 = -a1
    b2 = -(g - 1.0) * (0.25 + 0.5 * a2) - a2
    return (
        2.0 * np.array([b0, b1, b2], dtype=np.float64),
        np.array([1.0, -2.0 * a1, -2.0 * a2], dtype=np.float64),
    )


def half_blackman_window(n: int) -> np.ndarray:
    """Return the descending second half of a length-``2*n`` Blackman window."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    nn2 = np.arange(0, 2 * n, dtype=np.float64)
    window = (
        0.42
        - 0.5 * np.cos(2.0 * np.pi * nn2 / (2 * n - 1))
        + 0.08 * np.cos(4.0 * np.pi * nn2 / (2 * n - 1))
    )
    return window[n - 1 : 2 * n - 1]


def _select_active_segment(
    ref: np.ndarray,
    target: np.ndarray,
    n_total: int,
    seg_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to ``seg_len`` samples from the most active region of both tracks."""
    if n_total <= seg_len:
        return ref[:n_total], target[:n_total]

    stride = max(1, (n_total - seg_len) // 64)
    mid_start = (n_total - seg_len) // 2
    starts = np.concatenate(
        [
            np.array([mid_start], dtype=np.intp),
            np.arange(0, n_total - seg_len + 1, stride, dtype=np.intp),
        ]
    )

    e_ref = np.empty(n_total + 1, dtype=np.float64)
    e_ref[0] = 0.0
    np.cumsum(ref[:n_total] * ref[:n_total], out=e_ref[1:])

    e_tgt = np.empty(n_total + 1, dtype=np.float64)
    e_tgt[0] = 0.0
    np.cumsum(target[:n_total] * target[:n_total], out=e_tgt[1:])

    joint_energy = np.minimum(
        e_ref[starts + seg_len] - e_ref[starts],
        e_tgt[starts + seg_len] - e_tgt[starts],
    )
    best_start = int(starts[int(np.argmax(joint_energy))])
    return ref[best_start : best_start + seg_len], target[best_start : best_start + seg_len]


def gcc_phat_lag(
    ref: np.ndarray,
    target: np.ndarray,
    fs: int,
    max_lag_sec: float = 0.05,
) -> tuple[int, float, int]:
    """Estimate sample lag, correlation magnitude, and polarity via GCC-PHAT.

    Positive ``lag_samples`` indicates that ``target`` is delayed relative to
    ``ref``. Uses ``argmax(abs(cc))`` so 180-degree inverted polarity still
    resolves the true lag and reports ``polarity_sign = -1``.
    """
    ref_1d = np.asarray(ref, dtype=np.float64).ravel()
    target_1d = np.asarray(target, dtype=np.float64).ravel()
    n_total = min(len(ref_1d), len(target_1d))
    if n_total < 2 or fs <= 0:
        return 0, 0.0, 1

    seg_len = min(n_total, max(2, int(round(10.0 * fs))))
    ref_seg, target_seg = _select_active_segment(ref_1d, target_1d, n_total, seg_len)

    if np.max(np.abs(ref_seg)) < 1e-12 or np.max(np.abs(target_seg)) < 1e-12:
        return 0, 0.0, 1

    max_lag = min(max(0, int(round(max_lag_sec * fs))), seg_len - 1)
    n_fft = int(next_fast_len(2 * seg_len))
    cross_spec = np.fft.rfft(target_seg, n=n_fft) * np.conj(np.fft.rfft(ref_seg, n=n_fft))
    phat_spec = cross_spec / (np.abs(cross_spec) + 1e-12)
    cc = np.fft.irfft(phat_spec, n=n_fft)

    if max_lag == 0:
        lag = 0
        peak_val = float(cc[0])
    else:
        cc_window = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
        idx = int(np.argmax(np.abs(cc_window)))
        lag = idx - max_lag
        peak_val = float(cc_window[idx])

    polarity_sign = 1 if peak_val >= 0.0 else -1

    if lag > 0:
        r_aligned = ref_seg[:-lag]
        t_aligned = target_seg[lag:]
    elif lag < 0:
        r_aligned = ref_seg[-lag:]
        t_aligned = target_seg[:lag]
    else:
        r_aligned = ref_seg
        t_aligned = target_seg

    r_centered = r_aligned - np.mean(r_aligned)
    t_centered = t_aligned - np.mean(t_aligned)
    denom = float(np.sqrt(np.sum(r_centered * r_centered) * np.sum(t_centered * t_centered)))
    if denom <= 1e-12:
        corr_score = 0.0
    else:
        corr_score = float(np.clip(np.abs(np.sum(r_centered * t_centered)) / denom, 0.0, 1.0))

    return int(lag), corr_score, int(polarity_sign)


def smooth_log_magnitude_onesided(mag: np.ndarray, fraction: float) -> np.ndarray:
    """Apply O(N) prefix-sum fractional-octave log-magnitude smoothing.

    Smooths strictly over one-sided positive bins ``1..len(mag)-1`` and leaves
    DC bin ``mag[0]`` unchanged.
    """
    mag_arr = np.asarray(mag, dtype=np.float64)
    n = len(mag_arr)
    if fraction <= 0.0 or n <= 2:
        return mag_arr.copy()

    log_mag = np.log(np.maximum(mag_arr, 1e-12))
    prefix = np.empty(n + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(log_mag, out=prefix[1:])

    idx = np.arange(1, n, dtype=np.float64)
    lo = np.maximum(1, np.floor(idx * (2.0 ** (-fraction / 2.0))).astype(np.intp))
    hi = np.minimum(n - 1, np.ceil(idx * (2.0 ** (fraction / 2.0))).astype(np.intp))
    counts = (hi - lo + 1).astype(np.float64)

    out = mag_arr.copy()
    out[1:] = np.exp((prefix[hi + 1] - prefix[lo]) / counts)
    return out


def _min_phase_from_log_spectrum(log_amplitude: np.ndarray) -> np.ndarray:
    """Reconstruct a real minimum-phase impulse from a full-FFT log spectrum."""
    n = len(log_amplitude)
    real_cepstrum = np.fft.ifft(log_amplitude).real
    w = np.zeros(n, dtype=np.float64)
    w[0] = 1.0
    if n > 1:
        half = n // 2
        if n % 2 == 0:
            w[1:half] = 2.0
            w[half] = 1.0
        else:
            w[1 : half + 1] = 2.0
    return np.fft.ifft(np.exp(np.fft.fft(real_cepstrum * w))).real


def cepstral_minimum_phase(
    signal_or_mag: np.ndarray,
    n_cep: int | None = None,
    is_magnitude: bool = False,
) -> np.ndarray:
    """Synthesize a real minimum-phase impulse via real-cepstrum liftering.

    When ``is_magnitude=True``, ``signal_or_mag`` is a one-sided positive
    magnitude spectrum (``rfft`` bins); it is mirrored to ``n_cep`` (defaulting
    to ``2 * (len(mag) - 1)``) and returns a length-``n_cep`` impulse.
    When ``is_magnitude=False``, ``signal_or_mag`` is a time-domain impulse;
    the FFT uses ``n = len(ir)`` (or ``n_cep`` when provided) and returns the
    minimum-phase impulse truncated to ``len(ir)``.
    """
    arr = np.asarray(signal_or_mag, dtype=np.float64)
    if is_magnitude:
        if len(arr) == 0:
            return np.empty(0, dtype=np.float64)
        n = (1 if len(arr) == 1 else 2 * (len(arr) - 1)) if n_cep is None else int(n_cep)
        if n <= 0:
            return np.empty(0, dtype=np.float64)
        if n == 1:
            return np.array([float(arr[0])], dtype=np.float64)

        expected_bins = n // 2 + 1
        if len(arr) != expected_bins:
            arr = np.interp(
                np.linspace(0.0, 1.0, expected_bins),
                np.linspace(0.0, 1.0, len(arr)),
                arr,
            )

        if n % 2 == 0:
            full_mag = np.concatenate([arr, arr[-2:0:-1]])
        else:
            full_mag = np.concatenate([arr, arr[-1:0:-1]])
        log_amplitude = np.log(np.abs(full_mag) + 1e-10)
        return _min_phase_from_log_spectrum(log_amplitude)

    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    n = len(arr) if n_cep is None else int(n_cep)
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    spec = np.fft.fft(arr, n)
    log_amplitude = np.log(np.abs(spec) + 1e-10)
    return _min_phase_from_log_spectrum(log_amplitude)[: len(arr)]
