"""Pure-Python ports of the four GNU Octave IR variants from Cuki_IR_gen1t.m.

Ported from kienphanhuy/Cuki-IR-generator/Cuki_IR_gen1t.m@1dc88a7dc1fbc6c73ac657379a748a6f7bf6a2a3
with zero external GNU Octave dependency.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import signal

from acoustic_ir.dsp_filters import half_blackman_window, peaking_eq_octave_coeffs
from acoustic_ir.models import VariantSkipError

_JF45_SEGMENT_SIZE = 1 << 17  # 131072 samples (~3s at 44.1/48 kHz)
_JF45_MIN_SAMPLES = 17 * _JF45_SEGMENT_SIZE
_SUPPORTED_VARIANTS = frozenset(
    {"octave_geq", "octave_mph", "octave_itp", "octave_jf45"}
)


def _peak_normalize(x: np.ndarray, target: float = 0.95) -> np.ndarray:
    """Scale ``x`` so its peak absolute value equals ``target`` when nonzero."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    peak = float(np.max(np.abs(arr)))
    if peak <= 0.0 or not np.isfinite(peak):
        return arr.copy()
    return arr * (target / peak)


def octave_bp_synth(
    order: int,
    fcenter: float,
    bw: float,
    fs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize an IIR Butterworth bandpass filter via bilinear transform.

    Matches Neil Robertson's ``bp_synth`` in ``Cuki_IR_gen1t.m`` L1710–L1745,
    normalized to unity magnitude at the geometric center ``f0 = sqrt(f1 * f2)``.
    """
    f1 = fcenter - bw / 2.0
    f2 = fcenter + bw / 2.0
    if f2 >= fs / 2.0:
        raise ValueError("fcenter + bw/2 must be less than fs/2")
    if f1 <= 0.0:
        raise ValueError("fcenter - bw/2 must be greater than 0")

    k = np.arange(1, order + 1, dtype=np.float64)
    theta = (2.0 * k - 1.0) * np.pi / (2.0 * order)
    p_lp = -np.sin(theta) + 1j * np.cos(theta)

    f1_w = (fs / np.pi) * np.tan(np.pi * f1 / fs)
    f2_w = (fs / np.pi) * np.tan(np.pi * f2 / fs)
    bw_hz = f2_w - f1_w
    f0_w = np.sqrt(f1_w * f2_w)

    alpha = (bw_hz / f0_w) * 0.5 * p_lp
    beta = np.sqrt(1.0 - (bw_hz / f0_w * p_lp / 2.0) ** 2)
    pa = 2.0 * np.pi * f0_w * np.concatenate([alpha + 1j * beta, alpha - 1j * beta])

    p = (1.0 + pa / (2.0 * fs)) / (1.0 - pa / (2.0 * fs))
    q = np.concatenate([-np.ones(order, dtype=np.float64), np.ones(order, dtype=np.float64)])

    a = np.real(np.poly(p))
    b = np.real(np.poly(q))

    f0 = float(np.sqrt(f1 * f2))
    _, h = signal.freqz(b, a, worN=[f0], fs=fs)
    b = b / np.abs(h[0])
    return b, a


def octave_oct_spectrum2(
    s: np.ndarray,
    fs: int,
    weight_flag: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ANSI S1.11 1/3-octave band levels (dB or dBA) matching ``oct_spectrum2``.

    Uses ``rfft``/``irfft`` for the A-weighting curve ``alphaA`` so odd-length
    inputs never encounter length mismatches.
    """
    sig = np.asarray(s, dtype=np.float64).ravel()
    length = len(sig)
    if length == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    b_oct = 3.0
    g_ratio = 10.0 ** (3.0 / 10.0)
    fr = 1000.0
    x = np.arange(1, 44, dtype=np.float64)
    fm = fr * np.power(g_ratio, (x - 30.0) / b_oct)
    f2 = fm * np.power(g_ratio, 1.0 / (2.0 * b_oct))

    keep = (f2 >= 20.0) & (f2 < fs / 2.0)
    fm = fm[keep]
    f2 = f2[keep]
    f1 = fm * np.power(g_ratio, -1.0 / (2.0 * b_oct))

    if weight_flag == 1:
        ff = np.fft.rfftfreq(length, d=1.0 / fs)
        ff2 = ff * ff
        num = 3.5041384e16 * (ff2 ** 4)
        den = (
            ((20.598997**2 + ff2) ** 2)
            * (107.65265**2 + ff2)
            * (737.86223**2 + ff2)
            * ((12194.217**2 + ff2) ** 2)
        )
        alpha_a = num / den
        sig = np.fft.irfft(np.fft.rfft(sig) * alpha_a, n=length)

    levels = np.empty(len(fm), dtype=np.float64)
    for k in range(len(fm)):
        b_coef, a_coef = octave_bp_synth(
            2,
            0.5 * float(f1[k] + f2[k]),
            abs(float(f1[k] - f2[k])),
            fs,
        )
        sfilt = signal.lfilter(b_coef, a_coef, sig)
        levels[k] = 10.0 * np.log10(float(np.mean(sfilt * sfilt)) + 1e-12)

    return levels, fm


def _clipdb(s: np.ndarray, cutoff: float) -> np.ndarray:
    """Clip magnitude of ``s`` to at least ``cutoff`` dB below its maximum."""
    as_ = np.abs(s)
    mas = float(np.max(as_)) if as_.size else 0.0
    if mas == 0.0 or cutoff >= 0.0:
        return s.copy()
    thresh = mas * (10.0 ** (cutoff / 20.0))
    clipped = s.copy()
    clipped[as_ < thresh] = thresh
    return clipped


def _fold(r: np.ndarray) -> np.ndarray:
    """Fold left wing of an FFT-format vector onto its right wing (J.O. Smith)."""
    vec = np.asarray(r)
    n = len(vec)
    if n < 3:
        return vec.copy()
    if n % 2 == 1:
        nt = (n + 1) // 2
        return np.concatenate(
            [
                [vec[0]],
                vec[1:nt] + np.conj(vec[n - 1 : nt - 1 : -1]),
                np.zeros(n - nt, dtype=vec.dtype),
            ]
        )
    nt = n // 2
    rf = np.concatenate([vec[1:nt], [0.0]]) + np.conj(vec[n - 1 : nt - 1 : -1])
    return np.concatenate([[vec[0]], rf, np.zeros(n - nt - 1, dtype=vec.dtype)])


def _compute_irgeq(
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int,
) -> np.ndarray:
    """Compute Cuki Octave's ``IRGEQ`` via outlier-filtered FFT ratio + 3-pass GEQ fit."""
    nb = min(len(piezo), len(mic))
    n_buff = int(fs)
    nb_max = (nb // n_buff) - 10
    if nb < 20 * n_buff or nb_max <= 0:
        raise VariantSkipError("Audio too short for Octave GEQ: at least 20 seconds required.")

    alice = np.empty((ir_length, nb_max), dtype=np.complex128)
    unit_fir = None

    for n in range(nb_max):
        i = 2 * n_buff + (n + 1) * n_buff - 1
        mic_seg = mic[i : i + n_buff]
        pic_seg = piezo[i : i + n_buff]
        with np.errstate(divide="ignore", invalid="ignore"):
            fir = np.fft.fft(mic_seg, ir_length) / np.fft.fft(pic_seg, ir_length)
        if not np.all(np.isfinite(fir)):
            if unit_fir is None:
                ir_unit = np.zeros(ir_length, dtype=np.float64)
                ir_unit[0] = 1.0
                unit_fir = np.fft.fft(ir_unit, ir_length)
            fir = unit_fir
        alice[:, n] = fir

    alice_mean = np.empty(ir_length, dtype=np.complex128)
    for k in range(ir_length):
        row = alice[k, :]
        row_mean = np.mean(row)
        row_std = np.std(row, ddof=1) if nb_max > 1 else 0.0
        kept = row[np.abs(np.abs(row) - row_mean) < 2.0 * row_std]
        if len(kept) == 0:
            alice_mean[k] = 1.0
        else:
            val = np.mean(kept)
            alice_mean[k] = 1.0 if np.isnan(val) else val

    ir2 = np.fft.ifft(alice_mean) * half_blackman_window(ir_length)
    ir2_peak = float(np.max(np.abs(ir2))) if ir2.size else 0.0
    ir0 = np.real(ir2 * (0.95 / ir2_peak)) if ir2_peak > 0.0 and np.isfinite(ir2_peak) else np.real(ir2)

    ms = mic[10 * n_buff : 20 * n_buff]
    ps_raw = piezo[10 * n_buff : 20 * n_buff]
    ps = signal.fftconvolve(ps_raw, ir0, mode="same")

    p, cf = octave_oct_spectrum2(_peak_normalize(ms, 1.0), fs, weight_flag=1)
    p2, _ = octave_oct_spectrum2(_peak_normalize(ps, 1.0), fs, weight_flag=1)

    g0 = p - p2
    dgain = np.zeros(len(cf), dtype=np.float64)

    ir1 = ir0.copy()
    for _ in range(3):
        irx = np.zeros(ir_length, dtype=np.float64)
        irx[0] = 1.0
        ir1 = ir0.copy()
        for i in range(len(p)):
            b_coef, a_coef = peaking_eq_octave_coeffs(
                float(cf[i]),
                float(g0[i] + dgain[i]),
                4.0,
                fs,
            )
            irx = signal.lfilter(b_coef, a_coef, irx)
            ir1 = signal.lfilter(b_coef, a_coef, ir1)

        _, h_geq = signal.freqz(irx, [1.0], worN=cf, fs=fs)
        gain_geq = 20.0 * np.log10(np.maximum(np.abs(h_geq), 1e-12))
        dgain = dgain - (gain_geq - g0) / 2.0

    return _peak_normalize(ir1, 0.95)


def _compute_octave_mph(ir_geq: np.ndarray) -> np.ndarray:
    """Compute J.O. Smith minimum-phase version of ``ir_geq``."""
    s = np.fft.fft(ir_geq)
    clipped = _clipdb(s, -100.0)
    sm = np.exp(np.fft.fft(_fold(np.fft.ifft(np.log(clipped)))))
    return _peak_normalize(np.real(np.fft.ifft(sm)), 0.95)


def _compute_octave_itp(ir_geq: np.ndarray, fs: int) -> np.ndarray:
    """Compute log-frequency interpolated version of ``ir_geq``."""
    nbf = len(ir_geq)
    dnu = fs / nbf
    nux1 = (np.arange(nbf, dtype=np.float64) - nbf / 2.0) * dnu
    wi = (fs / 2.0 / 1e4) * np.logspace(1.0, 4.0, nbf)
    w = np.sort(np.concatenate([-wi, [0.0], wi]))

    s = np.fft.fftshift(np.fft.fft(ir_geq))
    ss_r = np.interp(w, nux1, s.real, left=np.nan, right=np.nan)
    ss_i = np.interp(w, nux1, s.imag, left=np.nan, right=np.nan)

    snew_r = np.interp(nux1, w, ss_r, left=np.nan, right=np.nan)
    snew_i = np.interp(nux1, w, ss_i, left=np.nan, right=np.nan)
    snew = snew_r + 1j * snew_i

    nan_mask = np.isnan(snew.real) | np.isnan(snew.imag)
    snew[nan_mask] = s[nan_mask]

    yy = np.real(np.fft.ifft(np.fft.ifftshift(snew)))
    return _peak_normalize(yy, 0.95)


def _compute_octave_jf45(
    piezo: np.ndarray,
    mic: np.ndarray,
    ir_length: int,
) -> np.ndarray:
    """Compute Jon Fields' JF45 segment-averaged deconvolved IR."""
    nb = min(len(piezo), len(mic))
    if nb < _JF45_MIN_SAMPLES:
        raise VariantSkipError(
            "Audio too short for Octave_JF45: requires at least "
            f"{_JF45_MIN_SAMPLES} samples (17 segments of {_JF45_SEGMENT_SIZE})."
        )

    ss = _JF45_SEGMENT_SIZE
    idx = np.arange(ss, dtype=np.float64)
    window = (
        0.42
        - 0.5 * np.cos(2.0 * np.pi * idx / (ss - 1))
        + 0.08 * np.cos(4.0 * np.pi * idx / (ss - 1))
    )

    acc = np.zeros(ss, dtype=np.complex128)
    count = 0
    near_zero_ratio = 10.0 ** (-65.0 / 20.0)

    for n in range(3, 18, 2):
        start = (n - 1) * ss
        finish = n * ss
        p_seg = piezo[start:finish]
        m_seg = mic[start:finish]
        smax = float(max(np.max(p_seg), np.max(m_seg)))
        if smax <= 0.999 and smax >= 0.178 and count < 4:
            pupfft = np.fft.fft(p_seg * window)
            micfft = np.fft.fft(m_seg * window)
            pupfftnnz = pupfft.copy()
            micfftnnz = micfft.copy()
            nearzero = near_zero_ratio * float(np.max(np.abs(pupfft)))
            mask = np.abs(pupfft) < nearzero
            pupfftnnz[mask] = 1.0
            micfftnnz[mask] = 1.0
            acc += micfftnnz / pupfftnnz
            count += 1

    if count == 0:
        raise VariantSkipError("JF45: zero valid segments processed due to clip/min errors")

    irnnz = np.real(np.fft.ifft(acc / count))[:ir_length]
    return _peak_normalize(irnnz, 0.95)


def compute_octave_variants(
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int,
    variant_ids: Sequence[str],
) -> dict[str, np.ndarray]:
    """Compute any subset of pure-Python Cuki Octave IR variants.

    Shares ``IRGEQ`` computation across ``octave_geq``, ``octave_mph``, and
    ``octave_itp``.
    """
    requested = list(variant_ids)
    unknown = [vid for vid in requested if vid not in _SUPPORTED_VARIANTS]
    if unknown:
        raise ValueError(f"Unknown Octave variant ID(s): {unknown}")

    if not requested:
        return {}

    piezo_1d = np.asarray(piezo, dtype=np.float64).ravel()
    mic_1d = np.asarray(mic, dtype=np.float64).ravel()

    results: dict[str, np.ndarray] = {}
    requested_set = set(requested)

    if requested_set & {"octave_geq", "octave_mph", "octave_itp"}:
        ir_geq = _compute_irgeq(piezo_1d, mic_1d, fs, ir_length)
        if "octave_geq" in requested_set:
            results["octave_geq"] = ir_geq
        if "octave_mph" in requested_set:
            results["octave_mph"] = _compute_octave_mph(ir_geq)
        if "octave_itp" in requested_set:
            results["octave_itp"] = _compute_octave_itp(ir_geq, fs)

    if "octave_jf45" in requested_set:
        results["octave_jf45"] = _compute_octave_jf45(piezo_1d, mic_1d, ir_length)

    return results
