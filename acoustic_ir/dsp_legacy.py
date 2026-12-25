"""Pure in-memory faithful ports of legacy Vic and Cuki Python IR generators.

This module MUST NOT import GUI, plotting, audio-device, or server modules.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import signal

from acoustic_ir.dsp_filters import cepstral_minimum_phase, half_blackman_window
from acoustic_ir.models import VariantSkipError

_CUKI_VARIANT_IDS = ("cuki_py_std", "cuki_py_m", "cuki_py_bld")


def _to_mono_f64(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr[:, 0]
    return np.ascontiguousarray(arr)


def _oct_bands_legacy(fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Return legacy 1/3-octave band edges (f1, f2) matching frozen scripts."""
    b = 3
    g = 10.0 ** (3.0 / 10.0)
    fr = 1000.0
    x = np.arange(1, 43)
    fm = np.power(g, (x - 30) / b) * fr
    f2 = np.power(g, 1.0 / (2 * b)) * fm
    valid = (f2 >= 20) & (f2 <= fs / 2)
    fm = fm[valid]
    f2 = f2[valid]
    f1 = np.power(g, -1.0 / (2 * b)) * fm
    return f1, f2


def _oct_spectrum_legacy(
    s: np.ndarray,
    fs: int,
    *,
    eps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute legacy 1/3-octave band levels (dB) and band edges."""
    f1, f2 = _oct_bands_legacy(fs)
    levels = np.zeros(len(f1), dtype=np.float64)
    for k in range(len(f1)):
        b_coef, a_coef = signal.butter(2, [f1[k], f2[k]], btype="bandpass", fs=fs)
        sfilt = signal.lfilter(b_coef, a_coef, s)
        rms2b = np.sqrt((1.0 / len(sfilt)) * np.sum(sfilt**2))
        levels[k] = 10.0 * np.log10(rms2b**2 + eps)
    return levels, f1, f2


def _vic_octave_smoothing(freq_response: np.ndarray, fraction: float = 1 / 3) -> np.ndarray:
    """Exact port of ``vics_ir_generator.octave_smoothing``."""
    mag = np.abs(freq_response)
    smoothed_mag = np.copy(mag)
    n = len(mag)
    factor = 2.0 ** (fraction / 2.0) - 2.0 ** (-fraction / 2.0)
    for i in range(1, n):
        width = int(i * factor)
        if width > 1:
            start = max(0, i - width // 2)
            end = min(n, i + width // 2)
            smoothed_mag[i] = np.mean(mag[start:end])
    phase = np.angle(freq_response)
    return smoothed_mag * np.exp(1j * phase)


def _require_finite(ir: np.ndarray, label: str) -> np.ndarray:
    if not np.all(np.isfinite(ir)):
        raise ValueError(f"{label} produced non-finite samples.")
    return ir


def compute_vic_original_ir(
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int = 2048,
    smoothing: float = 1 / 3,
) -> np.ndarray:
    """Compute a faithful in-memory port of ``vics_ir_generator.py``.

    Preserves the exact chunking, outlier rejection, fractional-octave
    smoothing, half-Blackman windowing, cepstral minimum phase, pre-GEQ fade,
    cascaded Stage 2 graphic EQ loop, and ``0.99`` final peak normalization.
    """
    p_data = _to_mono_f64(piezo)
    m_data = _to_mono_f64(mic)

    n_bf = int(ir_length)
    n_buff = int(fs)
    nb = min(len(p_data), len(m_data))
    nb_max = int(np.floor(nb / n_buff)) - 1
    if nb_max <= 0:
        raise VariantSkipError("Audio files are too short. At least 2 seconds required for chunk processing.")

    alice = np.zeros((n_bf, nb_max), dtype=complex)
    epsilon = 1e-12
    for n in range(nb_max):
        i = n_buff + n * n_buff
        mic_chunk_fft = np.fft.fft(m_data[i : i + n_buff - 1], n_bf)
        pic_chunk_fft = np.fft.fft(p_data[i : i + n_buff - 1], n_bf)
        fir = np.divide(mic_chunk_fft, pic_chunk_fft + epsilon)
        if np.any(np.isinf(fir)) or np.any(np.isnan(fir)):
            fir = np.ones(n_bf, dtype=complex)
        alice[:, n] = fir

    alice_avg = np.zeros(n_bf, dtype=complex)
    for i in range(n_bf):
        a = alice[i, :]
        std_val = np.std(a)
        if std_val > 0:
            mask = np.absolute(np.absolute(a) - np.mean(a)) < 2 * std_val
            kept = a[mask]
        else:
            kept = a
        if np.any(np.isnan(kept)) or np.any(np.isinf(kept)) or len(kept) == 0:
            alice_avg[i] = 1.0
        else:
            alice_avg[i] = np.mean(kept)

    if smoothing > 0:
        alice_avg = _vic_octave_smoothing(alice_avg, fraction=smoothing)

    ir_raw = np.fft.ifft(alice_avg)
    ir_raw = np.real(np.multiply(ir_raw, half_blackman_window(n_bf)))
    ir_min = cepstral_minimum_phase(ir_raw, is_magnitude=False)

    ir_stage1 = ir_min[:n_bf].copy()
    fade_len = int(n_bf * 0.1)
    if fade_len > 0:
        ir_stage1[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)
    peak1 = float(np.max(np.abs(ir_stage1)))
    if peak1 <= 0.0 or not math.isfinite(peak1):
        raise ValueError("Vic original Stage 1 produced a silent or non-finite IR.")
    ir_stage1 = ir_stage1 / peak1 * 0.95

    test_start = min(10 * n_buff, len(m_data) // 3)
    test_end = min(20 * n_buff, len(m_data) // 3 * 2)
    ms = m_data[test_start:test_end]
    ps = signal.oaconvolve(p_data[test_start:test_end], ir_stage1, mode="same")

    p_mic, f1, f2 = _oct_spectrum_legacy(ms / (np.max(np.abs(ms)) + 1e-12), fs, eps=1e-12)
    p_piezo, _, _ = _oct_spectrum_legacy(ps / (np.max(np.abs(ps)) + 1e-12), fs, eps=1e-12)
    g0 = p_mic - p_piezo

    ir1 = np.copy(ir_stage1)
    for i in range(len(f1)):
        g_db = np.clip(g0[i], -24.0, 24.0)
        g_linear = 10.0 ** (g_db / 20.0)
        b_coef, a_coef = signal.butter(2, [f1[i], f2[i]], btype="bandpass", fs=fs)
        sfilt1 = signal.lfilter(b_coef, a_coef, ir1) * (g_linear - 1.0)
        ir1 = ir1 + sfilt1

    peak2 = float(np.max(np.abs(ir1)))
    if peak2 <= 0.0 or not math.isfinite(peak2):
        raise ValueError("Vic original Stage 2 produced a silent or non-finite IR.")
    return _require_finite(ir1 / peak2 * 0.99, "Vic original")


def _compute_cuki_stage1(
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Cuki Python Stage 1 ``IR2`` and return ``(ir2, pic_sig, mic_sig)``."""
    p_data = _to_mono_f64(piezo)
    m_data = _to_mono_f64(mic)
    n_bf = int(ir_length)
    n_buff = int(fs)
    nb = min(len(p_data), len(m_data))
    nb_max = math.floor(nb / n_buff) - 10
    if nb < 20 * n_buff or nb_max <= 0:
        raise VariantSkipError(
            "Audio files are too short. At least 20 seconds required for Cuki Python baseline."
        )

    mic_sig = m_data[:nb]
    pic_sig = p_data[:nb]

    alice = np.zeros((n_bf, nb_max), dtype=complex)
    for n in range(nb_max):
        i = 3 * n_buff + n * n_buff
        with np.errstate(divide="ignore", invalid="ignore"):
            fir = np.divide(
                np.fft.fft(mic_sig[i : i + n_buff - 1], n_bf),
                np.fft.fft(pic_sig[i : i + n_buff - 1], n_bf),
            )
        if np.any(np.isinf(fir)) or np.any(np.isnan(fir)):
            impulse = np.zeros(n_buff, dtype=np.float64)
            impulse[0] = 1.0
            fir = np.fft.fft(impulse, n_bf)
        alice[0:n_bf, n] = fir

    alice_avg = np.zeros(n_bf, dtype=complex)
    for i in range(n_bf):
        a = alice[i, :]
        kept = a[np.absolute(np.absolute(a) - np.mean(a)) < 2 * np.std(a)]
        if len(kept) == 0:
            alice_avg[i] = np.nan
        elif np.any(np.isnan(kept)) or np.any(np.isinf(kept)):
            alice_avg[i] = 1.0
        else:
            alice_avg[i] = np.mean(kept)

    ir2_complex = np.fft.ifft(alice_avg)
    ir2_complex = np.multiply(ir2_complex, half_blackman_window(n_bf))
    peak2 = float(np.amax(np.absolute(ir2_complex)))
    if peak2 <= 0.0 or not math.isfinite(peak2):
        raise ValueError("Cuki Python Stage 1 produced a silent or non-finite IR.")
    ir2 = _require_finite(np.real(ir2_complex / peak2 * 0.95), "Cuki Python Std")
    return ir2, pic_sig, mic_sig


def _compute_cuki_bld(ir2: np.ndarray) -> np.ndarray:
    """Compute Cuki Python ``Std_Bld`` from Stage 1 ``ir2``."""
    irx = np.zeros(len(ir2), dtype=np.float64)
    irx[0] = 1.0
    return _require_finite((irx + ir2) / 2.0, "Cuki Python Std_Bld")


def _compute_cuki_stage2_m(
    pic_sig: np.ndarray,
    mic_sig: np.ndarray,
    fs: int,
    ir2: np.ndarray,
) -> np.ndarray:
    """Compute Cuki Python Stage 2 ``M`` from Stage 1 ``ir2``."""
    n_buff = int(fs)
    nn3 = np.arange(10 * n_buff + 1, 20 * n_buff)
    ms = mic_sig[nn3]
    ps = signal.oaconvolve(pic_sig[nn3], ir2, mode="same")
    p_mic, f1, f2 = _oct_spectrum_legacy(ms / np.amax(np.absolute(ms)), fs, eps=0.0)
    p_piezo, _, _ = _oct_spectrum_legacy(ps / np.amax(np.absolute(ps)), fs, eps=0.0)
    g0 = p_mic - p_piezo

    ir1 = ir2.copy()
    for i in range(len(f1)):
        g = 10.0 ** (g0[i] / 20.0)
        b_coef, a_coef = signal.butter(2, [f1[i], f2[i]], btype="bandpass", fs=fs)
        sfilt1 = signal.lfilter(b_coef, a_coef, ir1) * (g - 1.0)
        ir1 = ir1 + sfilt1

    peak1 = float(np.amax(np.absolute(ir1)))
    if peak1 <= 0.0 or not math.isfinite(peak1):
        raise ValueError("Cuki Python Stage 2 produced a silent or non-finite IR.")
    return _require_finite(ir1 / peak1 * 0.95, "Cuki Python M")


def compute_cuki_python_variants(
    piezo: np.ndarray,
    mic: np.ndarray,
    fs: int,
    ir_length: int,
    variant_ids: Sequence[str],
) -> dict[str, np.ndarray]:
    """Compute a faithful in-memory port of ``cuki_ir_core.py``.

    Supports any subset of ``("cuki_py_std", "cuki_py_m", "cuki_py_bld")``,
    reusing Stage 1 ``IR2`` across all requested variants.
    """
    requested = tuple(variant_ids)
    unknown = [vid for vid in requested if vid not in _CUKI_VARIANT_IDS]
    if unknown:
        raise ValueError(f"Unknown Cuki Python variant id(s): {unknown}")
    if not requested:
        return {}

    ir2, pic_sig, mic_sig = _compute_cuki_stage1(piezo, mic, fs, ir_length)

    out: dict[str, np.ndarray] = {}
    if "cuki_py_std" in requested:
        out["cuki_py_std"] = ir2.copy()

    if "cuki_py_bld" in requested:
        out["cuki_py_bld"] = _compute_cuki_bld(ir2)

    if "cuki_py_m" in requested:
        out["cuki_py_m"] = _compute_cuki_stage2_m(pic_sig, mic_sig, fs, ir2)

    return out
