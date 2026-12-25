from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal


def _biquad_peaking(f0: float, db_gain: float, q: float, fs: int) -> tuple[np.ndarray, np.ndarray]:
    gain_lin = 10.0 ** (db_gain / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cosw = np.cos(w0)
    b = np.array([1.0 + alpha * gain_lin, -2.0 * cosw, 1.0 - alpha * gain_lin], dtype=np.float64)
    a = np.array([1.0 + alpha / gain_lin, -2.0 * cosw, 1.0 - alpha / gain_lin], dtype=np.float64)
    return b / a[0], a / a[0]


def _biquad_highshelf(f0: float, db_gain: float, slope: float, fs: int) -> tuple[np.ndarray, np.ndarray]:
    gain_lin = 10.0 ** (db_gain / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cosw = np.cos(w0)
    sinw = np.sin(w0)
    alpha = sinw / 2.0 * np.sqrt((gain_lin + 1.0 / gain_lin) * (1.0 / slope - 1.0) + 2.0)
    sq_a = 2.0 * np.sqrt(gain_lin) * alpha
    b0 = gain_lin * ((gain_lin + 1.0) + (gain_lin - 1.0) * cosw + sq_a)
    b1 = -2.0 * gain_lin * ((gain_lin - 1.0) + (gain_lin + 1.0) * cosw)
    b2 = gain_lin * ((gain_lin + 1.0) + (gain_lin - 1.0) * cosw - sq_a)
    a0 = (gain_lin + 1.0) - (gain_lin - 1.0) * cosw + sq_a
    a1 = 2.0 * ((gain_lin - 1.0) - (gain_lin + 1.0) * cosw)
    a2 = (gain_lin + 1.0) - (gain_lin - 1.0) * cosw - sq_a
    return (
        np.array([b0, b1, b2], dtype=np.float64) / a0,
        np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64),
    )


@lru_cache(maxsize=8)
def _make_true_ir(fs: int, length: int = 2048) -> np.ndarray:
    """Deterministic minimum-phase 2048-tap acoustic guitar body IR."""
    h = np.zeros(length, dtype=np.float64)
    h[0] = 1.0
    for f0, gain_db, q in ((110.0, 6.0, 2.5), (230.0, 4.5, 3.0), (520.0, 3.5, 3.0)):
        if f0 < 0.45 * fs:
            b, a = _biquad_peaking(f0, gain_db, q, fs)
            h = signal.lfilter(b, a, h)
    if 5000.0 < 0.45 * fs:
        b, a = _biquad_highshelf(5000.0, -6.0, 1.0, fs)
        h = signal.lfilter(b, a, h)
    taper = min(32, length)
    h[-taper:] *= np.linspace(1.0, 0.0, taper, dtype=np.float64)
    h.setflags(write=False)
    return h


@lru_cache(maxsize=8)
def _build_chord_templates(fs: int) -> tuple[np.ndarray, ...]:
    """Precompute deterministic strummed guitar chord templates for a sample rate."""
    chords = (
        (82.41, 123.47, 164.81, 196.00, 246.94, 329.63),  # Em
        (98.00, 123.47, 146.83, 196.00, 246.94, 392.00),  # G
        (130.81, 164.81, 196.00, 261.63, 329.63),         # C
        (146.83, 220.00, 293.66, 369.99),                 # D
        (110.00, 164.81, 220.00, 261.63, 329.63),         # Am
    )
    note_len = int(0.95 * fs)
    t_note = np.arange(note_len, dtype=np.float64) / fs
    max_freq = min(16500.0, 0.45 * fs)
    templates: list[np.ndarray] = []

    for notes in chords:
        buf = np.zeros(note_len, dtype=np.float64)
        for s_idx, f0 in enumerate(notes):
            delay_s = int(round(s_idx * 0.012 * fs))
            if delay_s >= note_len:
                continue
            rem = note_len - delay_s
            t = t_note[:rem]
            k_max = min(64, int(max_freq // f0))
            ks = np.arange(1, k_max + 1, dtype=np.float64)
            sig = np.zeros(rem, dtype=np.float64)
            for start in range(0, len(ks), 32):
                kc = ks[start : start + 32, None]
                fk = f0 * kc
                amp = (1.0 / (kc ** 0.85)) * np.exp(-t[None, :] * (1.5 + 0.00025 * fk))
                sig += np.sum(
                    amp * np.sin(2.0 * np.pi * fk * t[None, :] + (0.37 * kc + s_idx)),
                    axis=0,
                )
            att = min(rem, max(1, int(0.002 * fs)))
            sig[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float64)
            buf[delay_s:] += sig
        buf /= max(1e-9, float(np.max(np.abs(buf))))
        buf.setflags(write=False)
        templates.append(buf)
    return tuple(templates)


def make_synth_guitar_pair(
    fs: int = 48000,
    duration_sec: float = 60.0,
    lag_samples: int = 28,
    add_bumps: bool = False,
    polarity: int = 1,
    gain: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate a deterministic synthetic piezo/mic guitar pair and ground-truth IR."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))
    piezo = np.zeros(n_samples, dtype=np.float64)

    chord_bufs = _build_chord_templates(fs)
    note_len = len(chord_bufs[0])
    t_p = np.arange(note_len, dtype=np.float64) / fs
    pluck_env = 0.28 * np.exp(-t_p / 0.035) + 0.045 * np.exp(-t_p / 0.45)
    sos_bp = signal.butter(
        2,
        [70.0, min(16000.0, 0.45 * fs)],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    strum_step = int(0.60 * fs)
    cycle_len = int(8.0 * fs)
    active_len = int(7.5 * fs)
    pos = int(0.05 * fs)
    strum_idx = 0
    while pos < n_samples:
        in_cycle = pos % cycle_len
        if in_cycle < active_len - int(0.15 * fs):
            cbuf = chord_bufs[strum_idx % len(chord_bufs)]
            vel = float(rng.uniform(0.78, 1.0))
            noise = signal.sosfilt(sos_bp, rng.standard_normal(note_len))
            noise /= max(1e-9, float(np.std(noise)))
            strum_wave = vel * (0.75 * cbuf + pluck_env * noise)

            gap_start = (pos // cycle_len) * cycle_len + active_len
            end = min(n_samples, pos + note_len, gap_start)
            if end > pos:
                seg = strum_wave[: end - pos].copy()
                if end == gap_start:
                    fade_out = min(int(0.02 * fs), end - pos)
                    if fade_out > 1:
                        seg[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float64)
                piezo[pos:end] += seg
            strum_idx += 1
        pos += strum_step

    for start in range(active_len, n_samples, cycle_len):
        piezo[start : min(n_samples, start + (cycle_len - active_len))] = 0.0

    true_ir = _make_true_ir(fs).copy()
    raw_mic = signal.fftconvolve(piezo, true_ir, mode="full")[:n_samples]
    ref_peak = max(float(np.max(np.abs(piezo))), float(np.max(np.abs(raw_mic))), 1e-12)
    scale = (0.55 * gain) / ref_peak
    piezo *= scale
    mic_aligned = raw_mic * scale

    mic = np.zeros(n_samples, dtype=np.float64)
    if lag_samples >= 0:
        if lag_samples < n_samples:
            mic[lag_samples:] = mic_aligned[: n_samples - lag_samples]
    else:
        shift = -lag_samples
        if shift < n_samples:
            mic[: n_samples - shift] = mic_aligned[shift:]
    mic *= float(polarity)

    if add_bumps:
        knock_len = max(64, int(0.025 * fs))
        t_k = np.arange(knock_len, dtype=np.float64) / fs
        knock_noise = rng.standard_normal(knock_len)
        knock_noise /= max(1e-9, float(np.max(np.abs(knock_noise))))
        knock = (0.90 * gain) * (
            0.75 * np.exp(-t_k / 0.005) * np.sin(2.0 * np.pi * 160.0 * t_k + 0.4)
            + 0.35 * np.exp(-t_k / 0.003) * knock_noise
        )
        for frac in (0.28, 0.68):
            idx = int(frac * n_samples)
            if idx + knock_len < n_samples:
                mic[idx : idx + knock_len] += knock

    return piezo, mic, true_ir, fs


@pytest.fixture
def write_wav_pair(tmp_path: Path):
    """Write a piezo/mic numpy pair to temporary WAV files and return their paths."""

    def _write(
        piezo: np.ndarray,
        mic: np.ndarray,
        fs: int = 48000,
        subtype: str = "PCM_24",
        piezo_name: str = "piezo.wav",
        mic_name: str = "mic.wav",
    ) -> tuple[Path, Path]:
        piezo_path = tmp_path / piezo_name
        mic_path = tmp_path / mic_name
        sf.write(piezo_path, piezo, fs, subtype=subtype)
        sf.write(mic_path, mic, fs, subtype=subtype)
        return piezo_path, mic_path

    return _write
