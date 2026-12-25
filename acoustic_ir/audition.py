"""Equal-loudness A/B audition buffer preparation and lock-free playback."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

from acoustic_ir.dsp_filters import gcc_phat_lag
from acoustic_ir.models import AuditionBuffers

_AUDITION_MAX_SR = 48000
_TARGET_RMS_DBFS = -16.0
_TARGET_RMS_LINEAR = 10.0 ** (_TARGET_RMS_DBFS / 20.0)
_PEAK_CEILING = 0.95
_MIN_CORR_FOR_ALIGN = 0.15
_CROSSFADE_SEC = 0.005
_EPS = 1e-12


def _select_peak_energy_window(
    piezo: np.ndarray,
    fs: int,
    clip_sec: float,
) -> tuple[int, int]:
    """Select the highest-energy window of length ``min(clip_sec, duration)``."""
    n_total = len(piezo)
    if n_total == 0 or fs <= 0:
        return 0, 0
    win_len = min(n_total, max(1, int(round(clip_sec * fs))))
    if win_len >= n_total:
        return 0, n_total

    step = max(1, int(fs))
    energy = np.empty(n_total + 1, dtype=np.float64)
    energy[0] = 0.0
    np.cumsum(piezo * piezo, out=energy[1:])

    starts = np.arange(0, n_total - win_len + 1, step, dtype=np.intp)
    last_start = n_total - win_len
    if starts[-1] != last_start:
        starts = np.append(starts, last_start)

    win_energies = energy[starts + win_len] - energy[starts]
    best_start = int(starts[int(np.argmax(win_energies))])
    return best_start, best_start + win_len


def _shift_align(track: np.ndarray, lag: int) -> np.ndarray:
    """Shift ``track`` to compensate for ``lag`` samples relative to reference."""
    n = len(track)
    if lag == 0 or n == 0:
        return track
    out = np.zeros(n, dtype=np.float64)
    if lag > 0:
        if lag < n:
            out[: n - lag] = track[lag:]
    else:
        shift = -lag
        if shift < n:
            out[shift:] = track[: n - shift]
    return out


def _downsample_if_needed(track: np.ndarray, fs: int, target_fs: int) -> np.ndarray:
    if fs <= target_fs or track.size == 0:
        return track
    divisor = math.gcd(int(fs), int(target_fs))
    up = int(target_fs) // divisor
    down = int(fs) // divisor
    return np.asarray(signal.resample_poly(track, up, down), dtype=np.float64)


def _match_loudness_f32(track: np.ndarray) -> np.ndarray:
    """Match track RMS to -16 dBFS with a 0.95 peak ceiling, returned as float32."""
    arr = np.asarray(track, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.zeros(arr.size, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    if rms <= _EPS or peak <= _EPS:
        return np.zeros(arr.size, dtype=np.float32)
    scale = min(_TARGET_RMS_LINEAR / rms, _PEAK_CEILING / peak)
    return np.asarray(arr * scale, dtype=np.float32)


def prepare_audition_buffers(
    piezo: np.ndarray,
    mic: np.ndarray,
    ir_map: dict[str, np.ndarray],
    fs: int,
    clip_sec: float = 12.0,
) -> AuditionBuffers:
    """Build time-aligned, equal-loudness float32 A/B audition buffers.

    Selects the highest-energy ``min(clip_sec, duration)`` window from ``piezo``,
    time-aligns ``pickup`` and every convolved IR clip to ``mic_clip`` via
    ``gcc_phat_lag`` when ``corr_score >= 0.15``, downsamples to 48 kHz when
    ``fs > 48000``, and RMS-matches every track to -16 dBFS (peak <= 0.95).
    """
    p_full = np.asarray(piezo, dtype=np.float64).ravel()
    m_full = np.asarray(mic, dtype=np.float64).ravel()
    n_common = min(len(p_full), len(m_full))
    p_full = p_full[:n_common]
    m_full = m_full[:n_common]

    start_idx, end_idx = _select_peak_energy_window(p_full, fs, clip_sec)
    p_clip = p_full[start_idx:end_idx]
    m_clip = m_full[start_idx:end_idx]
    clip_len = len(m_clip)

    out_fs = _AUDITION_MAX_SR if fs > _AUDITION_MAX_SR else int(fs)

    def _align_and_prepare(candidate: np.ndarray) -> np.ndarray:
        cand = np.asarray(candidate, dtype=np.float64).ravel()[:clip_len]
        if len(cand) < clip_len:
            padded = np.zeros(clip_len, dtype=np.float64)
            padded[: len(cand)] = cand
            cand = padded
        if clip_len > 0 and np.all(np.isfinite(cand)) and np.all(np.isfinite(m_clip)):
            lag, corr_score, _ = gcc_phat_lag(m_clip, cand, fs)
            if corr_score >= _MIN_CORR_FOR_ALIGN and lag != 0:
                cand = _shift_align(cand, lag)
        cand = _downsample_if_needed(cand, fs, out_fs)
        return _match_loudness_f32(cand)

    tracks: dict[str, np.ndarray] = {
        "pickup": _align_and_prepare(p_clip),
        "mic": _match_loudness_f32(_downsample_if_needed(m_clip, fs, out_fs)),
    }

    for variant_id, ir in ir_map.items():
        kernel = np.asarray(ir, dtype=np.float64).ravel()
        if kernel.size == 0 or clip_len == 0 or not np.all(np.isfinite(kernel)):
            continue
        convolved = signal.oaconvolve(p_clip, kernel, mode="full")[:clip_len]
        tracks[variant_id] = _align_and_prepare(convolved)

    # Ensure every track shares the exact same length after resampling.
    min_len = min((len(t) for t in tracks.values()), default=0)
    if min_len > 0:
        tracks = {k: v[:min_len] for k, v in tracks.items()}

    clip_start_sec = float(start_idx) / float(fs) if fs > 0 else 0.0
    clip_duration_sec = float(min_len) / float(out_fs) if out_fs > 0 else 0.0
    return AuditionBuffers(
        sample_rate=out_fs,
        clip_start_sec=clip_start_sec,
        clip_duration_sec=clip_duration_sec,
        tracks=tracks,
    )


class AuditionPlayer:
    """Thread-safe looping A/B audio player with lock-free 5 ms crossfading.

    ``sounddevice`` is imported lazily inside methods so headless environments
    without PortAudio can still import and use this module.
    """

    def __init__(self) -> None:
        self._buffers: AuditionBuffers | None = None
        self._stream: Any | None = None
        self._active_key: str | None = None
        self._target_key: str | None = None
        self._fade_from_key: str | None = None
        self._fade_pos: int = 0
        self._crossfade_samples: int = 240
        self._pos: int = 0
        self._playing: bool = False

    def is_available(self) -> tuple[bool, str | None]:
        """Return whether ``sounddevice`` can be imported and has an output device."""
        try:
            import sounddevice as sd
        except Exception as exc:
            return False, str(exc)
        try:
            devices = sd.query_devices()
            if not devices:
                return False, "No audio output devices found."
            return True, None
        except Exception as exc:
            return False, str(exc)

    def _open_stream(self, sample_rate: int) -> Any:
        import sounddevice as sd

        return sd.OutputStream(
            samplerate=int(sample_rate),
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
        )

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        self._playing = False
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        _status: Any,
    ) -> None:
        buffers = self._buffers
        if buffers is None or not self._playing or frames <= 0:
            outdata.fill(0.0)
            return

        tracks = buffers.tracks
        target_key = self._target_key
        active_key = self._active_key

        if target_key is None or target_key not in tracks:
            outdata.fill(0.0)
            return

        target_track = tracks[target_key]
        n_total = len(target_track)
        if n_total == 0:
            outdata.fill(0.0)
            return

        # Initiate a new 5 ms crossfade when the atomic target key changes.
        if active_key is not None and active_key != target_key and active_key in tracks:
            self._fade_from_key = active_key
            self._fade_pos = 0
            self._active_key = target_key
        elif active_key is None:
            self._active_key = target_key
            self._fade_from_key = None
            self._fade_pos = 0

        pos = self._pos % n_total
        idx = (pos + np.arange(frames, dtype=np.intp)) % n_total
        out = target_track[idx].astype(np.float32, copy=True)

        fade_from_key = self._fade_from_key
        if fade_from_key is not None and fade_from_key in tracks:
            fade_len = self._crossfade_samples
            fade_pos = self._fade_pos
            remain = fade_len - fade_pos
            if remain > 0:
                n_fade = min(frames, remain)
                prev_track = tracks[fade_from_key]
                prev_idx = (pos + np.arange(n_fade, dtype=np.intp)) % len(prev_track)
                alpha = (
                    np.arange(fade_pos, fade_pos + n_fade, dtype=np.float32) + 1.0
                ) / float(fade_len)
                out[:n_fade] = (1.0 - alpha) * prev_track[prev_idx] + alpha * out[:n_fade]
                fade_pos += n_fade
                if fade_pos >= fade_len:
                    self._fade_from_key = None
                    self._fade_pos = 0
                else:
                    self._fade_pos = fade_pos
            else:
                self._fade_from_key = None
                self._fade_pos = 0

        self._pos = int((pos + frames) % n_total)
        outdata[:, 0] = out

    def load(self, buffers: AuditionBuffers) -> None:
        """Stop any active stream and swap in an immutable ``AuditionBuffers`` object."""
        self._close_stream()
        self._buffers = buffers
        self._pos = 0
        self._active_key = None
        self._target_key = None
        self._fade_from_key = None
        self._fade_pos = 0
        self._crossfade_samples = max(1, int(_CROSSFADE_SEC * buffers.sample_rate))

    def play(self, source_key: str) -> tuple[bool, str | None]:
        """Start (or resume) playback of ``source_key``."""
        buffers = self._buffers
        if buffers is None:
            return False, "No audition buffers loaded."
        if source_key not in buffers.tracks:
            return False, f"Unknown audition source: {source_key!r}"

        self._target_key = source_key
        if self._stream is None:
            try:
                stream = self._open_stream(buffers.sample_rate)
            except Exception as exc:
                self._playing = False
                return False, str(exc)
            self._stream = stream
            self._active_key = source_key
            self._fade_from_key = None
            self._fade_pos = 0
            self._playing = True
            try:
                stream.start()
            except Exception as exc:
                self._close_stream()
                return False, str(exc)
            return True, None

        self._playing = True
        return True, None

    def switch_source(self, source_key: str) -> None:
        """Atomically request a 5 ms crossfade to ``source_key``."""
        buffers = self._buffers
        if buffers is not None and source_key in buffers.tracks:
            self._target_key = source_key

    def pause(self) -> None:
        """Pause playback while preserving the current playhead position."""
        self._playing = False

    def stop(self) -> None:
        """Stop playback and reset the playhead to the start of the clip."""
        self._close_stream()
        self._pos = 0
        self._active_key = None
        self._fade_from_key = None
        self._fade_pos = 0

    def close(self) -> None:
        """Release the active audio stream and buffer references."""
        self._close_stream()
        self._buffers = None
