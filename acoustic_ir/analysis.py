"""Reference-cached spectral metrics and pure-OO dual-panel plotting."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np
from scipy import signal

from acoustic_ir.dsp_filters import (
    iso_third_octave_bands,
    smooth_log_magnitude_onesided,
    sos_bandpass_bank,
)
from acoustic_ir.models import VariantMetrics

matplotlib.rcParams["font.sans-serif"] = [
    "DejaVu Sans",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "PingFang SC",
]
matplotlib.rcParams["axes.unicode_minus"] = False

_DB_FLOOR = 1e-12
_PSD_FLOOR = 1e-24
_WELCH_SMOOTH_FRACTION = 1.0 / 6.0
_GUITAR_BAND_HZ = (70.0, 16000.0)
_ALIGN_BAND_HZ = (80.0, 12000.0)
_PLOT_FREQ_MIN_HZ = 20.0
_PLOT_FREQ_MAX_HZ = 20000.0
_DEFAULT_NPERSEG = 8192

_BASELINE_COLORS = (
    "#2563eb",
    "#ea580c",
    "#7c3aed",
    "#0d9488",
    "#dc2626",
    "#65a30d",
    "#db2777",
    "#475569",
)
_BASELINE_STYLES = ("--", "-.", ":")


@dataclass
class ReferenceAnalysis:
    """Precomputed reference-track spectra and filter bank reused across variants."""

    fs: int
    fm: np.ndarray
    sos_bank: list[np.ndarray]
    mic_band_db: np.ndarray
    welch_freqs: np.ndarray
    mic_welch_db: np.ndarray
    guitar_mask: np.ndarray
    align_mask: np.ndarray


def _compute_band_db(samples: np.ndarray, sos_bank: list[np.ndarray]) -> np.ndarray:
    """Measure RMS level in dB across each bandpass filter in ``sos_bank``."""
    if len(sos_bank) == 0:
        return np.empty(0, dtype=np.float64)
    if len(samples) == 0:
        return np.full(len(sos_bank), 20.0 * np.log10(_DB_FLOOR), dtype=np.float64)

    levels = np.empty(len(sos_bank), dtype=np.float64)
    for idx, sos in enumerate(sos_bank):
        filtered = signal.sosfilt(sos, samples)
        rms = float(np.sqrt(np.mean(filtered * filtered)))
        levels[idx] = 20.0 * np.log10(max(rms, _DB_FLOOR))
    return levels


def _compute_smoothed_welch_db(
    samples: np.ndarray,
    fs: int,
    nperseg: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1/6-octave smoothed Welch magnitude response in dB."""
    if len(samples) < 2 or fs <= 0:
        freqs = np.array([0.0], dtype=np.float64)
        db = np.array([20.0 * np.log10(_DB_FLOOR)], dtype=np.float64)
        return freqs, db

    effective_nperseg = max(2, min(int(nperseg), len(samples)))
    freqs, pxx = signal.welch(samples, fs=fs, nperseg=effective_nperseg)
    mag = np.sqrt(np.maximum(pxx, _PSD_FLOOR))
    smoothed_mag = smooth_log_magnitude_onesided(mag, _WELCH_SMOOTH_FRACTION)
    db = 20.0 * np.log10(np.maximum(smoothed_mag, _DB_FLOOR))
    return freqs, db


def build_reference_analysis(mic_eval: np.ndarray, fs: int) -> ReferenceAnalysis:
    """Build cached 1/3-octave filterbank, band levels, and Welch curve for ``mic_eval``."""
    mic = np.asarray(mic_eval, dtype=np.float64).ravel()
    fm, f1, f2 = iso_third_octave_bands(fs)
    sos_bank = sos_bandpass_bank(f1, f2, fs, order=2)
    mic_band_db = _compute_band_db(mic, sos_bank)

    guitar_mask = (fm >= _GUITAR_BAND_HZ[0]) & (fm <= _GUITAR_BAND_HZ[1])
    align_mask = (fm >= _ALIGN_BAND_HZ[0]) & (fm <= _ALIGN_BAND_HZ[1])
    if not np.any(guitar_mask) and len(fm) > 0:
        guitar_mask = np.ones(len(fm), dtype=bool)
    if not np.any(align_mask) and len(fm) > 0:
        align_mask = guitar_mask.copy()

    welch_freqs, mic_welch_db = _compute_smoothed_welch_db(mic, fs, _DEFAULT_NPERSEG)
    return ReferenceAnalysis(
        fs=int(fs),
        fm=fm,
        sos_bank=sos_bank,
        mic_band_db=mic_band_db,
        welch_freqs=welch_freqs,
        mic_welch_db=mic_welch_db,
        guitar_mask=guitar_mask,
        align_mask=align_mask,
    )


def evaluate_variant(
    ir: np.ndarray,
    piezo_eval: np.ndarray,
    ref: ReferenceAnalysis,
) -> tuple[VariantMetrics, np.ndarray]:
    """Evaluate a candidate IR against ``ref`` and return metrics + aligned Welch dB curve."""
    piezo = np.asarray(piezo_eval, dtype=np.float64).ravel()
    kernel = np.asarray(ir, dtype=np.float64).ravel()
    n = len(piezo)

    if n == 0 or len(kernel) == 0:
        empty_metrics = VariantMetrics(
            rmse_guitar_db=float("nan"),
            max_dev_guitar_db=float("nan"),
            raw_gain_offset_db=0.0,
        )
        return empty_metrics, np.full_like(ref.welch_freqs, np.nan, dtype=np.float64)

    proc = signal.oaconvolve(piezo, kernel, mode="full")[:n]
    try:
        proc_band_db = _compute_band_db(proc, ref.sos_bank)
        diff_db = proc_band_db - ref.mic_band_db

        if np.any(ref.align_mask):
            raw_gain_offset_db = float(np.mean(diff_db[ref.align_mask]))
        elif len(diff_db) > 0:
            raw_gain_offset_db = float(np.mean(diff_db))
        else:
            raw_gain_offset_db = 0.0

        aligned_diff = diff_db - raw_gain_offset_db
        if np.any(ref.guitar_mask):
            guitar_err = aligned_diff[ref.guitar_mask]
            rmse_guitar_db = float(np.sqrt(np.mean(guitar_err * guitar_err)))
            max_dev_guitar_db = float(np.max(np.abs(guitar_err)))
        else:
            rmse_guitar_db = 0.0
            max_dev_guitar_db = 0.0

        nperseg = max(2, 2 * (len(ref.welch_freqs) - 1)) if len(ref.welch_freqs) > 1 else _DEFAULT_NPERSEG
        proc_freqs, proc_welch_db = _compute_smoothed_welch_db(proc, ref.fs, nperseg)
        if len(proc_freqs) != len(ref.welch_freqs) or not np.allclose(proc_freqs, ref.welch_freqs):
            proc_welch_db = np.interp(ref.welch_freqs, proc_freqs, proc_welch_db)
        aligned_welch_db = proc_welch_db - raw_gain_offset_db
    finally:
        del proc

    metrics = VariantMetrics(
        rmse_guitar_db=rmse_guitar_db,
        max_dev_guitar_db=max_dev_guitar_db,
        raw_gain_offset_db=raw_gain_offset_db,
    )
    return metrics, aligned_welch_db


def _variant_style(variant_id: str, idx: int) -> tuple[str, str, float, int]:
    """Return ``(color, linestyle, linewidth, zorder)`` for a plotted variant curve."""
    if variant_id == "merged":
        return "#e11d48", "-", 2.2, 4
    color = _BASELINE_COLORS[idx % len(_BASELINE_COLORS)]
    linestyle = _BASELINE_STYLES[(idx // len(_BASELINE_COLORS)) % len(_BASELINE_STYLES)]
    return color, linestyle, 1.35, 3


def build_comparison_figure(
    ref_freqs: np.ndarray,
    mic_db: np.ndarray,
    variant_curves: list[tuple[str, str, np.ndarray, float]],
    labels: dict[str, str],
) -> Figure:
    """Create a pure-OO 60%/40% dual-panel spectral comparison Figure."""
    freqs = np.asarray(ref_freqs, dtype=np.float64).ravel()
    mic = np.asarray(mic_db, dtype=np.float64).ravel()

    fig = Figure(figsize=(10.0, 7.2), dpi=100)
    FigureCanvasAgg(fig)
    ax_top, ax_bot = fig.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [60, 40], "hspace": 0.28},
    )

    band_mask = (freqs >= _PLOT_FREQ_MIN_HZ) & (freqs <= _PLOT_FREQ_MAX_HZ)
    if not np.any(band_mask):
        band_mask = freqs > 0.0

    # Top panel: target mic + loudness-aligned variant curves
    ax_top.semilogx(
        freqs[band_mask],
        mic[band_mask],
        color="#111827",
        linestyle="-",
        linewidth=2.4,
        label=labels.get("mic_label", "Target Mic"),
        zorder=5,
    )

    top_values: list[np.ndarray] = []
    mic_finite = mic[band_mask][np.isfinite(mic[band_mask])]
    if mic_finite.size > 0:
        top_values.append(mic_finite)

    # Bottom panel: 0 dB reference + +/-3 dB band + residuals
    ax_bot.axhspan(-3.0, 3.0, color="#10b981", alpha=0.10, zorder=0)
    ax_bot.axhline(0.0, color="#111827", linewidth=1.2, linestyle="-", alpha=0.75, zorder=1)

    residual_values: list[np.ndarray] = []
    baseline_idx = 0
    for variant_id, display_label, curve_db, _rmse_db in variant_curves:
        curve = np.asarray(curve_db, dtype=np.float64).ravel()
        if variant_id == "merged":
            color, linestyle, linewidth, zorder = _variant_style(variant_id, 0)
        else:
            color, linestyle, linewidth, zorder = _variant_style(variant_id, baseline_idx)
            baseline_idx += 1

        ax_top.semilogx(
            freqs[band_mask],
            curve[band_mask],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=display_label,
            zorder=zorder,
        )
        residual = curve - mic
        ax_bot.semilogx(
            freqs[band_mask],
            residual[band_mask],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=display_label,
            zorder=zorder,
        )

        curve_finite = curve[band_mask][np.isfinite(curve[band_mask])]
        if curve_finite.size > 0:
            top_values.append(curve_finite)
        res_finite = residual[band_mask][np.isfinite(residual[band_mask])]
        if res_finite.size > 0:
            residual_values.append(res_finite)

    if top_values:
        y_min = min(float(np.min(vals)) for vals in top_values)
        y_max = max(float(np.max(vals)) for vals in top_values)
        pad = max(2.0, 0.08 * (y_max - y_min))
        ax_top.set_ylim(y_min - pad, y_max + pad)
    else:
        ax_top.set_ylim(-60.0, 0.0)

    if residual_values:
        r_min = min(float(np.min(vals)) for vals in residual_values)
        r_max = max(float(np.max(vals)) for vals in residual_values)
        bound = max(4.0, max(abs(r_min), abs(r_max)) * 1.15)
        ax_bot.set_ylim(-bound, bound)
    else:
        ax_bot.set_ylim(-6.0, 6.0)

    tick_freqs = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    tick_labels = ["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"]
    ax_bot.set_xlim(_PLOT_FREQ_MIN_HZ, _PLOT_FREQ_MAX_HZ)
    ax_bot.xaxis.set_major_locator(FixedLocator(tick_freqs))
    ax_bot.xaxis.set_major_formatter(FixedFormatter(tick_labels))

    ax_top.set_title(labels.get("title_top", "Frequency Response (Smoothed, Loudness-Aligned)"))
    ax_top.set_ylabel(labels.get("ylabel_top", "Level (dB)"))
    ax_top.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.6)
    ax_top.legend(loc="best", fontsize=8, frameon=True, framealpha=0.88)

    ax_bot.set_title(labels.get("title_bottom", "Residual vs Target Mic (0 dB = exact match)"))
    ax_bot.set_xlabel(labels.get("xlabel", "Frequency (Hz)"))
    ax_bot.set_ylabel(labels.get("ylabel_bottom", "Error (dB)"))
    ax_bot.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.6)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.09)
    return fig
