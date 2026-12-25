"""Headless command-line interface for Acoustic IR Generator."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from acoustic_ir.i18n import plot_labels_for
from acoustic_ir.models import GenerationRequest, GenerationResult
from acoustic_ir.registry import VARIANT_IDS
from acoustic_ir.service import run_generation_job

_DEFAULT_VARIANTS = ["merged", "vic_orig", "cuki_py_m", "octave_mph"]


def _resolve_variants(raw: str) -> list[str]:
    token = raw.strip()
    if token.lower() == "default":
        return list(_DEFAULT_VARIANTS)
    if token.lower() == "all":
        return list(VARIANT_IDS)
    items = [part.strip() for part in token.split(",") if part.strip()]
    if not items:
        raise ValueError("No variants specified.")
    unknown = [vid for vid in items if vid not in VARIANT_IDS]
    if unknown:
        raise ValueError(
            f"Unknown variant(s): {', '.join(unknown)}. Valid: {', '.join(VARIANT_IDS)}"
        )
    return items


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acoustic_ir.cli",
        description="Generate acoustic guitar impulse responses from piezo and mic WAV recordings.",
    )
    parser.add_argument("piezo_path", type=Path, help="Path to piezo/pickup WAV file.")
    parser.add_argument("mic_path", type=Path, help="Path to reference microphone WAV file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to a timestamped folder next to piezo_path).",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="default",
        help="Variant selection: 'default', 'all', or comma-separated variant IDs.",
    )
    parser.add_argument("--ir-length", type=int, default=2048, help="IR length in samples.")
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Optional target sample rate in Hz (e.g. 44100 or 48000).",
    )
    parser.add_argument(
        "--bit-depth",
        choices=("PCM_16", "PCM_24", "FLOAT"),
        default="PCM_24",
        help="Output WAV bit depth.",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=1.0 / 3.0,
        help="Fractional-octave smoothing for merged/vic_orig (default: 1/3).",
    )
    parser.add_argument(
        "--normalization",
        choices=("peak_095", "unity_rms"),
        default="peak_095",
        help="Output IR normalization mode.",
    )
    parser.add_argument(
        "--export-previews",
        action="store_true",
        help="Export A/B audition preview WAVs under <output-dir>/previews/.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        help="Language code for plot/summary metadata.",
    )
    return parser


def _print_summary(result: GenerationResult) -> None:
    if not result.preflight.ok:
        print("Preflight failed:", file=sys.stderr)
        for err in result.preflight.errors:
            print(f"  - [{err.code}] {err.params}", file=sys.stderr)
        return

    print(f"{'Variant':<16} {'Status':<8} {'RMSE (dB)':>10} {'MaxDev (dB)':>12} {'File'}")
    print("-" * 76)
    for outcome in result.outcomes:
        rmse = f"{outcome.metrics.rmse_guitar_db:.2f}" if outcome.metrics is not None else "-"
        max_dev = f"{outcome.metrics.max_dev_guitar_db:.2f}" if outcome.metrics is not None else "-"
        fname = outcome.exported_path.name if outcome.exported_path is not None else outcome.message
        print(f"{outcome.spec.id:<16} {outcome.status:<8} {rmse:>10} {max_dev:>12} {fname}")

    print()
    print(f"Recommended: {result.recommended_variant_id or 'none'}")
    if result.output_dir is not None:
        print(f"Output dir:  {result.output_dir}")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run the generation job, and print an ASCII summary."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        selected = _resolve_variants(args.variants)
        if args.ir_length <= 0:
            raise ValueError("--ir-length must be a positive integer.")
        if args.sample_rate is not None and args.sample_rate <= 0:
            raise ValueError("--sample-rate must be a positive integer.")
        if not math.isfinite(args.smoothing) or args.smoothing < 0.0:
            raise ValueError("--smoothing must be a finite non-negative number.")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    request = GenerationRequest(
        piezo_path=args.piezo_path,
        mic_path=args.mic_path,
        output_dir=args.output_dir,
        selected_variants=selected,
        ir_length=args.ir_length,
        target_sample_rate=args.sample_rate,
        bit_depth=args.bit_depth,
        smoothing=args.smoothing,
        normalization=args.normalization,
        export_previews=args.export_previews,
    )
    result = run_generation_job(request, plot_labels=plot_labels_for(args.lang))
    _print_summary(result)
    return 0 if result.preflight.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
