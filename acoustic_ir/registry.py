"""Registry of supported IR generation variants and sample requirements."""

from __future__ import annotations

import math

from acoustic_ir.models import VariantSpec

_JF45_MIN_SAMPLES = 17 * 131072

VARIANTS: tuple[VariantSpec, ...] = (
    VariantSpec(
        id="merged",
        group="recommended",
        filename_token="Merged",
        uses_smoothing=True,
        min_duration_sec=4.0,
    ),
    VariantSpec(
        id="vic_orig",
        group="repo_baselines",
        filename_token="VicOrig",
        uses_smoothing=True,
        min_duration_sec=2.0,
    ),
    VariantSpec(
        id="cuki_py_std",
        group="repo_baselines",
        filename_token="CukiPy_Std",
        uses_smoothing=False,
        min_duration_sec=20.0,
    ),
    VariantSpec(
        id="cuki_py_m",
        group="repo_baselines",
        filename_token="CukiPy_M",
        uses_smoothing=False,
        min_duration_sec=20.0,
    ),
    VariantSpec(
        id="cuki_py_bld",
        group="repo_baselines",
        filename_token="CukiPy_StdBld",
        uses_smoothing=False,
        min_duration_sec=20.0,
    ),
    VariantSpec(
        id="octave_geq",
        group="octave_pure_py",
        filename_token="Octave_GEQ",
        uses_smoothing=False,
        min_duration_sec=20.0,
    ),
    VariantSpec(
        id="octave_mph",
        group="octave_pure_py",
        filename_token="Octave_MPh",
        uses_smoothing=False,
        min_duration_sec=20.0,
    ),
    VariantSpec(
        id="octave_itp",
        group="octave_pure_py",
        filename_token="Octave_itp",
        uses_smoothing=False,
        min_duration_sec=20.0,
    ),
    VariantSpec(
        id="octave_jf45",
        group="octave_pure_py",
        filename_token="Octave_JF45",
        uses_smoothing=False,
        min_duration_sec=51.0,
    ),
)

VARIANT_IDS: tuple[str, ...] = tuple(spec.id for spec in VARIANTS)

_VARIANT_BY_ID: dict[str, VariantSpec] = {spec.id: spec for spec in VARIANTS}


def get_variant_spec(variant_id: str) -> VariantSpec:
    """Return the VariantSpec for ``variant_id`` or raise KeyError if unknown."""
    if variant_id not in _VARIANT_BY_ID:
        raise KeyError(f"Unknown variant ID: {variant_id!r}")
    return _VARIANT_BY_ID[variant_id]


def list_variants_by_group() -> dict[str, list[VariantSpec]]:
    """Return variants grouped in canonical display order."""
    grouped: dict[str, list[VariantSpec]] = {}
    for spec in VARIANTS:
        grouped.setdefault(spec.group, []).append(spec)
    return grouped


def min_required_samples(spec: VariantSpec, fs: int) -> int:
    """Return the minimum sample count required to run ``spec`` at sample rate ``fs``."""
    if spec.id == "octave_jf45":
        return _JF45_MIN_SAMPLES
    return int(math.ceil(spec.min_duration_sec * fs))
