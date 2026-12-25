from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from acoustic_ir.dsp_legacy import compute_cuki_python_variants, compute_vic_original_ir
from conftest import make_synth_guitar_pair

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_frozen_script(code: str) -> None:
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_vic_original_matches_frozen_script_within_1_lsb(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    p_wav, m_wav, ref_wav = tmp_path / "p.wav", tmp_path / "m.wav", tmp_path / "ref.wav"
    sf.write(p_wav, p, fs, subtype="FLOAT")
    sf.write(m_wav, m, fs, subtype="FLOAT")
    _run_frozen_script(
        "import matplotlib; matplotlib.use('Agg'); "
        "import vics_ir_generator; "
        f"vics_ir_generator.generate_guitar_ir({str(p_wav)!r}, {str(m_wav)!r}, {str(ref_wav)!r}, "
        "ir_length=2048, smoothing=1/3, plot=False)"
    )
    ref_ir, _ = sf.read(ref_wav)
    got_ir = compute_vic_original_ir(p, m, fs, ir_length=2048, smoothing=1 / 3)
    assert np.max(np.abs(got_ir - ref_ir)) <= 2.0 / 32768.0  # <= 1-2 LSB of 16-bit PCM


def test_cuki_python_matches_frozen_script_within_1_lsb(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    # Add realistic low-level room/preamp variance so frozen cuki_ir_core.py does
    # not hit empty bins in its buggy `|abs(a) - mean(a)| < 2 * std(a)` filter
    # (which produces all-NaN in cuki_ir_core.py, clamped to -1.0 by PCM_24).
    rng = np.random.default_rng(123)
    p = p + rng.normal(0.0, 0.01, size=len(p))
    m = m + rng.normal(0.0, 0.05, size=len(m))
    p_wav, m_wav, out_dir = tmp_path / "p.wav", tmp_path / "m.wav", tmp_path / "cuki_out"
    sf.write(p_wav, p, fs, subtype="FLOAT")
    sf.write(m_wav, m, fs, subtype="FLOAT")
    _run_frozen_script(
        "import matplotlib; matplotlib.use('Agg'); "
        "from pathlib import Path; "
        "import cuki_ir_core; "
        f"cuki_ir_core.generate_irs(Path({str(p_wav)!r}), Path({str(m_wav)!r}), 2048, Path({str(out_dir)!r}))"
    )
    got = compute_cuki_python_variants(
        p, m, fs, 2048, ["cuki_py_std", "cuki_py_m", "cuki_py_bld"]
    )
    for key, suffix in [
        ("cuki_py_std", "_Std"),
        ("cuki_py_m", "_M"),
        ("cuki_py_bld", "_Std_Bld"),
    ]:
        ref_ir, _ = sf.read(out_dir / f"IR_cuki_44k_2048{suffix}.wav")
        assert np.max(np.abs(got[key] - ref_ir)) <= 1e-5


def test_cuki_python_rejects_short_audio():
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=15.0)
    with pytest.raises(ValueError, match="20"):
        compute_cuki_python_variants(p, m, fs, 2048, ["cuki_py_std"])


def test_cuki_python_raises_value_error_on_empty_outlier_bins():
    # On the clean noiseless fixture, cuki_ir_core.py's outlier mask empties bins
    # and yields all-NaN; dsp_legacy must fail loudly with ValueError.
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    with pytest.raises(ValueError, match="non-finite|silent"):
        compute_cuki_python_variants(p, m, fs, 2048, ["cuki_py_std"])


def test_cuki_python_subset_and_unknown_variant():
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    rng = np.random.default_rng(123)
    p = p + rng.normal(0.0, 0.01, size=len(p))
    m = m + rng.normal(0.0, 0.05, size=len(m))
    subset = compute_cuki_python_variants(p, m, fs, 2048, ["cuki_py_std", "cuki_py_bld"])
    assert set(subset.keys()) == {"cuki_py_std", "cuki_py_bld"}
    with pytest.raises(ValueError, match="Unknown"):
        compute_cuki_python_variants(p, m, fs, 2048, ["not_a_variant"])


def test_vic_original_rejects_short_audio():
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=1.5)
    with pytest.raises(ValueError, match="2"):
        compute_vic_original_ir(p, m, fs, ir_length=2048, smoothing=1 / 3)
