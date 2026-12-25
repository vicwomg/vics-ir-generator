import numpy as np
import pytest
from scipy import signal

from acoustic_ir.dsp_octave import (
    compute_octave_variants,
    octave_bp_synth,
    octave_oct_spectrum2,
)
from conftest import make_synth_guitar_pair


def test_octave_bp_synth_unit_gain_at_geometric_center():
    b, a = octave_bp_synth(2, 1000.0, 231.0, 48000)
    f0 = np.sqrt((1000.0 - 115.5) * (1000.0 + 115.5))
    _, h = signal.freqz(b, a, worN=[f0], fs=48000)
    assert np.isclose(np.abs(h[0]), 1.0, atol=1e-4)


def test_octave_oct_spectrum2_handles_odd_length_without_crash():
    rng = np.random.default_rng(1)
    s_odd = rng.standard_normal(44101)
    S, fm = octave_oct_spectrum2(s_odd, 44100, weight_flag=1)
    assert len(S) == len(fm) and len(S) >= 28 and np.all(np.isfinite(S))


def test_octave_geq_mph_itp_and_jf45_invariants():
    p, m, _, fs = make_synth_guitar_pair(fs=48000, duration_sec=52.0)
    res = compute_octave_variants(
        p, m, fs, 2048, ["octave_geq", "octave_mph", "octave_itp", "octave_jf45"]
    )
    for key in ("octave_geq", "octave_mph", "octave_itp", "octave_jf45"):
        ir = res[key]
        assert ir.shape == (2048,) and np.all(np.isfinite(ir))
        assert np.max(np.abs(ir)) <= 0.96
    # J.O. Smith minimum phase concentrates >70% energy in first 256 samples
    mph = res["octave_mph"]
    assert np.sum(mph[:256] ** 2) / np.sum(mph**2) > 0.70


def test_octave_jf45_raises_when_shorter_than_17_segments():
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=40.0)
    with pytest.raises(ValueError, match="JF45"):
        compute_octave_variants(p, m, fs, 2048, ["octave_jf45"])


@pytest.mark.parametrize("ir_length", [512, 1024])
def test_octave_geq_supports_short_ir_lengths(ir_length: int):
    p, m, _, fs = make_synth_guitar_pair(fs=48000, duration_sec=22.0)
    res = compute_octave_variants(
        p, m, fs, ir_length, ["octave_geq", "octave_mph", "octave_itp"]
    )
    for key in ("octave_geq", "octave_mph", "octave_itp"):
        ir = res[key]
        assert ir.shape == (ir_length,)
        assert np.all(np.isfinite(ir))
        assert np.max(np.abs(ir)) <= 0.96


def test_octave_geq_raises_when_shorter_than_20_seconds():
    p, m, _, fs = make_synth_guitar_pair(fs=48000, duration_sec=10.0)
    with pytest.raises(ValueError, match="20"):
        compute_octave_variants(p, m, fs, 2048, ["octave_geq"])
