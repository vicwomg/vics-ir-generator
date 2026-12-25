from __future__ import annotations

import json
import subprocess
import sys
import threading

import numpy as np
import soundfile as sf

from acoustic_ir.audition import AuditionPlayer, prepare_audition_buffers
from acoustic_ir.models import GenerationRequest
from acoustic_ir.service import run_generation_job
from conftest import make_synth_guitar_pair


def test_end_to_end_all_nine_variants_and_skip_isolation(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    rng = np.random.default_rng(123)
    p = p + rng.normal(0, 0.02, len(p))
    m = m + rng.normal(0, 0.04, len(m))
    p_wav, m_wav = tmp_path / "guitar.wav", tmp_path / "mic.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")
    req = GenerationRequest(
        piezo_path=p_wav,
        mic_path=m_wav,
        output_dir=tmp_path / "out",
        selected_variants=[
            "merged",
            "vic_orig",
            "cuki_py_std",
            "cuki_py_m",
            "cuki_py_bld",
            "octave_geq",
            "octave_mph",
            "octave_itp",
            "octave_jf45",
        ],
        export_previews=True,
    )
    res = run_generation_job(req)
    assert res.preflight.ok
    outcomes = {o.spec.id: o for o in res.outcomes}
    assert outcomes["octave_jf45"].status == "skipped"
    for vid in (
        "merged",
        "vic_orig",
        "cuki_py_std",
        "cuki_py_m",
        "cuki_py_bld",
        "octave_geq",
        "octave_mph",
        "octave_itp",
    ):
        assert outcomes[vid].status == "ok" and outcomes[vid].exported_path is not None and outcomes[vid].exported_path.exists()
    assert (res.output_dir / "comparison_plot.png").exists()
    assert (res.output_dir / "run_summary.json").exists()
    assert (res.output_dir / "previews" / "pickup.wav").exists()
    assert res.recommended_variant_id is not None
    assert "tkinter" not in sys.modules and "matplotlib.pyplot" not in sys.modules


def test_all_skipped_run_and_audition_high_sr_downsampling(tmp_path):
    # Review Focus #4 & #5: 96 kHz downsampled to 48 kHz; all-skipped still keeps pickup/mic audition
    p, m, _, fs = make_synth_guitar_pair(fs=96000, duration_sec=15.0)
    p_wav, m_wav = tmp_path / "p96.wav", tmp_path / "m96.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")
    req = GenerationRequest(
        piezo_path=p_wav,
        mic_path=m_wav,
        output_dir=tmp_path / "out_skip",
        selected_variants=["octave_jf45"],
    )
    res = run_generation_job(req)
    assert res.recommended_variant_id is None
    assert res.audition is not None and res.audition.sample_rate == 48000
    assert "pickup" in res.audition.tracks and "mic" in res.audition.tracks


def test_audition_player_degrades_gracefully_and_swaps_cleanly(monkeypatch):
    p, m, ir, fs = make_synth_guitar_pair(fs=48000, duration_sec=6.0)
    bufs = prepare_audition_buffers(p, m, {"merged": ir}, fs, clip_sec=4.0)
    player = AuditionPlayer()
    player.load(bufs)
    # Simulate missing PortAudio / ASIO exclusive lock
    monkeypatch.setattr(
        player,
        "_open_stream",
        lambda sr: (_ for _ in ()).throw(OSError("PortAudio busy")),
    )
    ok, err = player.play("pickup")
    assert not ok and "PortAudio" in (err or "")
    player.load(bufs)  # reload without deadlock
    player.close()


def test_cancel_event_stops_job_and_cli_runs(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=48000, duration_sec=6.0)
    p_wav, m_wav = tmp_path / "p.wav", tmp_path / "m.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")
    ev = threading.Event()
    ev.set()
    res = run_generation_job(
        GenerationRequest(p_wav, m_wav, tmp_path / "cancel", ["merged"]),
        cancel_event=ev,
    )
    assert res.cancelled is True
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "acoustic_ir.cli",
            str(p_wav),
            str(m_wav),
            "--variants",
            "merged",
            "--output-dir",
            str(tmp_path / "cli_out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert (
        json.loads((tmp_path / "cli_out" / "run_summary.json").read_text())[
            "recommended_variant_id"
        ]
        == "merged"
    )


def test_cuki_partial_family_survival_and_error_classification(tmp_path, monkeypatch):
    import acoustic_ir.service as svc

    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    rng = np.random.default_rng(123)
    p = p + rng.normal(0, 0.02, len(p))
    m = m + rng.normal(0, 0.04, len(m))
    p_wav, m_wav = tmp_path / "guitar.wav", tmp_path / "mic.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")

    def _boom_stage2(*_args, **_kwargs):
        raise ValueError("Cuki Python Stage 2 produced a silent or non-finite IR.")

    monkeypatch.setattr(svc, "_compute_cuki_stage2_m", _boom_stage2)

    req = GenerationRequest(
        piezo_path=p_wav,
        mic_path=m_wav,
        output_dir=tmp_path / "out_partial",
        selected_variants=["cuki_py_std", "cuki_py_m", "cuki_py_bld"],
    )
    res = run_generation_job(req)
    outcomes = {o.spec.id: o for o in res.outcomes}
    assert outcomes["cuki_py_std"].status == "ok"
    assert outcomes["cuki_py_bld"].status == "ok"
    assert outcomes["cuki_py_m"].status == "error"
    assert "silent or non-finite" in outcomes["cuki_py_m"].message


def test_low_headroom_pcm16_warning_deduplicated(tmp_path, monkeypatch):
    import acoustic_ir.service as svc
    from acoustic_ir.models import Diagnostic

    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    rng = np.random.default_rng(123)
    p = p + rng.normal(0, 0.02, len(p))
    m = m + rng.normal(0, 0.04, len(m))
    p_wav, m_wav = tmp_path / "guitar.wav", tmp_path / "mic.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")

    orig_norm = svc.normalize_ir

    def _always_low_headroom(ir, mode, p_ref=None, bit_depth="PCM_24"):
        out, _ = orig_norm(ir, mode, p_ref=p_ref, bit_depth=bit_depth)
        return out, [Diagnostic("warning", "low_headroom_pcm16", {"peak_dbfs": -24.0})]

    monkeypatch.setattr(svc, "normalize_ir", _always_low_headroom)

    req = GenerationRequest(
        piezo_path=p_wav,
        mic_path=m_wav,
        output_dir=tmp_path / "out_dedup",
        selected_variants=["merged", "vic_orig"],
        bit_depth="PCM_16",
        normalization="unity_rms",
    )
    res = run_generation_job(req)
    low_warnings = [w for w in res.preflight.warnings if w.code == "low_headroom_pcm16"]
    assert len(low_warnings) == 1


def test_cli_rejects_non_positive_numeric_flags(tmp_path):
    from acoustic_ir.cli import main as cli_main

    p_wav = tmp_path / "p.wav"
    m_wav = tmp_path / "m.wav"
    assert cli_main([str(p_wav), str(m_wav), "--sample-rate", "0"]) == 1
    assert cli_main([str(p_wav), str(m_wav), "--ir-length", "0"]) == 1
    assert cli_main([str(p_wav), str(m_wav), "--smoothing", "-0.5"]) == 1
