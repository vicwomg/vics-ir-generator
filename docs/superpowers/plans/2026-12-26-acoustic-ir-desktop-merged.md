# Acoustic IR Generator Desktop Merged Edition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline, bilingual (`en` default / `zh` toggle) Python desktop tool and headless CLI (`acoustic_ir/`) on branch `GEQ-combination` that generates a new two-stage `Merged` acoustic guitar IR plus 8 pure-Python legacy comparison variants (Vic, Cuki Python, Cuki Octave), with preflight validation, loudness-aligned metrics/plots, live equal-loudness A/B auditioning, and hardware-safe WAV export.

**Architecture:** Place all new code in a flat, strictly layered `acoustic_ir/` package with zero edits to frozen root scripts (`vics_ir_generator.py`, `cuki_ir_core.py`, `api.py`, `redirect_server.py`), `static/`, or `tests/*.mjs`. Core DSP (`dsp_*.py`), I/O (`io.py`), analysis (`analysis.py`), and orchestration (`service.py`) are pure Python/NumPy/SciPy modules that never import `tkinter`, `matplotlib.pyplot`, `sounddevice`, or `api.py`; `audition.py` lazy-imports `sounddevice` with WAV fallback, and `gui.py` isolates `tkinter` + `FigureCanvasTkAgg` on the main thread while running jobs on a background `threading.Thread` via `queue.Queue`.

**Tech Stack:** Python `>=3.10`, `uv` + `hatchling`, `numpy>=2.2.3`, `scipy>=1.15.1`, `soundfile>=0.13.1`, `matplotlib>=3.10.0` (pure OO `Figure` + `TkAgg`), `sounddevice>=0.5.0`, `tkinter` (stdlib), `pytest>=8.0.0` (dev dependency group).

**Spec:** [docs/designs/acoustic_ir_desktop_merged.md](../../designs/acoustic_ir_desktop_merged.md) (augmented with pinned upstream reference `kienphanhuy/Cuki-IR-generator@1dc88a7dc1fbc6c73ac657379a748a6f7bf6a2a3` and EGM Stage 5–8 DSP/safety corrections recorded below).

## Global Constraints

- **Target Git Branch:** All commits live on `GEQ-combination` branched from `origin/GEQ-combination` (`git checkout -B GEQ-combination origin/GEQ-combination`).
- **Frozen Files (Zero Diff):** Never modify `vics_ir_generator.py`, `cuki_ir_core.py`, `api.py`, `redirect_server.py`, `static/dsp.js`, `static/worker.js`, `static/index.html`, `tests/dsp.test.mjs`, `tests/generate-client.mjs`, `tests/generate-cuki-client.mjs`, `tests/generate-comparison-data.mjs`, or `tests/parity-report.mjs`.
- **Headless Isolation:** Importing or running `acoustic_ir.models`, `registry`, `dsp_*`, `io`, `analysis`, `audition`, `service`, or `cli` must never import `tkinter`, `matplotlib.pyplot`, or `api`, and must pass under `DISPLAY=`.
- **Zero GNU Octave Dependency:** All 4 Octave variants (`octave_geq`, `octave_mph`, `octave_itp`, `octave_jf45`) are pure NumPy/SciPy ports of `kienphanhuy/Cuki-IR-generator/Cuki_IR_gen1t.m` at commit `1dc88a7dc1fbc6c73ac657379a748a6f7bf6a2a3`.
- **Hardware-Safe WAV Export:** Explicit `format="WAV"` and `subtype` in `{"PCM_16", "PCM_24", "FLOAT"}` (default `"PCM_24"`, `ir_length=2048`, `normalization="peak_095"`); mono 1-D finite samples with `max(abs(ir)) <= 1.0`; short ASCII filenames `<stem>_<token>_<rate>_<len>_<bits>[_uni].wav` using exact rate tokens (`44k1`, `48k`, `96k`, `192k`).
- **Domain/UI Separation:** Core domain modules (`models.py`, `registry.py`, `io.py`, `service.py`) emit plain domain IDs and diagnostic codes; UI strings, bilingual `en`/`zh` labels, default checkbox states (4 flagship defaults: `merged`, `vic_orig`, `cuki_py_m`, `octave_mph`; all 9 selectable), and gear presets live exclusively in `i18n.py` and `gui.py`.
- **Fair Runtime Evaluation:** In `service.py`, all variants fit on the same full recording `[:Nb]` and are evaluated on the same active signal (eliminating asymmetric out-of-sample vs. in-sample winner bias and quiet-outro failure); true out-of-sample hold-out validation (`< 1.0 dB` RMSE across `512/1024/2048/4096`) is enforced in `tests/python/test_dsp_merged.py`.
- **Pinned Memory & Safety Bounds:** Reject files > 600 s before full decode (`sf.info`); `.copy()` channel 0 immediately when loading multi-channel WAVs; accumulate Stage 1 Welch spectra frame-by-frame; downsample audition buffers `> 48 kHz` to `48 kHz`; never pass `shell=True` to `subprocess`.
- **Backward Compatibility Gate:** `node --test tests/dsp.test.mjs`, `uv run vics-ir-generator --help`, and `uv build` must all pass cleanly.

## Review Focus

1. **Inverted preamp polarity (180° phase flip) between pickup and mic:** `gcc_phat_lag` locates the true delay via `argmax(abs(corr))` instead of locking onto a sidelobe, and `Merged` achieves `< 1.0 dB` hold-out RMSE (pinned in Tasks 2 & 3).
2. **Purely CJK/non-ASCII filenames (`木吉他拾音器.wav`) or Windows reserved stems (`CON.wav`):** `sanitize_stem` produces a non-empty hardware-safe ASCII stem (`"guitar"` / `"ir_CON"`) and writes valid WAV outputs without empty names or OS path errors (pinned in Task 6).
3. **Quiet (`-30 dBFS`) recordings and malformed 32-bit float DAW exports (`NaN`/`Inf` or all-zero silence):** Quiet valid audio produces a scale-invariant `Merged` IR (`< 1.0 dB` RMSE), while `NaN`/`Inf` or all-zero tracks are blocked cleanly in preflight with explicit error codes instead of divide-by-zero crashes (pinned in Tasks 3 & 6).
4. **High sample-rate (`96 kHz` / `192 kHz`) `Keep Original` audio with short `512`-tap IRs:** Stage 2 suppresses low-frequency integral windup (`fm < 1.5 / (ir_length / fs)`), `prepare_audition_buffers` downsamples audition playback to `48 kHz`, and any `(b, a)` IIR blowup in faithful legacy/Octave variants is isolated to `status="error"` on that variant only (pinned in Tasks 3 & 8).
5. **All-skipped runs (e.g., only `octave_jf45` selected on a 20 s take) and re-loading `AuditionPlayer` during active playback:** `run_generation_job` completes cleanly with `recommended_variant_id=None` while preserving `pickup`/`mic` audition tracks, and `AuditionPlayer.load()` stops the stream cleanly before swapping immutable snapshots without deadlock (pinned in Task 8).

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml` (Modify), `uv.lock` (Modify) | Add `sounddevice>=0.5.0`, `dev` group (`pytest>=8.0.0`), `acoustic-ir-gui` / `acoustic-ir-cli` scripts, explicit hatchling wheel config preserving `acoustic_ir`, root `.py` files, and `static/`. |
| `acoustic_ir/__init__.py` | Package version and top-level exports (`GenerationRequest`, `GenerationResult`, `run_generation_job`). |
| `acoustic_ir/models.py` | Pure domain dataclasses (`AudioTrack`, `Diagnostic`, `PreflightReport`, `VariantSpec`, `GenerationRequest`, `VariantMetrics`, `VariantDiagnostics`, `VariantOutcome`, `AuditionBuffers`, `GenerationResult`). |
| `acoustic_ir/registry.py` | Declarative 9-variant metadata table and `min_required_samples(spec, fs)`. |
| `acoustic_ir/dsp_filters.py` | Shared pure-NumPy/SciPy DSP primitives (ISO 1/3-oct bands, SOS bank, pinned `Cuki_IR_gen1t.m` peaking EQ coeffs, half-Blackman window, polarity-safe `gcc_phat_lag`, $O(N)$ one-sided log smoothing, zero-padded cepstral minimum phase). |
| `acoustic_ir/dsp_merged.py` | Two-stage `Merged` IR algorithm with clipped-frame exclusion, scale-invariant band-regularized Welch Stage 1, and actual-ratio finite-FIR closed-loop Stage 2 with LF anti-windup and no-regression guard. |
| `acoustic_ir/dsp_legacy.py` | Pure in-memory faithful ports of `vics_ir_generator.py` (`vic_orig`) and `cuki_ir_core.py` (`cuki_py_std`, `cuki_py_m`, `cuki_py_bld` sharing `IR2`). |
| `acoustic_ir/dsp_octave.py` | Pure-Python ports of `Cuki_IR_gen1t.m@1dc88a7d` (`octave_bp_synth`, odd-length-safe `octave_oct_spectrum2`, `octave_geq` shared `IRGEQ`, `octave_mph`, `octave_itp`, `octave_jf45`). |
| `acoustic_ir/io.py` | WAV loading (`sf.info` cap, ch0 `.copy()`, preflight validation, `resample_poly` guard), IR normalization (`peak_095`, `unity_rms`), filename/dir sanitization, WAV/JSON/preview export. |
| `acoustic_ir/analysis.py` | Precomputed `ReferenceAnalysis`, per-variant loudness-aligned metrics (`70 Hz–16 kHz`), and pure OO dual-panel `matplotlib.figure.Figure` builder. |
| `acoustic_ir/audition.py` | Highest-energy 10–12 s clip extraction, `>48 kHz` downsampling, cross-correlation alignment, `-16 dBFS` loudness matching, and thread-safe lazy-`sounddevice` `AuditionPlayer` with 5 ms crossfade. |
| `acoustic_ir/service.py` | Batch job orchestrator (`run_generation_job`): preflight, variant-boundary cancellation/progress, per-variant fault isolation, metrics, audition buffers, and artifact export. |
| `acoustic_ir/cli.py` | Headless `argparse` CLI (`acoustic-ir-cli`). |
| `acoustic_ir/i18n.py` | Flat `STRINGS = {"en": ..., "zh": ...}` UI translation dictionary with 100% key parity. |
| `acoustic_ir/gui.py` | Isolated `tkinter` + `FigureCanvasTkAgg` desktop UI (bilingual toggle, `ttk.Notebook` Basic/Advanced, UI-only presets, 4 flagship defaults, background worker + `queue.Queue`, safe folder opener, clean shutdown). |
| `README.md` (Modify) | Add `Local Desktop Merged Tool (GEQ-combination)` usage section. |
| `tests/python/*` | Headless pytest suite (`conftest.py` + 7 focused test modules). |

---

### Task 1: Branch Setup, Packaging, Domain Models & Variant Registry

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Create: `acoustic_ir/__init__.py`
- Create: `acoustic_ir/models.py`
- Create: `acoustic_ir/registry.py`
- Create: `tests/python/conftest.py`
- Test: `tests/python/test_models_and_registry.py`

**Interfaces:**
- Consumes: Existing `pyproject.toml` scripts/dependencies.
- Produces:
  - `acoustic_ir.models`:
    - `AudioTrack(samples: np.ndarray, sample_rate: int, orig_sample_rate: int, orig_channels: int, duration_sec: float, peak_dbfs: float, clipped_samples: int)`
    - `Diagnostic(level: Literal["warning", "error"], code: str, params: dict[str, Any] = field(default_factory=dict))`
    - `PreflightReport(ok: bool, warnings: list[Diagnostic], errors: list[Diagnostic], estimated_lag_samples: int = 0, correlation_score: float = 0.0, polarity_sign: int = 1)`
    - `VariantSpec(id: str, group: str, filename_token: str, uses_smoothing: bool, min_duration_sec: float)`
    - `GenerationRequest(piezo_path: Path, mic_path: Path, output_dir: Path | None, selected_variants: list[str], ir_length: int = 2048, target_sample_rate: int | None = None, bit_depth: Literal["PCM_16", "PCM_24", "FLOAT"] = "PCM_24", smoothing: float = 1/3, normalization: Literal["peak_095", "unity_rms"] = "peak_095", export_previews: bool = False)`
    - `VariantMetrics(rmse_guitar_db: float, max_dev_guitar_db: float, raw_gain_offset_db: float)`
    - `VariantDiagnostics(elapsed_sec: float, active_frames: int = 0, clamped_bands: int = 0, extra: dict[str, Any] = field(default_factory=dict))`
    - `VariantOutcome(spec: VariantSpec, status: Literal["ok", "skipped", "error"], ir_raw: np.ndarray | None = None, ir_exported: np.ndarray | None = None, exported_path: Path | None = None, metrics: VariantMetrics | None = None, welch_db: np.ndarray | None = None, diagnostics: VariantDiagnostics | None = None, message: str = "")`
    - `AuditionBuffers(sample_rate: int, clip_start_sec: float, clip_duration_sec: float, tracks: dict[str, np.ndarray])`
    - `GenerationResult(request: GenerationRequest, preflight: PreflightReport, sample_rate: int = 0, outcomes: list[VariantOutcome] = field(default_factory=list), recommended_variant_id: str | None = None, output_dir: Path | None = None, ref_welch_freqs: np.ndarray | None = None, ref_mic_welch_db: np.ndarray | None = None, audition: AuditionBuffers | None = None, cancelled: bool = False)`
  - `acoustic_ir.registry`: `VARIANTS: tuple[VariantSpec, ...]`, `VARIANT_IDS: tuple[str, ...]`, `get_variant_spec(variant_id: str) -> VariantSpec`, `list_variants_by_group() -> dict[str, list[VariantSpec]]`, `min_required_samples(spec: VariantSpec, fs: int) -> int`.
  - `tests/python/conftest.py`: deterministic `make_synth_guitar_pair(fs=48000, duration_sec=60.0, lag_samples=28, add_bumps=False, polarity=1, gain=1.0, seed=42)` helper returning `(piezo, mic, true_ir, fs)` with known acoustic body resonances (`110 Hz`, `230 Hz`, `520 Hz`, `-6 dB` shelf above `5 kHz`), strummed harmonics, silence gaps, and optional knocks.

- [ ] **Step 1: Checkout `GEQ-combination` and update `pyproject.toml`**

Checkout branch:
```bash
git checkout -B GEQ-combination origin/GEQ-combination
```
Update `pyproject.toml`:
- Add `"sounddevice>=0.5.0"` to `[project.dependencies]`.
- Add `[dependency-groups]` with `dev = ["pytest>=8.0.0"]`.
- Keep existing `[project.scripts]` (`vics-ir-generator`, `vics-ir-generator-web-dev`) and add:
  - `acoustic-ir-gui = "acoustic_ir.gui:main"`
  - `acoustic-ir-cli = "acoustic_ir.cli:main"`
- Add `[tool.hatch.build.targets.wheel]` using `only-include = ["acoustic_ir", "vics_ir_generator.py", "cuki_ir_core.py", "api.py", "redirect_server.py", "static"]` so `uv build` preserves both the new package and legacy/web surfaces.
- Add `[tool.pytest.ini_options]` with `pythonpath = [".", "tests/python"]` so test modules can import `from conftest import make_synth_guitar_pair` cleanly without modifying the frozen `tests/` root.
- Run `uv sync --dev`.

- [ ] **Step 2: Write the failing test in `tests/python/test_models_and_registry.py` and fixtures in `tests/python/conftest.py`**

```python
import sys
from pathlib import Path
import pytest
from acoustic_ir.models import GenerationRequest, VariantSpec
from acoustic_ir.registry import (
    VARIANT_IDS,
    get_variant_spec,
    list_variants_by_group,
    min_required_samples,
)

def test_registry_contains_all_nine_variants_in_expected_groups():
    assert VARIANT_IDS == (
        "merged",
        "vic_orig",
        "cuki_py_std",
        "cuki_py_m",
        "cuki_py_bld",
        "octave_geq",
        "octave_mph",
        "octave_itp",
        "octave_jf45",
    )
    grouped = list_variants_by_group()
    assert list(grouped.keys()) == ["recommended", "repo_baselines", "octave_pure_py"]
    assert get_variant_spec("merged").uses_smoothing is True
    assert get_variant_spec("vic_orig").uses_smoothing is True
    assert get_variant_spec("octave_geq").uses_smoothing is False

def test_min_required_samples_scales_for_jf45():
    jf45 = get_variant_spec("octave_jf45")
    assert min_required_samples(jf45, 44100) == 17 * 131072
    assert min_required_samples(jf45, 48000) == 17 * 131072
    assert min_required_samples(get_variant_spec("cuki_py_std"), 48000) == 20 * 48000
    assert min_required_samples(get_variant_spec("merged"), 48000) == 4 * 48000

def test_models_and_registry_stay_headless_and_ui_free():
    spec = get_variant_spec("merged")
    assert not hasattr(spec, "i18n_name_key")
    assert "tkinter" not in sys.modules
    assert "matplotlib.pyplot" not in sys.modules

def test_generation_request_defaults():
    req = GenerationRequest(piezo_path=Path("p.wav"), mic_path=Path("m.wav"), output_dir=None, selected_variants=["merged"])
    assert req.ir_length == 2048
    assert req.bit_depth == "PCM_24"
    assert req.normalization == "peak_095"
    assert req.target_sample_rate is None
    assert pytest.approx(req.smoothing, rel=1e-6) == 1 / 3
```

Create `tests/python/conftest.py` with `make_synth_guitar_pair(fs=48000, duration_sec=60.0, lag_samples=28, add_bumps=False, polarity=1, gain=1.0, seed=42)` using a fixed-seed multi-chord strummed harmonic synthesizer (with 0.5 s silence gaps every 8 s), a deterministic 2048-tap minimum-phase guitar-body target IR (resonances at `110 Hz`, `230 Hz`, `520 Hz`, HF shelf `-6 dB` above `5 kHz`), exact causal convolution + `lag_samples` shift + optional `polarity` flip + optional impulsive knocks (`+12 dB` mic-only spikes in 2 frames), plus a pytest fixture `write_wav_pair(tmp_path)` helper.

- [ ] **Step 3: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_models_and_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir'`

- [ ] **Step 4: Implement `acoustic_ir/__init__.py`, `acoustic_ir/models.py`, and `acoustic_ir/registry.py`**

- `acoustic_ir/models.py`: Define the dataclasses in **Interfaces** above with strict `Literal` / `Path` / `np.ndarray` annotations. Keep zero UI/i18n fields.
- `acoustic_ir/registry.py`: Register the 9 `VariantSpec` entries with exact filename tokens (`Merged`, `VicOrig`, `CukiPy_Std`, `CukiPy_M`, `CukiPy_StdBld`, `Octave_GEQ`, `Octave_MPh`, `Octave_itp`, `Octave_JF45`), groups (`recommended`, `repo_baselines`, `octave_pure_py`), `uses_smoothing`, and `min_duration_sec` (`4.0`, `2.0`, `20.0`, `20.0`, `20.0`, `20.0`, `20.0`, `20.0`, `51.0`). In `min_required_samples(spec, fs)`: return `17 * 131072` for `"octave_jf45"` and `int(math.ceil(spec.min_duration_sec * fs))` otherwise.
- `acoustic_ir/__init__.py`: Export `__version__ = "0.2.0"` and `GenerationRequest`, `GenerationResult` (add `run_generation_job` re-export in Task 8).

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_models_and_registry.py -v`
Expected: PASS (4 passed)

```bash
git add pyproject.toml uv.lock acoustic_ir/__init__.py acoustic_ir/models.py acoustic_ir/registry.py tests/python/conftest.py tests/python/test_models_and_registry.py
git commit -m "feat: scaffold acoustic_ir package, domain models, and variant registry"
```

---

### Task 2: Shared DSP Primitives (`acoustic_ir/dsp_filters.py`)

**Files:**
- Create: `acoustic_ir/dsp_filters.py`
- Test: `tests/python/test_dsp_filters.py`

**Interfaces:**
- Consumes: `numpy`, `scipy.signal`
- Produces:
  - `iso_third_octave_bands(fs: int, max_band_index: int = 44) -> tuple[np.ndarray, np.ndarray, np.ndarray]` — returns `(fm, f1, f2)` with `G = 10**(3/10)`, `fm = 1000 * G**((x - 30)/3)` for `x = 1..max_band_index`, filtered strictly to `(f2 >= 20.0) & (f2 < 0.99 * (fs / 2))`.
  - `sos_bandpass_bank(f1: np.ndarray, f2: np.ndarray, fs: int, order: int = 2) -> list[np.ndarray]` — `signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")`.
  - `peaking_eq_octave_coeffs(fc: float, gain_db: float, q: float, fs: int) -> tuple[np.ndarray, np.ndarray]` — exact `Cuki_IR_gen1t.m@1dc88a7d` L895–L911 formula (see Step 3).
  - `half_blackman_window(n: int) -> np.ndarray` — second half of length-`2*n` Blackman window matching `vics_ir_generator.py` / `cuki_ir_core.py`.
  - `gcc_phat_lag(ref: np.ndarray, target: np.ndarray, fs: int, max_lag_sec: float = 0.05) -> tuple[int, float, int]` — returns `(lag_samples, corr_score, polarity_sign)` using `np.argmax(np.abs(corr))` so 180° inverted polarity still resolves the true lag; positive `lag_samples` means `target` is delayed relative to `ref`.
  - `smooth_log_magnitude_onesided(mag: np.ndarray, fraction: float) -> np.ndarray` — $O(N)$ prefix-sum fractional-octave log-magnitude smoothing strictly over one-sided positive bins `1..len(mag)-1` (leaving DC `mag[0]` unchanged).
  - `cepstral_minimum_phase(signal_or_mag: np.ndarray, n_cep: int | None = None, is_magnitude: bool = False) -> np.ndarray` — supports 4x–8x zero-padded or unpadded real-cepstrum minimum-phase synthesis from either a time-domain impulse or a one-sided positive magnitude spectrum (`rfft` length `n_cep // 2 + 1`).

- [ ] **Step 1: Write the failing test in `tests/python/test_dsp_filters.py`**

```python
import numpy as np
from scipy import signal
from acoustic_ir.dsp_filters import (
    cepstral_minimum_phase,
    gcc_phat_lag,
    half_blackman_window,
    iso_third_octave_bands,
    peaking_eq_octave_coeffs,
    smooth_log_magnitude_onesided,
    sos_bandpass_bank,
)

def test_iso_bands_cover_20khz_at_48k_and_stay_below_nyquist():
    fm, f1, f2 = iso_third_octave_bands(48000)
    assert np.all(f2 >= 20.0)
    assert np.all(f2 < 0.99 * 24000)
    assert fm[-1] > 18000.0  # includes 20 kHz band at 48 kHz
    bank = sos_bandpass_bank(f1, f2, 48000)
    assert len(bank) == len(fm)
    # SOS remains finite at 192 kHz low band
    fm192, f1_192, f2_192 = iso_third_octave_bands(192000)
    sos_low = sos_bandpass_bank(f1_192[:1], f2_192[:1], 192000)[0]
    imp = np.zeros(4096); imp[0] = 1.0
    assert np.all(np.isfinite(signal.sosfilt(sos_low, imp)))

def test_peaking_eq_matches_gain_at_center_and_unity_at_dc_nyquist():
    for gain_db in (-9.0, 0.0, 6.0):
        b, a = peaking_eq_octave_coeffs(1000.0, gain_db, 4.0, 48000)
        _, h = signal.freqz(b, a, worN=[10.0, 1000.0, 23990.0], fs=48000)
        db = 20 * np.log10(np.abs(h))
        assert np.isclose(db[1], gain_db, atol=0.15)
        assert np.isclose(db[0], 0.0, atol=0.15)

def test_gcc_phat_handles_normal_and_inverted_polarity():
    rng = np.random.default_rng(7)
    ref = rng.standard_normal(48000)
    target = np.roll(ref, 37)
    lag, score, sign = gcc_phat_lag(ref, target, 48000)
    assert lag == 37 and score > 0.5 and sign == 1
    # Review Focus #1: 180-degree inverted polarity
    lag_inv, score_inv, sign_inv = gcc_phat_lag(ref, -target, 48000)
    assert lag_inv == 37 and score_inv > 0.5 and sign_inv == -1

def test_onesided_smoothing_and_minphase_front_loads_energy():
    mag = np.ones(4097)
    mag[500] = 10.0
    sm = smooth_log_magnitude_onesided(mag, 1 / 3)
    assert sm.shape == mag.shape and sm[0] == 1.0 and sm[500] < 3.0
    ir = cepstral_minimum_phase(sm, n_cep=8192, is_magnitude=True)[:2048]
    assert np.all(np.isfinite(ir))
    assert np.argmax(np.abs(ir)) < 16  # minimum-phase energy near sample 0
    assert len(half_blackman_window(2048)) == 2048
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_dsp_filters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.dsp_filters'`

- [ ] **Step 3: Implement `acoustic_ir/dsp_filters.py`**

Implement each function from **Interfaces**. Exact pinned formula for `peaking_eq_octave_coeffs` (`Cuki_IR_gen1t.m@1dc88a7d` L895–L911):
```python
def peaking_eq_octave_coeffs(fc: float, gain_db: float, q: float, fs: int) -> tuple[np.ndarray, np.ndarray]:
    g = 10.0 ** (gain_db / 20.0)
    t0 = 2.0 * np.pi * fc / fs
    beta = t0 / (2.0 * q) if g >= 1.0 else t0 / (2.0 * g * q)
    a2 = -0.5 * (1.0 - beta) / (1.0 + beta)
    a1 = (0.5 - a2) * np.cos(t0)
    b0 = (g - 1.0) * (0.25 + 0.5 * a2) + 0.5
    b1 = -a1
    b2 = -(g - 1.0) * (0.25 + 0.5 * a2) - a2
    return 2.0 * np.array([b0, b1, b2], dtype=np.float64), np.array([1.0, -2.0 * a1, -2.0 * a2], dtype=np.float64)
```
For `gcc_phat_lag`: use FFT cross-correlation over up to 10 s of the most active middle segment (`rfft`/`irfft` with PHAT weighting `X / (abs(X) + 1e-12)`), restrict search to `±int(max_lag_sec * fs)`, locate `idx = argmax(abs(cc))`, derive `polarity_sign = 1 if cc[idx] >= 0 else -1`, and compute `corr_score` as the normalized Pearson correlation magnitude between the lag-aligned segments (in `[0, 1]`).
For `smooth_log_magnitude_onesided`: if `fraction <= 0`, return `mag.copy()`; otherwise compute prefix sums of `np.log(np.maximum(mag, 1e-12))` and average `[max(1, floor(i * 2**(-fraction/2))), min(n - 1, ceil(i * 2**(fraction/2)))]` for each `i >= 1`, then `np.exp`.
For `cepstral_minimum_phase`: when `is_magnitude=True`, mirror `mag` (`np.concatenate([mag, mag[-2:0:-1]])`) to length `n_cep = 2 * (len(mag) - 1)`, take `ifft(log(full_mag + 1e-10)).real`, apply causal window (`w[0]=1, w[1:n//2]=2, w[n//2]=1, w[n//2+1:]=0`), return `ifft(exp(fft(cep * w))).real`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_dsp_filters.py -v`
Expected: PASS (4 passed)

```bash
git add acoustic_ir/dsp_filters.py tests/python/test_dsp_filters.py
git commit -m "feat: add shared DSP filter, alignment, smoothing, and cepstral primitives"
```

---

### Task 3: New Merged Two-Stage DSP Pipeline (`acoustic_ir/dsp_merged.py`)

**Files:**
- Create: `acoustic_ir/dsp_merged.py`
- Test: `tests/python/test_dsp_merged.py`

**Interfaces:**
- Consumes: `acoustic_ir.models.VariantDiagnostics`; `acoustic_ir.dsp_filters` (`iso_third_octave_bands`, `sos_bandpass_bank`, `peaking_eq_octave_coeffs`, `gcc_phat_lag`, `smooth_log_magnitude_onesided`, `cepstral_minimum_phase`).
- Produces:
  - `compute_merged_ir(piezo: np.ndarray, mic: np.ndarray, fs: int, ir_length: int = 2048, smoothing: float = 1 / 3) -> tuple[np.ndarray, VariantDiagnostics]`

- [ ] **Step 1: Write the failing test in `tests/python/test_dsp_merged.py`**

Write tests using `make_synth_guitar_pair` from `conftest.py` plus a local 1/3-octave loudness-aligned RMSE helper (matching `70 Hz–16 kHz` guitar band):
1. `test_merged_holdout_rmse_under_1db_across_all_ir_lengths`: For `ir_length in (512, 1024, 2048, 4096)` at `48000 Hz`, train `compute_merged_ir` on the first 48 s and evaluate on the unseen last 12 s; assert `rmse_db < 1.0`, `len(ir) == ir_length`, `np.all(np.isfinite(ir))`, peak index `< 32`, and last-5% tail decays cleanly (`abs(ir[-1]) < 1e-3`).
2. `test_merged_resists_bumps_and_beats_uncorrected_baseline`: With `add_bumps=True` on a 60 s pair, hold-out RMSE `< 1.0 dB`.
3. `test_merged_handles_inverted_polarity_and_quiet_minus_30dbfs` (**Review Focus #1 & #3**): With `polarity=-1` and `gain=10**(-30/20)` (`-30 dBFS`), hold-out RMSE remains `< 1.0 dB` (proving polarity safety and scale invariance of `λ`).
4. `test_merged_short_ir_96khz_no_lf_windup_and_band_boost_limits` (**Review Focus #4**): At `fs=96000, ir_length=512`, `compute_merged_ir` produces finite output with no sub-60 Hz / >18 kHz boost runaway and `diagnostics.extra["stage2_regressed"] is False`.

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_dsp_merged.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.dsp_merged'`

- [ ] **Step 3: Implement `compute_merged_ir` in `acoustic_ir/dsp_merged.py`**

Implement the exact two-stage algorithm with all pinned fixes:
1. **Preprocess & Align**: Remove DC mean from copies of `piezo` and `mic`, then scale both by the same constant `1.0 / (rms(piezo) + 1e-12)` so `S_pp` is gain-invariant while preserving the exact `mic / piezo` transfer ratio. Run `lag, corr_score, _ = gcc_phat_lag(p, m, fs, max_lag_sec=0.05)`. If `corr_score >= 0.15` and `lag != 0`, trim-align `(p, m)` (`m = m[lag:], p = p[:-lag]` for `lag > 0`; symmetric for `lag < 0`). Pass this aligned `(p, m)` pair to **both** Stage 1 and Stage 2.
2. **Stage 1 (Incremental Clipped-Safe Band-Regularized Welch + One-Sided Smooth + Zero-Padded Min-Phase)**:
   - `nfft = max(8192, 4 * ir_length)`, `hop = nfft // 2`, Hann window.
   - Pass 1 (lightweight per-frame RMS & peak scan, no 2D FFT matrix): find active frames where both tracks satisfy `rms >= 0.1 * P90(rms)` AND neither frame is clipped (`max(|frame_orig|) < 0.999`); if `< 4` frames survive, relax clipping check, then fall back to all non-zero frames.
   - Pass 2 (incremental accumulation): accumulate `S_pp` and `S_mm` as the mean of `|rfft(frame * win)|**2` over selected frames.
   - Compute 1/3-octave band mean powers of `S_pp` over `70 Hz – 16 kHz` (eliminating linear FFT bin skew toward 12–16 kHz), set `lam = 0.5 * P10(band_pp) + 1e-12 * max(S_pp)`, and compute `mag = np.sqrt(S_mm / (S_pp + lam))`.
   - Apply `smooth_log_magnitude_onesided(mag, smoothing)` -> `cepstral_minimum_phase(mag, n_cep=nfft, is_magnitude=True)[:ir_length]`, apply 10% linear tail fade, peak-normalize to `0.95` -> `ir_stage1`.
3. **Stage 2 (Fixed 1/3-Octave `Q=4` Closed-Loop Actual-FIR Cascaded Peaking EQ)**:
   - Causal convolution `proc = signal.oaconvolve(p, ir_stage1, mode="full")[:len(p)]`.
   - `fm, f1, f2 = iso_third_octave_bands(fs, max_band_index=44)` and `sos_bank = sos_bandpass_bank(f1, f2, fs)`.
   - Filter continuous `m` and `proc` once per band via `signal.sosfilt`; slice into 1-second frames; compute broadband active mask (`rms >= 0.1 * P90`) combined with per-band SNR mask (`band_power >= 4.0 * P10(band_power)` in active frames, falling back to broadband active frames if `< 3` frames or `0.0 dB` if silent); take median dB diff `g0[k] = median(10*log10(P_mic + 1e-12) - 10*log10(P_proc + 1e-12))`.
   - Zero-center `g0` by subtracting mean over `80 Hz <= fm <= 12000 Hz`; clamp to `[-24.0, +24.0]`; enforce `g0[k] = min(g0[k], 0.0)` for `fm[k] < 60.0` or `fm[k] > 18000.0`; record `clamped_bands`.
   - Compute `guitar_mask = (fm >= 70.0) & (fm <= 16000.0)` and short-IR LF anti-windup mask `active_eq_mask = fm >= (1.5 / (ir_length / fs))` (zeroing `g0` and `dgain` updates on physically unresolvable sub-period bands).
   - Precompute `_, h_stage1 = signal.freqz(ir_stage1, [1.0], worN=fm, fs=fs)` and `fade_len = max(16, int(ir_length * 0.05))`. Initialize `dgain = np.zeros_like(g0)`, `best_ir = ir_stage1.copy()`, `best_err = float(np.sqrt(np.mean(g0[guitar_mask & active_eq_mask] ** 2)))` (if any active guitar bands exist).
   - Run 5 damped iterations: apply cascaded `peaking_eq_octave_coeffs(fm[k], clamped_gain[k], 4.0, fs)` via `lfilter` to `ir_stage1` -> `ir_cand`, apply 5% linear tail fade to `ir_cand`, evaluate actual finite-FIR ratio `gain_actual = 20 * log10((|freqz(ir_cand, worN=fm)| + 1e-12) / (|h_stage1| + 1e-12))` (centered identically over `80..12000 Hz`), compute guitar-band residual `err = rms((gain_actual - g0)[guitar_mask & active_eq_mask])`, update `best_ir` only when `err < best_err` (no-regression guarantee), and update `dgain[active_eq_mask] -= 0.5 * (gain_actual - g0)[active_eq_mask]`.
   - Return `(best_ir / (max(abs(best_ir)) + 1e-12) * 0.95, VariantDiagnostics(...))`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_dsp_merged.py -v`
Expected: PASS (4 passed)

```bash
git add acoustic_ir/dsp_merged.py tests/python/test_dsp_merged.py
git commit -m "feat: implement two-stage Merged acoustic IR DSP pipeline"
```

---

### Task 4: Faithful Legacy Baselines — Vic Original & Cuki Python (`acoustic_ir/dsp_legacy.py`)

**Files:**
- Create: `acoustic_ir/dsp_legacy.py`
- Test: `tests/python/test_legacy_parity.py`

**Interfaces:**
- Consumes: `acoustic_ir.dsp_filters` (`half_blackman_window`, `cepstral_minimum_phase`), `numpy`, `scipy.signal`
- Produces:
  - `compute_vic_original_ir(piezo: np.ndarray, mic: np.ndarray, fs: int, ir_length: int = 2048, smoothing: float = 1 / 3) -> np.ndarray` — pure in-memory match to `vics_ir_generator.py` (including cascaded `IR1 = IR1 + (g - 1) * lfilter(B, A, IR1)` and `0.99` final scaling).
  - `compute_cuki_python_variants(piezo: np.ndarray, mic: np.ndarray, fs: int, ir_length: int, variant_ids: Sequence[str]) -> dict[str, np.ndarray]` — pure in-memory match to `cuki_ir_core.py` for any subset of `("cuki_py_std", "cuki_py_m", "cuki_py_bld")`, sharing Stage 1 `IR2` via a local variable and replacing slow Python `sum()`/`np.convolve` with `np.sum`/`signal.oaconvolve`. Raises `ValueError` when `len < 20 * fs` or `Nbmax <= 0`.

- [ ] **Step 1: Write the failing test in `tests/python/test_legacy_parity.py`**

```python
import numpy as np
import soundfile as sf
import pytest
import vics_ir_generator
import cuki_ir_core
from acoustic_ir.dsp_legacy import compute_cuki_python_variants, compute_vic_original_ir
from conftest import make_synth_guitar_pair

def test_vic_original_matches_frozen_script_within_1_lsb(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    p_wav, m_wav, ref_wav = tmp_path / "p.wav", tmp_path / "m.wav", tmp_path / "ref.wav"
    sf.write(p_wav, p, fs, subtype="FLOAT")
    sf.write(m_wav, m, fs, subtype="FLOAT")
    vics_ir_generator.generate_guitar_ir(str(p_wav), str(m_wav), str(ref_wav), ir_length=2048, smoothing=1/3, plot=False)
    ref_ir, _ = sf.read(ref_wav)
    got_ir = compute_vic_original_ir(p, m, fs, ir_length=2048, smoothing=1/3)
    assert np.max(np.abs(got_ir - ref_ir)) <= 2.0 / 32768.0  # <= 1-2 LSB of 16-bit PCM

def test_cuki_python_matches_frozen_script_within_1_lsb(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    p_wav, m_wav, out_dir = tmp_path / "p.wav", tmp_path / "m.wav", tmp_path / "cuki_out"
    sf.write(p_wav, p, fs, subtype="FLOAT")
    sf.write(m_wav, m, fs, subtype="FLOAT")
    cuki_ir_core.generate_irs(p_wav, m_wav, 2048, out_dir)
    got = compute_cuki_python_variants(p, m, fs, 2048, ["cuki_py_std", "cuki_py_m", "cuki_py_bld"])
    for key, suffix in [("cuki_py_std", "_Std"), ("cuki_py_m", "_M"), ("cuki_py_bld", "_Std_Bld")]:
        ref_ir, _ = sf.read(out_dir / f"IR_cuki_44k_2048{suffix}.wav")
        assert np.max(np.abs(got[key] - ref_ir)) <= 1e-5

def test_cuki_python_rejects_short_audio():
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=15.0)
    with pytest.raises(ValueError, match="20"):
        compute_cuki_python_variants(p, m, fs, 2048, ["cuki_py_std"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_legacy_parity.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.dsp_legacy'`

- [ ] **Step 3: Implement `acoustic_ir/dsp_legacy.py`**

Port `vics_ir_generator.py` L7–L218 and `cuki_ir_core.py` L11–L170 faithfully into pure in-memory functions (zero file writes, zero `matplotlib.pyplot`). Preserve the exact cascaded Stage 2 loop (`sfilt1 = signal.lfilter(B, A, IR1) * (g - 1); IR1 = IR1 + sfilt1`), exact `min(len(piezo), len(mic))` truncation, exact `10s..20s` / `min(10*fs, len//3)` slice bounds, and raise `ValueError` on non-finite outputs or insufficient length (`< 2s` for Vic, `< 20s` or `Nbmax <= 0` for Cuki Python).

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_legacy_parity.py -v`
Expected: PASS (3 passed)

```bash
git add acoustic_ir/dsp_legacy.py tests/python/test_legacy_parity.py
git commit -m "feat: add pure in-memory Vic and Cuki Python legacy baselines"
```

---

### Task 5: Pure-Python Cuki Octave Variants (`acoustic_ir/dsp_octave.py`)

**Files:**
- Create: `acoustic_ir/dsp_octave.py`
- Test: `tests/python/test_octave_variants.py`

**Interfaces:**
- Consumes: `acoustic_ir.dsp_filters` (`peaking_eq_octave_coeffs`, `half_blackman_window`), `numpy`, `scipy.signal`
- Produces:
  - `octave_bp_synth(order: int, fcenter: float, bw: float, fs: int) -> tuple[np.ndarray, np.ndarray]` — Neil Robertson bilinear Butterworth bandpass synthesis (`Cuki_IR_gen1t.m@1dc88a7d` L1710–L1745).
  - `octave_oct_spectrum2(s: np.ndarray, fs: int, weight_flag: int = 1) -> tuple[np.ndarray, np.ndarray]` — returns `(S_db, fm)` matching `Cuki_IR_gen1t.m@1dc88a7d` L1579–L1650 using `rfft`/`irfft` for `alphaA` so odd lengths never fail.
  - `compute_octave_variants(piezo: np.ndarray, mic: np.ndarray, fs: int, ir_length: int, variant_ids: Sequence[str]) -> dict[str, np.ndarray]` — computes any subset of `("octave_geq", "octave_mph", "octave_itp", "octave_jf45")`, sharing `IRGEQ` across `octave_geq`/`octave_mph`/`octave_itp`.

- [ ] **Step 1: Write the failing test in `tests/python/test_octave_variants.py`**

```python
import numpy as np
from scipy import signal
import pytest
from acoustic_ir.dsp_octave import compute_octave_variants, octave_bp_synth, octave_oct_spectrum2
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
    res = compute_octave_variants(p, m, fs, 2048, ["octave_geq", "octave_mph", "octave_itp", "octave_jf45"])
    for key in ("octave_geq", "octave_mph", "octave_itp", "octave_jf45"):
        ir = res[key]
        assert ir.shape == (2048,) and np.all(np.isfinite(ir))
        assert np.max(np.abs(ir)) <= 0.96
    # J.O. Smith minimum phase concentrates >70% energy in first 256 samples
    mph = res["octave_mph"]
    assert np.sum(mph[:256] ** 2) / np.sum(mph ** 2) > 0.70

def test_octave_jf45_raises_when_shorter_than_17_segments():
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=40.0)
    with pytest.raises(ValueError, match="JF45"):
        compute_octave_variants(p, m, fs, 2048, ["octave_jf45"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_octave_variants.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.dsp_octave'`

- [ ] **Step 3: Implement `acoustic_ir/dsp_octave.py`**

Implement faithful ports of `kienphanhuy/Cuki-IR-generator/Cuki_IR_gen1t.m@1dc88a7dc1fbc6c73ac657379a748a6f7bf6a2a3`:
- `octave_bp_synth`: exact Neil Robertson bilinear pole/zero synthesis (`L1710–L1745`), normalized to unity gain at `f0 = sqrt(f1 * f2)`.
- `octave_oct_spectrum2`: ISO bands `x=1..43`, exclude `f2 < 20 | f2 > fs/2`, apply A-weighting `alphaA` via `rfft`/`irfft` (handles odd `L`), filter with `octave_bp_synth(2, (f1+f2)/2, abs(f1-f2), fs)`, return `10*log10(mean(sfilt**2) + 1e-12)`.
- `IRGEQ` (`octave_geq`): requires `Nb >= 20 * fs` and `Nbmax = floor(Nb/fs) - 10 > 0`; 1-second chunks starting at `i = 2*fs + (n+1)*fs - 1` (`n=0..Nbmax-1`), outlier filter `< 2*std`, half-Blackman window, `10s..20s` slice `conv(..., 'same')` + `oct_spectrum2`, 3 iterations of cascaded `peaking_eq_octave_coeffs(cf[i], g0[i]+dgain[i], 4.0, fs)` with `freqz(IRX, [1.0], worN=cf, fs=fs)` (or nearest FFT bin guarded against empty/multi-bin match at `ir_length=512` so short lengths never crash) and `dgain -= (gainGEQ - g0) / 2`, peak-scaled to `0.95`.
- `octave_mph`: J.O. Smith `clipdb(s, -100)` + `fold(ifft(log(clipped)))` -> `real(ifft(exp(fft(folded))))`, peak-scaled to `0.95`.
- `octave_itp`: complex linear `np.interp` on `w = sort([-wi, 0, wi])` where `wi = (fs / 2 / 1e4) * np.logspace(1, 4, ir_length)`, back to `nuX1`, replace NaN with original `s`, `real(ifft(ifftshift(snew)))`, peak-scaled to `0.95`.
- `octave_jf45`: requires `Nb >= 17 * 131072` (raise `ValueError("Audio too short for Octave_JF45...")`); loop `n in range(3, 18, 2)` (`start=(n-1)*ss, finish=n*ss`, `ss=2**17`), check `smax = max(max(p_seg), max(m_seg))` (`<= 0.999` and `>= 0.178`), up to `count < 4` good segments (raise `ValueError("JF45: zero valid segments...")` if `count == 0`), Blackman window, replace `abs(pupfft) < 10**(-65/20) * max(abs(pupfft))` with `1.0` in both spectra, average `micfftnnz / pupfftnnz`, `real(ifft(...))[:ir_length]`, peak-scaled to `0.95`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_octave_variants.py -v`
Expected: PASS (4 passed)

```bash
git add acoustic_ir/dsp_octave.py tests/python/test_octave_variants.py
git commit -m "feat: add pure-Python Cuki Octave IR variants (GEQ, MPh, itp, JF45)"
```

---

### Task 6: Audio I/O, Preflight Validation, Normalization & Hardware-Safe Export (`acoustic_ir/io.py`)

**Files:**
- Create: `acoustic_ir/io.py`
- Test: `tests/python/test_io_and_export.py`

**Interfaces:**
- Consumes: `acoustic_ir.models` (`AudioTrack`, `Diagnostic`, `PreflightReport`, `GenerationRequest`, `GenerationResult`), `acoustic_ir.dsp_filters.gcc_phat_lag`, `soundfile`, `scipy.signal.resample_poly`.
- Produces:
  - `MAX_DURATION_SEC = 600.0`, `MAX_RESAMPLE_RATIO = 512`
  - `load_and_validate_pair(piezo_path: Path, mic_path: Path, target_sample_rate: int | None = None, max_duration_sec: float = MAX_DURATION_SEC) -> tuple[AudioTrack | None, AudioTrack | None, PreflightReport]`
  - `normalize_ir(ir: np.ndarray, mode: Literal["peak_095", "unity_rms"], p_ref: np.ndarray | None = None, bit_depth: str = "PCM_24") -> tuple[np.ndarray, list[Diagnostic]]`
  - `format_sample_rate_token(fs: int) -> str` (`44100 -> "44k1"`, `48000 -> "48k"`, `88200 -> "88k2"`, `96000 -> "96k"`, `192000 -> "192k"`, generic fallback)
  - `sanitize_stem(raw_stem: str, max_len: int = 16) -> str`
  - `format_ir_filename(stem: str, token: str, fs: int, ir_length: int, bit_depth: str, normalization: str) -> str`
  - `create_output_dir(base_dir: Path, timestamp: datetime | None = None) -> Path`
  - `write_wav_safe(path: Path, ir: np.ndarray, fs: int, subtype: Literal["PCM_16", "PCM_24", "FLOAT"], expected_length: int | None = None) -> None`
  - `export_run_artifacts(result: GenerationResult, request: GenerationRequest, figure: Any | None = None) -> Path`
  - `export_preview_wavs(audition: AuditionBuffers, output_dir: Path) -> Path`

- [ ] **Step 1: Write the failing test in `tests/python/test_io_and_export.py`**

```python
from datetime import datetime
import numpy as np
import soundfile as sf
import pytest
from acoustic_ir.io import (
    create_output_dir,
    format_ir_filename,
    format_sample_rate_token,
    load_and_validate_pair,
    normalize_ir,
    sanitize_stem,
    write_wav_safe,
)
from conftest import make_synth_guitar_pair

def test_preflight_blocks_nan_silence_and_mismatched_rate(tmp_path):
    # Review Focus #3: NaN & all-zero blocking
    p_nan = np.zeros(48000); p_nan[10] = np.nan
    m_ok = np.ones(48000) * 0.1
    sf.write(tmp_path / "nan.wav", p_nan, 48000, subtype="FLOAT")
    sf.write(tmp_path / "zero.wav", np.zeros(48000), 48000, subtype="PCM_24")
    sf.write(tmp_path / "ok48.wav", m_ok, 48000, subtype="PCM_24")
    sf.write(tmp_path / "ok44.wav", m_ok, 44100, subtype="PCM_24")

    _, _, rep_nan = load_and_validate_pair(tmp_path / "nan.wav", tmp_path / "ok48.wav")
    assert not rep_nan.ok and any(e.code == "non_finite_audio" for e in rep_nan.errors)
    _, _, rep_zero = load_and_validate_pair(tmp_path / "zero.wav", tmp_path / "ok48.wav")
    assert not rep_zero.ok and any(e.code == "silent_audio" for e in rep_zero.errors)
    _, _, rep_sr = load_and_validate_pair(tmp_path / "ok44.wav", tmp_path / "ok48.wav", target_sample_rate=None)
    assert not rep_sr.ok and any(e.code == "sample_rate_mismatch" for e in rep_sr.errors)

def test_stereo_extraction_warning_and_pre_resampling(tmp_path):
    p, m, _, _ = make_synth_guitar_pair(fs=44100, duration_sec=6.0)
    stereo_p = np.column_stack([p, np.zeros_like(p)])
    sf.write(tmp_path / "p_st.wav", stereo_p, 44100, subtype="PCM_24")
    sf.write(tmp_path / "m.wav", m, 44100, subtype="PCM_24")
    tp, tm, rep = load_and_validate_pair(tmp_path / "p_st.wav", tmp_path / "m.wav", target_sample_rate=48000)
    assert rep.ok and tp.sample_rate == 48000 and tm.sample_rate == 48000
    assert tp.samples.base is None  # copied, not holding channel 1 view
    assert any(w.code == "multichannel_extracted" for w in rep.warnings)

def test_coprime_resample_guard_blocks_oom(tmp_path):
    x = np.sin(2 * np.pi * 440 * np.arange(44099) / 44099.0)
    sf.write(tmp_path / "odd.wav", x, 44099, subtype="PCM_24")
    _, _, rep = load_and_validate_pair(tmp_path / "odd.wav", tmp_path / "odd.wav", target_sample_rate=48000)
    assert not rep.ok and any(e.code == "unsupported_resample_ratio" for e in rep.errors)

def test_filename_sanitization_and_rate_tokens():
    # Review Focus #2: CJK fallback & Windows reserved names
    assert sanitize_stem("木吉他拾音器") == "guitar"
    assert sanitize_stem("CON") == "ir_CON"
    assert sanitize_stem("My Martin D-28 Take #1!!!") == "My_Martin_D_28_T"
    assert format_sample_rate_token(44100) == "44k1"
    assert format_sample_rate_token(48000) == "48k"
    assert format_sample_rate_token(96000) == "96k"
    assert format_ir_filename("guitar", "Merged", 48000, 2048, "PCM_24", "peak_095") == "guitar_Merged_48k_2048_24b.wav"
    assert format_ir_filename("guitar", "Octave_GEQ", 44100, 1024, "PCM_24", "unity_rms") == "guitar_Octave_GEQ_44k1_1024_24b_uni.wav"

def test_wav_subtypes_unity_rms_and_dir_collision(tmp_path):
    ir = np.zeros(2048); ir[0] = 0.8
    for subtype in ("PCM_16", "PCM_24", "FLOAT"):
        p = tmp_path / f"test_{subtype}.wav"
        write_wav_safe(p, ir, 48000, subtype, expected_length=2048)
        info = sf.info(p)
        assert info.format == "WAV" and info.subtype == subtype and info.frames == 2048 and info.channels == 1
    p_ref = np.sin(2 * np.pi * 220 * np.arange(48000) / 48000.0) * 0.2
    ir_uni, diags = normalize_ir(ir * 0.01, "unity_rms", p_ref=p_ref, bit_depth="PCM_16")
    assert np.max(np.abs(ir_uni)) <= 0.95 and np.all(np.isfinite(ir_uni))
    ts = datetime(2026, 12, 26, 10, 0, 0)
    d1 = create_output_dir(tmp_path, ts)
    d2 = create_output_dir(tmp_path, ts)
    assert d1.name == "IR_Output_20261226_100000" and d2.name == "IR_Output_20261226_100000_01"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_io_and_export.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.io'`

- [ ] **Step 3: Implement `acoustic_ir/io.py`**

- `load_and_validate_pair`: inspect `sf.info` first (blocking errors: `file_unreadable`, `duration_exceeds_limit` > `max_duration_sec`, `sample_rate_mismatch` when `target_sample_rate is None`, `unsupported_resample_ratio` when `max(up, down) > 512`); read with `sf.read(path, dtype="float64", always_2d=True)` and immediately `.copy()` channel 0 (`samples = raw[:, 0].copy()`); block on `non_finite_audio` or `silent_audio` (`max(abs) < 1e-9` or `rms_dbfs < -60.0`); emit warnings for `multichannel_extracted`, `clipping_detected` (`|x| >= 0.999` > `0.1%`), `nonstandard_hardware_rate` (`Keep Original` and `fs not in (44100, 48000)`), and `low_correlation` (`corr_score < 0.15` from `gcc_phat_lag`); resample via `resample_poly` when `orig_fs != target_sample_rate`; trim both tracks to common length `Nb`.
- `normalize_ir`: add `+ 1e-12` to all denominators; for `unity_rms`, cap `scale = min(rms(p_ref)/(rms(conv)+1e-12), 0.95/(max(|ir|)+1e-12), 0.98/(max(|conv|)+1e-12))` and emit `low_headroom_pcm16` warning when `bit_depth == "PCM_16"` and `20*log10(max(|ir_out|)+1e-12) < -18.0`.
- `sanitize_stem`: replace non-`[A-Za-z0-9]` with `_`, collapse/strip underscores, truncate to `max_len`, fallback `"guitar"` if empty, prefix `"ir_"` if uppercase matches Windows reserved names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`).
- `write_wav_safe`: assert 1-D, finite, `max(|ir|) <= 1.0`, `expected_length` match, then `sf.write(..., format="WAV", subtype=subtype)`.
- `export_run_artifacts`: write each `ok` variant WAV, save `comparison_plot.png` (300 DPI) if `figure` supplied, and write `run_summary.json` (plain UTF-8 JSON with request parameters, per-variant status/metrics/filename, and `recommended_variant_id`). `export_preview_wavs` writes `previews/<name>.wav` (`PCM_16` / `FLOAT`).

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_io_and_export.py -v`
Expected: PASS (5 passed)

```bash
git add acoustic_ir/io.py tests/python/test_io_and_export.py
git commit -m "feat: implement audio I/O, preflight validation, normalization, and WAV export"
```

---

### Task 7: Reference-Cached Metrics & Pure OO Dual-Panel Plotting (`acoustic_ir/analysis.py`)

**Files:**
- Create: `acoustic_ir/analysis.py`
- Test: `tests/python/test_analysis_and_plotting.py`

**Interfaces:**
- Consumes: `acoustic_ir.models.VariantMetrics`, `acoustic_ir.dsp_filters` (`iso_third_octave_bands`, `sos_bandpass_bank`, `smooth_log_magnitude_onesided`), `matplotlib.figure.Figure` (NO `matplotlib.pyplot`).
- Produces:
  - `ReferenceAnalysis(fs: int, fm: np.ndarray, sos_bank: list[np.ndarray], mic_band_db: np.ndarray, welch_freqs: np.ndarray, mic_welch_db: np.ndarray, guitar_mask: np.ndarray, align_mask: np.ndarray)`
  - `build_reference_analysis(mic_eval: np.ndarray, fs: int) -> ReferenceAnalysis` — computes SOS bank, `mic` 1/3-oct band levels, and 1/6-oct smoothed `mic` Welch curve **once** per job.
  - `evaluate_variant(ir: np.ndarray, piezo_eval: np.ndarray, ref: ReferenceAnalysis) -> tuple[VariantMetrics, np.ndarray]` — returns `(VariantMetrics, loudness_aligned_smoothed_welch_db)` using causal `oaconvolve`, releasing the convolved array before returning.
  - `build_comparison_figure(ref_freqs: np.ndarray, mic_db: np.ndarray, variant_curves: list[tuple[str, str, np.ndarray, float]], labels: dict[str, str]) -> Figure` — pure OO `Figure` (60%/40% dual panels: smoothed overlay + `0 dB` residual with `±3 dB` reference band, `20–20000 Hz` log x-axis, y-limits computed strictly within `20–20000 Hz`, thicker solid lines for `Target Mic` & `merged` vs. thinner/dashed lines for baselines, CJK font fallback list).

- [ ] **Step 1: Write the failing test in `tests/python/test_analysis_and_plotting.py`**

```python
import sys
import numpy as np
from acoustic_ir.analysis import build_comparison_figure, build_reference_analysis, evaluate_variant
from conftest import make_synth_guitar_pair

def test_reference_analysis_and_identity_zero_rmse():
    p, m, true_ir, fs = make_synth_guitar_pair(fs=48000, duration_sec=10.0, lag_samples=0)
    ref = build_reference_analysis(m, fs)
    metrics, curve = evaluate_variant(true_ir * 0.25, p, ref)  # scaled IR still aligns to ~0 dB RMSE
    assert metrics.rmse_guitar_db < 0.25
    assert metrics.max_dev_guitar_db < 0.5
    assert curve.shape == ref.welch_freqs.shape

def test_comparison_figure_is_pure_oo_and_saves_png(tmp_path):
    freqs = np.linspace(0, 24000, 4097)
    mic_db = -20.0 - 0.0005 * freqs
    curves = [
        ("merged", "Merged (0.42 dB)", mic_db + 0.3, 0.42),
        ("vic_orig", "VicOrig (1.85 dB)", mic_db - 1.5, 1.85),
    ]
    labels = {
        "title_top": "Frequency Response (Smoothed, Loudness-Aligned)",
        "title_bottom": "Residual vs Target Mic (0 dB = exact match)",
        "xlabel": "Frequency (Hz)",
        "ylabel_top": "Level (dB)",
        "ylabel_bottom": "Error (dB)",
        "mic_label": "Target Mic",
    }
    fig = build_comparison_figure(freqs, mic_db, curves, labels)
    assert len(fig.axes) == 2
    out_png = tmp_path / "plot.png"
    fig.savefig(out_png, dpi=150)
    assert out_png.stat().st_size > 1000
    assert "matplotlib.pyplot" not in sys.modules
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_analysis_and_plotting.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.analysis'`

- [ ] **Step 3: Implement `acoustic_ir/analysis.py`**

Implement `build_reference_analysis`, `evaluate_variant`, and `build_comparison_figure` using `matplotlib.figure.Figure` + `matplotlib.backends.backend_agg.FigureCanvasAgg` (only attached when saving outside TkAgg). Set `matplotlib.rcParams["font.sans-serif"]` fallback chain (`["DejaVu Sans", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"]`) and `axes.unicode_minus = False`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_analysis_and_plotting.py -v`
Expected: PASS (2 passed)

```bash
git add acoustic_ir/analysis.py tests/python/test_analysis_and_plotting.py
git commit -m "feat: add reference-cached metrics and pure-OO dual-panel plotting"
```

---

### Task 8: A/B Auditioning, Job Orchestrator Service & Headless CLI (`audition.py`, `service.py`, `cli.py`)

**Files:**
- Create: `acoustic_ir/audition.py`
- Create: `acoustic_ir/service.py`
- Create: `acoustic_ir/cli.py`
- Modify: `acoustic_ir/__init__.py` (re-export `run_generation_job`)
- Test: `tests/python/test_service_audition_cli.py`

**Interfaces:**
- Consumes: `models`, `registry`, `dsp_filters`, `dsp_merged`, `dsp_legacy`, `dsp_octave`, `io`, `analysis`.
- Produces:
  - `acoustic_ir.audition`:
    - `prepare_audition_buffers(piezo: np.ndarray, mic: np.ndarray, ir_map: dict[str, np.ndarray], fs: int, clip_sec: float = 12.0) -> AuditionBuffers` — slides a 1-second step over `piezo` to pick the highest-energy `min(clip_sec, duration)` window, time-aligns `mic` and every convolved IR clip to the reference clip via `gcc_phat_lag` (preventing rhythmic A/B switch jumps), downsamples to `48000 Hz` when `fs > 48000` (**Review Focus #4**), RMS-matches every track to `-16 dBFS` with peak limit `<= 0.95`, and stores `float32` arrays under keys `"pickup"`, `"mic"`, plus each `variant_id`.
    - `AuditionPlayer`: lazy-imports `sounddevice`; exposes `is_available() -> tuple[bool, str | None]`, `load(buffers: AuditionBuffers) -> None`, `play(source_key: str) -> tuple[bool, str | None]`, `switch_source(source_key: str) -> None`, `pause() -> None`, `stop() -> None`, `close() -> None`. Thread-safety contract: `load()` stops any active stream before swapping the immutable `AuditionBuffers` reference; `switch_source()` writes a target-key attribute atomically (read by callback to execute a 5 ms linear crossfade); never holds a lock across `stream.stop()`/`close()`.
  - `acoustic_ir.service`:
    - `run_generation_job(request: GenerationRequest, progress_cb: Callable[[str, float], None] | None = None, cancel_event: threading.Event | None = None, plot_labels: dict[str, str] | None = None) -> GenerationResult`
    - Checks `cancel_event` at variant/family boundaries; isolates per-variant duration skips (`status="skipped"`) and runtime/non-finite errors (`status="error"`); shares `cuki_py_*` and `octave_*` calls per family; evaluates all `ok` variants on the same full signal via `ReferenceAnalysis`; sets `recommended_variant_id` to lowest `rmse_guitar_db` (or `None` if zero variants succeeded); prepares `AuditionBuffers` (always including `"pickup"` and `"mic"`); exports WAVs, plot PNG, `run_summary.json`, and optional `previews/`.
  - `acoustic_ir.cli`: `main(argv: list[str] | None = None) -> int` supporting `piezo_path`, `mic_path`, `--output-dir`, `--variants` (`default`, `all`, or comma-separated IDs), `--ir-length`, `--sample-rate`, `--bit-depth`, `--smoothing`, `--normalization`, `--export-previews`, `--lang`.

- [ ] **Step 1: Write the failing test in `tests/python/test_service_audition_cli.py`**

```python
import json, subprocess, sys, threading
import numpy as np
import soundfile as sf
from acoustic_ir.audition import AuditionPlayer, prepare_audition_buffers
from acoustic_ir.models import GenerationRequest
from acoustic_ir.service import run_generation_job
from conftest import make_synth_guitar_pair

def test_end_to_end_all_nine_variants_and_skip_isolation(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=44100, duration_sec=25.0)
    p_wav, m_wav = tmp_path / "guitar.wav", tmp_path / "mic.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")
    req = GenerationRequest(
        piezo_path=p_wav, mic_path=m_wav, output_dir=tmp_path / "out",
        selected_variants=["merged", "vic_orig", "cuki_py_std", "cuki_py_m", "cuki_py_bld", "octave_geq", "octave_mph", "octave_itp", "octave_jf45"],
        export_previews=True,
    )
    res = run_generation_job(req)
    assert res.preflight.ok
    outcomes = {o.spec.id: o for o in res.outcomes}
    assert outcomes["octave_jf45"].status == "skipped"
    for vid in ("merged", "vic_orig", "cuki_py_std", "cuki_py_m", "cuki_py_bld", "octave_geq", "octave_mph", "octave_itp"):
        assert outcomes[vid].status == "ok" and outcomes[vid].exported_path.exists()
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
    req = GenerationRequest(piezo_path=p_wav, mic_path=m_wav, output_dir=tmp_path / "out_skip", selected_variants=["octave_jf45"])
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
    monkeypatch.setattr(player, "_open_stream", lambda sr: (_ for _ in ()).throw(OSError("PortAudio busy")))
    ok, err = player.play("pickup")
    assert not ok and "PortAudio" in (err or "")
    player.load(bufs)  # reload without deadlock
    player.close()

def test_cancel_event_stops_job_and_cli_runs(tmp_path):
    p, m, _, fs = make_synth_guitar_pair(fs=48000, duration_sec=6.0)
    p_wav, m_wav = tmp_path / "p.wav", tmp_path / "m.wav"
    sf.write(p_wav, p, fs, subtype="PCM_24")
    sf.write(m_wav, m, fs, subtype="PCM_24")
    ev = threading.Event(); ev.set()
    res = run_generation_job(GenerationRequest(p_wav, m_wav, tmp_path / "cancel", ["merged"]), cancel_event=ev)
    assert res.cancelled is True
    proc = subprocess.run(
        [sys.executable, "-m", "acoustic_ir.cli", str(p_wav), str(m_wav), "--variants", "merged", "--output-dir", str(tmp_path / "cli_out")],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0
    assert json.loads((tmp_path / "cli_out" / "run_summary.json").read_text())["recommended_variant_id"] == "merged"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_service_audition_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.audition'`

- [ ] **Step 3: Implement `acoustic_ir/audition.py`, `acoustic_ir/service.py`, `acoustic_ir/cli.py`, and update `acoustic_ir/__init__.py`**

Implement each module according to **Interfaces** above:
- In `audition.py`: verify `prepare_audition_buffers` computes sliding-window RMS on `piezo`, aligns every track to `mic_clip` via `gcc_phat_lag` when `corr_score >= 0.15`, downsamples `fs > 48000` to `48000`, normalizes RMS to `10**(-16/20)` with peak ceiling `0.95`, and casts to `float32`. In `AuditionPlayer`, implement a lock-free 5 ms crossfade inside `_audio_callback` using integer frame indices (`crossfade_samples = int(0.005 * sr)`).
- In `service.py`: schedule `merged` first, then `vic_orig`, then batch `cuki_py_*`, then batch `octave_*`; catch `ValueError` (duration/segments -> `status="skipped"`) and `Exception` / non-finite IRs (`status="error"`) per variant so a single failure (including 96/192 kHz legacy `(b, a)` instability) never aborts the batch.
- In `cli.py`: parse args, resolve `--variants` (`default` -> `["merged", "vic_orig", "cuki_py_m", "octave_mph"]`, `all` -> all 9, or comma list), call `run_generation_job`, print a concise ASCII metrics table and output path, return `0` on success (or `1` on preflight error), and include `if __name__ == "__main__": raise SystemExit(main())`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `DISPLAY= uv run pytest tests/python/test_service_audition_cli.py -v`
Expected: PASS (4 passed)

```bash
git add acoustic_ir/audition.py acoustic_ir/service.py acoustic_ir/cli.py acoustic_ir/__init__.py tests/python/test_service_audition_cli.py
git commit -m "feat: implement A/B audition player, batch orchestrator service, and CLI"
```

---

### Task 9: Bilingual Desktop GUI (`i18n.py`, `gui.py`), README & Full Verification

**Files:**
- Create: `acoustic_ir/i18n.py`
- Create: `acoustic_ir/gui.py`
- Modify: `README.md`
- Test: `tests/python/test_i18n_and_gui_logic.py`

**Interfaces:**
- Consumes: `acoustic_ir.models`, `acoustic_ir.registry`, `acoustic_ir.io.export_preview_wavs`, `acoustic_ir.analysis.build_comparison_figure`, `acoustic_ir.audition.AuditionPlayer`, `acoustic_ir.service.run_generation_job`.
- Produces:
  - `acoustic_ir.i18n`: `STRINGS: dict[str, dict[str, str]]` (`"en"` default, `"zh"` toggle), `t(key: str, lang: str = "en", **kwargs) -> str`, `plot_labels_for(lang: str) -> dict[str, str]`.
  - `acoustic_ir.gui`: `DEFAULT_CHECKED_VARIANTS = ("merged", "vic_orig", "cuki_py_m", "octave_mph")`, `GEAR_PRESETS: dict[str, dict[str, Any]]` (UI-only one-way fill: `keep_original`, `universal_pedal`, `classic_pedal`, `compact_slot`), `open_folder_safe(path: Path) -> bool` (no `shell=True`: `os.startfile` on Windows, `subprocess.Popen(["open", str(path)])` on macOS, `subprocess.Popen(["xdg-open", str(path)])` on Linux), `main() -> int` (protective `tkinter` import with EN/ZH install hint if missing; Windows `try/except` `SetProcessDpiAwareness(1)`).

- [ ] **Step 1: Write the failing test in `tests/python/test_i18n_and_gui_logic.py`**

```python
import sys
from pathlib import Path
from acoustic_ir.i18n import STRINGS, plot_labels_for, t
from acoustic_ir.registry import VARIANT_IDS

def test_i18n_en_and_zh_keys_match_exactly():
    assert set(STRINGS["en"].keys()) == set(STRINGS["zh"].keys())
    for vid in VARIANT_IDS:
        assert f"variant_{vid}_name" in STRINGS["en"]
        assert f"variant_{vid}_desc" in STRINGS["en"]
    for lang in ("en", "zh"):
        labels = plot_labels_for(lang)
        assert all(k in labels and labels[k] for k in ("title_top", "title_bottom", "xlabel", "ylabel_top", "ylabel_bottom", "mic_label"))
    assert t("app_title", "en") != t("app_title", "zh")

def test_gui_module_metadata_and_safe_folder_open(monkeypatch, tmp_path):
    from acoustic_ir import gui
    assert gui.DEFAULT_CHECKED_VARIANTS == ("merged", "vic_orig", "cuki_py_m", "octave_mph")
    assert set(gui.GEAR_PRESETS.keys()) == {"keep_original", "universal_pedal", "classic_pedal", "compact_slot"}
    calls = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(gui.subprocess, "Popen", lambda args, **kw: calls.append((args, kw)))
    assert gui.open_folder_safe(tmp_path) is True
    assert calls == [([ "xdg-open", str(tmp_path)], {})]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `DISPLAY= uv run pytest tests/python/test_i18n_and_gui_logic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'acoustic_ir.i18n'`

- [ ] **Step 3: Implement `acoustic_ir/i18n.py`, `acoustic_ir/gui.py`, and update `README.md`**

- `acoustic_ir/i18n.py`: Complete `STRINGS["en"]` and `STRINGS["zh"]` covering app chrome, 60–75 s recording guide, all preflight diagnostic codes, all 4 gear presets, all 9 variant names + plain-language tone descriptions, normalization/bit-depth/smoothing options, audition controls/fallback messages, and plot labels.
- `acoustic_ir/gui.py`:
  - Lazy-import `tkinter`, `ttk`, `filedialog`, `messagebox`, and `matplotlib.backends.backend_tkagg` inside `AcousticIRApp` / `main()` so importing `acoustic_ir.gui` metadata stays headless-safe.
  - Two-pane layout: left column uses `ttk.Notebook` (`Basic` tab: Pickup/Mic `*.wav *.WAV` selectors + preflight status indicator, one-way `Gear Preset` dropdown, grouped 9-variant checkboxes with `DEFAULT_CHECKED_VARIANTS` pre-checked, output dir, `Generate`/`Cancel` + progress bar; `Advanced` tab: bit depth, IR length, target sample rate, smoothing `{0, 1/6, 1/3, 1/2, 1}`, normalization + compatibility notes); top bar includes 60–75 s recording guide popup and `English` / `中文` toggle.
  - Right column: recommended-winner banner, A/B audition bar (`Play/Pause`, `Pickup`, `Mic`, generated IR buttons + `Export Preview WAVs` fallback button), **single reused** `FigureCanvasTkAgg` + `NavigationToolbar2Tk`, results/status `ttk.Treeview`, collapsible log box, and `Open Output Folder` button.
  - Concurrency & lifecycle: on `Generate`, call `self.player.stop()`, lock controls, spawn one daemon `threading.Thread` calling `run_generation_job`, push progress/result events to `queue.Queue`, poll via `root.after(50, ...)`, route both initial setup and language switch through unified `refresh_labels()` + `render_result(self._last_result)`, and clean up `cancel_event`, `player.close()`, and `after_cancel` on `WM_DELETE_WINDOW`.
- `README.md`: Append a concise `## Local Desktop Merged Tool (GEQ-combination)` section documenting `uv run acoustic-ir-gui`, `uv run acoustic-ir-cli`, 60–75 s recording guidelines, the 9 variants, Linux `python3-tk` / `libportaudio2` notes, and the frozen legacy/web boundary.

- [ ] **Step 4: Run full verification suite and commit**

Run all verification commands:
```bash
uv sync --dev
uv build
DISPLAY= uv run pytest tests/python -v
node --test tests/dsp.test.mjs
uv run vics-ir-generator --help
git diff -- vics_ir_generator.py cuki_ir_core.py api.py redirect_server.py static/ tests/*.mjs
```
Expected:
- `uv sync --dev` and `uv build` exit 0.
- `DISPLAY= uv run pytest tests/python -v` — all tests pass with 0 failures.
- `node --test tests/dsp.test.mjs` — all JS DSP tests pass.
- `uv run vics-ir-generator --help` — exits 0.
- Frozen-file `git diff` — empty output (zero modifications).

```bash
git add acoustic_ir/i18n.py acoustic_ir/gui.py README.md tests/python/test_i18n_and_gui_logic.py
git commit -m "feat: add bilingual desktop GUI, documentation, and full test verification"
```
