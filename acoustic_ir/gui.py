"""Bilingual tkinter desktop GUI for Acoustic IR Generator (GEQ Merged).

Headless-safe metadata (``DEFAULT_CHECKED_VARIANTS``, ``GEAR_PRESETS``, and
``open_folder_safe``) can be imported without a display server or tkinter.
All ``tkinter`` and ``matplotlib.backends.backend_tkagg`` imports are kept
inside ``AcousticIRApp`` and ``main()``.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from acoustic_ir.analysis import build_comparison_figure
from acoustic_ir.audition import AuditionPlayer
from acoustic_ir.i18n import plot_labels_for, t
from acoustic_ir.io import export_preview_wavs
from acoustic_ir.models import Diagnostic, GenerationRequest, GenerationResult
from acoustic_ir.registry import list_variants_by_group
from acoustic_ir.service import run_generation_job

DEFAULT_CHECKED_VARIANTS: tuple[str, ...] = (
    "merged",
    "vic_orig",
    "cuki_py_m",
    "octave_mph",
)

GEAR_PRESETS: dict[str, dict[str, Any]] = {
    "keep_original": {
        "bit_depth": "PCM_24",
        "ir_length": 2048,
        "target_sample_rate": None,
    },
    "universal_pedal": {
        "bit_depth": "PCM_24",
        "ir_length": 2048,
        "target_sample_rate": 48000,
    },
    "classic_pedal": {
        "bit_depth": "PCM_24",
        "ir_length": 2048,
        "target_sample_rate": 44100,
    },
    "compact_slot": {
        "bit_depth": "PCM_24",
        "ir_length": 1024,
        "target_sample_rate": 48000,
    },
}

_SMOOTHING_OPTIONS: tuple[tuple[str, float], ...] = (
    ("smoothing_0", 0.0),
    ("smoothing_1_6", 1.0 / 6.0),
    ("smoothing_1_3", 1.0 / 3.0),
    ("smoothing_1_2", 0.5),
    ("smoothing_1", 1.0),
)

_IR_LENGTH_OPTIONS: tuple[int, ...] = (512, 1024, 2048, 4096)
_SAMPLE_RATE_OPTIONS: tuple[int | None, ...] = (None, 44100, 48000, 96000)
_BIT_DEPTH_OPTIONS: tuple[str, ...] = ("PCM_16", "PCM_24", "FLOAT")
_NORMALIZATION_OPTIONS: tuple[str, ...] = ("peak_095", "unity_rms")


def open_folder_safe(path: Path) -> bool:
    """Open ``path`` in the platform file manager without ``shell=True``."""
    target = str(path)
    try:
        if sys.platform == "win32":
            os.startfile(target)  # type: ignore[attr-defined]
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", target])
            return True
        subprocess.Popen(["xdg-open", target])
        return True
    except Exception:
        return False


def _format_diagnostic(diag: Diagnostic, lang: str) -> str:
    key = f"diag_{diag.code}"
    params = dict(diag.params)
    if "clip_ratio" in params and "ratio_pct" not in params:
        try:
            params["ratio_pct"] = float(params["clip_ratio"]) * 100.0
        except Exception:
            params["ratio_pct"] = 0.0
    return t(key, lang, **params)


class AcousticIRApp:
    """Main tkinter desktop application controller."""

    def __init__(self, root: Any, tk: Any, ttk: Any, filedialog: Any, messagebox: Any) -> None:
        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg,
            NavigationToolbar2Tk,
        )
        from matplotlib.figure import Figure

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self._Figure = Figure
        self._FigureCanvasTkAgg = FigureCanvasTkAgg
        self._NavigationToolbar2Tk = NavigationToolbar2Tk

        self.root = root
        self.lang = "en"
        self.player = AuditionPlayer()
        self._event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cancel_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._poll_after_id: str | None = None
        self._last_result: GenerationResult | None = None
        self._last_progress: tuple[str, float] | None = None
        self._last_audition_status: tuple[str, dict[str, Any]] | None = None
        self._preflight_dirty: bool = False
        self._is_running = False
        self._is_playing = False
        self._active_audition_key = "pickup"
        self._log_visible = False
        self._log_entries: list[str] = []

        # Tk variables
        self.pickup_var = tk.StringVar(value="")
        self.mic_var = tk.StringVar(value="")
        self.output_dir_var = tk.StringVar(value="")
        self.preset_var = tk.StringVar(value="keep_original")
        self.bit_depth_var = tk.StringVar(value="PCM_24")
        self.ir_length_var = tk.StringVar(value="2048")
        self.sample_rate_var = tk.StringVar(value="keep")
        self.smoothing_var = tk.StringVar(value="smoothing_1_3")
        self.normalization_var = tk.StringVar(value="peak_095")
        self.progress_var = tk.DoubleVar(value=0.0)

        self.variant_vars: dict[str, Any] = {}
        for _group, specs in list_variants_by_group().items():
            for spec in specs:
                self.variant_vars[spec.id] = tk.BooleanVar(
                    value=spec.id in DEFAULT_CHECKED_VARIANTS
                )

        # Widget references populated by _build_ui
        self._variant_checks: dict[str, Any] = {}
        self._variant_descs: dict[str, Any] = {}
        self._group_frames: dict[str, Any] = {}
        self._audition_buttons: dict[str, Any] = {}
        self._lockable_widgets: list[Any] = []
        self._canvas: Any = None
        self._toolbar: Any = None
        self._plot_container: Any = None

        self.root.geometry("1180x780")
        self.root.minsize(960, 640)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self.refresh_labels()
        self._update_preflight_hint()
        self._poll_events()

    def _build_ui(self) -> None:
        tk = self._tk
        ttk = self._ttk

        # Top bar
        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill="x")
        self._title_lbl = ttk.Label(top, font=("TkDefaultFont", 13, "bold"))
        self._title_lbl.pack(side="left")

        self._lang_btn = ttk.Button(top, command=self._toggle_language)
        self._lang_btn.pack(side="right", padx=(6, 0))
        self._guide_btn = ttk.Button(top, command=self._show_recording_guide)
        self._guide_btn.pack(side="right")

        # Main two-pane area
        paned = ttk.Panedwindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        left_pane = ttk.Frame(paned, padding=(0, 0, 6, 0))
        right_pane = ttk.Frame(paned, padding=(6, 0, 0, 0))
        paned.add(left_pane, weight=0)
        paned.add(right_pane, weight=1)

        # Left column: Notebook (Basic / Advanced)
        self._notebook = ttk.Notebook(left_pane)
        self._notebook.pack(fill="both", expand=True)

        self._basic_tab = ttk.Frame(self._notebook, padding=8)
        self._advanced_tab = ttk.Frame(self._notebook, padding=8)
        self._notebook.add(self._basic_tab, text="Basic")
        self._notebook.add(self._advanced_tab, text="Advanced")

        self._build_basic_tab()
        self._build_advanced_tab()

        # Bottom of left column: Generate / Cancel + progress
        action_frame = ttk.Frame(left_pane, padding=(0, 8, 0, 0))
        action_frame.pack(fill="x")

        btn_row = ttk.Frame(action_frame)
        btn_row.pack(fill="x")
        self._generate_btn = ttk.Button(btn_row, command=self._on_generate)
        self._generate_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self._cancel_btn = ttk.Button(btn_row, command=self._on_cancel, state="disabled")
        self._cancel_btn.pack(side="left")

        self._progress_bar = ttk.Progressbar(
            action_frame, variable=self.progress_var, maximum=100.0
        )
        self._progress_bar.pack(fill="x", pady=(6, 2))
        self._status_lbl = ttk.Label(action_frame, anchor="w", wraplength=380)
        self._status_lbl.pack(fill="x")

        # Right column
        self._build_right_pane(right_pane)

    def _build_basic_tab(self) -> None:
        ttk = self._ttk
        parent = self._basic_tab

        # Input files
        self._inputs_frame = ttk.LabelFrame(parent, padding=6)
        self._inputs_frame.pack(fill="x", pady=(0, 6))

        self._pickup_lbl = ttk.Label(self._inputs_frame)
        self._pickup_lbl.grid(row=0, column=0, sticky="w")
        pickup_entry = ttk.Entry(self._inputs_frame, textvariable=self.pickup_var, width=28)
        pickup_entry.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(2, 4))
        self._pickup_browse_btn = ttk.Button(
            self._inputs_frame, command=lambda: self._browse_wav(self.pickup_var)
        )
        self._pickup_browse_btn.grid(row=1, column=1, pady=(2, 4))

        self._mic_lbl = ttk.Label(self._inputs_frame)
        self._mic_lbl.grid(row=2, column=0, sticky="w")
        mic_entry = ttk.Entry(self._inputs_frame, textvariable=self.mic_var, width=28)
        mic_entry.grid(row=3, column=0, sticky="ew", padx=(0, 4), pady=(2, 4))
        self._mic_browse_btn = ttk.Button(
            self._inputs_frame, command=lambda: self._browse_wav(self.mic_var)
        )
        self._mic_browse_btn.grid(row=3, column=1, pady=(2, 4))

        self._preflight_lbl = ttk.Label(self._inputs_frame, wraplength=340, justify="left")
        self._preflight_lbl.grid(row=4, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self._inputs_frame.columnconfigure(0, weight=1)

        self._lockable_widgets.extend(
            [pickup_entry, self._pickup_browse_btn, mic_entry, self._mic_browse_btn]
        )

        # Gear preset (one-way fill)
        self._preset_frame = ttk.LabelFrame(parent, padding=6)
        self._preset_frame.pack(fill="x", pady=(0, 6))
        self._preset_lbl = ttk.Label(self._preset_frame)
        self._preset_lbl.pack(anchor="w")
        self._preset_combo = ttk.Combobox(
            self._preset_frame, state="readonly", values=list(GEAR_PRESETS.keys())
        )
        self._preset_combo.pack(fill="x", pady=(2, 2))
        self._preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)
        self._preset_hint_lbl = ttk.Label(
            self._preset_frame, wraplength=340, justify="left"
        )
        self._preset_hint_lbl.pack(anchor="w")
        self._lockable_widgets.append(self._preset_combo)

        # Variants grouped
        self._variants_frame = ttk.LabelFrame(parent, padding=6)
        self._variants_frame.pack(fill="both", expand=True, pady=(0, 6))
        for group_key, specs in list_variants_by_group().items():
            grp = ttk.LabelFrame(self._variants_frame, padding=4)
            grp.pack(fill="x", pady=(0, 4))
            self._group_frames[group_key] = grp
            for spec in specs:
                cb = ttk.Checkbutton(grp, variable=self.variant_vars[spec.id])
                cb.pack(anchor="w")
                desc = ttk.Label(grp, wraplength=330, justify="left")
                desc.pack(anchor="w", padx=(20, 0), pady=(0, 2))
                self._variant_checks[spec.id] = cb
                self._variant_descs[spec.id] = desc
                self._lockable_widgets.append(cb)

        # Output folder
        out_frame = ttk.Frame(parent)
        out_frame.pack(fill="x")
        self._out_dir_lbl = ttk.Label(out_frame)
        self._out_dir_lbl.grid(row=0, column=0, sticky="w")
        out_entry = ttk.Entry(out_frame, textvariable=self.output_dir_var, width=28)
        out_entry.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(2, 0))
        self._out_browse_btn = ttk.Button(out_frame, command=self._browse_output_dir)
        self._out_browse_btn.grid(row=1, column=1, pady=(2, 0))
        out_frame.columnconfigure(0, weight=1)
        self._lockable_widgets.extend([out_entry, self._out_browse_btn])

        self.pickup_var.trace_add("write", lambda *_: self._on_input_path_changed())
        self.mic_var.trace_add("write", lambda *_: self._on_input_path_changed())

    def _build_advanced_tab(self) -> None:
        ttk = self._ttk
        parent = self._advanced_tab

        self._format_frame = ttk.LabelFrame(parent, padding=8)
        self._format_frame.pack(fill="x", pady=(0, 8))

        self._bit_depth_lbl = ttk.Label(self._format_frame)
        self._bit_depth_lbl.pack(anchor="w")
        self._bit_depth_combo = ttk.Combobox(self._format_frame, state="readonly")
        self._bit_depth_combo.pack(fill="x", pady=(2, 6))
        self._bit_depth_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._sync_adv_combo("bit_depth")
        )

        self._ir_len_lbl = ttk.Label(self._format_frame)
        self._ir_len_lbl.pack(anchor="w")
        self._ir_len_combo = ttk.Combobox(
            self._format_frame,
            state="readonly",
            values=[str(v) for v in _IR_LENGTH_OPTIONS],
            textvariable=self.ir_length_var,
        )
        self._ir_len_combo.pack(fill="x", pady=(2, 6))

        self._sr_lbl = ttk.Label(self._format_frame)
        self._sr_lbl.pack(anchor="w")
        self._sr_combo = ttk.Combobox(self._format_frame, state="readonly")
        self._sr_combo.pack(fill="x", pady=(2, 6))
        self._sr_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._sync_adv_combo("sample_rate")
        )

        self._smoothing_lbl = ttk.Label(self._format_frame)
        self._smoothing_lbl.pack(anchor="w")
        self._smoothing_combo = ttk.Combobox(self._format_frame, state="readonly")
        self._smoothing_combo.pack(fill="x", pady=(2, 6))
        self._smoothing_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._sync_adv_combo("smoothing")
        )

        self._norm_lbl = ttk.Label(self._format_frame)
        self._norm_lbl.pack(anchor="w")
        self._norm_combo = ttk.Combobox(self._format_frame, state="readonly")
        self._norm_combo.pack(fill="x", pady=(2, 2))
        self._norm_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._sync_adv_combo("normalization")
        )

        self._compat_frame = ttk.LabelFrame(parent, padding=8)
        self._compat_frame.pack(fill="x")
        self._compat_lbl = ttk.Label(
            self._compat_frame, wraplength=340, justify="left"
        )
        self._compat_lbl.pack(anchor="w")

        self._lockable_widgets.extend(
            [
                self._bit_depth_combo,
                self._ir_len_combo,
                self._sr_combo,
                self._smoothing_combo,
                self._norm_combo,
            ]
        )

    def _build_right_pane(self, parent: Any) -> None:
        tk = self._tk
        ttk = self._ttk

        # Recommended winner banner
        self._winner_lbl = ttk.Label(parent, font=("TkDefaultFont", 11, "bold"))
        self._winner_lbl.pack(fill="x", pady=(0, 6))

        # A/B audition bar
        self._audition_frame = ttk.LabelFrame(parent, padding=6)
        self._audition_frame.pack(fill="x", pady=(0, 6))

        controls_row = ttk.Frame(self._audition_frame)
        controls_row.pack(fill="x")
        self._play_btn = ttk.Button(controls_row, command=self._toggle_playback)
        self._play_btn.pack(side="left", padx=(0, 6))

        self._audition_sources_frame = ttk.Frame(controls_row)
        self._audition_sources_frame.pack(side="left", fill="x", expand=True)

        self._export_previews_btn = ttk.Button(
            controls_row, command=self._on_export_previews
        )
        self._export_previews_btn.pack(side="right")

        self._audition_status_lbl = ttk.Label(
            self._audition_frame, wraplength=700, justify="left"
        )
        self._audition_status_lbl.pack(anchor="w", pady=(4, 0))

        # Single reused FigureCanvasTkAgg + NavigationToolbar2Tk
        self._plot_container = ttk.Frame(parent)
        self._plot_container.pack(fill="both", expand=True, pady=(0, 6))

        empty_fig = self._Figure(figsize=(7.5, 4.2), dpi=100)
        ax = empty_fig.add_subplot(111)
        ax.set_axis_off()
        self._empty_plot_text = ax.text(
            0.5, 0.5, "", ha="center", va="center", transform=ax.transAxes
        )
        self._canvas = self._FigureCanvasTkAgg(empty_fig, master=self._plot_container)
        self._toolbar = self._NavigationToolbar2Tk(self._canvas, self._plot_container)
        self._toolbar.update()
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

        # Results Treeview
        self._results_frame = ttk.LabelFrame(parent, padding=4)
        self._results_frame.pack(fill="x", pady=(0, 6))
        cols = ("variant", "status", "rmse", "max_dev", "file")
        self._tree = ttk.Treeview(
            self._results_frame, columns=cols, show="headings", height=5
        )
        self._tree.column("variant", width=150, anchor="w")
        self._tree.column("status", width=75, anchor="center")
        self._tree.column("rmse", width=85, anchor="e")
        self._tree.column("max_dev", width=95, anchor="e")
        self._tree.column("file", width=260, anchor="w")
        self._tree.pack(fill="x")

        # Bottom row: Open Output Folder + collapsible log toggle
        footer = ttk.Frame(parent)
        footer.pack(fill="x")
        self._log_toggle_btn = ttk.Button(footer, command=self._toggle_log)
        self._log_toggle_btn.pack(side="left")
        self._open_folder_btn = ttk.Button(footer, command=self._on_open_folder)
        self._open_folder_btn.pack(side="right")

        self._log_frame = ttk.Frame(parent, padding=(0, 4, 0, 0))
        self._log_text = tk.Text(self._log_frame, height=6, wrap="word", state="disabled")
        self._log_text.pack(fill="both", expand=True)

    # --- i18n refresh & combos ---

    def _refresh_combos(self) -> None:
        lang = self.lang

        preset_keys = list(GEAR_PRESETS.keys())
        self._preset_combo["values"] = [t(f"gear_preset_{k}", lang) for k in preset_keys]
        cur_preset = self.preset_var.get()
        if cur_preset in preset_keys:
            self._preset_combo.current(preset_keys.index(cur_preset))

        self._bit_depth_combo["values"] = [
            t(f"bit_depth_{k}", lang) for k in _BIT_DEPTH_OPTIONS
        ]
        cur_bd = self.bit_depth_var.get()
        if cur_bd in _BIT_DEPTH_OPTIONS:
            self._bit_depth_combo.current(_BIT_DEPTH_OPTIONS.index(cur_bd))

        sr_labels = [
            t("sample_rate_keep", lang) if r is None else f"{r} Hz"
            for r in _SAMPLE_RATE_OPTIONS
        ]
        self._sr_combo["values"] = sr_labels
        cur_sr = self.sample_rate_var.get()
        sr_keys = ["keep" if r is None else str(r) for r in _SAMPLE_RATE_OPTIONS]
        if cur_sr in sr_keys:
            self._sr_combo.current(sr_keys.index(cur_sr))

        self._smoothing_combo["values"] = [t(k, lang) for k, _ in _SMOOTHING_OPTIONS]
        sm_keys = [k for k, _ in _SMOOTHING_OPTIONS]
        cur_sm = self.smoothing_var.get()
        if cur_sm in sm_keys:
            self._smoothing_combo.current(sm_keys.index(cur_sm))

        self._norm_combo["values"] = [
            t(f"normalization_{k}", lang) for k in _NORMALIZATION_OPTIONS
        ]
        cur_norm = self.normalization_var.get()
        if cur_norm in _NORMALIZATION_OPTIONS:
            self._norm_combo.current(_NORMALIZATION_OPTIONS.index(cur_norm))

    def _sync_adv_combo(self, which: str) -> None:
        if which == "bit_depth":
            idx = self._bit_depth_combo.current()
            if 0 <= idx < len(_BIT_DEPTH_OPTIONS):
                self.bit_depth_var.set(_BIT_DEPTH_OPTIONS[idx])
        elif which == "sample_rate":
            idx = self._sr_combo.current()
            if 0 <= idx < len(_SAMPLE_RATE_OPTIONS):
                val = _SAMPLE_RATE_OPTIONS[idx]
                self.sample_rate_var.set("keep" if val is None else str(val))
        elif which == "smoothing":
            idx = self._smoothing_combo.current()
            if 0 <= idx < len(_SMOOTHING_OPTIONS):
                self.smoothing_var.set(_SMOOTHING_OPTIONS[idx][0])
        elif which == "normalization":
            idx = self._norm_combo.current()
            if 0 <= idx < len(_NORMALIZATION_OPTIONS):
                self.normalization_var.set(_NORMALIZATION_OPTIONS[idx])

    def _on_preset_selected(self, _event: Any = None) -> None:
        preset_keys = list(GEAR_PRESETS.keys())
        idx = self._preset_combo.current()
        if not (0 <= idx < len(preset_keys)):
            return
        key = preset_keys[idx]
        self.preset_var.set(key)
        cfg = GEAR_PRESETS[key]
        self.bit_depth_var.set(cfg["bit_depth"])
        self.ir_length_var.set(str(cfg["ir_length"]))
        tsr = cfg["target_sample_rate"]
        self.sample_rate_var.set("keep" if tsr is None else str(tsr))
        self._refresh_combos()

    def refresh_labels(self) -> None:
        lang = self.lang
        self.root.title(t("app_title", lang))
        self._title_lbl.config(text=t("app_title", lang))
        self._lang_btn.config(text=t("lang_toggle", lang))
        self._guide_btn.config(text=t("recording_guide_btn", lang))

        self._notebook.tab(self._basic_tab, text=t("tab_basic", lang))
        self._notebook.tab(self._advanced_tab, text=t("tab_advanced", lang))

        self._inputs_frame.config(text=t("section_inputs", lang))
        self._pickup_lbl.config(text=t("pickup_label", lang))
        self._mic_lbl.config(text=t("mic_label", lang))
        self._pickup_browse_btn.config(text=t("browse_btn", lang))
        self._mic_browse_btn.config(text=t("browse_btn", lang))
        self._out_dir_lbl.config(text=t("output_dir_label", lang))
        self._out_browse_btn.config(text=t("browse_btn", lang))

        self._preset_frame.config(text=t("section_gear_preset", lang))
        self._preset_lbl.config(text=t("gear_preset_label", lang))
        self._preset_hint_lbl.config(text=t("gear_preset_hint", lang))

        self._variants_frame.config(text=t("section_variants", lang))
        for group_key, frame in self._group_frames.items():
            frame.config(text=t(f"group_{group_key}", lang))
        for vid, cb in self._variant_checks.items():
            cb.config(text=t(f"variant_{vid}_name", lang))
            self._variant_descs[vid].config(text=t(f"variant_{vid}_desc", lang))

        self._generate_btn.config(text=t("generate_btn", lang))
        self._cancel_btn.config(text=t("cancel_btn", lang))

        self._format_frame.config(text=t("section_format", lang))
        self._bit_depth_lbl.config(text=t("bit_depth_label", lang))
        self._ir_len_lbl.config(text=t("ir_length_label", lang))
        self._sr_lbl.config(text=t("sample_rate_label", lang))
        self._smoothing_lbl.config(text=t("smoothing_label", lang))
        self._norm_lbl.config(text=t("normalization_label", lang))
        self._compat_frame.config(text=t("compat_notes_title", lang))
        self._compat_lbl.config(text=t("compat_notes_body", lang))

        self._audition_frame.config(text=t("audition_title", lang))
        self._play_btn.config(
            text=t("audition_pause" if self._is_playing else "audition_play", lang)
        )
        self._export_previews_btn.config(text=t("audition_export_previews", lang))

        self._results_frame.config(text=t("results_title", lang))
        self._tree.heading("variant", text=t("col_variant", lang))
        self._tree.heading("status", text=t("col_status", lang))
        self._tree.heading("rmse", text=t("col_rmse", lang))
        self._tree.heading("max_dev", text=t("col_max_dev", lang))
        self._tree.heading("file", text=t("col_file", lang))

        self._log_toggle_btn.config(
            text=t("log_toggle_hide" if self._log_visible else "log_toggle_show", lang)
        )
        self._open_folder_btn.config(text=t("open_folder_btn", lang))

        self._refresh_combos()
        self._update_preflight_hint()

        if self._last_audition_status is not None:
            a_key, a_params = self._last_audition_status
            self._audition_status_lbl.config(text=t(a_key, lang, **a_params))
        else:
            self._audition_status_lbl.config(text="")

        if self._last_progress is not None and self._is_running:
            stage_key, frac = self._last_progress
            stage_text = t(f"stage_{stage_key}", lang)
            self._status_lbl.config(
                text=t("status_progress", lang, stage=stage_text, pct=int(round(frac * 100)))
            )
        elif not self._is_running and self._last_result is None:
            self._status_lbl.config(text=t("status_idle", lang))

        self.render_result(self._last_result)

    def _toggle_language(self) -> None:
        self.lang = "zh" if self.lang == "en" else "en"
        self.refresh_labels()

    # --- Dialogs & helpers ---

    def _show_recording_guide(self) -> None:
        tk = self._tk
        ttk = self._ttk
        win = tk.Toplevel(self.root)
        win.title(t("recording_guide_title", self.lang))
        win.transient(self.root)
        win.grab_set()
        frame = ttk.Frame(win, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text=t("recording_guide_body", self.lang),
            wraplength=480,
            justify="left",
        ).pack(anchor="w", pady=(0, 12))
        ttk.Button(frame, text=t("close", self.lang), command=win.destroy).pack(
            anchor="e"
        )

    def _browse_wav(self, target_var: Any) -> None:
        lang = self.lang
        path = self._filedialog.askopenfilename(
            parent=self.root,
            filetypes=[
                (t("filedialog_wav_label", lang), "*.wav *.WAV"),
                (t("filedialog_all_label", lang), "*.*"),
            ],
        )
        if path:
            target_var.set(path)

    def _browse_output_dir(self) -> None:
        path = self._filedialog.askdirectory(parent=self.root)
        if path:
            self.output_dir_var.set(path)

    def _on_input_path_changed(self) -> None:
        self._preflight_dirty = True
        self._update_preflight_hint()

    def _update_preflight_hint(self) -> None:
        p = self.pickup_var.get().strip()
        m = self.mic_var.get().strip()
        if not p or not m:
            self._preflight_lbl.config(text=t("preflight_waiting", self.lang))
        elif (
            not self._preflight_dirty
            and self._last_result is not None
            and not self._last_result.preflight.ok
        ):
            errs = self._last_result.preflight.errors
            lines = [t("preflight_errors", self.lang, count=len(errs))]
            lines.extend(_format_diagnostic(d, self.lang) for d in errs)
            self._preflight_lbl.config(text="\n".join(lines))
        elif (
            not self._preflight_dirty
            and self._last_result is not None
            and self._last_result.preflight.warnings
        ):
            warns = self._last_result.preflight.warnings
            lines = [t("preflight_warnings", self.lang, count=len(warns))]
            lines.extend(_format_diagnostic(d, self.lang) for d in warns)
            self._preflight_lbl.config(text="\n".join(lines))
        else:
            self._preflight_lbl.config(text=t("preflight_ok", self.lang))

    def _append_log(self, line: str) -> None:
        self._log_entries.append(line)
        self._log_text.config(state="normal")
        self._log_text.insert("end", line + "\n")
        self._log_text.see("end")
        self._log_text.config(state="disabled")

    def _toggle_log(self) -> None:
        self._log_visible = not self._log_visible
        if self._log_visible:
            self._log_frame.pack(fill="x")
        else:
            self._log_frame.pack_forget()
        self._log_toggle_btn.config(
            text=t("log_toggle_hide" if self._log_visible else "log_toggle_show", self.lang)
        )

    def _set_controls_locked(self, locked: bool) -> None:
        state = "disabled" if locked else "normal"
        for w in self._lockable_widgets:
            try:
                if str(w.winfo_class()) == "TCombobox":
                    w.config(state="disabled" if locked else "readonly")
                else:
                    w.config(state=state)
            except Exception:
                pass
        self._generate_btn.config(state="disabled" if locked else "normal")
        self._cancel_btn.config(state="normal" if locked else "disabled")

    # --- Generation job lifecycle ---

    def _build_request(self) -> GenerationRequest | None:
        p = self.pickup_var.get().strip()
        m = self.mic_var.get().strip()
        if not p or not m:
            self._messagebox.showwarning(
                t("app_title", self.lang), t("err_missing_files", self.lang)
            )
            return None
        selected = [vid for vid, var in self.variant_vars.items() if var.get()]
        if not selected:
            self._messagebox.showwarning(
                t("app_title", self.lang), t("err_no_variants", self.lang)
            )
            return None

        out_raw = self.output_dir_var.get().strip()
        out_dir = Path(out_raw) if out_raw else None

        sr_raw = self.sample_rate_var.get()
        target_sr = None if sr_raw == "keep" else int(sr_raw)

        sm_map = dict(_SMOOTHING_OPTIONS)
        smoothing = sm_map.get(self.smoothing_var.get(), 1.0 / 3.0)

        return GenerationRequest(
            piezo_path=Path(p),
            mic_path=Path(m),
            output_dir=out_dir,
            selected_variants=selected,
            ir_length=int(self.ir_length_var.get()),
            target_sample_rate=target_sr,
            bit_depth=self.bit_depth_var.get(),  # type: ignore[arg-type]
            smoothing=smoothing,
            normalization=self.normalization_var.get(),  # type: ignore[arg-type]
            export_previews=False,
        )

    def _on_generate(self) -> None:
        if self._is_running:
            return
        request = self._build_request()
        if request is None:
            return

        # Stop any active audition playback before starting a new run.
        self.player.stop()
        self._is_playing = False
        self._play_btn.config(text=t("audition_play", self.lang))

        self._cancel_event = threading.Event()
        self._is_running = True
        self._last_progress = ("loading", 0.0)
        self.progress_var.set(0.0)
        self._set_controls_locked(True)
        self._status_lbl.config(
            text=t("status_progress", self.lang, stage=t("stage_loading", self.lang), pct=0)
        )
        self._append_log(
            f"[START] pickup={request.piezo_path.name} mic={request.mic_path.name} "
            f"variants={','.join(request.selected_variants)}"
        )

        cancel_ev = self._cancel_event
        labels = plot_labels_for(self.lang)

        def _worker() -> None:
            try:
                res = run_generation_job(
                    request,
                    progress_cb=lambda stage, frac: self._event_queue.put(
                        ("progress", (stage, frac))
                    ),
                    cancel_event=cancel_ev,
                    plot_labels=labels,
                )
                self._event_queue.put(("result", res))
            except Exception as exc:
                self._event_queue.put(("error", str(exc)))

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._status_lbl.config(text=t("status_cancelling", self.lang))
            self._cancel_btn.config(state="disabled")

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self._event_queue.get_nowait()
                if kind == "progress":
                    stage, frac = payload
                    self._last_progress = (stage, frac)
                    self.progress_var.set(frac * 100.0)
                    self._status_lbl.config(
                        text=t(
                            "status_progress",
                            self.lang,
                            stage=t(f"stage_{stage}", self.lang),
                            pct=int(round(frac * 100.0)),
                        )
                    )
                    self._append_log(f"[PROGRESS] {stage} ({int(round(frac * 100.0))}%)")
                elif kind == "result":
                    self._handle_job_result(payload)
                elif kind == "error":
                    self._is_running = False
                    self._set_controls_locked(False)
                    self._status_lbl.config(text=t("status_error", self.lang, msg=payload))
                    self._append_log(f"[ERROR] {payload}")
        except queue.Empty:
            pass
        self._poll_after_id = self.root.after(50, self._poll_events)

    def _handle_job_result(self, result: GenerationResult) -> None:
        self._is_running = False
        self._last_progress = None
        self._set_controls_locked(False)
        self._last_result = result
        self._preflight_dirty = False

        if result.cancelled:
            self.progress_var.set(0.0)
            self._status_lbl.config(text=t("status_cancelled", self.lang))
            self._append_log("[CANCELLED]")
            return

        if not result.preflight.ok:
            msgs = [_format_diagnostic(d, self.lang) for d in result.preflight.errors]
            self._status_lbl.config(
                text=t("preflight_errors", self.lang, count=len(msgs))
            )
            for m in msgs:
                self._append_log(f"[PREFLIGHT ERROR] {m}")
            self._update_preflight_hint()
            return

        for w in result.preflight.warnings:
            self._append_log(f"[WARNING] {_format_diagnostic(w, self.lang)}")

        if result.audition is not None:
            self.player.load(result.audition)
            self._active_audition_key = (
                result.recommended_variant_id
                if result.recommended_variant_id in result.audition.tracks
                else "pickup"
            )

        if result.recommended_variant_id is not None:
            winner_name = t(f"variant_{result.recommended_variant_id}_name", self.lang)
            self._status_lbl.config(text=t("status_done", self.lang, winner=winner_name))
        else:
            self._status_lbl.config(text=t("status_done_no_winner", self.lang))

        self.progress_var.set(100.0)
        self._update_preflight_hint()
        self.render_result(result)
        self._append_log(
            f"[DONE] winner={result.recommended_variant_id} out={result.output_dir}"
        )

    # --- Rendering (plot, winner banner, treeview, audition buttons) ---

    def _replace_canvas_figure(self, new_fig: Any) -> None:
        """Swap the figure inside the single reused ``FigureCanvasTkAgg`` widget."""
        if self._canvas is None:
            return
        old_fig = self._canvas.figure
        if old_fig is not None:
            new_fig.set_size_inches(old_fig.get_size_inches(), forward=False)
        self._canvas.figure = new_fig
        new_fig.set_canvas(self._canvas)
        self._canvas.draw_idle()
        if self._toolbar is not None:
            self._toolbar.update()

    def render_result(self, result: GenerationResult | None) -> None:
        lang = self.lang
        ttk = self._ttk

        # Clear treeview
        for item in self._tree.get_children():
            self._tree.delete(item)

        # Rebuild audition source buttons
        for child in self._audition_sources_frame.winfo_children():
            child.destroy()
        self._audition_buttons.clear()

        if result is None or not result.preflight.ok:
            self._winner_lbl.config(text=t("winner_banner_empty", lang))
            empty_fig = self._Figure(figsize=(7.5, 4.2), dpi=100)
            ax = empty_fig.add_subplot(111)
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                t("plot_empty_hint", lang),
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            self._replace_canvas_figure(empty_fig)
            return

        # Winner banner
        winner_outcome = None
        for outcome in result.outcomes:
            if outcome.spec.id == result.recommended_variant_id:
                winner_outcome = outcome
                break
        if winner_outcome is not None and winner_outcome.metrics is not None:
            self._winner_lbl.config(
                text=t(
                    "winner_banner_value",
                    lang,
                    name=t(f"variant_{winner_outcome.spec.id}_name", lang),
                    rmse=winner_outcome.metrics.rmse_guitar_db,
                    max_dev=winner_outcome.metrics.max_dev_guitar_db,
                )
            )
        else:
            self._winner_lbl.config(text=t("winner_banner_empty", lang))

        # Populate Treeview
        for outcome in result.outcomes:
            name = t(f"variant_{outcome.spec.id}_name", lang)
            badge = t(f"status_badge_{outcome.status}", lang)
            rmse = (
                f"{outcome.metrics.rmse_guitar_db:.2f}"
                if outcome.metrics is not None
                else "-"
            )
            max_dev = (
                f"{outcome.metrics.max_dev_guitar_db:.2f}"
                if outcome.metrics is not None
                else "-"
            )
            detail = (
                outcome.exported_path.name
                if outcome.exported_path is not None
                else outcome.message
            )
            self._tree.insert("", "end", values=(name, badge, rmse, max_dev, detail))

        # Audition buttons
        if result.audition is not None:
            def _make_btn(key: str, label: str) -> None:
                btn = ttk.Button(
                    self._audition_sources_frame,
                    text=label,
                    command=lambda k=key: self._select_audition_source(k),
                )
                btn.pack(side="left", padx=(0, 4))
                self._audition_buttons[key] = btn

            _make_btn("pickup", t("audition_pickup", lang))
            _make_btn("mic", t("audition_mic", lang))
            for outcome in result.outcomes:
                if outcome.status == "ok" and outcome.spec.id in result.audition.tracks:
                    _make_btn(
                        outcome.spec.id,
                        t(f"variant_{outcome.spec.id}_name", lang),
                    )

        # Comparison plot (reuse single canvas widget)
        if result.ref_welch_freqs is not None and result.ref_mic_welch_db is not None:
            variant_curves: list[tuple[str, str, Any, float]] = []
            for outcome in result.outcomes:
                if (
                    outcome.status == "ok"
                    and outcome.welch_db is not None
                    and outcome.metrics is not None
                ):
                    label = (
                        f"{t(f'variant_{outcome.spec.id}_name', lang)} "
                        f"(RMSE {outcome.metrics.rmse_guitar_db:.2f} dB)"
                    )
                    variant_curves.append(
                        (
                            outcome.spec.id,
                            label,
                            outcome.welch_db,
                            outcome.metrics.rmse_guitar_db,
                        )
                    )
            fig = build_comparison_figure(
                result.ref_welch_freqs,
                result.ref_mic_welch_db,
                variant_curves,
                plot_labels_for(lang),
            )
            self._replace_canvas_figure(fig)

    # --- Audition & folder actions ---

    def _select_audition_source(self, source_key: str) -> None:
        self._active_audition_key = source_key
        if self._is_playing:
            self.player.switch_source(source_key)
        else:
            self._toggle_playback()

    def _set_audition_status(self, key: str | None, **params: Any) -> None:
        if key is None:
            self._last_audition_status = None
            self._audition_status_lbl.config(text="")
            return
        self._last_audition_status = (key, params)
        self._audition_status_lbl.config(text=t(key, self.lang, **params))

    def _toggle_playback(self) -> None:
        lang = self.lang
        if self._last_result is None or self._last_result.audition is None:
            self._set_audition_status("audition_no_buffers")
            return
        if self._is_playing:
            self.player.pause()
            self._is_playing = False
            self._play_btn.config(text=t("audition_play", lang))
            return

        available, reason = self.player.is_available()
        if not available:
            self._set_audition_status(
                "audition_unavailable", reason=reason or "unknown"
            )
            return

        ok, err = self.player.play(self._active_audition_key)
        if not ok:
            self._set_audition_status(
                "audition_unavailable", reason=err or "unknown"
            )
            return
        self._is_playing = True
        self._play_btn.config(text=t("audition_pause", lang))
        self._set_audition_status(None)

    def _on_export_previews(self) -> None:
        if (
            self._last_result is None
            or self._last_result.audition is None
            or self._last_result.output_dir is None
        ):
            self._set_audition_status("audition_no_buffers")
            return
        try:
            export_preview_wavs(
                self._last_result.audition, self._last_result.output_dir
            )
            preview_dir = self._last_result.output_dir / "previews"
            self._set_audition_status("audition_exported", path=str(preview_dir))
        except Exception as exc:
            self._set_audition_status("audition_export_failed", reason=str(exc))

    def _on_open_folder(self) -> None:
        if self._last_result is None or self._last_result.output_dir is None:
            self._status_lbl.config(text=t("open_folder_missing", self.lang))
            return
        if not open_folder_safe(self._last_result.output_dir):
            self._messagebox.showwarning(
                t("app_title", self.lang),
                t("err_open_folder", self.lang, path=str(self._last_result.output_dir)),
            )

    def _on_close(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None
        try:
            self.player.close()
        except Exception:
            pass
        self.root.destroy()


def main() -> int:
    """Launch the bilingual Acoustic IR Generator desktop GUI."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except Exception:
        print(t("tkinter_missing_hint", "en"), file=sys.stderr)
        print(file=sys.stderr)
        print(t("tkinter_missing_hint", "zh"), file=sys.stderr)
        return 1

    root = tk.Tk()
    AcousticIRApp(root, tk, ttk, filedialog, messagebox)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
