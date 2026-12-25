"""Bilingual (English / Simplified Chinese) UI string dictionary and helpers."""

from __future__ import annotations

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        # App chrome
        "app_title": "Acoustic IR Generator (GEQ Merged)",
        "lang_toggle": "中文",
        "recording_guide_btn": "Recording Guide",
        "recording_guide_title": "60–75 s Recording Guide",
        "recording_guide_body": (
            "For the most accurate, pedal-ready acoustic IR:\n\n"
            "1. Record simultaneously: feed your guitar's piezo/pickup straight into "
            "channel 1 (DI) and a condenser/dynamic mic aimed at the 12th fret or body "
            "sweet spot into channel 2.\n"
            "2. Duration: play for 60–75 seconds (minimum 20 s for Cuki/Octave GEQ, "
            "51 s+ for Octave JF45). Mix full open chords, strumming, and fingerpicking "
            "across the fretboard.\n"
            "3. Levels: keep both tracks peaking around -12 to -6 dBFS with zero clipping.\n"
            "4. Format: mono WAV at 44.1 kHz or 48 kHz (24-bit recommended). If using "
            "higher rates or stereo files, the app extracts Ch 1 and can resample.\n"
            "5. Consistency: hold a steady playing position during the take so the mic "
            "phase and tone stay consistent."
        ),
        "close": "Close",
        # Tabs
        "tab_basic": "Basic",
        "tab_advanced": "Advanced",
        # File selectors & preflight
        "section_inputs": "Input Recordings (WAV)",
        "pickup_label": "Pickup / Piezo WAV:",
        "mic_label": "Reference Mic WAV:",
        "browse_btn": "Browse...",
        "filedialog_wav_label": "WAV audio files",
        "filedialog_all_label": "All files",
        "output_dir_label": "Output Folder:",
        "output_dir_default_placeholder": "(Auto-create next to Pickup WAV)",
        "preflight_waiting": "Select both Pickup and Mic WAV files.",
        "preflight_ok": "Files selected — ready to generate.",
        "preflight_warnings": "Preflight warnings ({count}):",
        "preflight_errors": "Preflight failed ({count}):",
        # Gear presets
        "section_gear_preset": "Gear Preset (One-Way Fill)",
        "gear_preset_label": "Preset:",
        "gear_preset_keep_original": "Keep Original (24-bit / 2048 / source SR)",
        "gear_preset_universal_pedal": "Universal Pedal (24-bit / 2048 / 48 kHz)",
        "gear_preset_classic_pedal": "Classic Pedal (16-bit / 2048 / 44.1 kHz)",
        "gear_preset_compact_slot": "Compact Slot (16-bit / 1024 / 44.1 kHz)",
        "gear_preset_hint": "Changing a preset fills Advanced settings below once; you can still tweak them freely.",
        # Variants
        "section_variants": "IR Algorithms",
        "group_recommended": "Recommended",
        "group_repo_baselines": "Repository Baselines",
        "group_octave_pure_py": "Octave Pure-Python",
        "variant_merged_name": "Merged (GEQ Hybrid)",
        "variant_merged_desc": "Smooth, natural body tone balancing Vic's minimum-phase match with Octave's GEQ polish.",
        "variant_vic_orig_name": "Vic Original",
        "variant_vic_orig_desc": "Original windowed-FFT minimum-phase curve with fractional-octave smoothing.",
        "variant_cuki_py_std_name": "Cuki Py Std",
        "variant_cuki_py_std_desc": "Linear-phase Cuki spectral match with tight midrange definition.",
        "variant_cuki_py_m_name": "Cuki Py M",
        "variant_cuki_py_m_desc": "Minimum-phase Cuki match with zero pre-ringing and quick attack.",
        "variant_cuki_py_bld_name": "Cuki Py Blend",
        "variant_cuki_py_bld_desc": "Blended phase Cuki IR softening transient edge while retaining warmth.",
        "variant_octave_geq_name": "Octave GEQ",
        "variant_octave_geq_desc": "Pure-Python 1/3-octave graphic EQ match without phase correction.",
        "variant_octave_mph_name": "Octave MPh",
        "variant_octave_mph_desc": "Minimum-phase Octave GEQ match; low latency and punchy feel.",
        "variant_octave_itp_name": "Octave ITP",
        "variant_octave_itp_desc": "Interpolated-phase Octave GEQ match smoothing sharp band transitions.",
        "variant_octave_jf45_name": "Octave JF45",
        "variant_octave_jf45_desc": "Long-window 45-degree phase variant (needs 51 s+ audio for full frames).",
        # Actions & progress
        "generate_btn": "Generate IRs",
        "cancel_btn": "Cancel",
        "status_idle": "Ready",
        "status_progress": "Working: {stage} ({pct}%)",
        "status_cancelling": "Cancelling...",
        "status_cancelled": "Generation cancelled.",
        "status_done": "Done — recommended: {winner}",
        "status_done_no_winner": "Done — no valid IR produced.",
        "status_error": "Error: {msg}",
        "stage_loading": "Loading & validating audio",
        "stage_variant:merged": "Computing Merged IR",
        "stage_variant:vic_orig": "Computing Vic Original IR",
        "stage_family:cuki_py": "Computing Cuki Python variants",
        "stage_family:octave_geq": "Computing Octave GEQ/MPh/ITP",
        "stage_variant:octave_jf45": "Computing Octave JF45",
        "stage_evaluating": "Evaluating spectral accuracy",
        "stage_audition": "Preparing A/B audition clips",
        "stage_exporting": "Exporting WAVs & plot",
        "stage_done": "Complete",
        # Advanced options
        "section_format": "Export Format & DSP",
        "bit_depth_label": "Bit Depth:",
        "bit_depth_PCM_16": "16-bit PCM (Classic Pedals)",
        "bit_depth_PCM_24": "24-bit PCM (Recommended)",
        "bit_depth_FLOAT": "32-bit Float (DAW / Archive)",
        "ir_length_label": "IR Length (samples):",
        "sample_rate_label": "Target Sample Rate:",
        "sample_rate_keep": "Keep Original",
        "smoothing_label": "Smoothing (Merged / VicOrig):",
        "smoothing_0": "None (0)",
        "smoothing_1_6": "1/6 octave",
        "smoothing_1_3": "1/3 octave (default)",
        "smoothing_1_2": "1/2 octave",
        "smoothing_1": "1 octave",
        "normalization_label": "Normalization:",
        "normalization_peak_095": "Peak -0.45 dBFS (0.95)",
        "normalization_unity_rms": "Unity RMS (matched loudness)",
        "compat_notes_title": "Hardware Compatibility Notes",
        "compat_notes_body": (
            "• Most IR loader pedals (HX Stomp, Nux Pulse, Sonicake, TC Impulse) expect "
            "48 kHz or 44.1 kHz mono WAVs at 16-bit or 24-bit.\n"
            "• 1024 samples (~21 ms at 48 kHz) fits compact pedals; 2048 samples (~43 ms) "
            "preserves fuller low-end wood resonance.\n"
            "• Smoothing only applies to Merged and Vic Original."
        ),
        # Right column: banner, audition, plot, results, log
        "winner_banner_empty": "Recommended Winner: —",
        "winner_banner_value": "Recommended Winner: {name} (RMSE {rmse:.2f} dB, MaxDev {max_dev:.2f} dB)",
        "audition_title": "A/B Audition (Equal-Loudness)",
        "audition_play": "Play",
        "audition_pause": "Pause",
        "audition_pickup": "Pickup",
        "audition_mic": "Mic",
        "audition_export_previews": "Export Preview WAVs",
        "audition_unavailable": "Live audio playback unavailable ({reason}). Use Export Preview WAVs instead.",
        "audition_no_buffers": "Generate IRs first to audition audio.",
        "audition_exported": "Preview WAVs saved to: {path}",
        "audition_export_failed": "Failed to export preview WAVs: {reason}",
        "plot_empty_hint": "Frequency response comparison plot will appear here after generation.",
        "results_title": "Generated Results",
        "col_variant": "Variant",
        "col_status": "Status",
        "col_rmse": "RMSE (dB)",
        "col_max_dev": "MaxDev (dB)",
        "col_file": "Output File / Message",
        "status_badge_ok": "OK",
        "status_badge_skipped": "Skipped",
        "status_badge_error": "Error",
        "log_toggle_show": "Show Log",
        "log_toggle_hide": "Hide Log",
        "open_folder_btn": "Open Output Folder",
        "open_folder_missing": "Output folder does not exist yet.",
        # Validation / UI messages
        "err_missing_files": "Please select both Pickup and Mic WAV files.",
        "err_no_variants": "Please select at least one IR variant.",
        "err_open_folder": "Could not open folder automatically: {path}",
        "tkinter_missing_hint": (
            "tkinter is not available in this Python environment.\n"
            "On Debian/Ubuntu Linux, install it with: sudo apt-get install python3-tk\n"
            "On Fedora: sudo dnf install python3-tkinter\n"
            "You can still use the headless CLI: uv run acoustic-ir-cli <pickup.wav> <mic.wav>"
        ),
        # Preflight diagnostic codes (matching io.py)
        "diag_file_unreadable": "Unreadable audio file ({role}): {path} ({reason})",
        "diag_duration_exceeds_limit": "{role} audio duration ({duration_sec:.1f}s) exceeds limit ({max_duration_sec:.0f}s).",
        "diag_unsupported_resample_ratio": "{role} sample rate conversion ratio ({orig_sample_rate} -> {target_sample_rate} Hz) is unsupported.",
        "diag_multichannel_extracted": "{role} has {channels} channels; using channel 1 (mono).",
        "diag_silent_audio": "{role} audio appears silent or below threshold.",
        "diag_non_finite_audio": "{role} audio contains NaN or Inf samples.",
        "diag_clipping_detected": "{role} audio has {clipped_samples} clipped samples ({ratio_pct:.2f}%).",
        "diag_sample_rate_mismatch": "Sample rate mismatch: Pickup is {piezo_sample_rate} Hz, Mic is {mic_sample_rate} Hz.",
        "diag_nonstandard_hardware_rate": "Sample rate {sample_rate} Hz is non-standard for many hardware pedals (44.1 / 48 kHz recommended).",
        "diag_low_correlation": "Low pickup/mic correlation ({correlation_score:.2f}); verify both tracks are from the same take.",
        "diag_low_headroom_pcm16": "Normalized IR peak is low ({peak_dbfs:.1f} dBFS) for 16-bit export; consider 24-bit or Peak normalization.",
        # Plot labels
        "plot_mic_label": "Target Mic",
        "plot_title_top": "Frequency Response (Smoothed, Loudness-Aligned)",
        "plot_ylabel_top": "Level (dB)",
        "plot_title_bottom": "Residual vs Target Mic (0 dB = exact match)",
        "plot_xlabel": "Frequency (Hz)",
        "plot_ylabel_bottom": "Error (dB)",
    },
    "zh": {
        # App chrome
        "app_title": "声学吉他 IR 生成器 (GEQ 融合版)",
        "lang_toggle": "English",
        "recording_guide_btn": "录音指南",
        "recording_guide_title": "60–75 秒录音指南",
        "recording_guide_body": (
            "为获得最准确、可直接导入效果器的声学 IR，建议按以下方式录音：\n\n"
            "1. 同步录制：将吉他压电拾音器 (Pickup/DI) 直连声卡第 1 通道，将电容/动圈麦克风"
            "对准 12 品或琴体甜点位置接入第 2 通道。\n"
            "2. 录音时长：建议演奏 60–75 秒（Cuki/Octave GEQ 至少需要 20 秒，Octave JF45 需要 "
            "51 秒以上）。内容应涵盖开放和弦、扫弦与指弹，覆盖高中低把位。\n"
            "3. 电平控制：两轨峰值保持在 -12 至 -6 dBFS 之间，避免削波失真 (clipping)。\n"
            "4. 文件格式：推荐使用 44.1 kHz 或 48 kHz 单声道 WAV（24-bit 最佳）。如导入多声道或"
            "更高采样率文件，程序会自动提取第 1 声道并支持重采样。\n"
            "5. 保持稳定：录音过程中尽量保持坐姿和拾音距离一致，以保证麦克风相位和音色连贯。"
        ),
        "close": "关闭",
        # Tabs
        "tab_basic": "基础",
        "tab_advanced": "高级",
        # File selectors & preflight
        "section_inputs": "输入录音文件 (WAV)",
        "pickup_label": "拾音器 / 压电 WAV:",
        "mic_label": "参考麦克风 WAV:",
        "browse_btn": "浏览...",
        "filedialog_wav_label": "WAV 音频文件",
        "filedialog_all_label": "所有文件",
        "output_dir_label": "输出文件夹:",
        "output_dir_default_placeholder": "（默认自动创建在拾音器 WAV 同级目录）",
        "preflight_waiting": "请同时选择拾音器和麦克风 WAV 文件。",
        "preflight_ok": "文件已就绪，可以开始生成。",
        "preflight_warnings": "预检警告 ({count}):",
        "preflight_errors": "预检失败 ({count}):",
        # Gear presets
        "section_gear_preset": "效果器预设（单向填充）",
        "gear_preset_label": "预设:",
        "gear_preset_keep_original": "保持原始 (24-bit / 2048 / 源采样率)",
        "gear_preset_universal_pedal": "通用效果器 (24-bit / 2048 / 48 kHz)",
        "gear_preset_classic_pedal": "经典效果器 (16-bit / 2048 / 44.1 kHz)",
        "gear_preset_compact_slot": "精简槽位 (16-bit / 1024 / 44.1 kHz)",
        "gear_preset_hint": "切换预设会一次性填充“高级”选项中的参数，您仍可随时手动微调。",
        # Variants
        "section_variants": "IR 生成算法",
        "group_recommended": "推荐",
        "group_repo_baselines": "原仓库基线算法",
        "group_octave_pure_py": "Octave 纯 Python 实现",
        "variant_merged_name": "Merged（GEQ 融合）",
        "variant_merged_desc": "兼顾 Vic 最小相位匹配与 Octave GEQ 润色，箱体共鸣自然顺滑。",
        "variant_vic_orig_name": "Vic Original",
        "variant_vic_orig_desc": "原版分窗 FFT 最小相位频响匹配，支持分数倍频程平滑。",
        "variant_cuki_py_std_name": "Cuki Py Std",
        "variant_cuki_py_std_desc": "线性相位 Cuki 频谱匹配，中频清晰扎实。",
        "variant_cuki_py_m_name": "Cuki Py M",
        "variant_cuki_py_m_desc": "最小相位 Cuki 匹配，无预振铃、瞬态响应迅速。",
        "variant_cuki_py_bld_name": "Cuki Py Blend",
        "variant_cuki_py_bld_desc": "混合相位 Cuki IR，柔和瞬态边缘同时保留温暖度。",
        "variant_octave_geq_name": "Octave GEQ",
        "variant_octave_geq_desc": "纯 Python 1/3 倍频程图示均衡匹配，不做相位校正。",
        "variant_octave_mph_name": "Octave MPh",
        "variant_octave_mph_desc": "最小相位 Octave GEQ 匹配，低延迟、手感直接有力。",
        "variant_octave_itp_name": "Octave ITP",
        "variant_octave_itp_desc": "插值相位 Octave GEQ 匹配，使频段过渡更加圆润。",
        "variant_octave_jf45_name": "Octave JF45",
        "variant_octave_jf45_desc": "长窗口 45 度相位变体（需要 51 秒以上音频以获得完整帧）。",
        # Actions & progress
        "generate_btn": "生成 IR",
        "cancel_btn": "取消",
        "status_idle": "就绪",
        "status_progress": "正在处理: {stage} ({pct}%)",
        "status_cancelling": "正在取消...",
        "status_cancelled": "已取消生成。",
        "status_done": "完成 — 推荐: {winner}",
        "status_done_no_winner": "完成 — 未生成有效 IR。",
        "status_error": "错误: {msg}",
        "stage_loading": "加载并校验音频",
        "stage_variant:merged": "计算 Merged IR",
        "stage_variant:vic_orig": "计算 Vic Original IR",
        "stage_family:cuki_py": "计算 Cuki Python 系列",
        "stage_family:octave_geq": "计算 Octave GEQ/MPh/ITP",
        "stage_variant:octave_jf45": "计算 Octave JF45",
        "stage_evaluating": "评估频谱匹配精度",
        "stage_audition": "准备 A/B 试听缓冲",
        "stage_exporting": "导出 WAV 与对比图",
        "stage_done": "全部完成",
        # Advanced options
        "section_format": "导出格式与 DSP 参数",
        "bit_depth_label": "位深:",
        "bit_depth_PCM_16": "16-bit PCM（经典效果器）",
        "bit_depth_PCM_24": "24-bit PCM（推荐）",
        "bit_depth_FLOAT": "32-bit 浮点（DAW / 存档）",
        "ir_length_label": "IR 长度 (采样点):",
        "sample_rate_label": "目标采样率:",
        "sample_rate_keep": "保持原始",
        "smoothing_label": "平滑度 (Merged / VicOrig):",
        "smoothing_0": "无 (0)",
        "smoothing_1_6": "1/6 倍频程",
        "smoothing_1_3": "1/3 倍频程（默认）",
        "smoothing_1_2": "1/2 倍频程",
        "smoothing_1": "1 倍频程",
        "normalization_label": "归一化方式:",
        "normalization_peak_095": "峰值 -0.45 dBFS (0.95)",
        "normalization_unity_rms": "单位 RMS（响度对齐）",
        "compat_notes_title": "硬件兼容性说明",
        "compat_notes_body": (
            "• 大多数 IR 效果器（HX Stomp、Nux Pulse、Sonicake、TC Impulse）支持 "
            "48 kHz 或 44.1 kHz 的 16-bit/24-bit 单声道 WAV。\n"
            "• 1024 采样点（48 kHz 下约 21 ms）适合精简槽位；2048 采样点（约 43 ms）"
            "能保留更完整的低频琴体共鸣。\n"
            "• 平滑度参数仅作用于 Merged 和 Vic Original。"
        ),
        # Right column: banner, audition, plot, results, log
        "winner_banner_empty": "推荐最优: —",
        "winner_banner_value": "推荐最优: {name} (RMSE {rmse:.2f} dB, MaxDev {max_dev:.2f} dB)",
        "audition_title": "A/B 试听（等响度对齐）",
        "audition_play": "播放",
        "audition_pause": "暂停",
        "audition_pickup": "拾音器",
        "audition_mic": "麦克风",
        "audition_export_previews": "导出试听 WAV",
        "audition_unavailable": "无法启用实时播放 ({reason})，请改用“导出试听 WAV”。",
        "audition_no_buffers": "请先生成 IR 后再进行试听。",
        "audition_exported": "试听 WAV 已导出至: {path}",
        "audition_export_failed": "导出试听 WAV 失败: {reason}",
        "plot_empty_hint": "生成完成后，此处将显示频响对比图。",
        "results_title": "生成结果",
        "col_variant": "算法",
        "col_status": "状态",
        "col_rmse": "RMSE (dB)",
        "col_max_dev": "最大偏差 (dB)",
        "col_file": "输出文件 / 说明",
        "status_badge_ok": "成功",
        "status_badge_skipped": "已跳过",
        "status_badge_error": "失败",
        "log_toggle_show": "显示日志",
        "log_toggle_hide": "隐藏日志",
        "open_folder_btn": "打开输出文件夹",
        "open_folder_missing": "输出文件夹尚未创建。",
        # Validation / UI messages
        "err_missing_files": "请先选择拾音器和麦克风 WAV 文件。",
        "err_no_variants": "请至少选择一种 IR 算法。",
        "err_open_folder": "无法自动打开文件夹: {path}",
        "tkinter_missing_hint": (
            "当前 Python 环境缺少 tkinter。\n"
            "Debian/Ubuntu Linux 请执行: sudo apt-get install python3-tk\n"
            "Fedora 请执行: sudo dnf install python3-tkinter\n"
            "您也可以直接使用命令行版本: uv run acoustic-ir-cli <pickup.wav> <mic.wav>"
        ),
        # Preflight diagnostic codes (matching io.py)
        "diag_file_unreadable": "无法读取音频文件 ({role}): {path} ({reason})",
        "diag_duration_exceeds_limit": "{role} 音频时长 ({duration_sec:.1f}s) 超过上限 ({max_duration_sec:.0f}s)。",
        "diag_unsupported_resample_ratio": "不支持 {role} 的采样率转换比例 ({orig_sample_rate} -> {target_sample_rate} Hz)。",
        "diag_multichannel_extracted": "{role} 包含 {channels} 个声道，已自动提取第 1 声道（单声道）。",
        "diag_silent_audio": "{role} 音频几乎静音或低于阈值。",
        "diag_non_finite_audio": "{role} 音频包含 NaN 或 Inf 异常采样值。",
        "diag_clipping_detected": "{role} 音频检测到 {clipped_samples} 个削波采样点 ({ratio_pct:.2f}%)。",
        "diag_sample_rate_mismatch": "采样率不一致：拾音器为 {piezo_sample_rate} Hz，麦克风为 {mic_sample_rate} Hz。",
        "diag_nonstandard_hardware_rate": "采样率 {sample_rate} Hz 对部分硬件效果器非标准（推荐 44.1 / 48 kHz）。",
        "diag_low_correlation": "拾音器与麦克风相关性较低 ({correlation_score:.2f})，请确认两者来自同一遍演奏。",
        "diag_low_headroom_pcm16": "归一化后的 IR 峰值偏低 ({peak_dbfs:.1f} dBFS)，不利于 16-bit 导出；建议改用 24-bit 或峰值归一化。",
        # Plot labels
        "plot_mic_label": "目标麦克风",
        "plot_title_top": "频率响应（平滑，响度对齐）",
        "plot_ylabel_top": "电平 (dB)",
        "plot_title_bottom": "相对目标麦克风残差（0 dB = 完全匹配）",
        "plot_xlabel": "频率 (Hz)",
        "plot_ylabel_bottom": "误差 (dB)",
    },
}


def t(key: str, lang: str = "en", **kwargs: object) -> str:
    """Look up a localized string for ``key`` in ``lang`` (fallback to ``en`` then ``key``)."""
    table = STRINGS.get(lang, STRINGS["en"])
    template = table.get(key, STRINGS["en"].get(key, key))
    if kwargs:
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template


def plot_labels_for(lang: str) -> dict[str, str]:
    """Return localized plot label dictionary compatible with ``build_comparison_figure``."""
    return {
        "mic_label": t("plot_mic_label", lang),
        "title_top": t("plot_title_top", lang),
        "ylabel_top": t("plot_ylabel_top", lang),
        "title_bottom": t("plot_title_bottom", lang),
        "xlabel": t("plot_xlabel", lang),
        "ylabel_bottom": t("plot_ylabel_bottom", lang),
    }
