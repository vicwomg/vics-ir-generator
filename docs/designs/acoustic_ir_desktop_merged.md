# Acoustic IR Generator — Local Desktop Merged Edition (Vic + Cuki Octave GEQ)

*   **Author:** lj5409
*   **Status:** Proposed
*   **Date:** 2026-12-26

--------------------------------------------------------------------------------

## Overview

本设计规划在 `lj5409/Acoustic-IR-generator` 的 `GEQ-combination` 分支上，面向单人本机使用场景，新增一套基于 Python 的本地桌面脉冲响应（IR）生成与对比工具（不改动现有 `static/` 浏览器网页端与 `api.py` 后端服务）。

用户只需准备同一场木吉他演奏同步录制的两个单声道 WAV 文件（拾音器直录 `Pickup` 与麦克风录声 `Mic`，推荐时长 60–75 秒），即可通过默认英文、支持一键切换中文的本地桌面界面，一次性生成“新融合版”以及来自 Vic、Cuki Python 和 Cuki Octave（纯 Python 复现，无需安装 GNU Octave）的全部 9 项对照 IR，在界面内按等响度即时盲听对比，并将兼容主流硬件效果器与 DAW 插件的 WAV 文件导出到独立目录。

## The Problem

木吉他压电/拾音器直录声音通常带有发干、发扁和中高频刺耳感，而现场又难以直接架设麦克风收音。目前开源社区里最常用的三个声学 IR 生成项目（`Cuki-IR-generator` Octave 版、`Cuki-IR-generator-Python`、`vics-ir-generator`）各有明显短板，单独使用任何一个都无法在“音色最贴近麦克风录音”与“本机易用、硬件通用”两件事上同时达标：

1.  **算法保真度各自残缺**：
    *   **Cuki Octave 版**拥有更严谨的串联二阶 Peaking EQ（`Q=4`）3 轮闭环迭代拟合，但依赖安装 GNU Octave 运行环境，前端缺少分数倍频程平滑，且源码中存在功率谱双倍 A 计权缺陷、固定 `10s–20s` 峰值归一化参考窗（遇单次磕碰或打品即造成数 dB 偏移），以及 512/1024 点短 IR 下粗粒度 FFT 频点碰撞问题。
    *   **Cuki Python 版**去掉了 Octave 依赖，但把串联迭代 Peaking EQ 简化成了单次并联二阶 Butterworth 带通叠加，相邻频段相位干涉造成中高频染色偏亮；同时不做平滑和最小相位处理，且硬编码 `10s–20s` 参考区间，录音短于 20 秒即崩溃。
    *   **Vic 原版（`vics_ir_generator.py`）**引入了 1/3 倍频程平滑与倒谱最小相位转换，听感更自然且零延迟，但后端沿用了 Cuki Python 的并联带通染色；且其第一阶段隐藏了多项影响保真度的缺陷——每秒切片被无窗截断丢弃 95%–99% 采样、双边数组平滑破坏共轭对称性将高频折回低频、跨 60 秒复数平均易因身体轻微晃动造成高频相位抵消、无补零倒谱产生时域混叠，以及 `mode='same'` 卷积使参考信号错位半个 IR 长度。
2.  **硬件兼容性与导出细节存在隐患**：`vics_ir_generator.py` 调用 `soundfile.write` 未显式指定 `subtype`，实际输出 16-bit PCM；各项目默认输出位深、采样率与峰值电平不一致（峰值归一化 `0.95`/`0.99` 在不同 IR 间可造成 `6–15 dB` 感知音量跳变），易导致硬件效果器拒绝读取、截断或输入过载。
3.  **不懂 IR 原理的吉他手缺少可靠选型闭环**：仅凭多条原始 Welch 频响曲线和未做响度对齐的误差指标，非 DSP 用户无法判断哪一个 IR 真正更像麦克风、是否存在空心感或瞬态软化；把多份文件逐个拷进 DAW 或效果器试听门槛高，且音量不一致会误导主观听感。

**核心解法**：在 `GEQ-combination` 分支构建一套与遗留代码解耦的本地桌面工具，把三个项目中最有利于贴近麦克风的机制融合并修复两阶段缺陷形成 **New Merged** 算法，同时保留全部遗留对照变体供多选横评，并提供目标效果器预设、输入前置体检、留出验证段上的等响度实时 A/B 试听与响度对齐双面板频响误差图。

## Goals

*   **核心音色保真度可量化提升**：新融合版（`Merged`）结合两阶段深度修复与 Octave 串联 Peaking EQ 闭环拟合，在 512 / 1024 / 2048 / 4096 点全长度上，对已知目标传递函数（含静音与磕碰干扰）的留出验证段吉他频段（70 Hz–16 kHz）1/3 倍频程 RMSE 显著优于 Vic 原版与未修正 Octave 融合基线（干净及常见磕碰仿真下保持 `< 1.0 dB`），同时保持最小相位零延迟起音与干净尾音衰减。
*   **全部 9 项对照变体单次多选生成与故障隔离**：用户在界面内可任意多选 `Merged`、`Vic_Orig`、`CukiPy_Std`、`CukiPy_M`、`CukiPy_Std_Bld`、`Octave_GEQ`、`Octave_MPh`、`Octave_itp`、`Octave_JF45`；所有 Octave 变体以纯 Python 实现（零外部 Octave 依赖）；当某变体不满足时长前提（如 `< 51 秒` 的 `Octave_JF45` 或 `< 20 秒` 的 Cuki Python）时仅跳过该项并给出明确提示，不中断其余变体。
*   **本机极简交互与双语支持**：基于 Python 标准库 `tkinter` 提供开箱即用的桌面界面，**默认英文、支持界面内一键切换中文**；内置推荐录制时长（60–75 秒）引导、输入前置体检（采样率、声道、时长、削波、相关性）与常见效果器预设，同时折叠保留完整自定义参数。
*   **硬件效果器与插件广泛兼容**：默认导出 **24-bit PCM** 标准 RIFF 单声道 WAV、**2048 点**、保持原采样率；支持在界面选择位深（16-bit PCM / 24-bit PCM / 32-bit float）、IR 长度（512 / 1024 / 2048 / 4096）、目标采样率（保持原样 / 44.1 kHz / 48 kHz，输入端前置重采样）、平滑度（0 / 1/6 / 1/3 / 1/2 / 1 倍频程）以及导出电平模式（传统峰值归一化 `0.95` / 等响度安全电平），输出到带时间戳的独立目录并使用无冲突短 ASCII 文件名。
*   **直观的听感与频响双闭环验证**：在留出验证段（录音末尾 15%–20%）上提供基于 `sounddevice` 的界面内等响度实时 A/B 试听（原拾音器 / 目标麦克风 / 各候选 IR 之间 5 ms 淡变即时切换，设备不可用或 ASIO 独占时自动降级为导出等响度试听 WAV），并生成响度对齐的双面板对比图（平滑频响叠加 + 0 dB 误差残差图）及 1/3 倍频程 RMSE / 最大频段偏差汇总表。
*   **零破坏向后兼容与无头可测性**：现有 `static/` 浏览器端、`api.py`、`vics_ir_generator.py` 与 `cuki_ir_core.py` 的对外接口及 `node --test tests/dsp.test.mjs` 保持 100% 通过；新引擎与 GUI 完全解耦并配套无头 Python 自动化测试（不依赖 `$DISPLAY` 或音频设备）。

## Non-Goals

*   **不改动网页端与 Web 服务**：不修改或同步 `static/`（`dsp.js`、`index.html`、`worker.js`）及 `api.py`。
*   **不依赖本机 GNU Octave**：不调用外部 `octave` 命令行，也不打包 Octave 运行时。
*   **不实现现场防啸叫变体（`_Fbk`）**：`_Fbk` 故意在 800 Hz 以下砍掉箱体共振并低切，会主动偏离真实麦克风音色，不在本次范围内。
*   **不提供软件内实时录音功能**：不接入多轨录音/音频接口采集流程，输入始终为已录好的成对 WAV 文件。
*   **不做立体声或多麦克风空间混响 IR**：输出严格为适用于吉他效果器/插件的单声道 IR。

## Open Questions

当前无未决架构问题。先前列出的 3 项架构决策均已由作者拍板并固化至下方 `Technical Plan`：
1. 遗留边界：**冻结根目录旧脚本不动**，在 `acoustic_ir/dsp/` 内维护纯内存基线实现并通过一致性测试校验。
2. 新融合版第一阶段估计器：**重叠窗正则化 Welch 功率谱幅度比**（`sqrt(S_mm / (S_pp + λ))`）。
3. 平滑度与第二阶段配合：**第二阶段固定执行 1/3 倍频程（`Q=4`）Peaking EQ**，平滑度滑块仅控制第一阶段细微频谱纹理。

## Critical User Journeys (CUJs)

### CUJ 1: 不懂 IR 原理的吉他手首次生成并选出最像麦克风的硬件可用 IR

*   **Given**: 用户在个人电脑上已同步录制好 60–75 秒的木吉他单声道 `pickup.wav` 与 `mic.wav`（同一场演奏），通过 `uv run` 启动本地桌面工具（默认英文界面，可右上角一键切为中文）。
*   **When**: 用户选入 Pickup 与 Mic 两个 WAV 文件，界面前置体检显示绿色通过；用户选用目标效果器预设（如 `Universal Pedal: 48 kHz / 24-bit / 2048`），保持默认勾选（含 `Merged` 与主要对照项）与默认或等响度导出设置，点击 `Generate`。
*   **Then**: 后台工作线程在不卡死界面的前提下完成前置重采样、各变体生成与留出验证段评估；结果区高亮推荐最佳匹配项并展示平滑双面板频响/误差图与 RMSE 表；用户直接在窗口内点击切换 `Original Pickup` / `Target Mic` / 各候选 IR 等响度试听 10–12 秒验证段，用耳朵确认胜出者后打开独立时间戳结果目录，直接将硬件友好命名的 24-bit WAV 导入效果器或插件。

### CUJ 2: 全量 9 项变体深度对比与自定义硬件规格导出

*   **Given**: 用户拥有一段 65 秒的 44.1 kHz 或 48 kHz 成对木吉他录音，希望同时横向比较新融合版、Vic 原版、Cuki Python 全部 3 项以及 Cuki Octave 全部 4 项（含 `Octave_JF45`）。
*   **When**: 用户在分组多选列表中勾选全部 9 项，展开自定义参数设置 `1024` 点（适配短槽位效果器）、`24-bit PCM`、`48 kHz` 与 `Unity Loudness (Safe)`，点击 `Generate`。
*   **Then**: 引擎先将输入双轨前置重采样至 48 kHz，共享上游公共分析缓存并逐一生成全部 9 项 1024 点最小相位/原味 IR，全部按无冲突短 ASCII 文件名写入独立结果文件夹，同时保存高清双面板对比图 PNG 与指标汇总，用户可在图表与试听区逐项对比差异。

### CUJ 3: 录音时长不足、格式异常或音频驱动受限时的容错降级

*   **Given**: 用户提供了 25 秒的短录音（或其中一轨为立体声 / 采样率不一致 / 存在轻度削波），且运行环境缺少 Linux `libportaudio2` 或 Windows 音频设备正被 DAW 的独占 ASIO 驱动占用。
*   **When**: 用户加载文件并勾选全部 9 项（包含需要 `>= 51 秒` 的 `Octave_JF45`）点击生成，并尝试在界面内试听。
*   **Then**: 前置体检明确列出格式/削波/时长提醒（双声道给出单声道提取提示、采样率不一致给出明确报错或目标重采样引导）；生成阶段自动跳过不满足 51 秒门槛的 `Octave_JF45` 并在状态列注明原因，其余 8 项正常生成导出；当 `sounddevice` 无法打开输出流时，界面不报错崩溃，而是显示设备不可用提示并提供一键导出等响度 10 秒试听 WAV 供用户双击播放对比。

## Technical Plan (Architecture)

### 1. 系统分层与单向依赖架构

新功能以独立 Python 包 `acoustic_ir/` 落地在 `GEQ-combination` 分支上，与仓库原有的根目录遗留文件彻底隔离（按决策 1，冻结 `vics_ir_generator.py`、`cuki_ir_core.py`、`api.py`、`static/` 及 `tests/dsp.test.mjs` 零改动）。层间严格遵守单向依赖，核心 DSP、分析与导出模块禁止导入 `tkinter`、`matplotlib.pyplot`、`sounddevice` 或 `api.py`（避免 `api.py` 顶层 `matplotlib.use('Agg')` 污染后端，并保证无头测试与 CLI 不依赖 `$DISPLAY` 或音频驱动）。

```text
+-------------------------------------------------------------------------+
|  Entry Points:  acoustic_ir/gui/ (tkinter + TkAgg)  | acoustic_ir/cli.py |
+------------------------------------+------------------------------------+
                                     | GenerationRequest / ExportConfig
                                     v
+-------------------------------------------------------------------------+
|  acoustic_ir/service.py                                                 |
|  - Job orchestration, train/val split, shared stage caching             |
|  - Per-variant fault isolation (ok / skipped / error)                   |
|  - Cooperative progress callback & threading.Event cancellation         |
+-----------+------------------------+------------------------+-----------+
            |                        |                        |
            v                        v                        v
+---------------------+  +-----------------------+  +---------------------+
| acoustic_ir/io/     |  | acoustic_ir/dsp/      |  | acoustic_ir/analysis|
| - audio_io.py       |  | - registry.py (9 specs|  | - metrics.py        |
|   (load, preflight, |  | - filters.py (SOS/PEQ)|  |   (gain-aligned     |
|    resample_poly)   |  | - merged.py (New DSP) |  |    1/3-oct RMSE)    |
| - export.py         |  | - legacy.py (Vic/Cuki)|  | - plotting.py       |
|   (PCM16/24/FLOAT,  |  | - octave.py (4 ports) |  |   (OO Figure 2-panel|
|    naming, manifest)|  | (Pure NumPy / SciPy)  |  |    smoothed+err)    |
+---------------------+  +-----------------------+  +---------------------+
                                                              |
                                                              v
                                                    +---------------------+
                                                    | acoustic_ir/audio/  |
                                                    | - audition.py       |
                                                    |   (sounddevice 5ms  |
                                                    |    xfade + WAV      |
                                                    |    export fallback) |
                                                    +---------------------+

Frozen Legacy Surfaces (Untouched):
vics_ir_generator.py | cuki_ir_core.py | api.py | static/ | tests/dsp.test.mjs
```

### 2. 核心数据契约与 9 项变体声明式注册表

所有层通过强类型 dataclass（`acoustic_ir/models.py`）交换数据，将**内存计算（Compute）**与**磁盘导出（Export）**及**界面展示（View）**分离：

*   **`AudioTrack` & `PreflightReport`**：记录单声道 `float64` 样本数组、原/目标采样率、原声道数、时长、峰值 dBFS、削波样本数、GCC-PHAT 估计时延、双轨相关性评分以及分级的 `warnings` / `errors`。
*   **`GenerationRequest`**：包含 `piezo_path`、`mic_path`、`output_dir`、`selected_variants: list[str]`、`ir_length`（`512/1024/2048/4096`，默认 `2048`）、`target_sample_rate`（`None` 保持原样 / `44100` / `48000`）、`bit_depth`（`"PCM_24"` 默认 / `"PCM_16"` / `"FLOAT"`）、`smoothing`（`0.0, 1/6, 1/3, 1/2, 1.0`，默认 `1/3`）、`normalization`（`"peak_095"` 默认 / `"unity_rms"`）。
*   **`VariantSpec` 注册表（`acoustic_ir/dsp/registry.py`）**：统一驱动 UI 分组复选框、前置时长校验、批处理调度、图表图例与导出文件名，避免散落的 `if/elif` 分支：

| Group | Variant ID | Filename Token | Default Checked | Uses Smoothing | Min Duration | Input Split |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| Recommended | `merged` | `Merged` | Yes | Yes | `>= 4s` | 前 80%–85% 训练（`< 25s` 回退全段） |
| Repo Baselines | `vic_orig` | `VicOrig` | Yes | Yes | `>= 2s` | 全段（忠实基线） |
| Repo Baselines | `cuki_py_std` | `CukiPy_Std` | Yes | No | `>= 20s` | 全段（忠实基线） |
| Repo Baselines | `cuki_py_m` | `CukiPy_M` | Yes | No | `>= 20s` | 全段（忠实基线） |
| Repo Baselines | `cuki_py_bld` | `CukiPy_StdBld` | Yes | No | `>= 20s` | 全段（忠实基线） |
| Cuki Octave (Pure Py) | `octave_geq` | `Octave_GEQ` | Yes | No | `>= 20s` | 全段（忠实基线） |
| Cuki Octave (Pure Py) | `octave_mph` | `Octave_MPh` | Yes | No | `>= 20s` | 全段（忠实基线） |
| Cuki Octave (Pure Py) | `octave_itp` | `Octave_itp` | No | No | `>= 20s` | 全段（忠实基线） |
| Cuki Octave (Pure Py) | `octave_jf45` | `Octave_JF45` | No | No | `ceil(17 * 131072 / fs)`（44.1k 约 51s / 48k 约 47s） | 全段（忠实基线） |

*   **`VariantOutcome` & `GenerationResult`**：每个变体独立返回 `status`（`ok` / `skipped` / `error`）、原始与归一化后的 `float64` IR 数组、验证指标（`rmse_guitar_db`、`max_dev_guitar_db`、`raw_gain_offset_db`、`is_holdout`）、诊断统计（活跃帧数、限幅频段数、耗时）及跳过/失败原因。任何单个变体的时长不足或异常仅标记该项，不中断整批任务。

### 3. 输入前置处理、重采样与留出验证切分

1.  **解码与单声道规范化（`acoustic_ir/io/audio_io.py`）**：以 `soundfile.read(path, dtype="float64", always_2d=True)` 读取。若输入为多声道，提取第 0 声道并在 `PreflightReport` 中发出可见提示（不静默丢弃）。
2.  **采样率校验与前置重采样**：
    *   选择 `Keep Original`（`target_sample_rate=None`）时，严格校验 `fs_piezo == fs_mic`；若不一致则阻止运行并提示改选 `44.1 kHz` 或 `48 kHz` 自动统一采样率。
    *   选择目标采样率（`44100` 或 `48000`）时，**在进入任何 DSP 之前**对采样率不匹配的输入轨执行 `scipy.signal.resample_poly(x, target_fs // g, orig_fs // g)`（`g = gcd(target_fs, orig_fs)`），确保生成的 IR 原生处于目标采样率、精确满足 `ir_length` 且无事后重采样引入的前振铃。
    *   当 `Keep Original` 检测到非常规硬件采样率（非 `44100` 且非 `48000`）时在 UI 提示效果器兼容风险。
3.  **长度对齐与前置体检**：双轨截齐至公共长度 `Nb = min(len(piezo), len(mic))`；执行静音检测（RMS `< -60 dBFS`）、削波比例检测（`|x| >= 0.999` 占比 `> 0.1%`）、GCC-PHAT 互相关粗时延与相关性检查（捕捉误选不同步录音或错选同一文件）。
4.  **训练 / 留出验证切分**：当 `Nb / fs >= 25.0` 时，划出末尾 `val_len = min(int(12 * fs), int(0.20 * Nb))` 作为统一评估与 A/B 试听片段（`train_end = Nb - val_len`）。`Merged` 仅在 `[:train_end]` 上拟合两阶段参数，在 `[train_end:Nb]` 上做无偏验证；遗留基线接收全段 `[:Nb]` 以保证 60 秒录音可完整跑通含 `Octave_JF45` 在内的全部 9 项，并在指标表中以 `Hold-out` 列明确标注。

### 4. DSP 管线详细数学规格

#### 4.1 新融合版管线（`acoustic_ir/dsp/merged.py`）

先对训练副本去直流偏置（`x - mean(x)`），再顺序执行以下两阶段：

*   **Stage 1 — 全局对齐 + 重叠窗正则化 Welch 幅度比 + 对称平滑 + 补零最小相位**：
    1.  **全局粗时延对齐**：在训练段活跃中段做 GCC-PHAT 互相关（最大搜索时延 `±50 ms`），对齐 `piezo` 与 `mic` 以防麦克风物理距离或 DAW 偏移导致分帧失配。
    2.  **重叠窗分帧与双轨活跃门限**：取 `nfft = max(8192, 4 * ir_length)`、`hop = nfft // 2` 与 Hann 窗遍历全部训练音频。仅保留双轨均满足 `rms >= 0.1 * percentile_90(rms)` 的活跃帧（若少于 4 帧则回退全部非零帧）。
    3.  **正则化 Welch 功率谱幅度比（决策 2 — 方案 B）**：在单边正频谱（`rfft`，索引 `0 .. nfft//2`）上分别求平均功率谱 $S_{pp}(f)$ 与 $S_{mm}(f)$；取吉他频段 `70 Hz – 16 kHz` 内 $S_{pp}$ 的 10 分位值构造正则化底噪保护 $\lambda = 0.5 \cdot P_{10}(S_{pp}) + 10^{-12}$，计算 $|H_1(f)| = \sqrt{S_{mm}(f) / (S_{pp}(f) + \lambda)}$。该估计器不跨帧平均复数相位，彻底免疫录制期间身体晃动。
    4.  **单边共轭安全对数平滑**：当 `smoothing > 0` 时，仅在单边正频谱 `i = 1 .. nfft//2` 上，对每个频点取倍频程索引窗口 `[i * 2^(-frac/2), i * 2^(+frac/2)]`（截断至 `[1, nfft//2]`），用前缀和在 $O(N)$ 内计算 `log(|H_1| + 1e-12)` 均值后指数还原，彻底修复 Vic 原版遍历双边数组破坏共轭对称性的缺陷。
    5.  **4x–8x 补零倒谱最小相位重建**：将单边平滑幅度镜像拼出长度 `n_cep = nfft`（`>= 4 * ir_length`）的完整偶对称幅度谱，计算实倒谱 `ifft(log(mag + 1e-10)).real`，施加因果最小相位窗（`w[0]=1, w[1:n_cep//2]=2, w[n_cep//2]=1, w[n_cep//2+1:]=0`），逆变换回时域后截取前 `ir_length` 点，末尾 10% 施加线性淡出并峰值归一化至 `0.95`，得 `ir_stage1`。

*   **Stage 2 — 固定 1/3 倍频程（`Q=4`）闭环真实截断 FIR 串联 Peaking EQ（决策 3 — 方案 A）**：
    1.  **扩展 ISO 1/3 倍频程频带表（`acoustic_ir/dsp/filters.py`）**：取 `x = 1..44`、`G = 10^(3/10)`、`fm = 1000 * G^((x-30)/3)`、`f1 = fm * G^(-1/6)`、`f2 = fm * G^(+1/6)`，保留严格满足 `f2 >= 20` 且 `f2 < 0.99 * (fs / 2)` 的频段（在 48/96 kHz 下包含 20 kHz 频段，使 `> 18 kHz` 防放大保护切实生效）。
    2.  **因果对齐卷积与连续 SOS 滤波**：使用 `proc = scipy.signal.oaconvolve(p_train, ir_stage1, mode='full')[:len(p_train)]` 保持采样点 0 因果对齐（修复 `mode='same'` 提前半个 IR 长度的错位）。对每个频段用 `butter(2, [f1, f2], btype='bandpass', fs=fs, output='sos')` 生成数值稳定的二阶级联滤波器，对整段连续 `m_train` 与 `proc` 执行一次 `sosfilt`（消除逐帧启动瞬态与高采样率低频多项式病态）。
    3.  **双门限活跃帧中位数差分与频段保护**：将滤波后信号按 1 秒切帧；筛选同时通过宽带活跃门限（双轨均 `>= 0.1 * percentile_90`）且通过单频段信噪比门限（该帧频段能量 `>= 4.0 * percentile_10` 即高于该频段底噪 `+6 dB`，不足 3 帧时回退宽带活跃帧或全底噪时置 `0 dB`）的帧，计算 `g0[k] = median(10*log10(P_mic_k + 1e-12) - 10*log10(P_proc_k + 1e-12))`。随后减去 `80 Hz – 12 kHz` 频段均值使 `g0` 归零，钳位至 `[-24, +24] dB`，并对 `fm < 60 Hz` 或 `fm > 18000 Hz` 施加 `g0[k] = min(g0[k], 0.0)`（允许衰减，禁止正向放大低频隆隆声与极高频嘶声）。
    4.  **5 轮阻尼闭环真实有限长 FIR 拟合**：采用已核验的 `Cuki_IR_gen1t.m` 二阶 Peaking EQ（`Q=4`）系数公式，串联 `lfilter` 作用在 `ir_stage1`（得 `ir_cand`）与长度 `ir_length` 的单位脉冲 `delta`（得 `ir_eq`）上；每轮对 `ir_cand` 与 `ir_eq` **同步施加 5% 线性尾部淡出**（`fade_len = max(16, int(ir_length * 0.05))`），再用 `scipy.signal.freqz(ir_eq, [1.0], worN=cf, fs=fs)` 在精确中心频率 `cf` 上直接求解**真实截断且淡出后的有限长 FIR 频响** `gain_eq_actual`（彻底消除 512/1024 点短 IR 下的 FFT bin 碰撞与无限长 IIR 失配）。以阻尼步长 `dgain -= 0.5 * (gain_eq_actual - g0)` 迭代 5 轮，每轮对总增益 `g0 + dgain` 同样执行 `±24 dB` 及 `<60 Hz` / `>18 kHz` 正增益保护，并记录吉他频段残差最小的 `best_ir` 作为最终输出。

#### 4.2 遗留基线与纯 Python Octave 复现（`legacy.py` & `octave.py`）

*   **Vic Original（`legacy.py`）**：忠实复现 `vics_ir_generator.py` 两阶段计算逻辑（保留其 1 秒切片、双边平滑、并联 Butterworth 带通与 `±24 dB` 限幅），仅修补不等长输入截齐与有限值保护，确保与冻结的根目录 `vics_ir_generator.py` 数值对齐。
*   **Cuki Python 3 项（`legacy.py`）**：忠实复现 `cuki_ir_core.py`（`3*fs` 偏移、`Nbmax = floor(Nb/fs) - 10`、黑曼窗、`10s–20s` 切片并联带通），将慢速 Python `sum()` 和 `np.convolve` 替换为数值等价的 `np.sum` 和 `oaconvolve`，并在多选时共享第一阶段 `IR2` 计算缓存。
*   **Cuki Octave 4 项（`octave.py`，纯 Python）**：严格依据已核验的上游 `kienphanhuy/Cuki-IR-generator`（`Cuki_IR_gen1t.m`）公式实现：`2*fs` 偏移、`bp_synth` 2 阶带通与 `oct_spectrum2`（保护奇数长度 `alphaA` 拼接不越界）、3 轮 `Q=4` 串联 Peaking EQ 产出 `Octave_GEQ`（共享底座缓存），在此之上分别导出 J.O. Smith `clipdb(-100)+fold` 的 `Octave_MPh` 与复数谱对数网格线性插值的 `Octave_itp`；独立实现 Jon Fields 算法 `Octave_JF45`（`ss = 2^17`、`nstart=3, nstep=2, nlast=17`、`-65 dB` 近零置 1、截断至 `ir_length`）。

### 5. 电平归一化、WAV 硬件安全导出与无冲突命名

*   **电平策略（`acoustic_ir/io/export.py`）**：
    *   `peak_095`（默认）：`ir = ir / max(abs(ir)) * 0.95`。
    *   `unity_rms`（等响度安全电平）：在活跃参考段 `p_ref` 上计算 `scale = rms(p_ref) / (rms(oaconvolve(p_ref, ir)[:len(p_ref)]) + 1e-12)`，按安全上限截断 `scale = min(scale, 0.95 / max(abs(ir)), 0.98 / max(abs(convolved)))`，确保开启 IR 前后音量一致且不推爆效果器输入；若与 `PCM_16` 同时选中且最终峰值 `< -18 dBFS`，在 UI 给出 16-bit 量化余量提示。
*   **WAV 写入安全契约**：写入前断言 `ir.ndim == 1`、`len(ir) == ir_length`、`np.all(np.isfinite(ir))`、`max(abs(ir)) <= 1.0`；显式指定 `format="WAV"` 与 `subtype`（`"PCM_24"` / `"PCM_16"` / `"FLOAT"`）；采用先写临时文件再 `os.replace` 原子落盘，防止取消任务留下损坏 WAV。
*   **输出目录与命名规范**：默认在 Pickup 所在目录自动创建带时间戳的独立子目录 `IR_Output_YYYYMMDD_HHMMSS/`（用户可改）；文件名严格采用短 ASCII 硬件安全格式：`<stem>_<token>_<rate>_<len>_<bits>[_uni].wav`（例如 `guitar_Merged_48k_2048_24b.wav`、`guitar_Octave_GEQ_44k1_1024_24b_uni.wav`），采样率由整数精确映射（`44k1`、`48k`、`96k`、`192k`，杜绝旧代码 `str(fs/1000)[0:2]` 截断 bug）；目录内同时保存 `comparison_plot.png` 与 `run_summary.json`（含参数、验证 RMSE 排名与推荐文件名）。

### 6. 响度对齐评估、双面板图表与实时 A/B 试听

*   **评估指标（`acoustic_ir/analysis/metrics.py`）**：在评估片段 `[train_end:Nb]` 上因果卷积各候选 IR，统一使用 `sosfilt` 1/3 倍频程频带能量，计算 `raw_gain_offset_db = mean((S_cand - S_mic)[80..12000])` 后归零对齐，输出吉他频段（`70 Hz – 16 kHz`）的 `rmse_guitar_db`、`max_dev_guitar_db` 与 `raw_gain_offset_db`。每个候选 IR 卷积后的长数组在算完指标与 Welch 谱后立即释放，控制峰值内存。
*   **双面板面向对象图表（`acoustic_ir/analysis/plotting.py`）**：仅使用 `matplotlib.figure.Figure`（零 `pyplot` 调用），主线程嵌入 `FigureCanvasTkAgg` 并支持导出 300 DPI PNG：
    *   **上图（60% 高度）**：1/6 倍频程平滑且响度对齐的 Welch 频响叠加（`20 Hz – 20 kHz` 对数横轴，纵轴范围仅按 `20–20000 Hz` 内数据自适应），图例标注各曲线的吉他频段 `RMSE (dB)`。
    *   **下图（40% 高度）**：以 `0 dB` 为中心的残差曲线（`IR - Mic`，含 `±3 dB` 参考带），确保最多 9 条曲线叠加时依然清晰可辨。
    *   配置跨平台字体回退链（`DejaVu Sans`、`Microsoft YaHei`、`SimHei`、`Noto Sans CJK SC`、`PingFang SC`），避免切换中文时图表出现方块乱码。
*   **界面内等响度 A/B 实时试听与降级（`acoustic_ir/audio/audition.py`）**：
    *   从评估片段中自动截取能量最活跃的连续 10–12 秒窗口，预渲染 `Original Pickup`、`Target Mic` 与各生成 IR 的 `float32` 试听缓冲，全部 RMS 对齐至 `-16 dBFS`（峰值限幅 `<= 0.95`）。
    *   使用延迟导入的 `sounddevice.OutputStream` 回调驱动循环播放，切换源时（按钮或快捷键 `Space` 播停、`P` 拾音器、`M` 麦克风、`1–9` 候选 IR）在播放回调内做 **5 ms 线性淡入淡出**，实现无爆音无缝对比。
    *   若 `sounddevice` 不可用、Linux 缺少 `libportaudio2` 或 Windows 音频设备被独占 ASIO 锁定，捕获异常后不报错退出，改为显示清晰提示并启用 `Export Preview WAVs` 按钮，将上述等响度试听缓冲写入输出目录的 `previews/` 子目录供双击对比。

### 7. 桌面界面布局、双语切换与并发模型

*   **界面结构与渐进式信息披露（`acoustic_ir/gui/`）**：
    *   顶部栏：标题、推荐 60–75 秒录音提示入口、**语言切换开关（默认 `English`，一键切换 `中文`）**，通过扁平词典 `acoustic_ir/gui/i18n.py` 实时刷新全部控件与图表标签。
    *   左侧控制区（可滚动，兼容 Windows 125%–200% High-DPI 缩放与大小写不敏感 `*.wav *.WAV` 文件过滤）：Pickup / Mic 选择器与前置体检状态灯 -> **目标效果器预设下拉框**（`Keep Original (Native / 24-bit / 2048)`、`Universal Pedal (48k / 24-bit / 2048)`、`Classic Pedal (44.1k / 24-bit / 2048)`、`Compact Slot (48k / 24-bit / 1024)`、`Custom`）-> 可折叠自定义导出参数（位深、长度、采样率、平滑度、电平模式 + 硬件兼容警告）-> 分组 9 项变体多选框（通俗听感描述）-> 输出目录（默认自动时间戳目录）-> `Generate` / `Cancel` 与进度条。
    *   右侧结果区：推荐胜出横幅（按验证段最低 RMSE 提示）-> 实时 A/B 试听条 -> 嵌入双面板 `FigureCanvasTkAgg` 与缩放工具栏 -> 指标与状态表格（含 `OK / Skipped / Error` 状态）-> 可折叠诊断日志与 `Open Output Folder` 按钮。
*   **并发与生命周期安全**：点击 `Generate` 后锁定输入控件，在单个后台 `threading.Thread` 中执行 `service.run_job()`；进度与结果严格通过 `queue.Queue` 回传，由主线程 `root.after(50, ...)` 消费更新 UI 与重绘图表；窗口关闭（`WM_DELETE_WINDOW`）时置位取消事件、停止 `sounddevice` 音频流并取消定时轮询，彻底避免 Tcl/Tk 跨线程崩溃。

## Alternatives Considered

以下逐条记录在头脑风暴与架构决策阶段评估并否决的备选方案及其技术依据：

### Alternative A: 同步修改浏览器静态版（`static/dsp.js`）或以 `fastapi`/`uvicorn` 拉起本机网页界面

*   **Pros**: 复用仓库现有 `static/index.html` 的拖放与浏览器 `<audio>` 标签能力，无需维护桌面 GUI 框架。
*   **Cons**: 若走纯浏览器 `static/dsp.js`，必须在 JavaScript 中重写真实截断闭环 Peaking EQ、SOS 滤波、重采样与 4 项 Octave 变体并持续维护 Python/JS 双端对齐；若以本机 Web 服务方式运行，需处理端口占用、后台进程生命周期以及跨平台自动打开/关闭浏览器状态管理。
*   **Reason for Rejection**: Rejected by author: 作者明确表示只在本机个人使用、不需要网页端，且在试听方案权衡中选择原生 `tkinter` + `sounddevice` 方案，保持 `static/` 与 `api.py` 冻结不动。

### Alternative B: 仅升级第二阶段 GEQ 而原样保留 Vic 第一阶段

*   **Pros**: 实现改动最小，形成只替换 GEQ 环节的单变量对照实验。
*   **Cons**: 源码审查确认 `vics_ir_generator.py` 第一阶段存在每秒切片无窗截断丢弃 95%–99% 采样、双边 FFT 数组平滑破坏共轭对称性将高频折回低频、实数幅度减复数均值离群值 bug、无补零倒谱混叠与身体晃动相位抵消等根因缺陷，第二阶段只能被迫修补第一阶段引入的失真。
*   **Reason for Rejection**: Rejected by author: 作者同意在新融合版中一并重构第一阶段以最大化贴近麦克风听感，同时保留未改动的 `Vic_Orig` 作为单变量对比基线。

### Alternative C: 重构根目录 `vics_ir_generator.py` 与 `cuki_ir_core.py` 为薄包装（而非冻结旧脚本）

*   **Pros**: Python 侧仅维护一份 Vic/Cuki 基线计算代码，消除根目录脚本与 `acoustic_ir/dsp/legacy.py` 之间约 150 行重复逻辑。
*   **Cons**: 必须改动上游根目录核心脚本，后续若从 `vicwomg/vics-ir-generator` 拉取上游提交会产生合并冲突，且抽取过程中存在破坏 `api.py` 或旧 CLI 细微兼容行为的风险。
*   **Reason for Rejection**: Rejected by author: 作者在架构决策 1 中选择冻结根目录原有脚本不动，在 `acoustic_ir/dsp/` 中维护独立纯内存基线并用自动化一致性测试防止漂移。

### Alternative D: 第一阶段采用全局互谱 `H1` 或 2 秒短块局部对齐 `H1` 中位数

*   **Pros**: `H1` 互谱天然抵消与拾音器不相关的麦克风房间底噪与突发磕碰；2 秒短块中位数可在噪杂环境下同时缓解慢速晃动。
*   **Cons**: 实测仿真表明，全局 `H1` 在演奏者身体晃动 `±2.5 cm` 时高频相位旋转抵消，第一阶段误差恶化至 `6.62 dB`（最大 `18.3 dB` 塌陷）；2 秒短块 `H1` 在安静静态录音下方差高于 Welch 幅度比（`1.09 dB` 对比 `0.62 dB`）且在 2 秒内快速晃动时仍有衰减。
*   **Reason for Rejection**: Rejected by author: 作者在架构决策 2 中选择重叠窗正则化 Welch 功率谱幅度比（干净静态 `0.62 dB`、晃动 `0.73 dB`），优先保障家庭/室内安静录制下对坐姿微动的免疫与高频细腻度，同时由第二阶段活跃帧中位数 GEQ 兜底抑制单次磕碰。

### Alternative E: 在界面增加独立第二阶段 GEQ 开关，或随平滑度自动联动第二阶段 Q 值与频带宽度

*   **Pros**: 当用户把平滑度调粗至 `1/2` 或 `1` 倍频程时，关闭或放宽第二阶段可避免 1/3 倍频程滤波器重新拉出 1/3 倍频程峰谷。
*   **Cons**: 额外开关增加了非技术用户误关核心 GEQ 补偿的风险；动态切换 1/3、1/2、1 倍频程三套滤波器拓扑会大幅增加参数分支与测试矩阵，且偏离 Octave 标准的 30 段 1/3 倍频程结构。
*   **Reason for Rejection**: Rejected by author: 作者在架构决策 3 中选择第二阶段固定执行 1/3 倍频程（`Q=4`）Peaking EQ，保持控制逻辑直观统一。

### Alternative F: 从 9 项变体中裁剪 `_Octave_itp` 与 `_Octave_JF45`

*   **Pros**: 减少外部算法移植与黄金验证成本，降低界面复选框数量。
*   **Cons**: 无法在一次运行里完整横向对比文档提及的三个开源项目全部主要输出变体。
*   **Reason for Rejection**: Rejected by author: 作者明确要求保留全部 9 项在界面中多选可见，改用分组展示、通俗听感描述、合理默认勾选与单变体时长跳过隔离来控制上手复杂度。

### Alternative G: 不引入 `sounddevice`，仅导出 10 秒试听 WAV 供外部双击播放

*   **Pros**: `pyproject.toml` 零新增第三方音频播放依赖，彻底规避 PortAudio 驱动环境差异。
*   **Cons**: 不懂 IR 原理的吉他手每次对比都需切出程序在系统播放器或 DAW 里逐个打开 WAV，无法实现即时等响度 A/B 盲听切换。
*   **Reason for Rejection**: Rejected by author: 作者选择允许引入轻量 `sounddevice` 实现窗口内 5 ms 淡变即时 A/B 切换，同时保留驱动不可用时的试听 WAV 导出降级兜底。

### Alternative H: 保留 Octave 原版双倍 A 计权（`alphaA = |H_A(f)|^2`）与固定 `10s–20s` 峰值归一化窗口

*   **Pros**: 与 `Cuki_IR_gen1t.m` 字面代码完全一致。
*   **Cons**: 源码核对证实 `alphaA` 在 `p_mic - p_piezo` 差分中基本抵消，且将功率谱权重误乘在幅度谱上（双倍衰减斜率）会把弱低频压入 `1e-12` 噪声底；固定 `10s–20s` 峰值归一化在遇单次磕碰时实测将误差从 `0.41 dB` 放大至 `1.78–2.75 dB`。
*   **Reason for Rejection**: 仅在遗留对照变体 `Octave_GEQ` 中按原貌保留，新融合版 `Merged` 基于仿真证据改用无加权连续 `sosfilt` 活跃帧中位数差分与 80 Hz–12 kHz 均值归零。

### Alternative I: 在本机调用外部 GNU Octave 命令行执行 `Cuki_IR_gen1t.m`

*   **Pros**: 无需在 Python 中复现 4 个 Octave 变体的数学代码。
*   **Cons**: 强迫用户在 Windows/Linux 上额外安装体积庞大的 GNU Octave 及信号处理包，子进程调用路径与错误处理脆弱，与“越简单越好”的目标背道而驰。
*   **Reason for Rejection**: 基于已核验的 `Cuki_IR_gen1t.m` 源码公式，全部 4 个 Octave 变体均可用现有 `numpy` + `scipy` 纯 Python 复现，零外部运行时依赖。

### Alternative J: 先按原采样率生成 IR，再对成品 IR 事后重采样至 44.1 kHz / 48 kHz

*   **Pros**: 无需重采样长达 1–2 分钟的输入音轨，计算耗时略短。
*   **Cons**: 对 2048 点成品 IR 重采样会改变样本总数（如 48k -> 44.1k 变为 1882 点），强行截断或补零会破坏尾部衰减，且线性相位重采样滤波器会在样本 0 之前引入前振铃（pre-ringing），破坏最小相位零延迟特性。
*   **Reason for Rejection**: 改为在进入 DSP 前对源音轨执行 `scipy.signal.resample_poly`，保证导出 IR 原生精确长度且保持最小相位。

### Alternative K: 在工作线程直接调用 `vics_ir_generator.generate_guitar_ir()` / `cuki_ir_core.generate_irs()` 或纳入 `_Fbk` 防啸叫变体

*   **Pros**: 看似可复用旧函数入口，或覆盖 Octave 源码的最后一个保存分支。
*   **Cons**: 旧函数无返回值、硬编码写盘且直接调用线程不安全的 `plt.show()` / `plt.close('all')`，在 `tkinter` 工作线程运行会触发 Tcl/Tk 崩溃并销毁嵌入式图表；`_Fbk` 故意在 800 Hz 以下对主箱体共振做 `-6 dB` 陷波与低切，与“最贴近麦克风录音”目标相反。
*   **Reason for Rejection**: 通过独立纯内存 `acoustic_ir/dsp/` 层彻底消除副作用，并将 `_Fbk` 列入 Non-Goals。

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Performance & Memory Bounds**:
    *   在常见个人电脑 CPU 上，对 60–75 秒、48 kHz 双单声道录音执行单次 `Merged` 生成与验证应在 `<= 5 秒` 内完成；勾选全部 9 项变体批处理（借助 Cuki Python / Octave 公共第一阶段缓存与 `oaconvolve` / 向量化 `sosfilt`）应在 `<= 20 秒` 内完成。
    *   峰值内存受控：即使输入 2 分钟 96 kHz 双轨 WAV（约 184 MB float64），每个候选 IR 的全长卷积结果在算完 Welch 谱与 1/3 倍频程指标后立即释放，峰值内存控制在 `<= 500 MB`（不超过单轨大小 3 倍叠加基础依赖开销）。
*   **Privacy & Offline Execution**:
    *   所有解码、DSP、绘图、试听与导出 100% 在本机离线执行，零网络请求、零音频上传。
*   **Cross-Platform Reliability (Windows / Linux / macOS)**:
    *   Windows 启用 High-DPI 感知（`SetProcessDpiAwareness(1)` 异常保护），Linux 缺 `python3-tk` 启动 GUI 时给出明确安装提示而不影响 CLI/测试；Linux 缺 `libportaudio2` 或 Windows 独占 ASIO 冲突时自动降级为试听 WAV 导出；文件路径全面采用 `pathlib.Path` 支持中文/非 ASCII 目录名。
*   **Backward Compatibility & Rollback**:
    *   全部改动限定在 `GEQ-combination` 分支的新增包 `acoustic_ir/`、`tests/`（Python 测试）及 `pyproject.toml` 增量配置；冻结的 `vics_ir_generator.py`、`cuki_ir_core.py`、`api.py`、`static/` 与 `node --test tests/dsp.test.mjs` 保持零回归，随时可切回 `main` 分支无损回滚。

--------------------------------------------------------------------------------

### Additional Resources

*   前置头脑风暴记录：`concepts_brief.md`（会话 Artifact 目录）
*   上游 Octave 参考源码：`kienphanhuy/Cuki-IR-generator` (`Cuki_IR_gen1t.m`, `master` 分支)
*   仓库现有基准实现：`vics_ir_generator.py`、`cuki_ir_core.py`、`static/dsp.js`、`tests/dsp.test.mjs`

### Future Improvements

*   **单文件立体声输入支持**：后续可在 `audio_io.py` 扩展单条立体声 WAV（左声道拾音器、右声道麦克风，支持声道对调）快捷加载，兼容 Zoom H5 等便携录音机默认输出格式。
*   **硬件效果器批量多格式打包导出**：一次计算后自动按用户预设清单同时导出 `44.1k/1024`、`48k/2048` 等多套目录，方便跨多台效果器管理。
*   **可选防啸叫现场衍生版（`_Fbk`）**：若后续增加现场大声压演出场景需求，可在独立“Live Stage”分组中按需开启，不与录音棚保真主目标混淆。

--------------------------------------------------------------------------------

## Detailed Implementation Plan

所有代码改动均先在本地检出追踪远端分支 `GEQ-combination`（`git checkout -B GEQ-combination origin/GEQ-combination`）后推进。以下为唯一完整的实施清单，明确覆盖每一个新增、修改与冻结的文件及验证标准。

### Frozen Files (Do Not Modify)

以下仓库既有文件在本次实施中**严禁修改**，作为向后兼容与回归基准：
*   `vics_ir_generator.py`、`cuki_ir_core.py`、`api.py`、`redirect_server.py`
*   `static/dsp.js`、`static/worker.js`、`static/index.html`
*   `tests/dsp.test.mjs`、`tests/generate-client.mjs`、`tests/generate-cuki-client.mjs`、`tests/generate-comparison-data.mjs`、`tests/parity-report.mjs`

### Target Files to Create/Modify

#### 1. `pyproject.toml` (Modify) & `uv.lock` (Modify)

*   **Type / Scope**: Python 打包配置、依赖与 CLI/GUI 入口点。
*   **Proposed Changes**:
    *   在 `[project.dependencies]` 中新增 `"sounddevice>=0.5.0"`（保留现有 `numpy`/`scipy`/`soundfile`/`matplotlib`/`fastapi`/`uvicorn`/`python-multipart`）。
    *   新增 `[dependency-groups]` 下的 `dev = ["pytest>=8.0.0"]`，使测试依赖不污染运行环境。
    *   在 `[project.scripts]` 中保留原有 `vics-ir-generator` 与 `vics-ir-generator-web-dev`，新增：
        *   `acoustic-ir-gui = "acoustic_ir.gui.app:main"`
        *   `acoustic-ir-cli = "acoustic_ir.cli:main"`
    *   显式配置 `[tool.hatch.build.targets.wheel]`：`packages = ["acoustic_ir"]` 并包含根目录兼容模块（`vics_ir_generator.py`、`cuki_ir_core.py`、`api.py`、`redirect_server.py`），确保 `uv build` 与 `uv sync` 均能正常构建。
    *   执行 `uv lock` 同步更新 `uv.lock`。

#### 2. `acoustic_ir/__init__.py` (Create) & `acoustic_ir/models.py` (Create)

*   **Type / Scope**: 包入口与核心强类型数据模型（纯标准库 + `numpy` 类型标注）。
*   **Proposed Changes**:
    *   `acoustic_ir/__init__.py`：暴露包版本号、`run_generation_job`、`GenerationRequest`、`GenerationResult`。
    *   `acoustic_ir/models.py`：定义全部不可变/结构化 dataclass 与硬件预设表：
        *   `AudioTrack(samples, sample_rate, orig_sample_rate, orig_channels, duration_sec, peak_dbfs, clipped_samples)`
        *   `DiagnosticMessage(level, code, text_key, params)` 与 `PreflightReport(ok, warnings, errors, estimated_lag_samples, correlation_score)`
        *   `GearPreset(id, i18n_name_key, target_sample_rate, bit_depth, ir_length, normalization)` 及 `GEAR_PRESETS`（含 `Keep Original`、`Universal Modern Pedal 48k/24b/2048`、`Classic 44.1k Pedal`、`Compact Slot 48k/24b/1024`、`Custom`）
        *   `VariantSpec(id, group, i18n_name_key, i18n_desc_key, filename_token, default_checked, uses_smoothing, min_duration_sec, min_samples_fn)`
        *   `GenerationRequest`、`VariantMetrics(rmse_guitar_db, max_dev_guitar_db, raw_gain_offset_db, is_holdout)`、`VariantDiagnostics(elapsed_sec, active_frames, clamped_bands, extra)`、`VariantOutcome(spec, status, ir_raw, ir_exported, exported_path, metrics, diagnostics, message)`、`AuditionBuffers(sample_rate, clip_start_sec, clip_duration_sec, tracks)`、`GenerationResult`。

#### 3. `acoustic_ir/dsp/__init__.py` (Create) & `acoustic_ir/dsp/registry.py` (Create)

*   **Type / Scope**: 9 项 IR 变体声明式注册表（零 GUI / I/O 依赖）。
*   **Proposed Changes**:
    *   注册全部 9 个 `VariantSpec`：`merged`、`vic_orig`、`cuki_py_std`、`cuki_py_m`、`cuki_py_bld`、`octave_geq`、`octave_mph`、`octave_itp`、`octave_jf45`。
    *   提供 `get_variant_spec(variant_id)`、`list_variants_by_group()`、`min_required_samples(spec, fs)`（针对 `octave_jf45` 精确返回 `17 * 131072` 样本门槛，其余按 `int(min_duration_sec * fs)` 计算）。

#### 4. `acoustic_ir/dsp/filters.py` (Create)

*   **Type / Scope**: 纯 NumPy/SciPy 共享声学 DSP 基础原语。
*   **Proposed Changes**:
    *   `iso_third_octave_bands(fs, max_band_index=44) -> tuple[fm, f1, f2]`：生成扩展 ISO 1/3 倍频程频带（覆盖 20 kHz 频段），严格过滤 `f2 >= 20.0` 且 `f2 < 0.99 * (fs / 2)`。
    *   `sos_bandpass_bank(f1, f2, fs, order=2) -> list[np.ndarray]`：使用 `signal.butter(..., output='sos')` 预计算二阶级联滤波器组。
    *   `peaking_eq_octave_coeffs(fc, gain_db, q, fs) -> tuple[b, a]`：按 `Cuki_IR_gen1t.m` L895–L911 实现二阶 Peaking EQ 系数。
    *   `octave_bp_synth(order, fcenter, bw, fs) -> tuple[b, a]`：按 `Cuki_IR_gen1t.m` L1710–L1745 实现 Neil Robertson Butterworth 带通系数合成（专供 `octave.py` 忠实复现）。
    *   `half_blackman_window(n) -> np.ndarray`、`gcc_phat_lag(ref, target, fs, max_lag_sec=0.05) -> tuple[lag_samples, corr_score]`、`smooth_log_magnitude_onesided(mag, fraction) -> np.ndarray`（$O(N)$ 前缀和单边正频谱平滑）、`cepstral_minimum_phase(signal_or_mag, n_cep=None, is_magnitude=False) -> np.ndarray`（支持 4x–8x 补零与无补零两种模式）。

#### 5. `acoustic_ir/dsp/merged.py` (Create)

*   **Type / Scope**: 新融合版两阶段核心 DSP 算法。
*   **Proposed Changes**:
    *   `compute_merged_ir(piezo, mic, fs, ir_length, smoothing, progress_cb=None, cancel_event=None) -> tuple[np.ndarray, VariantDiagnostics]`：
        *   去直流偏置后执行 Stage 1：GCC-PHAT 全局粗对齐 -> `nfft = max(8192, 4 * ir_length)`、`hop = nfft // 2` Hann 窗分帧 + 双轨 `0.1 * P90` 活跃门限 -> 正则化 Welch 功率谱幅度比 `sqrt(S_mm / (S_pp + λ))`（`λ = 0.5 * P10(S_pp[70..16k]) + 1e-12`）-> 单边 `rfft` 对数分数倍频程平滑 -> `n_cep = nfft` 补零倒谱最小相位 + 10% 尾部淡出 + 峰值 0.95。
        *   执行 Stage 2（固定 1/3 倍频程 `Q=4`）：因果 `oaconvolve` -> 连续 `sosfilt` + 1 秒帧双门限（宽带活跃 + 单频段 `+6 dB` SNR）中位数差分 `g0` -> 80 Hz–12 kHz 均值归零 -> `±24 dB` 限幅与 `<60 Hz` / `>18 kHz` 正增益禁止 -> 5 轮阻尼（步长 `0.5`）串联 Peaking EQ 闭环迭代，每轮对 `ir_cand` 和 `ir_eq` 同步截断至 `ir_length` 并做 5% 线性淡出，用 `signal.freqz(ir_eq, [1.0], worN=cf, fs=fs)` 评价真实有限长 FIR 频响，保留吉他频段误差最小的 `best_ir` 并校验全有限值。
        *   各主循环检查 `cancel_event` 并上报进度。

#### 6. `acoustic_ir/dsp/legacy.py` (Create)

*   **Type / Scope**: 冻结根目录旧脚本的纯内存等价实现（决策 1 方案 A）。
*   **Proposed Changes**:
    *   `compute_vic_original_ir(piezo, mic, fs, ir_length, smoothing, progress_cb=None, cancel_event=None) -> np.ndarray`：忠实复现 `vics_ir_generator.py` 两阶段计算（含 `min(len)` 截齐安全修复与有限值校验）。
    *   `compute_cuki_python_variants(piezo, mic, fs, ir_length, variant_ids, progress_cb=None, cancel_event=None) -> dict[str, np.ndarray]`：忠实复现 `cuki_ir_core.py` 的 `_Std`、`_M`、`_Std_Bld`，共用 Stage 1 `IR2` 缓存，用 `np.sum` / `oaconvolve` 替代慢速 Python `sum` / `np.convolve`，显式校验 `Nb >= 20 * fs` 与 `Nbmax > 0`（不足则抛出带清晰原因的 `ValueError`）。

#### 7. `acoustic_ir/dsp/octave.py` (Create)

*   **Type / Scope**: `kienphanhuy/Cuki-IR-generator` (`Cuki_IR_gen1t.m`) 4 项变体的纯 Python 复现。
*   **Proposed Changes**:
    *   `octave_oct_spectrum2(s, fs, weight_flag=1) -> tuple[S, fm]`：复现 `Cuki_IR_gen1t.m` L1579–L1650 的 `alphaA`（以 `rfft`/`irfft` 消除原代码奇数长度错位崩溃）与 `bp_synth` 滤波。
    *   `compute_octave_variants(piezo, mic, fs, ir_length, variant_ids, progress_cb=None, cancel_event=None) -> dict[str, np.ndarray]`：
        *   需要 `octave_geq` / `octave_mph` / `octave_itp` 任一项时共享计算一次 `IRGEQ`（`2*fs` 偏移、3 轮 `Q=4` Peaking EQ）；
        *   `octave_mph`：实现 J.O. Smith `clipdb(s, -100)` + `fold` 倒谱最小相位；
        *   `octave_itp`：实现复数频谱 `logspace(1, 4, NbF)` 对数网格线性插值往返平滑；
        *   `octave_jf45`：独立实现 Jon Fields `ss = 2^17`、`nstart=3, nstep=2, nlast=17`、`-65 dB` 近零置 1 算法（不足 `17 * 131072` 样本时按单变体跳过）。

#### 8. `acoustic_ir/io/__init__.py` (Create)、`acoustic_ir/io/audio_io.py` (Create) & `acoustic_ir/io/export.py` (Create)

*   **Type / Scope**: WAV 加载、输入体检、前置重采样、归一化与硬件安全原子导出。
*   **Proposed Changes**:
    *   `audio_io.py`：`load_and_validate_pair(piezo_path, mic_path, target_sample_rate)` 读取 `float64` 2D 数组、多声道取左声道并记录警告、校验或用 `scipy.signal.resample_poly` 前置重采样、截齐公共长度 `Nb`、检测静音/削波与 GCC-PHAT 相关性。
    *   `export.py`：实现 `normalize_ir`（`peak_095` 与 `unity_rms` 安全封顶）、`format_sample_rate_token`（`44k1`/`48k`/`96k`/`192k`）、`sanitize_stem`、`format_ir_filename`、`write_wav_atomic`（显式 `format="WAV"` + `subtype="PCM_16"|"PCM_24"|"FLOAT"`、有限值/峰值断言、临时文件 + `os.replace`）、`create_output_dir`、`export_run_artifacts`（写出 WAV、300 DPI `comparison_plot.png` 与 `run_summary.json`）及 `export_preview_wavs`。

#### 9. `acoustic_ir/analysis/__init__.py` (Create)、`acoustic_ir/analysis/metrics.py` (Create) & `acoustic_ir/analysis/plotting.py` (Create)

*   **Type / Scope**: 响度对齐验证指标与面向对象双面板图表（零 `pyplot`）。
*   **Proposed Changes**:
    *   `metrics.py`：`evaluate_variant(ir, piezo_eval, mic_eval, fs, is_holdout)` 计算因果卷积、连续 `sosfilt` 1/3 倍频程能量差、`80 Hz–12 kHz` 均值响度对齐、`70 Hz–16 kHz` 的 `rmse_guitar_db` / `max_dev_guitar_db` / `raw_gain_offset_db` 以及 1/6 倍频程平滑 Welch 曲线，随后立即释放长卷积数组。
    *   `plotting.py`：`build_comparison_figure(mic_freqs, mic_db, variant_curves, lang="en") -> Figure` 纯 OO `matplotlib.figure.Figure`，绘制 60%/40% 双面板（平滑叠加主图 + `0 dB` 残差副图及 `±3 dB` 参考带）、仅按 `20–20000 Hz` 自动缩放纵轴、内置 CJK 字体回退链。

#### 10. `acoustic_ir/audio/__init__.py` (Create) & `acoustic_ir/audio/audition.py` (Create)

*   **Type / Scope**: 留出验证段等响度实时 A/B 试听与降级导出。
*   **Proposed Changes**:
    *   `prepare_audition_buffers(piezo_eval, mic_eval, ir_map, fs, clip_sec=12.0)`：在评估片段中滑动寻找能量最高连续 10–12 秒窗口，生成 `-16 dBFS` RMS 对齐、峰值 `<= 0.95` 的 `float32` 缓冲（`pickup`、`mic` 及全部成功生成的变体）。
    *   `AuditionPlayer`：延迟导入 `sounddevice`，使用 `OutputStream` 音频回调循环播放并在切源时做 5 ms 线性淡变；封装 `is_available()`、`load()`、`play()`、`switch_source()`、`pause()`、`stop()`、`close()`；遇到 `ImportError`/`OSError`/`PortAudioError` 时返回可读降级原因供 UI 切换为“导出试听 WAV”。

#### 11. `acoustic_ir/service.py` (Create) & `acoustic_ir/cli.py` (Create)

*   **Type / Scope**: 批处理编排服务与无头命令行入口。
*   **Proposed Changes**:
    *   `service.py`：`run_generation_job(request, progress_cb=None, cancel_event=None) -> GenerationResult` 统一执行输入加载与前置体检 -> `>= 25s` 留出验证段切分 -> 分组公共缓存调度与单变体异常隔离（`ok` / `skipped` / `error`）-> 归一化 -> 验证段评估与 Welch 曲线 -> 试听缓冲生成 -> 最低 RMSE 推荐项标记 -> 原子落盘导出。
    *   `cli.py`：`argparse` 命令行接口（`acoustic-ir-cli piezo.wav mic.wav [options]`），支持 `--output-dir`、`--variants`、`--ir-length`、`--sample-rate`、`--bit-depth`、`--smoothing`、`--normalization`、`--export-previews`、`--lang`，输出体检提示、变体误差表与输出路径。

#### 12. `acoustic_ir/gui/__init__.py` (Create)、`acoustic_ir/gui/i18n.py` (Create) & `acoustic_ir/gui/app.py` (Create)

*   **Type / Scope**: 独立隔离的 `tkinter` 本地桌面 GUI 与中英双语词典。
*   **Proposed Changes**:
    *   `i18n.py`：扁平 `STRINGS = {"en": {...}, "zh": {...}}`（默认 `"en"`），涵盖全部界面文本、效果器预设名、9 项变体通俗听感描述、60–75 秒录制建议、硬件兼容提示与图表轴标题。
    *   `app.py`：
        *   `main()` 中先保护性导入 `tkinter`（缺 `python3-tk` 或 `$DISPLAY` 时打印清晰中文/英文指引后非零退出），Windows 下 `try/except` 启用 `SetProcessDpiAwareness(1)`。
        *   两栏响应式布局（左侧可滚动配置区：语言切换、双文件选择 `*.wav *.WAV` + 体检状态灯、目标效果器预设、可折叠自定义参数与风险警告、分组 9 项多选框、输出目录、`Generate`/`Cancel` + 进度条；右侧结果区：推荐胜出横幅、实时 A/B 试听条与快捷键 `Space`/`P`/`M`/`1–9` + 降级 `Export Preview WAVs` 按钮、嵌入 `FigureCanvasTkAgg` + 工具栏、结果与状态 `Treeview`、可折叠诊断日志、`Open Output Folder`）。
        *   后台单 `threading.Thread` + `queue.Queue` + 主线程 `root.after(50, ...)` 严格线程安全；`WM_DELETE_WINDOW` 清理音频流、取消事件与定时轮询。

#### 13. `README.md` (Modify)

*   **Type / Scope**: 项目使用文档增量补充。
*   **Proposed Changes**:
    *   在保留原有 CLI 与 Static Web Interface 文档的基础上，新增 `Local Desktop Merged Tool (GEQ-combination)` 章节，说明安装启动命令（`uv run acoustic-ir-gui` / `uv run acoustic-ir-cli`）、推荐 60–75 秒录制方法、9 项输出变体说明、Linux `python3-tk` / `libportaudio2` 说明以及 `static/` 与 `api.py` 保持不变的兼容边界。

#### 14. `tests/python/` 无头自动化测试套件 (Create)

*   **Type / Scope**: 不依赖 `$DISPLAY` 与物理音频设备的自动化回归测试。
*   **Proposed Changes**:
    *   `tests/python/conftest.py`：构造确定性合成吉他测试夹具（含已知箱体共振 IR、28 采样点物理延迟、多和弦/单音谐波、静音段、低频隆隆声与随机磕碰）。
    *   `tests/python/test_dsp_merged.py`：验证 512/1024/2048/4096 点下 `Merged` 留出验证段吉他频段 RMSE `< 1.0 dB`（干净与含磕碰均显著优于 `Vic_Orig`）、单边平滑对称性、最小相位主峰位于采样点 0 附近、`< 60 Hz` / `> 18 kHz` 禁止正增益与 5% 尾部淡出。
    *   `tests/python/test_legacy_parity.py`：验证 `acoustic_ir/dsp/legacy.py` 与冻结根目录 `vics_ir_generator.py`、`cuki_ir_core.py` 数值对齐（`<= 1 LSB` WAV 或 `< 1e-6` 浮点误差）。
    *   `tests/python/test_octave_variants.py`：验证 `Octave_GEQ`、`Octave_MPh`、`Octave_itp`、`Octave_JF45` 数学不变量（`bp_synth` 中心频率单位增益、奇数长度 `alphaA` 无崩溃、J.O. Smith 最小相位能量前置、`JF45` 不足 51 秒时报错触发跳过）。
    *   `tests/python/test_io_and_export.py`：验证 `PCM_16`/`PCM_24`/`FLOAT` WAV 头与样本回环、`resample_poly` 前置重采样精确点数、多声道警告、采样率不匹配拦截、`unity_rms` 安全封顶与 16-bit 提示、采样率文件名映射（`44k1`/`48k`/`96k`/`192k`）、NaN 拒绝与原子写盘。
    *   `tests/python/test_service_and_cli.py`：端到端测试全 9 项批处理、25 秒短录音下 `Octave_JF45` 单项跳过而其余 8 项成功、`run_summary.json` 与 `comparison_plot.png` 落盘、`cancel_event` 取消、`AuditionPlayer` 驱动异常降级导出试听 WAV，以及 `acoustic-ir-cli` 子进程运行；断言无头运行期间未导入 `tkinter` 与 `matplotlib.pyplot`。
    *   `tests/python/test_i18n_and_plotting.py`：验证 `en` / `zh` 词典键集合完全一致，以及双语模式下纯 OO `Figure` 生成成功且无 `pyplot` 状态污染。

### Verification Plan

实施完成后必须按以下清单逐项验证并全部通过：

*   **Package Sync & Build**:
    *   `uv sync --dev` 成功解析并安装依赖（含 `sounddevice` 与 `pytest`）。
    *   `uv build` 成功产出包含 `acoustic_ir` 与根目录兼容模块的 wheel 与 sdist。
*   **Python Headless Unit & Integration Tests**:
    *   `uv run pytest tests/python -v` 全部通过（在无 `$DISPLAY` 环境下同样通过：`DISPLAY= uv run pytest tests/python -v`）。
    *   覆盖核心验收断言：合成基准 512–4096 点留出验证段吉他频段 RMSE `< 1.0 dB`、`legacy.py` 与冻结根目录脚本数值对齐、全 9 项批处理与单变体跳过、显式 `PCM_16`/`PCM_24`/`FLOAT` WAV 头校验、60 秒 48 kHz 单次 `Merged` 耗时 `<= 5 秒` / 全量 9 项 `<= 20 秒`。
*   **Frozen Surface Backward Compatibility**:
    *   `git diff -- vics_ir_generator.py cuki_ir_core.py api.py redirect_server.py static/ tests/*.mjs` 输出为空（零改动）。
    *   `node --test tests/dsp.test.mjs` 全部通过。
    *   `uv run vics-ir-generator --help` 正常退出 0。
*   **End-to-End CLI & Desktop Smoke Check**:
    *   `uv run acoustic-ir-cli <synth_pickup.wav> <synth_mic.wav> --variants all --bit-depth PCM_24 --ir-length 2048 --export-previews` 成功生成 9 个 WAV、`comparison_plot.png`、`run_summary.json` 与 `previews/`。
    *   在有图形桌面环境验证 `uv run acoustic-ir-gui` 启动、语言切换（`English` <-> `中文`）、预设联动、生成、实时 A/B 切换（或降级提示）与关闭窗口无残留进程；并在真实木吉他双单声道录音上由作者试听最终验收。

--------------------------------------------------------------------------------

*Drafted with EGM*
