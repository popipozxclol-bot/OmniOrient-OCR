# OmniOrient-OCR

**Omni-orientation Cyrillic + Latin OCR models (`PP-OCRv5` fine-tuned) & a native Rust Windows screen-translator overlay with DXGI Exclusive Fullscreen hooking.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg)](rust/ocr-overlay/Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](src/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU-005CED.svg)](src/eval/infer_local.py)

---

## Highlights

- **Omni-Orientation Text Detection (`v4_mobile_det`, `4.63 MB` ONNX):**
  Trained across `v2 → v3 → v4` on procedural multi-source synthetic datasets (UI screenshots, 3D-textured games, phone photos of screens/paper, thermal receipts, terminal/IDE captures) covering upright `0°`, upside-down `180°`, sideways `90°/270°`, mixed-orientation layouts, and arbitrary angles — achieving **`0.9841` Hmean** (`P = 0.9883`, `R = 0.9799`) on a 500-image uniform multi-orientation validation suite.
- **Native Rust Desktop + Exclusive Fullscreen Screen Translator (`ocr-overlay.exe` + `ocr_dxgi_hook.dll`):**
  - Captures the monitor with **DXGI Desktop Duplication** (+ GDI fallback) and a `<0.5 ms` `64×36` luma diff check so ONNX stays completely idle (`0%` CPU) when the screen isn't changing.
  - Renders subtle **50% translucent gray bounding polygons** click-through over desktop, browsers, borderless windows, **and directly inside Exclusive Fullscreen Direct3D 11 swapchains** (`IDXGISwapChain::Present` / `Present1` / `ResizeBuffers` detour via shared memory, Discord/Steam-style).
  - **`Alt + Left Click`** intercepts the click cleanly (zero stray clicks underneath), runs recognition on **only the clicked crop** (~`100–120 ms`), copies the text, translates it (Google Translate + fallback providers), and shows an instant ClearType popup card.
- **Procedural Synthetic Data & Kaggle Cloud Training Pipeline (`src/synth`, `kaggle/`):**
  20 categorized font styles, 9 distinct scene sources, perspective warps, physical degradations, RAM-streamed sharded `.tar` + `.dat` export, and automated Kaggle `T4` notebook builder + isolated `paddle2onnx` ONNX export.

---

## Live Preview

![OmniOrient OCR Screen Overlay Demo](docs/overlay_demo.jpg)

---

## Benchmarks & Model Evaluation

### 1. Multi-Orientation Detection Quality (`500` uniform val images)

| Model | Stage | Overall Precision | Overall Recall | Overall Hmean | Upright `0°` | Upside-Down `180°` | Sideways `90°/270°` | Arbitrary Angle | Mixed | ONNX Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v4_mobile_det`** | Finetuned | **0.9883** | **0.9799** | **0.9841** | 0.9923 | 0.9963 | 0.9809 | 0.9595 | 0.9893 | **`4.63 MB`** |
| `v4_server_det` | Finetuned | 0.9850 | 0.9778 | 0.9814 | 0.9720 | 0.9905 | 0.9887 | 0.9721 | 0.9834 | `100.6 MB` |

### 2. Local CPU Latency (`Intel Core i3-3220 @ 3.30GHz`, 2 cores / 4 threads, Ivy Bridge AVX1)

Measured natively with Rust `ocr-overlay.exe --bench` (`2` ORT threads) on a `1600×900` UI screenshot:

| `det_limit_side_len` | `v4_mobile_det` (`det`) | Detected Quads | Single Crop `v0_eslav_rec` (warm) | Recommended Dirty-Check / Det Interval |
|---:|---:|---:|---:|---|
| **`640`** (`640×352`) | **`312.5 ms`** | 36 | `118.5 ms` | `180 ms` diff check / **`800–1000 ms`** det |
| **`960`** (`960×544`) | **`973.7 ms`** | 60 | `101.0 ms` | `180 ms` diff check / **`1500–2000 ms`** det |
| **`1280`** (`1280×704`) | **`1624.4 ms`** | 63 | `185.7 ms` | Best for static high-DPI captures |

### 3. Why FP32 Beats Post-Training INT8 Quantization Here

Tested `onnxruntime.quantization` on `v4_mobile_det` (`i3-3220`, `2` ORT threads, no AVX2/VNNI):

| Precision Mode | `side=640` Latency | `side=960` Latency | `IoU` vs FP32 | Verdict |
|---|---:|---:|---:|---|
| **FP32 (`det.onnx`)** | `329.3 ms` min | `855.1 ms` min | `1.000` | **Used in production** |
| Dynamic INT8 | `363.2 ms` *(slower)* | `865.7 ms` | `0.351–0.515` | No speedup, loses quality |
| Static QDQ / QOperator | `243–251 ms` | `630–633 ms` | `0.000–0.001` | Collapses `DBHead` logits |
| Per-channel QDQ (excl. tail) | `180.0 ms` | `571.7 ms` | `0.004–0.262` | Destroys small-text recall |

Because `PPLCNetV3 + RSEFPN + DBHead` has sensitive channel ranges and `i3-3220` lacks AVX2/VNNI integer instructions, keeping **FP32 `v4_mobile_det`** + frame-diff skipping + single-crop on-demand `rec` delivers both top accuracy and real-time responsiveness.

---

## Quick Start: Windows Screen Overlay (Rust)

### Option A: Download Prebuilt Release
Grab `OmniOrient-OCR-Overlay-v0.1.0-win64.zip` from the [**GitHub Releases**](../../releases) page — it bundles `ocr-overlay.exe`, `ocr_dxgi_hook.dll`, `onnxruntime.dll`, `ppocrv5_eslav_dict.txt`, and both `v4_mobile_det` + `v0_eslav_rec` ONNX models.

### Option B: Build from Source

Prerequisites: Rust (`stable-x86_64-pc-windows-msvc`), Visual Studio C++ Build Tools, `onnxruntime.dll` (1.24+), and the ONNX models from Releases.

```powershell
cd rust\ocr-overlay
cargo build --release -j 2
```

Run the overlay:

```powershell
.\target\release\ocr-overlay.exe --det-side 640 --interval-ms 900 --threads 2 --sl auto --tl ru
```

#### Hotkeys & Controls

| Shortcut / Action | Behavior |
|---|---|
| **`Alt + Left Click`** | Intercepts click completely (no pass-through), OCRs text under cursor, copies original text, translates, and shows popup card |
| **`Ctrl + Alt + O`** | Injects `ocr_dxgi_hook.dll` into the active 64-bit Direct3D 11 window for Exclusive Fullscreen rendering |
| **`Esc`** | Hides the active translation popup card |
| **`Ctrl + Alt + Q`** | Cleanly shuts down the overlay daemon and unhooks global listeners |

> **Safety Note:** `ocr_dxgi_hook.dll` includes an automatic blocklist for Windows system processes and common kernel anti-cheats (`EasyAntiCheat`, `vgc/vgk`, `BattlEye`, `FACEIT`, etc.). Only attach the DXGI hook to offline/single-player or non-anti-cheat D3D11 applications.

---

## Architecture (`rust/ocr-overlay`)

```text
+-------------------------------------------------------------------+
| ocr-overlay.exe (Host Daemon)                                     |
|  - DXGI Desktop Duplication / GDI BitBlt + 64x36 Luma Diff        |
|  - OcrEngine (ort load-dynamic: v4_mobile_det + v0_eslav_rec)     |
|  - Dedicated ll_hooks thread (WH_MOUSE_LL / WH_KEYBOARD_LL)       |
|  - WinHTTP multi-provider translator + GDI ClearType popup card   |
|  - Desktop Layered Overlay (WS_EX_LAYERED | TRANSPARENT | TOPMOST)|
+-------------------------------+-----------------------------------+
                                |
          Windows Shared Memory (Local\OmniOrientOverlayShm_v1)
          Seqlock-protected normalized quads + RGBA popup bitmap
                                |
+-------------------------------v-----------------------------------+
| ocr_dxgi_hook.dll (In-process D3D11 Hook for Exclusive Fullscreen)|
|  - Detours IDXGISwapChain::Present, Present1, ResizeBuffers       |
|  - Renders 50% translucent gray quads + popup texture directly    |
|    onto the game's swapchain backbuffer, restoring pipeline state |
+-------------------------------------------------------------------+
```

---

## Python Pipeline (Synthetic Data, Training, ONNX Inference)

### Local ONNX / Paddle Inference
```powershell
python -m src.eval.infer_local "path\to\screenshot.png" `
  --det-dir models\v4_mobile_det\output\det_infer `
  --rec-dir models\v0_eslav_rec\rec_infer `
  --backend onnx --ui-preset --cpu-threads 2
```

### Synthetic Dataset Generator (`--profile uniform`)
```powershell
python -m src.synth.download_fonts
python -m src.synth.fetch_corpus
python -m src.synth.generate_dataset `
  --output-dir F:\ocr_datasets\synth_v4_uniform `
  --train-count 9000 --val-count 540 `
  --profile uniform --stratify-sources --archive-mode --workers 3 --seed 2026
```

### Fine-Tuning from Released Checkpoints
Download `omni_v4_mobile_det_train_ckpt.zip` or `omni_v4_server_det_train_ckpt.zip` from [**Releases**](https://github.com/popipozxclol-bot/OmniOrient-OCR/releases/tag/v0.1.0) (contains `ckpt/det_best.pdparams`, `ckpt/det_best.states`, PaddleOCR config YAML, `det_infer/*`, and `det.onnx`). Pass the extracted weights to PaddleOCR:

```bash
python tools/train.py -c config/PP-OCRv5_mobile_det.yml \
  -o Global.pretrained_model=./ckpt/det_best \
     Global.epoch_num=6 \
     Optimizer.lr.learning_rate=0.0005
```

Or use our Kaggle notebook generator (`python kaggle/build_notebook.py --det-variant mobile`) to resume training on Kaggle `T4` GPUs and automatically export updated ONNX + `.pdparams` checkpoints.

### Run Tests
```powershell
# Python test suite (37 tests)
python -m unittest discover -s tests -v

# Rust workspace tests (7 tests)
cd rust\ocr-overlay
cargo test --workspace
```

---

## Repository Layout

- `rust/ocr-overlay/` — Rust workspace (`overlay-ipc`, `ocr-engine`, `ocr-dxgi-hook`, `ocr-overlay`)
- `src/synth/` — Procedural multi-source & multi-orientation synthetic generator
- `src/eval/` — Local ONNX / PaddleOCR inference & benchmark metrics
- `src/utils/` — Optional Telegram training/progress notification helper
- `kaggle/` — Automated Kaggle `T4` notebook generator (`build_notebook.py`) & `paddle2onnx` exporter (`onnx_export/`)
- `assets/` — Dictionary (`ppocrv5_eslav_dict.txt`), text corpora, and font corpus manifest
- `tests/` — Python unit tests (`test_synth_and_metrics.py`, `test_infer_local.py`, `test_tg_notify.py`)

---

## License

Released under the [MIT License](LICENSE).
