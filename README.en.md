# Video Super-Resolution Upscaler

[繁體中文](README.md) | English

Upscale low-resolution videos (e.g. 640×480) to HD quality (720p / 1080p / 4K) using three interfaces:

| Interface | Description | Best for |
|-----------|-------------|----------|
| `start.bat` double-click | GUI with all features and live progress | General users |
| `batch_upscale.py` | CLI batch processing | Advanced / automation |
| `upscale.py` | CLI single-file | Advanced / scripting |

---

## Requirements

| Item | Requirement |
|------|-------------|
| OS | Windows 10 / 11 |
| Python | 3.10 or higher |
| FFmpeg | See installation steps |
| GPU | Optional (AI mode is ~10× faster with GPU) |

---

## Installation

### Step 1: Install FFmpeg (required)

Open PowerShell and run:

```powershell
winget install --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
```

**Reopen** the terminal after installation for the PATH to take effect. The tool automatically searches for FFmpeg in the Windows Registry, so it works even if PATH has not been refreshed yet.

### Step 2: Install AI packages (AI mode only)

**Option A (recommended):** open the GUI and click "Install AI Packages". It detects an NVIDIA GPU and installs the matching build.

**Option B:** run the batch file:

```powershell
install_ai.bat
```

Installs `torch` 2.13+ (CUDA 13.0 build on NVIDIA GPUs; needs a recent NVIDIA driver) and `numpy`.
`realesrgan`, `basicsr` and `opencv-python` are no longer needed. Model weights are downloaded to `weights/` on first use and verified by SHA-256.

## Usage

### Option 1: GUI (easiest)

Double-click `start.bat` to open the graphical interface.

**UI sections:**

| Section | Description |
|---------|-------------|
| Processing mode | Switch between "Single file" and "Batch folder" |
| Paths | Select input video/folder and output location |
| Target resolution | 480p / 720p / 1080p / 1440p / 4K |
| Method | Fast Lanczos or AI Super-Resolution |
| Include subfolders | Recursive search in batch mode |
| Install AI packages | One-click install with auto GPU/CPU detection |
| GPU status bar | Detects GPU and PyTorch version at startup; shows a fix button if misconfigured |
| Language switcher | Button in the top-right header; switches between English and 中文 instantly |
| Progress panel | Live percentage, FPS, speed, and ETA |
| Execution log | Detailed step-by-step output |

**Progress panel example:**

```
Progress
Overall: ████████████░░░░░░░  60%   3 / 5 files
         PITAZO_ENERO_12_2015.mp4
Current: ████████████████░░░  78%
         43 fps   AI processing   ETA 00:45
```

---

### Option 2: CLI — Single file

```powershell
# Basic: 640x480 → 1080p (fast mode)
python upscale.py input.mp4 --target 1080p

# Specify output filename
python upscale.py input.mp4 output_hd.mp4 --target 1080p

# AI super-resolution mode
python upscale.py input.mp4 --target 1080p --mode ai

# Upscale to 4K
python upscale.py input.mp4 --target 4k --mode ai

# Custom resolution
python upscale.py input.mp4 --target 1920x1080
```

**All arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `input` | required | Input video path |
| `output` | auto-generated `_upscaled` | Output video path |
| `--target` | `1080p` | Target resolution (480p / 720p / 1080p / 1440p / 4k / WxH) |
| `--mode` | `simple` | `simple` (Lanczos) or `ai` (Real-ESRGAN) |
| `--model` | `RealESRGAN_x4plus` | AI model (ai mode only) |

---

### Option 3: CLI — Batch processing

```powershell
# All videos in a folder → 1080p (output to ./raw_videos/upscaled/)
python batch_upscale.py ./raw_videos --target 1080p

# Specify output folder
python batch_upscale.py ./raw_videos ./output --target 1080p

# AI mode batch upscale to 4K
python batch_upscale.py ./raw_videos ./output --mode ai --target 4k

# Include subfolders, skip already-converted files
python batch_upscale.py ./raw_videos --recursive --skip-existing
```

**All arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `input_dir` | required | Input folder path |
| `output_dir` | `input_dir/upscaled` | Output folder |
| `--target` | `1080p` | Target resolution |
| `--mode` | `simple` | Processing method |
| `--model` | `RealESRGAN_x4plus` | AI model |
| `--recursive` / `-r` | off | Search subfolders recursively |
| `--skip-existing` | off | Skip files already present in output folder |

A `batch_log.txt` is written to the output folder after each run recording success/failure per file.

---

## Method Comparison

| | Simple (Lanczos) | AI (Real-ESRGAN) |
|---|---|---|
| Speed | Seconds to minutes | Minutes to hours |
| Quality | Enlarged with slightly sharper edges | AI-reconstructed textures, noticeably better detail |
| GPU | Not required | Optional (much faster with GPU) |
| Setup | Ready to use | Requires AI packages |
| Best for | Quick preview, large batch jobs | Final output quality |

## AI Models

| Model | Scale | Best for |
|-------|-------|----------|
| `RealESRGAN_x4plus` | 4× | Real-world footage, faces, natural scenes (default) |
| `RealESRGAN_x2plus` | 2× | Source with decent quality needing only a small boost |

---

## GPU Acceleration (NVIDIA)

### Automatic install (recommended)

Open the GUI and click **"Install AI Packages"**. The installer detects your NVIDIA GPU and installs the **CUDA 13.0** build of PyTorch.

### Manual install

```powershell
pip install "torch>=2.13" --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Verify:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

### GPU status bar

The GUI automatically detects and displays GPU status at startup:

| Display | Meaning |
|---------|---------|
| 🟢 `GPU Ready: RTX 5060   PyTorch 2.x.x+cu130` | All good — AI mode uses GPU |
| 🔴 `Warning: NVIDIA GPU detected but PyTorch is CPU build...` | CPU build installed — a **One-Click Fix** button appears |
| ⚫ `No NVIDIA GPU detected` | No NVIDIA card — AI mode uses CPU |

### AI processing pipeline

```
FFmpeg decode ─pipe→ reader thread → GPU inference → writer thread ─pipe→ FFmpeg encode
```

| Optimization | Description |
|------|------|
| In-memory streaming | Frames never touch disk: zero temp space, memory independent of video length |
| Duplicate-frame skip | Identical consecutive frames are inferred once |
| GPU pre/post-processing | Normalize, resize to target and convert to 8-bit on the GPU |
| VRAM-aware tiling | Tile size chosen from measured model VRAM use, avoiding spill into shared memory |
| FP16 + channels_last | Enabled automatically on GPU |
| NVENC | One-frame trial encode first, falls back to libx264 |

Measured on an RTX 5060 (8 GB):

| Test (2–5 s clips) | Before | After | Temp disk (before→after) |
|---|---|---|---|
| AI x2, 360p→720p | 49.1 s | 25.9 s | 96 MB → 0 |
| AI x4, 360p→1440p | 172.1 s | 83.8 s | 344 MB → 0 |
| AI x2, 720p→1440p | 99.3 s | 69.2 s | 217 MB → 0 |
| AI x4, 720p→4K (2 s) | failed after 317 s | 137.4 s | — → 0 |

For 720p→4K, `--model RealESRGAN_x2plus` takes about 41 s on the same clip (slightly less detail than x4plus).

## Output Specs

- Video: H.264 `yuv420p`. AI mode uses h264_nvenc on NVIDIA GPUs; otherwise (and in Lanczos mode) libx264 CRF 18
- Resolution: presets (480p–4k) **keep the source aspect ratio**, fitting inside the box (rotated for portrait); an explicit `WxH` is used as given and must be even, 16–7680
- MP4/MOV: `-movflags +faststart`
- Audio: copied when the container supports it, otherwise AAC (MP3 for AVI)
- Container: same as input; `.webm`, `.wmv`, `.mpg` cannot hold H.264 and become `.mp4`
- Safe writes: output goes to a temporary file and is renamed only on success; "output = input" is refused
- Batch: subfolder layout is mirrored and same-named files are disambiguated

## Force-Delete Locked Files

Use `force_delete.bat` (logic in `force_delete.ps1`): double-click and pick files (`Ctrl` for multi-select), or drag files onto the bat.

> ⚠️ Batch-file limitation: **do not drag** a file whose name contains `&` or `^` and no spaces (cmd would run part of the name as a command). Use the picker instead.

The script:
1. Finds only this tool's `upscale.py` processes, their FFmpeg children, and FFmpeg processes using the selected files
2. Lists what it will stop and delete, and **proceeds only after you type `y`** (folders are refused)
3. Retries deletion 5 times; then offers deletion on next reboot (requires Administrator)

## Troubleshooting

**`ffmpeg not found` error**
→ The tool searches the Windows Registry automatically. If the error persists, reinstall FFmpeg.

**`AI dependencies not installed`**
→ Click "Install AI Packages" in the GUI or run `install_ai.bat`.

**AI mode hammers CPU at 99% but GPU stays at 0–5%**
→ A CPU build of PyTorch is installed — AI inference runs entirely on CPU. If the GPU status bar shows a red warning, click **One-Click Fix** to reinstall the CUDA build. Or run manually:
```powershell
pip install "torch>=2.13" --index-url https://download.pytorch.org/whl/cu130 --force-reinstall
```
Restart the app after installation; GPU utilization should rise significantly.

**AI mode is very slow (no GPU)**
→ Without a GPU, each frame takes 5–30 seconds. Long videos require patience; use fast mode first to verify the workflow.

**Out of memory (OOM)**
→ Tiling follows free VRAM and retries with smaller tiles on OOM. Close other programs using the GPU.

**GUI won't open**
→ Confirm Python is installed and in PATH; or run `python launcher.py` directly from the terminal.

**Output file won't play**
→ Ensure the conversion completed normally (do not read the output file while encoding). Successfully completed files include `-movflags +faststart` and are playable in all major players.

**File locked and cannot be deleted**
→ Use `force_delete.bat` (see above).

---

## Testing

```powershell
python -m pytest test_upscale.py -q
```

107 tests. Integration tests generate their own clip; tests needing FFmpeg or torch are skipped when unavailable. Covers target resolution, FFmpeg discovery, the streaming pipeline, tiling, weight verification, data-safety and argument-injection regressions, and an end-to-end AI pipeline.

## File Structure

```
video-upscaler/
├── start.bat           # Double-click to open the GUI
├── launcher.py         # GUI
├── upscale.py          # Single-file CLI
├── batch_upscale.py    # Batch CLI
├── ai_engine.py        # Real-ESRGAN network, weight verification, streaming pipeline
├── ffmpeg_utils.py     # FFmpeg discovery, input restrictions, probing, safe writes
├── upscaler_common.py  # Shared constants, batch planning, install steps
├── requirements.txt    # AI-mode dependencies
├── test_upscale.py     # Unit and integration tests
├── force_delete.bat    # Force-delete launcher
├── force_delete.ps1    # Force-delete logic
├── install_ai.bat      # AI package installer (CLI)
├── README.md           # Documentation (Traditional Chinese)
└── README.en.md        # Documentation (English)
```
