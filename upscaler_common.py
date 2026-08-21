"""
Shared constants and helpers for the launcher GUI and batch/CLI wrappers.
Keeps the video-extension list and the upscale.py invocation contract in
exactly one place instead of duplicated across launcher.py / batch_upscale.py.
"""

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
UPSCALE_PY = SCRIPT_DIR / "upscale.py"
PYTHON     = sys.executable

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv",
              ".webm", ".m4v", ".ts", ".mts", ".mpg", ".mpeg"}

TARGET_OPTS = ["480p", "720p", "1080p", "1440p", "4k"]
MODEL_OPTS  = ["RealESRGAN_x4plus", "RealESRGAN_x2plus"]


def build_upscale_cmd(src, dst, target: str, mode: str, model: str) -> list:
    """Build the `python upscale.py ...` argv for one file."""
    cmd = [PYTHON, str(UPSCALE_PY), str(src)]
    if dst:
        cmd.append(str(dst))
    cmd += ["--target", target, "--mode", mode]
    if mode == "ai":
        cmd += ["--model", model]
    return cmd


def find_video_files(input_dir: Path, recursive: bool) -> list:
    pattern = "**/*" if recursive else "*"
    return sorted(f for f in input_dir.glob(pattern) if f.suffix.lower() in VIDEO_EXTS)
