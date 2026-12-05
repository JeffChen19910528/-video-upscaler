"""
Shared constants and helpers for the launcher GUI and batch/CLI wrappers.
Keeps the video-extension list, output naming, the upscale.py invocation
contract and the dependency installation steps in exactly one place.

    python upscaler_common.py --install     # install AI dependencies
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from ffmpeg_utils import OUTPUT_CONTAINERS, is_partial

SCRIPT_DIR = Path(__file__).resolve().parent
UPSCALE_PY = SCRIPT_DIR / "upscale.py"
REQUIREMENTS = SCRIPT_DIR / "requirements.txt"
PYTHON     = sys.executable

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv",
              ".webm", ".m4v", ".ts", ".mts", ".mpg", ".mpeg"}

TARGET_OPTS = ["480p", "720p", "1080p", "1440p", "4k"]
MODEL_OPTS  = ["RealESRGAN_x4plus", "RealESRGAN_x2plus"]

OUTPUT_SUFFIX = "_upscaled"
TORCH_INDEX_CUDA = "https://download.pytorch.org/whl/cu130"
TORCH_INDEX_CPU  = "https://download.pytorch.org/whl/cpu"
TORCH_SPEC = "torch>=2.13"


def build_upscale_cmd(src, dst, target: str, mode: str, model: str) -> list:
    """Build the `python upscale.py ...` argv for one file."""
    cmd = [PYTHON, str(UPSCALE_PY), "--target", target, "--mode", mode]
    if mode == "ai":
        cmd += ["--model", model]
    # "--" so that a file named e.g. "-clip.mp4" is never parsed as an option.
    cmd += ["--", str(src)]
    if dst:
        cmd.append(str(dst))
    return cmd


def _output_ext(src: Path) -> str:
    """Keep the source container when it can hold H.264, otherwise use .mp4."""
    return src.suffix if src.suffix.lower() in OUTPUT_CONTAINERS else ".mp4"


def default_output_name(src: Path) -> str:
    return src.stem + OUTPUT_SUFFIX + _output_ext(src)


def _is_link_dir(entry: os.DirEntry) -> bool:
    if entry.is_symlink():
        return True
    attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    return bool(attrs & 0x400)   # reparse point (junction)


def find_video_files(input_dir: Path, recursive: bool, exclude: Path | None = None) -> list:
    """
    Sorted video files under input_dir. One directory listing per folder — O(n)
    to walk, O(n log n) to sort. Links/junctions are not followed (cycles), and
    `exclude` (the output folder) is skipped so results are never re-processed.
    """
    input_dir = Path(input_dir)
    skip = os.path.normcase(os.path.abspath(exclude)) if exclude else None
    if skip == os.path.normcase(os.path.abspath(input_dir)):
        skip, own_output = None, True
    else:
        own_output = False

    found, stack = [], [input_dir]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for e in it:
                    try:
                        if e.is_dir():
                            if (recursive and not _is_link_dir(e)
                                    and os.path.normcase(os.path.abspath(e.path)) != skip):
                                stack.append(Path(e.path))
                            continue
                        if not e.is_file():
                            continue
                    except OSError:
                        continue
                    stem, ext = os.path.splitext(e.name)
                    if ext.lower() not in VIDEO_EXTS or is_partial(e.name):
                        continue
                    if own_output and stem.endswith(OUTPUT_SUFFIX):
                        continue
                    found.append(Path(e.path))
        except OSError as err:
            if current == input_dir:
                raise
            print(f"  [WARN] Skipping unreadable folder: {err}")
    return sorted(found)


def plan_batch(input_dir: Path, output_dir: Path, recursive: bool) -> list:
    """
    Return [(source, destination)] with unique destinations: the subfolder layout
    is mirrored, and same-stem files in one folder are disambiguated.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    taken: set[str] = set()
    jobs = []
    for src in find_video_files(input_dir, recursive, exclude=output_dir):
        folder = output_dir / src.parent.relative_to(input_dir)
        dst = folder / default_output_name(src)
        n = 1
        while os.path.normcase(str(dst)) in taken:
            tag = src.suffix.lstrip(".").lower() + (f"_{n}" if n > 1 else "")
            dst = folder / f"{src.stem}_{tag}{OUTPUT_SUFFIX}{_output_ext(src)}"
            n += 1
        taken.add(os.path.normcase(str(dst)))
        jobs.append((src, dst))
    return jobs


# ── Dependency installation ──────────────────────────────────────────────────

def has_nvidia_gpu() -> bool:
    candidates = [
        os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ]
    if sys.platform != "win32":
        candidates.append(shutil.which("nvidia-smi") or "")
    return any(os.path.isfile(p) for p in candidates)


def install_steps(has_nvidia: bool) -> list:
    index = TORCH_INDEX_CUDA if has_nvidia else TORCH_INDEX_CPU
    return [
        [PYTHON, "-m", "pip", "install", "--upgrade", TORCH_SPEC, "--index-url", index],
        [PYTHON, "-m", "pip", "install", "-r", str(REQUIREMENTS)],
    ]


def main():
    if sys.argv[1:] != ["--install"]:
        sys.exit("Usage: python upscaler_common.py --install")
    nvidia = has_nvidia_gpu()
    print("NVIDIA GPU detected — installing CUDA build" if nvidia
          else "No NVIDIA GPU detected — installing CPU build")
    for cmd in install_steps(nvidia):
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
