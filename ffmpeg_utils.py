"""
FFmpeg / ffprobe helpers: safe discovery, hardened input handling, probing,
progress reporting and atomic output files.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

_TIME_RE  = re.compile(r"time=(\d+):(\d+):([\d.]+)")
_FPS_RE   = re.compile(r"fps=\s*([\d.]+)")
_SPEED_RE = re.compile(r"speed=\s*([\d.]+)x")

NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

# Only real video containers, read from local disk. Without this, a text file
# renamed to .mp4 (concat script / playlist) can make ffmpeg pull in other
# local files or remote URLs.
INPUT_FORMATS = "mov,matroska,webm,avi,asf,flv,live_flv,mpegts,mpeg,mpegvideo,m4v"
SAFE_INPUT_ARGS = ["-protocol_whitelist", "file", "-format_whitelist", INPUT_FORMATS]

MAX_SOURCE_SIDE = 8192
PROBE_TIMEOUT = 60

# Containers that can hold the H.264 stream we produce, and which source audio
# codecs each can take without re-encoding (None = anything).
OUTPUT_CONTAINERS = {
    ".mp4":  {"aac", "mp3", "ac3", "eac3", "alac"},
    ".m4v":  {"aac", "mp3", "ac3", "alac"},
    ".mov":  {"aac", "mp3", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s24le"},
    ".mkv":  None,
    ".avi":  {"mp3", "ac3", "pcm_s16le"},
    ".ts":   {"aac", "mp3", "mp2", "ac3"},
    ".mts":  {"aac", "mp3", "mp2", "ac3"},
    ".m2ts": {"aac", "mp3", "mp2", "ac3"},
    ".flv":  {"aac", "mp3"},
}


def find_ffmpeg():
    """
    Locate ffmpeg, reading the registry PATH so stale-environment callers still work.

    Only absolute directories are searched: shutil.which() on Windows also looks
    in the current directory, so an ffmpeg.exe planted next to downloaded videos
    would be executed.
    """
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    search_dirs: list[str] = os.environ.get("PATH", "").split(os.pathsep)

    if sys.platform == "win32":
        # The real current PATH (catches winget installs made after launch).
        try:
            import winreg
            for hive, sub in [
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                (winreg.HKEY_CURRENT_USER,  r"Environment"),
            ]:
                try:
                    with winreg.OpenKey(hive, sub) as key:
                        val, _ = winreg.QueryValueEx(key, "PATH")
                except OSError:
                    continue
                search_dirs.extend(os.path.expandvars(val).split(os.pathsep))
        except ImportError:
            pass

        local = os.environ.get("LOCALAPPDATA", "")
        if local and os.path.isabs(local):
            winget = Path(local) / "Microsoft" / "WinGet"
            search_dirs.append(str(winget / "Links"))
            search_dirs.extend(str(p) for p in sorted(
                winget.glob("Packages/Gyan.FFmpeg*/**/bin"), reverse=True))
        search_dirs += [r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"]

    for d in search_dirs:
        d = d.strip().strip('"')
        if not d or not os.path.isabs(d):
            continue
        p = Path(d) / exe
        try:
            if p.is_file():
                return str(p)
        except OSError:
            continue
    return None


def ffprobe_for(ffmpeg: str) -> str:
    p = Path(ffmpeg)
    return str(p.with_name(p.name.lower().replace("ffmpeg", "ffprobe")))


def parse_time(h, m, s) -> float:
    return int(h) * 3600 + int(m) * 60 + float(s)


def _rate(text) -> Fraction | None:
    try:
        f = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return f if 0 < f <= 1000 else None


def probe(ffprobe: str, input_path: str) -> dict:
    """Return validated metadata for the first real video stream."""
    cmd = [ffprobe, "-v", "error", *SAFE_INPUT_ARGS,
           "-print_format", "json", "-show_streams", "-show_format", input_path]
    try:
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8",
                           errors="replace", timeout=PROBE_TIMEOUT, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffprobe timed out on '{input_path}'") from None
    if r.returncode != 0 or not (r.stdout or "").strip():
        raise RuntimeError(f"ffprobe failed on '{input_path}': {(r.stderr or '').strip()[-500:]}")
    data = json.loads(r.stdout)

    streams = data.get("streams", [])
    video = next((s for s in streams
                  if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise RuntimeError(f"No video stream in '{input_path}'")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if not (0 < width <= MAX_SOURCE_SIDE and 0 < height <= MAX_SOURCE_SIDE):
        raise RuntimeError(f"Unsupported source resolution {width}x{height} "
                           f"(limit {MAX_SOURCE_SIDE} per side)")

    # ffmpeg auto-rotates while decoding, so report the displayed orientation.
    rotation = 0
    for sd in video.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(float(sd["rotation"]))
    sar = video.get("sample_aspect_ratio", "1:1")
    sar_f = _rate(sar.replace(":", "/")) or Fraction(1)
    if abs(rotation) % 180 == 90:
        width, height = height, width
        sar_f = 1 / sar_f

    # avg_frame_rate is the true rate; r_frame_rate can be a timebase (e.g. 1000)
    # for variable-frame-rate sources.
    rate = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) or Fraction(30)

    try:
        duration = float(data.get("format", {}).get("duration", 0))
    except (TypeError, ValueError):
        duration = 0.0

    return {
        "width": width, "height": height, "rate": rate, "duration": max(duration, 0.0),
        "sar": sar_f, "color_space": video.get("color_space"),
        "audio_codec": audio.get("codec_name") if audio else None,
    }


def get_video_info(ffprobe, input_path):
    """Return (width, height, fps, duration) for the input video."""
    i = probe(ffprobe, input_path)
    return i["width"], i["height"], round(float(i["rate"]), 3), i["duration"]


def audio_args(audio_codec: str | None, output_path: str) -> list[str]:
    allowed = OUTPUT_CONTAINERS.get(Path(output_path).suffix.lower())
    if audio_codec is None or allowed is None or audio_codec in allowed:
        return ["-c:a", "copy"]
    codec = "libmp3lame" if Path(output_path).suffix.lower() == ".avi" else "aac"
    return ["-c:a", codec, "-b:a", "192k"]


def container_args(output_path: str) -> list[str]:
    if Path(output_path).suffix.lower() in (".mp4", ".m4v", ".mov"):
        return ["-movflags", "+faststart"]
    return []


def cleanup(path: str):
    """Delete an incomplete output file, ignoring errors if it's already gone or locked."""
    try:
        p = Path(path)
        if p.is_file():
            p.unlink()
            print(f"  (removed incomplete file: {p.name})")
    except OSError:
        pass


PARTIAL_TAG = ".upscale-part"


def is_partial(name: str) -> bool:
    return PARTIAL_TAG in name


def remove_partials(output_path: str):
    """Remove leftovers of a killed job. Files still held open cannot be removed."""
    out = Path(output_path)
    prefix = out.stem + PARTIAL_TAG
    try:
        for p in out.parent.iterdir():
            if p.name.startswith(prefix) and p.suffix == out.suffix:
                cleanup(str(p))
    except OSError:
        pass


@contextmanager
def atomic_output(output_path: str):
    """
    Yield a temporary sibling path and move it over output_path only on success,
    so a failed or killed job never destroys an existing file or leaves a
    truncated one under the final name.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    remove_partials(output_path)
    part = out.with_name(f"{out.stem}{PARTIAL_TAG}{os.getpid()}{out.suffix}")
    try:
        yield str(part)
        os.replace(part, out)
    finally:
        if part.exists():
            cleanup(str(part))


def drain(stream, tail: deque) -> threading.Thread:
    """Consume a subprocess pipe in the background, keeping only the last lines."""
    def _run():
        for line in iter(stream.readline, b""):
            tail.append(line.decode("utf-8", "replace").rstrip())
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def run_ffmpeg(cmd: list, duration: float, output_path: str):
    """Run FFmpeg, printing PROGRESS: lines so the GUI can track progress."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        creationflags=NO_WINDOW,
    )
    t0 = time.time()
    tail: deque = deque(maxlen=15)
    try:
        for raw in proc.stderr:
            m = _TIME_RE.search(raw)
            if not m:
                tail.append(raw.rstrip())
                continue
            cur = parse_time(*m.groups())
            pct = min(cur / duration * 100, 99.9) if duration > 0 else 0
            fps_m   = _FPS_RE.search(raw)
            speed_m = _SPEED_RE.search(raw)
            fps   = fps_m.group(1)   if fps_m   else "?"
            speed = speed_m.group(1) if speed_m else "?"
            elapsed = time.time() - t0
            eta = max(elapsed / (pct / 100) - elapsed, 0) if pct > 0 else 0
            # Structured line for GUI — prefix keeps it out of user-visible log
            print(f"PROGRESS:{pct:.1f}:{fps}:{speed}:{eta:.0f}", flush=True)
    except BaseException:
        proc.kill()
        raise
    finally:
        proc.wait()

    if proc.returncode != 0:
        print("\n".join(tail))
        cleanup(output_path)
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def check_nvenc(ffmpeg: str) -> bool:
    """Return True if this ffmpeg build lists the h264_nvenc encoder."""
    try:
        r = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW,
        )
        return "h264_nvenc" in r.stdout
    except Exception:
        return False


def nvenc_works(ffmpeg: str, width: int, height: int) -> bool:
    """Trial-encode one frame: a listed encoder may still fail (driver, >4096 px)."""
    try:
        r = subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color=s={width}x{height}",
             "-frames:v", "1", *encoder_args(True), "-pix_fmt", "yuv420p", "-f", "null", "-"],
            capture_output=True, timeout=30, creationflags=NO_WINDOW,
        )
        return r.returncode == 0
    except Exception:
        return False


def encoder_args(use_nvenc: bool) -> list[str]:
    if use_nvenc:
        # NVENC: hardware H.264 encoding on NVIDIA GPU
        return ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "18",
                "-preset", "p4", "-b:v", "0"]
    return ["-c:v", "libx264", "-crf", "18", "-preset", "medium"]
