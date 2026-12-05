"""
Video Super-Resolution Upscaler
Supports two modes:
  --mode simple  : FFmpeg Lanczos interpolation (fast, no GPU needed)
  --mode ai      : Real-ESRGAN AI upscaling (best quality, GPU optional)
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import ffmpeg_utils as fu
from ffmpeg_utils import (
    find_ffmpeg, ffprobe_for, get_video_info,
    parse_time as _parse_time,
    cleanup as _cleanup,
    check_nvenc as _check_nvenc,
    encoder_args as _encoder_args,
)
from upscaler_common import default_output_name

# Force stdout/stderr to UTF-8 so filenames with any Unicode characters print correctly
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PRESETS = {
    "480p":  (854,  480),
    "720p":  (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k":    (3840, 2160),
}
MIN_TARGET_SIDE = 16
MAX_TARGET_SIDE = 7680


def _auto_tile_size(use_gpu: bool) -> int:
    """Upper bound for the Real-ESRGAN tile size based on total GPU VRAM (0 = no bound)."""
    if not use_gpu:
        return 256
    try:
        import torch
        vram = torch.cuda.get_device_properties(0).total_memory
        # Use 7.5 GiB threshold: NVIDIA "8GB" cards report ~7.8 GiB actual
        if vram >= 7.5 * 1024 ** 3:
            return 0
        if vram >= 5.5 * 1024 ** 3:
            return 768
        if vram >= 3.5 * 1024 ** 3:
            return 512
        return 256
    except Exception:
        return 512


def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def resolve_target(w, h, target_res):
    """
    Given source (w, h) and a target like '1080p', '4k', or '1920x1080',
    return (target_w, target_h, scale_factor).

    Presets keep the source aspect ratio, fitting inside the preset box (rotated
    for portrait sources). An explicit WxH is used as given.
    """
    key = target_res.strip().lower()
    if key in PRESETS:
        bw, bh = PRESETS[key]
        if h > w:
            bw, bh = bh, bw
        fit = min(bw / w, bh / h)
        tw, th = min(_even(w * fit), bw), min(_even(h * fit), bh)
    else:
        m = re.fullmatch(r"(\d{1,5})x(\d{1,5})", key)
        if not m:
            raise ValueError(f"Unrecognised target resolution: '{target_res}'. "
                             "Use e.g. 1080p, 4k, 1920x1080")
        tw, th = int(m.group(1)), int(m.group(2))
        if not all(MIN_TARGET_SIDE <= v <= MAX_TARGET_SIDE for v in (tw, th)):
            raise ValueError(f"Target {tw}x{th} out of range "
                             f"({MIN_TARGET_SIDE}–{MAX_TARGET_SIDE} per side)")
        if tw % 2 or th % 2:
            raise ValueError(f"Target {tw}x{th} must use even numbers (H.264 requirement)")

    scale = max(tw / w, th / h)
    return tw, th, scale


def check_paths(input_path: str, output_path: str):
    """Reject output paths that would damage the source or cannot be written."""
    inp, out = Path(input_path), Path(output_path)
    same = os.path.normcase(str(inp.resolve())) == os.path.normcase(str(out.resolve()))
    if same or (out.exists() and os.path.samefile(inp, out)):
        raise ValueError("Output must not be the same file as the input")
    if out.is_dir():
        raise ValueError(f"Output path is a directory: {out}")
    if out.suffix.lower() not in fu.OUTPUT_CONTAINERS:
        raise ValueError(f"Unsupported output container '{out.suffix}'. "
                         f"Use one of: {', '.join(sorted(fu.OUTPUT_CONTAINERS))}")


def upscale_simple(input_path, output_path, target_w, target_h, ffmpeg, ffprobe):
    """FFmpeg Lanczos upscaling — fast, no AI."""
    check_paths(input_path, output_path)
    info = fu.probe(ffprobe, input_path)
    print(f"  Source  : {info['width']}x{info['height']}  "
          f"{float(info['rate']):.3f} fps  {info['duration']:.1f}s")
    print(f"  Target  : {target_w}x{target_h}")
    print(f"  Method  : Lanczos interpolation (FFmpeg)")

    print("\nRunning FFmpeg ...\n")
    with fu.atomic_output(output_path) as part:
        cmd = [
            ffmpeg, "-nostdin", *fu.SAFE_INPUT_ARGS, "-i", input_path,
            "-map", "0:V:0", "-map", "0:a:0?",
            "-vf", f"scale={target_w}:{target_h}:flags=lanczos,format=yuv420p",
            *_encoder_args(False),
            *fu.audio_args(info["audio_codec"], output_path),
            *fu.container_args(output_path),
            "-y", part,
        ]
        fu.run_ffmpeg(cmd, info["duration"], part)
    print(f"\nDone: {output_path}")


def upscale_ai(input_path, output_path, target_w, target_h, ffmpeg, ffprobe, model_name):
    """Real-ESRGAN upscaling through the in-memory streaming pipeline (see ai_engine)."""
    check_paths(input_path, output_path)
    try:
        import ai_engine
    except ImportError as e:
        print(f"\n[WARN] AI dependencies not installed ({e}).")
        print("Run: install_ai.bat  (or: python upscaler_common.py --install)")
        print("\nFalling back to simple Lanczos mode ...\n")
        upscale_simple(input_path, output_path, target_w, target_h, ffmpeg, ffprobe)
        return

    info = fu.probe(ffprobe, input_path)
    w, h = info["width"], info["height"]
    needed = max(target_w / w, target_h / h)
    if model_name not in ai_engine.MODELS:
        print(f"[WARN] Unknown model '{model_name}', defaulting to RealESRGAN_x4plus")
        model_name = "RealESRGAN_x4plus"
    # x4plus on a <3x job renders a 4x intermediate only to shrink it again.
    if needed < 3 and model_name == "RealESRGAN_x4plus":
        model_name = "RealESRGAN_x2plus"
        print("  [Auto]  Switched to RealESRGAN_x2plus (scale < 3x, much faster)")

    print(f"  Source  : {w}x{h}  {float(info['rate']):.3f} fps  {info['duration']:.1f}s")
    print(f"  Target  : {target_w}x{target_h}")
    print(f"  Model   : {model_name}", flush=True)

    frames = ai_engine.upscale_video(input_path, output_path, info, (target_w, target_h),
                                     model_name, ffmpeg, _auto_tile_size)
    print(f"\nDone: {output_path}  ({frames} frames)")


def run(args):
    input_path = str(Path(args.input).resolve())
    if not Path(input_path).is_file():
        raise ValueError(f"Input file not found: {input_path}")

    output_path = str(Path(args.output).resolve()) if args.output else \
        str(Path(input_path).with_name(default_output_name(Path(input_path))))
    check_paths(input_path, output_path)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValueError("ffmpeg not found. Install via: winget install Gyan.FFmpeg")
    ffprobe = ffprobe_for(ffmpeg)

    w, h, *_ = get_video_info(ffprobe, input_path)
    target_w, target_h, _ = resolve_target(w, h, args.target)

    print(f"\n{'='*54}")
    print(f"  Video Upscaler")
    print(f"{'='*54}")
    print(f"  Input   : {Path(input_path).name}")
    print(f"  Output  : {Path(output_path).name}")
    print(f"  Mode    : {args.mode.upper()}")

    if args.mode == "simple":
        upscale_simple(input_path, output_path, target_w, target_h, ffmpeg, ffprobe)
    else:
        upscale_ai(input_path, output_path, target_w, target_h, ffmpeg, ffprobe, args.model)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Upscale video resolution using Lanczos or AI super-resolution"
    )
    parser.add_argument("input",  help="Input video file (e.g. video.mp4)")
    parser.add_argument("output", nargs="?", help="Output file (default: input_upscaled.mp4)")
    parser.add_argument("--target", default="1080p",
                        help="Target resolution: 720p, 1080p, 4k, or WxH (default: 1080p)")
    parser.add_argument("--mode", choices=["simple", "ai"], default="simple",
                        help="Upscaling mode: simple=FFmpeg Lanczos, ai=Real-ESRGAN (default: simple)")
    parser.add_argument("--model", default="RealESRGAN_x4plus",
                        choices=["RealESRGAN_x4plus", "RealESRGAN_x2plus"],
                        help="AI model to use (only in ai mode)")
    args = parser.parse_args(argv)

    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit("[ERROR] Interrupted")
    except subprocess.CalledProcessError as e:
        sys.exit(f"[ERROR] ffmpeg failed (returncode={e.returncode})")
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
