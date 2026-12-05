"""
Batch Video Upscaler (CLI)
Process all videos in a folder with the same settings.

Usage:
  python batch_upscale.py <input_folder> [output_folder] [options]
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from ffmpeg_utils import remove_partials
from upscaler_common import UPSCALE_PY, build_upscale_cmd, plan_batch


# Paths containing characters the console code page lacks must not crash the batch
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def process_file(src: Path, dst: Path, args) -> bool:
    cmd = build_upscale_cmd(src, dst, args.target, args.mode, args.model)
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="Batch upscale all videos in a folder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python batch_upscale.py ./raw_videos --target 1080p
  python batch_upscale.py ./raw_videos ./output --mode ai --target 4k
  python batch_upscale.py ./raw_videos --recursive --target 720p
        """
    )
    parser.add_argument("input_dir",        help="Folder containing source videos")
    parser.add_argument("output_dir",       nargs="?", help="Output folder (default: input_dir/upscaled)")
    parser.add_argument("--target",         default="1080p",
                        choices=["480p", "720p", "1080p", "1440p", "4k"],
                        help="Target resolution (default: 1080p)")
    parser.add_argument("--mode",           default="simple", choices=["simple", "ai"],
                        help="Upscale method: simple=Lanczos, ai=Real-ESRGAN (default: simple)")
    parser.add_argument("--model",          default="RealESRGAN_x4plus",
                        choices=["RealESRGAN_x4plus", "RealESRGAN_x2plus"],
                        help="AI model (ai mode only)")
    parser.add_argument("--recursive", "-r", action="store_true",
                        help="Search subfolders recursively")
    parser.add_argument("--skip-existing",  action="store_true",
                        help="Skip files that already exist in output folder")
    args = parser.parse_args()

    # ── Validate ──────────────────────────────────────────────────────────
    if not UPSCALE_PY.exists():
        sys.exit(f"[ERROR] upscale.py not found at {UPSCALE_PY}")

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        sys.exit(f"[ERROR] Not a directory: {input_dir}")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else input_dir / "upscaled"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Collect files ─────────────────────────────────────────────────────
    jobs = plan_batch(input_dir, output_dir, args.recursive)

    if not jobs:
        print(f"No video files found in: {input_dir}")
        return

    print(f"\n{'='*60}")
    print(f"  Batch Video Upscaler")
    print(f"{'='*60}")
    print(f"  Input     : {input_dir}")
    print(f"  Output    : {output_dir}")
    print(f"  Target    : {args.target}")
    print(f"  Mode      : {args.mode.upper()}")
    print(f"  Files     : {len(jobs)}")
    print(f"{'='*60}\n")

    # ── Process ───────────────────────────────────────────────────────────
    ok_list   = []
    fail_list = []
    skip_list = []
    batch_start = time.time()

    width = len(str(len(jobs)))
    for i, (src, out) in enumerate(jobs, 1):
        name = str(src.relative_to(input_dir))
        prefix = f"[{i:>{width}} / {len(jobs)}]"

        if args.skip_existing and out.exists():
            print(f"{prefix}  SKIP  {name}")
            skip_list.append(name)
            continue

        print(f"{prefix}  ►  {name}")
        print(f"            →  {out.name}", flush=True)

        t0 = time.time()
        try:
            success = process_file(src, out, args) and out.is_file()
        except KeyboardInterrupt:
            remove_partials(str(out))
            sys.exit("[ERROR] Interrupted")
        elapsed = time.time() - t0

        if success:
            size_mb = out.stat().st_size / 1_048_576
            print(f"            ✓  Done  ({fmt_time(elapsed)}, {size_mb:.1f} MB)\n")
            ok_list.append(name)
        else:
            print(f"            ✗  FAILED\n")
            fail_list.append(name)

    # ── Summary ───────────────────────────────────────────────────────────
    total_time = time.time() - batch_start
    print(f"\n{'='*60}")
    print(f"  Batch Summary  ({fmt_time(total_time)} total)")
    print(f"{'='*60}")
    print(f"  Succeeded : {len(ok_list)}")
    print(f"  Failed    : {len(fail_list)}")
    if skip_list:
        print(f"  Skipped   : {len(skip_list)}")

    if fail_list:
        print("\n  Failed files:")
        for name in fail_list:
            print(f"    - {name}")

    # ── Write log ─────────────────────────────────────────────────────────
    log_path = output_dir / "batch_log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Batch Upscale Log\n")
        f.write(f"Input  : {input_dir}\n")
        f.write(f"Output : {output_dir}\n")
        f.write(f"Target : {args.target}  Mode: {args.mode}\n\n")
        f.write(f"Succeeded ({len(ok_list)}):\n")
        for name in ok_list:
            f.write(f"  OK    {name}\n")
        if fail_list:
            f.write(f"\nFailed ({len(fail_list)}):\n")
            for name in fail_list:
                f.write(f"  FAIL  {name}\n")
        if skip_list:
            f.write(f"\nSkipped ({len(skip_list)}):\n")
            for name in skip_list:
                f.write(f"  SKIP  {name}\n")

    print(f"\n  Log saved: {log_path}\n")


if __name__ == "__main__":
    main()
