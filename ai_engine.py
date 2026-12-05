"""
Real-ESRGAN inference and the streaming video pipeline.

    ffmpeg (decode) ─pipe→ reader thread ─queue→ GPU ─queue→ writer thread ─pipe→ ffmpeg (encode)

Frames never touch the disk: temp-disk usage is zero and memory is bounded by the
queue sizes, independent of video length. Work is O(frames × pixels), and runs of
identical frames are inferred only once.

Requires only torch + numpy. The RRDBNet architecture follows BasicSR
(Apache-2.0, https://github.com/XPixelGroup/BasicSR).
"""

import hashlib
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ffmpeg_utils as fu

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

MODELS = {
    "RealESRGAN_x4plus": {
        "scale": 4,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
    },
    "RealESRGAN_x2plus": {
        "scale": 2,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    },
}
MAX_WEIGHT_BYTES = 200 * 1024 * 1024
TILE_PAD = 10
QUEUE_FRAMES = 4
TILE_CHOICES = (768, 512, 384, 256, 192, 128)


# ── Network ──────────────────────────────────────────────────────────────────

class _DenseBlock(nn.Module):
    def __init__(self, nf, gc):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, nf, gc):
        super().__init__()
        self.rdb1 = _DenseBlock(nf, gc)
        self.rdb2 = _DenseBlock(nf, gc)
        self.rdb3 = _DenseBlock(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, scale, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        in_ch = 3 * (4 if scale == 2 else 1)
        self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            x = F.pixel_unshuffle(x, 2)
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


# ── Weights ──────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_weights(model_name: str) -> Path:
    """Return a local weight file whose SHA-256 matches the pinned value."""
    spec = MODELS[model_name]
    target = WEIGHTS_DIR / f"{model_name}.pth"
    if target.is_file():
        if _sha256(target) == spec["sha256"]:
            return target
        print(f"  [WARN] Checksum mismatch, re-downloading: {target}")

    if not spec["url"].startswith("https://"):
        raise RuntimeError("Model URL must use https")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(f".{os.getpid()}.part")
    print(f"  Downloading model: {spec['url']}", flush=True)
    try:
        with urllib.request.urlopen(spec["url"], timeout=60) as r, open(part, "wb") as f:  # nosec B310
            size = 0
            while block := r.read(1 << 20):
                size += len(block)
                if size > MAX_WEIGHT_BYTES:
                    raise RuntimeError("Model download exceeds size limit")
                f.write(block)
        if _sha256(part) != spec["sha256"]:
            raise RuntimeError(f"Checksum mismatch for downloaded {model_name}; refusing to load")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return target


def load_model(model_name: str, device: torch.device) -> RRDBNet:
    # weights_only=True: a tampered checkpoint cannot execute code while loading.
    state = torch.load(ensure_weights(model_name), map_location="cpu", weights_only=True)
    model = RRDBNet(MODELS[model_name]["scale"])
    model.load_state_dict(state["params_ema" if "params_ema" in state else "params"], strict=True)
    model.eval().requires_grad_(False)
    model.to(device)
    if device.type == "cuda":
        model.half().to(memory_format=torch.channels_last)
    return model


# ── Inference ────────────────────────────────────────────────────────────────

def tile_grid(width: int, height: int, tile: int, pad: int) -> tuple[int, int]:
    """
    Columns and rows that cover the frame with the least total inferred area while
    no input window exceeds the (tile + 2*pad)² pixels the VRAM budget allows.
    Fixed square tiles would e.g. infer 1.8x the pixels of a 1280x720 frame.
    """
    limit = (tile + 2 * pad) ** 2
    best = None
    for nx in range(1, -(-width // 32) + 1):
        win_w = min(width, -(-width // nx) + 2 * pad)
        for ny in range(1, -(-height // 32) + 1):
            win_h = min(height, -(-height // ny) + 2 * pad)
            if win_w * win_h <= limit:
                cost = (nx * ny * win_w * win_h, nx * ny)
                if best is None or cost < best[0]:
                    best = (cost, nx, ny)
                break   # more rows only add overlap
    if best is None:
        raise ValueError(f"Tile size {tile} is too small")
    return best[1], best[2]


def tile_boxes(width: int, height: int, tile: int, pad: int):
    """
    Cover a frame with tiles whose input windows all have the same size (stable
    shapes keep cuDNN fast). Returns ((win_w, win_h), boxes) where each box is
    (window_x, window_y, core_x0, core_y0, core_x1, core_y1).
    """
    nx, ny = tile_grid(width, height, tile, pad)
    core_w, core_h = -(-width // nx), -(-height // ny)
    win_w = min(width, core_w + 2 * pad)
    win_h = min(height, core_h + 2 * pad)
    boxes = []
    for y0 in range(0, height, core_h):
        for x0 in range(0, width, core_w):
            wx = min(max(x0 - pad, 0), width - win_w)
            wy = min(max(y0 - pad, 0), height - win_h)
            boxes.append((wx, wy, x0, y0, min(x0 + core_w, width), min(y0 + core_h, height)))
    return (win_w, win_h), boxes


class Upscaler:
    """
    Turns an HxWx3 uint8 RGB frame into a frame of the requested size.
    Frames are inferred one at a time: this network is compute-bound on the GPU,
    so batching adds VRAM use without adding throughput.
    """

    def __init__(self, model, model_scale: int, device: torch.device,
                 out_size: tuple[int, int], tile: int = 0):
        self.model = model
        self.scale = model_scale
        self.device = device
        self.out_w, self.out_h = out_size
        self.tile = tile
        self.half = device.type == "cuda"

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h, pad_w = (h % 2, w % 2) if self.scale == 2 else (0, 0)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), "replicate")
        if self.half:
            x = x.contiguous(memory_format=torch.channels_last)
        y = self.model(x)
        return y[..., : h * self.scale, : w * self.scale]

    def _tiled(self, x: torch.Tensor) -> torch.Tensor:
        _, c, h, w = x.shape
        s = self.scale
        (win_w, win_h), boxes = tile_boxes(w, h, self.tile, TILE_PAD)
        out = x.new_empty((1, c, h * s, w * s))
        for wx, wy, x0, y0, x1, y1 in boxes:
            res = self._forward(x[:, :, wy:wy + win_h, wx:wx + win_w])
            out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = \
                res[:, :, (y0 - wy) * s:(y1 - wy) * s, (x0 - wx) * s:(x1 - wx) * s]
        return out

    @torch.inference_mode()
    def _infer(self, frame: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(frame).to(self.device).permute(2, 0, 1).unsqueeze(0)
        x = (x.half() if self.half else x.float()).div_(255.0)
        y = self._tiled(x) if self.tile else self._forward(x)
        y = y.clamp(0, 1)
        if y.shape[-2:] != (self.out_h, self.out_w):
            y = F.interpolate(y.float(), size=(self.out_h, self.out_w),
                              mode="bicubic", antialias=True, align_corners=False).clamp_(0, 1)
        y = y.mul_(255.0).round_().to(torch.uint8)
        return y[0].permute(1, 2, 0).contiguous().cpu().numpy()

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Infer one frame, shrinking the tile size if the GPU runs out of memory."""
        while True:
            try:
                return self._infer(frame)
            except torch.cuda.OutOfMemoryError:
                smaller = [t for t in TILE_CHOICES if not self.tile or t < self.tile]
                if not smaller:
                    raise
                self.tile = smaller[0]
            torch.cuda.empty_cache()   # outside "except": the traceback pins tensors
            print(f"  [WARN] GPU out of memory — retrying with tile={self.tile}", flush=True)


def plan_tile(model, device, width: int, height: int, max_tile: int) -> int:
    """
    Choose a tile size (0 = whole frame) from measured VRAM use. On Windows an
    oversized request usually spills into shared memory (many times slower)
    instead of failing, so relying on OutOfMemoryError alone is not enough.
    """
    if device.type != "cuda":
        return max_tile if max_tile and width * height > max_tile * max_tile else 0

    side = 192
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        x = torch.zeros((1, 3, side, side), device=device).half()
        model(x.contiguous(memory_format=torch.channels_last))
        del x
    per_px = (torch.cuda.max_memory_allocated(device) - base) / (side * side)
    torch.cuda.empty_cache()
    budget = torch.cuda.mem_get_info(device)[0] * 0.75

    if per_px * width * height * 1.1 <= budget and (not max_tile or max(width, height) <= max_tile * 2):
        return 0
    for tile in TILE_CHOICES:
        if max_tile and tile > max_tile:
            continue
        if per_px * min(width, tile + 2 * TILE_PAD) * min(height, tile + 2 * TILE_PAD) <= budget:
            return tile
    return TILE_CHOICES[-1]


# ── Streaming pipeline ───────────────────────────────────────────────────────

class _Aborted(Exception):
    pass


def _put(q, item, stop):
    while not stop.is_set():
        try:
            return q.put(item, timeout=0.1)
        except queue.Full:
            pass
    raise _Aborted


def _get(q, stop):
    while not stop.is_set():
        try:
            return q.get(timeout=0.1)
        except queue.Empty:
            pass
    raise _Aborted


def _read_exact(stream, buf: memoryview) -> bool:
    got = 0
    while got < len(buf):
        n = stream.readinto(buf[got:])
        if not n:
            return False
        got += n
    return True


def process_stream(upscale, source, sink, width: int, height: int, total_frames: int,
                   progress_interval: float = 0.25) -> int:
    """
    Read raw RGB frames from `source`, upscale them, write raw frames to `sink`.
    Returns the number of frames written. Any thread's failure stops all of them.
    """
    read_q: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
    write_q: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
    stop = threading.Event()
    errors: list[BaseException] = []

    def _reader():
        try:
            while True:
                frame = np.empty((height, width, 3), dtype=np.uint8)
                if not _read_exact(source, memoryview(frame).cast("B")):
                    break
                _put(read_q, frame, stop)
            _put(read_q, None, stop)
        except _Aborted:
            pass
        except BaseException as e:
            errors.append(e)
            stop.set()

    def _writer():
        try:
            while (frame := _get(write_q, stop)) is not None:
                sink.write(memoryview(frame))
        except _Aborted:
            pass
        except BaseException as e:
            errors.append(e)
            stop.set()

    reader = threading.Thread(target=_reader, daemon=True)
    writer = threading.Thread(target=_writer, daemon=True)
    reader.start()
    writer.start()

    done, t0, last_report = 0, time.time(), 0.0
    previous_in = previous_out = None
    try:
        while (frame := _get(read_q, stop)) is not None:
            # Static shots and frame-rate padding repeat frames: skip the GPU.
            if previous_in is None or not np.array_equal(frame, previous_in):
                previous_in, previous_out = frame, upscale(frame)
            _put(write_q, previous_out, stop)
            done += 1
            now = time.time()
            if now - last_report >= progress_interval:
                last_report = now
                total = max(total_frames, done)
                fps = done / max(now - t0, 1e-6)
                print(f"PROGRESS:{min(done / total * 100, 99.9):.1f}:{fps:.2f}:AI:"
                      f"{(total - done) / fps:.0f}", flush=True)
        _put(write_q, None, stop)
        writer.join()
    except _Aborted:
        pass
    finally:
        if sys.exc_info()[0] is not None or errors:
            stop.set()
    if errors:
        raise errors[0]
    return done


def output_sar(src_sar, src_size, out_size) -> Fraction:
    """
    Pixel aspect ratio that preserves the display aspect (as ffmpeg's scale filter
    does), ignoring the sub-1% drift caused by rounding to even dimensions.
    """
    stretch = Fraction(src_size[0] * out_size[1], src_size[1] * out_size[0])
    if abs(stretch - 1) < Fraction(1, 100):
        return Fraction(src_sar)
    return (Fraction(src_sar) * stretch).limit_denominator(10000)


def upscale_video(input_path: str, output_path: str, info: dict, target: tuple[int, int],
                  model_name: str, ffmpeg: str, max_tile_fn) -> int:
    width, height, rate, duration = info["width"], info["height"], info["rate"], info["duration"]
    out_w, out_h = target
    scale = MODELS[model_name]["scale"]

    use_gpu = torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    if use_gpu:
        torch.backends.cudnn.benchmark = True
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU     : {torch.cuda.get_device_name(0)} (CUDA — FP16 啟用, "
              f"{props.total_memory / 1024 ** 3:.1f} GB VRAM)")
    else:
        ver = torch.__version__
        print(f"  [錯誤] GPU 無法使用！PyTorch 版本：{ver}")
        if "+cpu" in ver:
            print("  ► 原因：安裝的是 CPU 版 PyTorch，沒有 CUDA 支援。")
            print("  ► 修復：在程式介面按「安裝 AI 套件」重新安裝。")
        else:
            print("  ► 原因：CUDA 驅動程式或版本不符，請確認 NVIDIA 驅動已正確安裝。")
        print("  ► 目前退回 CPU 處理，速度將非常慢。")

    model = load_model(model_name, device)
    tile = plan_tile(model, device, width, height, max_tile_fn(use_gpu))
    print(f"  Tile    : {tile or '無分塊'}  (依可用 VRAM 自動選擇)")
    upsampler = Upscaler(model, scale, device, (out_w, out_h), tile=tile)

    use_nvenc = use_gpu and fu.check_nvenc(ffmpeg) and fu.nvenc_works(ffmpeg, out_w, out_h)
    print(f"  Encoder : {'h264_nvenc (GPU)' if use_nvenc else 'libx264 (CPU)'}")

    src_matrix = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601",
                  "bt2020nc": "bt2020"}.get(info["color_space"],
                                            "bt709" if height >= 720 else "bt601")
    rate_s = f"{Fraction(rate).numerator}/{Fraction(rate).denominator}"
    sar = output_sar(info["sar"], (width, height), (out_w, out_h))

    decode_cmd = [
        ffmpeg, "-v", "error", "-nostdin", *fu.SAFE_INPUT_ARGS, "-i", input_path,
        "-map", "0:V:0",
        # Constant frame rate from t=0 keeps variable-rate sources in sync with audio.
        "-vf", f"fps={rate_s}:start_time=0,scale=in_color_matrix={src_matrix},format=rgb24",
        "-f", "rawvideo", "pipe:1",
    ]
    with fu.atomic_output(output_path) as part:
        encode_cmd = [
            ffmpeg, "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}",
            "-r", rate_s, "-i", "pipe:0",
            *fu.SAFE_INPUT_ARGS, "-i", input_path,
            "-map", "0:v", "-map", "1:a:0?",
            "-vf", "scale=out_color_matrix=bt709,format=yuv420p,"
                   f"setsar={sar.numerator}/{sar.denominator}",
            *fu.encoder_args(use_nvenc),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            *fu.audio_args(info["audio_codec"], output_path),
            *fu.container_args(output_path),
            "-y", part,
        ]
        decoder = subprocess.Popen(decode_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, creationflags=fu.NO_WINDOW)
        encoder = None
        dec_tail: deque = deque(maxlen=15)
        enc_tail: deque = deque(maxlen=15)
        try:
            encoder = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE,
                                       stderr=subprocess.PIPE, creationflags=fu.NO_WINDOW)
            drains = [fu.drain(decoder.stderr, dec_tail), fu.drain(encoder.stderr, enc_tail)]
            try:
                frames = process_stream(upsampler, decoder.stdout, encoder.stdin,
                                        width, height, round(float(rate) * duration))
                encoder.stdin.close()
            except OSError:
                # Broken pipe: report what the encoder said, not the pipe error.
                encoder.wait(timeout=30)
                drains[1].join(timeout=5)
                raise RuntimeError("Encoder failed:\n" + "\n".join(enc_tail)) from None
            decoder.wait()
            encoder.wait()
            for t in drains:
                t.join(timeout=5)
            for name, proc, tail in (("Decoder", decoder, dec_tail), ("Encoder", encoder, enc_tail)):
                if proc.returncode != 0:
                    raise RuntimeError(f"{name} failed:\n" + "\n".join(tail))
            if frames == 0:
                raise RuntimeError("No frames could be decoded from the input")
        finally:
            for proc in (decoder, encoder):
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait()
    return frames
