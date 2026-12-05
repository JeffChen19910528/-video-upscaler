"""
Unit & integration tests for upscale.py, batch_upscale.py, and launcher.py.
Run: python -m pytest test_upscale.py -v
     python -m unittest test_upscale.py -v
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# ── Ensure project root is importable ────────────────────────────────────────
REPO = Path(__file__).parent
sys.path.insert(0, str(REPO))

import upscale
import batch_upscale
import upscaler_common


# ─────────────────────────────────────────────────────────────────────────────
# upscale._parse_time
# ─────────────────────────────────────────────────────────────────────────────

class TestParseTime(unittest.TestCase):

    def test_zero(self):
        self.assertAlmostEqual(upscale._parse_time("0", "0", "0"), 0.0)

    def test_seconds_only(self):
        self.assertAlmostEqual(upscale._parse_time("0", "0", "30.5"), 30.5)

    def test_minutes_and_seconds(self):
        self.assertAlmostEqual(upscale._parse_time("0", "2", "15.0"), 135.0)

    def test_hours_minutes_seconds(self):
        self.assertAlmostEqual(upscale._parse_time("1", "30", "0"), 5400.0)

    def test_fractional_seconds(self):
        self.assertAlmostEqual(upscale._parse_time("0", "0", "1.5"), 1.5)


# ─────────────────────────────────────────────────────────────────────────────
# upscale.resolve_target
# ─────────────────────────────────────────────────────────────────────────────

class TestResolveTarget(unittest.TestCase):

    def _call(self, w, h, target):
        return upscale.resolve_target(w, h, target)

    # preset names
    def test_480p(self):
        tw, th, scale = self._call(640, 360, "480p")
        self.assertEqual((tw, th), (854, 480))

    def test_720p(self):
        tw, th, scale = self._call(640, 360, "720p")
        self.assertEqual((tw, th), (1280, 720))

    def test_1080p(self):
        tw, th, scale = self._call(640, 360, "1080p")
        self.assertEqual((tw, th), (1920, 1080))

    def test_1440p(self):
        tw, th, scale = self._call(1280, 720, "1440p")
        self.assertEqual((tw, th), (2560, 1440))

    def test_4k(self):
        tw, th, scale = self._call(1280, 720, "4k")
        self.assertEqual((tw, th), (3840, 2160))

    def test_case_insensitive(self):
        tw, th, _ = self._call(640, 360, "1080P")
        self.assertEqual((tw, th), (1920, 1080))

    # WxH literal
    def test_wxh_format(self):
        tw, th, _ = self._call(640, 360, "1920x1080")
        self.assertEqual((tw, th), (1920, 1080))

    def test_wxh_lowercase_x(self):
        tw, th, _ = self._call(320, 240, "640x480")
        self.assertEqual((tw, th), (640, 480))

    # scale factor
    def test_scale_correct_for_1080p_from_360p(self):
        _, _, scale = self._call(640, 360, "1080p")
        self.assertAlmostEqual(scale, 3.0, places=1)

    def test_scale_uses_max_axis(self):
        # portrait: height is limiting dimension
        _, _, scale = self._call(360, 640, "1080p")
        self.assertGreater(scale, 1.5)

    # invalid input
    def test_invalid_preset_raises(self):
        with self.assertRaises(ValueError):
            self._call(640, 360, "8k")

    def test_invalid_format_raises(self):
        with self.assertRaises((ValueError, Exception)):
            self._call(640, 360, "badformat")


# ─────────────────────────────────────────────────────────────────────────────
# upscale._cleanup
# ─────────────────────────────────────────────────────────────────────────────

class TestCleanup(unittest.TestCase):

    def test_deletes_existing_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = f.name
        self.assertTrue(Path(path).exists())
        upscale._cleanup(path)
        self.assertFalse(Path(path).exists())

    def test_nonexistent_file_no_error(self):
        upscale._cleanup("/nonexistent/path/file.mp4")

    def test_empty_path_no_error(self):
        upscale._cleanup("")


# ─────────────────────────────────────────────────────────────────────────────
# upscale.find_ffmpeg
# ─────────────────────────────────────────────────────────────────────────────

class TestFindFfmpeg(unittest.TestCase):

    def test_returns_string_or_none(self):
        result = upscale.find_ffmpeg()
        self.assertIsInstance(result, (str, type(None)))

    def test_found_path_is_executable(self):
        result = upscale.find_ffmpeg()
        if result is not None:
            self.assertTrue(Path(result).exists(), f"ffmpeg path does not exist: {result}")

    def test_returns_ffmpeg_when_on_path(self):
        import shutil
        shutil_found = shutil.which("ffmpeg")
        result = upscale.find_ffmpeg()
        if shutil_found:
            self.assertIsNotNone(result)


# ─────────────────────────────────────────────────────────────────────────────
# upscale._check_nvenc  (new)
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckNvenc(unittest.TestCase):

    @patch("upscale.subprocess.run")
    def test_returns_true_when_nvenc_present(self, mock_run):
        mock_run.return_value = MagicMock(
            stdout=" V..... h264_nvenc           NVIDIA NVENC H.264 encoder")
        self.assertTrue(upscale._check_nvenc("ffmpeg"))

    @patch("upscale.subprocess.run")
    def test_returns_false_when_nvenc_absent(self, mock_run):
        mock_run.return_value = MagicMock(
            stdout=" V..... libx264              libx264 H.264 / AVC / MPEG-4 AVC")
        self.assertFalse(upscale._check_nvenc("ffmpeg"))

    @patch("upscale.subprocess.run")
    def test_returns_false_on_subprocess_exception(self, mock_run):
        mock_run.side_effect = FileNotFoundError("ffmpeg not found")
        self.assertFalse(upscale._check_nvenc("nonexistent_ffmpeg"))

    @patch("upscale.subprocess.run")
    def test_returns_false_on_timeout(self, mock_run):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ffmpeg", timeout=10)
        self.assertFalse(upscale._check_nvenc("ffmpeg"))


# ─────────────────────────────────────────────────────────────────────────────
# upscale._encoder_args  (new)
# ─────────────────────────────────────────────────────────────────────────────

class TestEncoderArgs(unittest.TestCase):

    def test_nvenc_contains_h264_nvenc(self):
        args = upscale._encoder_args(True)
        self.assertIn("h264_nvenc", args)

    def test_nvenc_does_not_contain_libx264(self):
        args = upscale._encoder_args(True)
        self.assertNotIn("libx264", args)

    def test_cpu_contains_libx264(self):
        args = upscale._encoder_args(False)
        self.assertIn("libx264", args)

    def test_cpu_does_not_contain_h264_nvenc(self):
        args = upscale._encoder_args(False)
        self.assertNotIn("h264_nvenc", args)

    def test_returns_list(self):
        self.assertIsInstance(upscale._encoder_args(True),  list)
        self.assertIsInstance(upscale._encoder_args(False), list)

    def test_nvenc_codec_flag_position(self):
        # -c:v must immediately precede the codec name
        args = upscale._encoder_args(True)
        idx = args.index("-c:v")
        self.assertEqual(args[idx + 1], "h264_nvenc")

    def test_cpu_codec_flag_position(self):
        args = upscale._encoder_args(False)
        idx = args.index("-c:v")
        self.assertEqual(args[idx + 1], "libx264")


# ─────────────────────────────────────────────────────────────────────────────
# upscale._auto_tile_size  (new)
# ─────────────────────────────────────────────────────────────────────────────

class TestAutoTileSize(unittest.TestCase):

    def test_cpu_always_returns_256(self):
        self.assertEqual(upscale._auto_tile_size(False), 256)

    def test_gpu_returns_valid_int(self):
        result = upscale._auto_tile_size(True)
        self.assertIsInstance(result, int)
        self.assertIn(result, [0, 256, 512, 768])

    def _patched(self, vram_bytes):
        """Call _auto_tile_size(True) with a mocked torch reporting vram_bytes."""
        mock_torch = MagicMock()
        mock_torch.cuda.get_device_properties.return_value.total_memory = vram_bytes
        with patch.dict(sys.modules, {"torch": mock_torch}):
            return upscale._auto_tile_size(True)

    def test_vram_above_10gb_returns_0(self):
        self.assertEqual(self._patched(11 * 1024 ** 3), 0)

    def test_vram_8gb_returns_0(self):
        # "8GB" cards report ~7.8 GiB actual, still above the 7.5 GiB no-tile threshold
        self.assertEqual(self._patched(8 * 1024 ** 3), 0)

    def test_vram_exactly_7_5gb_returns_0(self):
        self.assertEqual(self._patched(int(7.5 * 1024 ** 3)), 0)

    def test_vram_6gb_returns_768(self):
        self.assertEqual(self._patched(6 * 1024 ** 3), 768)

    def test_vram_4gb_returns_512(self):
        self.assertEqual(self._patched(4 * 1024 ** 3), 512)

    def test_vram_2gb_returns_256(self):
        self.assertEqual(self._patched(2 * 1024 ** 3), 256)

    def test_exception_falls_back_to_512(self):
        mock_torch = MagicMock()
        mock_torch.cuda.get_device_properties.side_effect = RuntimeError("no GPU")
        with patch.dict(sys.modules, {"torch": mock_torch}):
            result = upscale._auto_tile_size(True)
        self.assertEqual(result, 512)


# ─────────────────────────────────────────────────────────────────────────────
# ai_engine — streaming pipeline and tiling  (skip without torch)
# ─────────────────────────────────────────────────────────────────────────────

try:
    import numpy as _np
    import torch as _torch
    import ai_engine
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class _FailingSink(io.RawIOBase):
    def writable(self):
        return True

    def write(self, data):
        raise BrokenPipeError("encoder died")


@unittest.skipUnless(_HAS_TORCH, "torch not installed — skipping AI engine tests")
class TestProcessStream(unittest.TestCase):
    W, H = 8, 6

    def _source(self, values):
        return io.BytesIO(b"".join(bytes([v]) * (self.W * self.H * 3) for v in values))

    def _run(self, values, upsampler=None, sink=None):
        upsampler = upsampler or MagicMock(side_effect=lambda f: 255 - f)
        sink = sink or io.BytesIO()
        n = ai_engine.process_stream(upsampler, self._source(values), sink,
                                     self.W, self.H, len(values))
        return n, upsampler, sink

    def test_every_frame_written_in_order(self):
        values = list(range(50))
        n, _, sink = self._run(values)
        self.assertEqual(n, 50)
        size = self.W * self.H * 3
        self.assertEqual([sink.getvalue()[i * size] for i in range(50)], [255 - v for v in values])

    def test_identical_frames_inferred_once(self):
        n, upsampler, sink = self._run([1, 1, 1, 2, 2, 1])
        self.assertEqual(n, 6)
        self.assertEqual(upsampler.call_count, 3)
        self.assertEqual(len(sink.getvalue()), 6 * self.W * self.H * 3)

    def test_empty_stream(self):
        self.assertEqual(self._run([])[0], 0)

    def test_truncated_trailing_frame_ignored(self):
        src = io.BytesIO(bytes(self.W * self.H * 3 + 5))
        n = ai_engine.process_stream(lambda f: f, src, io.BytesIO(), self.W, self.H, 1)
        self.assertEqual(n, 1)

    def test_inference_error_propagates_without_hanging(self):
        with self.assertRaises(ValueError):
            self._run(list(range(100)), upsampler=MagicMock(side_effect=ValueError("boom")))

    def test_writer_error_propagates_without_hanging(self):
        with self.assertRaises(BrokenPipeError):
            self._run(list(range(100)), sink=_FailingSink())


@unittest.skipUnless(_HAS_TORCH, "torch not installed — skipping AI engine tests")
class TestTiling(unittest.TestCase):

    def test_cores_cover_frame_exactly_once(self):
        for w, h, tile in [(640, 360, 128), (1281, 721, 512), (100, 80, 128), (257, 257, 128)]:
            (ww, wh), boxes = ai_engine.tile_boxes(w, h, tile, 10)
            hits = _np.zeros((h, w), dtype=int)
            for wx, wy, x0, y0, x1, y1 in boxes:
                hits[y0:y1, x0:x1] += 1
                self.assertTrue(0 <= wx <= x0 and x1 <= wx + ww <= w)
                self.assertTrue(0 <= wy <= y0 and y1 <= wy + wh <= h)
            self.assertTrue((hits == 1).all())

    def test_windows_respect_limit_with_little_overlap(self):
        for w, h, tile in [(1280, 720, 512), (1920, 1080, 512), (720, 1280, 256)]:
            (ww, wh), boxes = ai_engine.tile_boxes(w, h, tile, 10)
            self.assertLessEqual(ww * wh, (tile + 20) ** 2)
            self.assertLess(len(boxes) * ww * wh, 1.25 * w * h)

    def _upscaler(self, scale, out, tile):
        class Nearest(_torch.nn.Module):
            def forward(self, x):
                return _torch.nn.functional.interpolate(x, scale_factor=scale, mode="nearest")
        return ai_engine.Upscaler(Nearest(), scale, _torch.device("cpu"), out, tile=tile)

    def test_tiled_matches_untiled(self):
        frame = _np.random.randint(0, 256, (150, 301, 3), dtype=_np.uint8)
        a = self._upscaler(2, (602, 300), 0)(frame)
        b = self._upscaler(2, (602, 300), 128)(frame)
        self.assertTrue((a == b).all())

    def test_output_resized_to_requested_target(self):
        frame = _np.zeros((48, 64, 3), dtype=_np.uint8)
        self.assertEqual(self._upscaler(4, (144, 108), 0)(frame).shape, (108, 144, 3))

    def test_tampered_weights_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ai_engine, "WEIGHTS_DIR", Path(tmp)), \
                patch.object(ai_engine.urllib.request, "urlopen",
                             return_value=io.BytesIO(b"malicious")):
            (Path(tmp) / "RealESRGAN_x2plus.pth").write_bytes(b"tampered")
            with self.assertRaisesRegex(RuntimeError, "Checksum"):
                ai_engine.ensure_weights("RealESRGAN_x2plus")
            self.assertEqual(list(Path(tmp).glob("*.part")), [])


# ─────────────────────────────────────────────────────────────────────────────
# batch_upscale.fmt_time
# ─────────────────────────────────────────────────────────────────────────────

class TestFmtTime(unittest.TestCase):

    def test_zero(self):
        self.assertEqual(batch_upscale.fmt_time(0), "00:00")

    def test_seconds_only(self):
        self.assertEqual(batch_upscale.fmt_time(45), "00:45")

    def test_one_minute(self):
        self.assertEqual(batch_upscale.fmt_time(60), "01:00")

    def test_minutes_and_seconds(self):
        self.assertEqual(batch_upscale.fmt_time(90), "01:30")

    def test_one_hour(self):
        self.assertEqual(batch_upscale.fmt_time(3600), "01:00:00")

    def test_hours_minutes_seconds(self):
        self.assertEqual(batch_upscale.fmt_time(3661), "01:01:01")

    def test_float_input_truncates(self):
        self.assertEqual(batch_upscale.fmt_time(90.9), "01:30")


# ─────────────────────────────────────────────────────────────────────────────
# launcher._fmt_eta  (new)
# ─────────────────────────────────────────────────────────────────────────────

from launcher import _fmt_eta as _launcher_fmt_eta


class TestFmtEta(unittest.TestCase):

    def test_zero(self):
        self.assertEqual(_launcher_fmt_eta(0), "00:00")

    def test_seconds_only(self):
        self.assertEqual(_launcher_fmt_eta(45), "00:45")

    def test_minutes_and_seconds(self):
        self.assertEqual(_launcher_fmt_eta(90), "01:30")

    def test_one_hour(self):
        self.assertEqual(_launcher_fmt_eta(3600), "01:00:00")

    def test_hours_minutes_seconds(self):
        self.assertEqual(_launcher_fmt_eta(3723), "01:02:03")

    def test_negative_clamps_to_zero(self):
        self.assertEqual(_launcher_fmt_eta(-99), "00:00")

    def test_float_truncates(self):
        self.assertEqual(_launcher_fmt_eta(59.9), "00:59")


# ─────────────────────────────────────────────────────────────────────────────
# launcher.LANGS — translation dict integrity  (new)
# ─────────────────────────────────────────────────────────────────────────────

from launcher import LANGS as _LANGS
import re as _re


class TestLangStructure(unittest.TestCase):

    def test_exactly_two_languages(self):
        self.assertEqual(set(_LANGS.keys()), {"zh", "en"})

    def test_both_languages_have_identical_keys(self):
        zh_keys = set(_LANGS["zh"].keys())
        en_keys = set(_LANGS["en"].keys())
        self.assertEqual(zh_keys, en_keys,
                         f"Missing in EN: {zh_keys - en_keys}  "
                         f"Missing in ZH: {en_keys - zh_keys}")

    def test_no_empty_translations(self):
        for lang, data in _LANGS.items():
            for key, val in data.items():
                self.assertNotEqual(
                    val.strip(), "",
                    f"Empty translation in '{lang}': key='{key}'",
                )

    def test_format_placeholders_match_between_languages(self):
        ph_re = _re.compile(r"\{(\w+)\}")
        for key in _LANGS["zh"]:
            zh_phs = set(ph_re.findall(_LANGS["zh"][key]))
            en_phs = set(ph_re.findall(_LANGS["en"][key]))
            self.assertEqual(
                zh_phs, en_phs,
                f"Placeholder mismatch for key '{key}': ZH={zh_phs} EN={en_phs}",
            )

    def test_lang_btn_values_differ(self):
        # Each lang's button shows the *other* language name
        self.assertNotEqual(_LANGS["zh"]["lang_btn"], _LANGS["en"]["lang_btn"])

    def test_all_values_are_strings(self):
        for lang, data in _LANGS.items():
            for key, val in data.items():
                self.assertIsInstance(
                    val, str,
                    f"Non-string value in '{lang}': key='{key}' type={type(val)}",
                )


# ─────────────────────────────────────────────────────────────────────────────
# upscale.get_video_info  (integration — requires ffprobe + test_clip.mp4)
# ─────────────────────────────────────────────────────────────────────────────

_CLIP_DIR = tempfile.TemporaryDirectory()
TEST_CLIP = Path(_CLIP_DIR.name) / "test_clip.mp4"
if upscale.find_ffmpeg():
    subprocess.run([upscale.find_ffmpeg(), "-v", "error",
                    "-f", "lavfi", "-i", "testsrc=s=640x360:r=30:d=5",
                    "-f", "lavfi", "-i", "sine=d=5", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(TEST_CLIP)], check=True)


@unittest.skipUnless(TEST_CLIP.exists(), "ffmpeg not available — skipping integration tests")
class TestGetVideoInfo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ffmpeg  = upscale.find_ffmpeg()
        cls.ffprobe = str(Path(cls.ffmpeg).parent / "ffprobe.exe") if cls.ffmpeg else None

    @unittest.skipIf(not upscale.find_ffmpeg(), "ffprobe not available")
    def test_returns_four_values(self):
        w, h, fps, dur = upscale.get_video_info(self.ffprobe, str(TEST_CLIP))
        self.assertIsNotNone(w)
        self.assertIsNotNone(h)
        self.assertIsNotNone(fps)
        self.assertIsNotNone(dur)

    @unittest.skipIf(not upscale.find_ffmpeg(), "ffprobe not available")
    def test_resolution_is_positive(self):
        w, h, fps, dur = upscale.get_video_info(self.ffprobe, str(TEST_CLIP))
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    @unittest.skipIf(not upscale.find_ffmpeg(), "ffprobe not available")
    def test_fps_is_reasonable(self):
        _, _, fps, _ = upscale.get_video_info(self.ffprobe, str(TEST_CLIP))
        self.assertGreater(fps, 0)
        self.assertLessEqual(fps, 120)

    @unittest.skipIf(not upscale.find_ffmpeg(), "ffprobe not available")
    def test_duration_matches_clip(self):
        _, _, _, dur = upscale.get_video_info(self.ffprobe, str(TEST_CLIP))
        self.assertAlmostEqual(dur, 5.0, delta=1.0)

    @unittest.skipIf(not upscale.find_ffmpeg(), "ffprobe not available")
    def test_known_source_resolution(self):
        w, h, _, _ = upscale.get_video_info(self.ffprobe, str(TEST_CLIP))
        self.assertEqual(w, 640)
        self.assertEqual(h, 360)


# ─────────────────────────────────────────────────────────────────────────────
# upscale.upscale_simple  (integration — runs actual FFmpeg)
# ─────────────────────────────────────────────────────────────────────────────

@unittest.skipUnless(TEST_CLIP.exists(), "ffmpeg not available — skipping integration tests")
@unittest.skipUnless(upscale.find_ffmpeg(), "ffmpeg not available — skipping integration tests")
class TestUpscaleSimple(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ffmpeg  = upscale.find_ffmpeg()
        cls.ffprobe = str(Path(cls.ffmpeg).parent / "ffprobe.exe")

    def test_output_file_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "out_simple.mp4")
            upscale.upscale_simple(str(TEST_CLIP), out, 1280, 720, self.ffmpeg, self.ffprobe)
            self.assertTrue(Path(out).exists())
            self.assertGreater(Path(out).stat().st_size, 0)

    def test_output_resolution_matches_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "out_720p.mp4")
            upscale.upscale_simple(str(TEST_CLIP), out, 1280, 720, self.ffmpeg, self.ffprobe)
            w, h, _, _ = upscale.get_video_info(self.ffprobe, out)
            self.assertEqual(w, 1280)
            self.assertEqual(h, 720)

    def test_cleanup_on_nonexistent_output(self):
        upscale._cleanup("/no/such/file.mp4")

    def test_invalid_input_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "out.mp4")
            with self.assertRaises(Exception):
                upscale.upscale_simple("/nonexistent.mp4", out, 1280, 720,
                                       self.ffmpeg, self.ffprobe)


# ─────────────────────────────────────────────────────────────────────────────
# upscaler_common.build_upscale_cmd / find_video_files  (new — shared module)
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildUpscaleCmd(unittest.TestCase):

    def test_simple_mode_no_model_arg(self):
        cmd = upscaler_common.build_upscale_cmd("in.mp4", "out.mp4", "1080p", "simple", "RealESRGAN_x4plus")
        self.assertNotIn("--model", cmd)

    def test_ai_mode_includes_model_arg(self):
        cmd = upscaler_common.build_upscale_cmd("in.mp4", "out.mp4", "1080p", "ai", "RealESRGAN_x2plus")
        self.assertIn("--model", cmd)
        self.assertIn("RealESRGAN_x2plus", cmd)

    def test_omits_output_when_dst_falsy(self):
        cmd = upscaler_common.build_upscale_cmd("in.mp4", None, "1080p", "simple", "RealESRGAN_x4plus")
        self.assertNotIn(None, cmd)
        self.assertEqual(cmd.count("in.mp4"), 1)

    def test_includes_input_and_output_paths(self):
        cmd = upscaler_common.build_upscale_cmd("in.mp4", "out.mp4", "1080p", "simple", "RealESRGAN_x4plus")
        self.assertIn("in.mp4", cmd)
        self.assertIn("out.mp4", cmd)

    def test_target_forwarded(self):
        cmd = upscaler_common.build_upscale_cmd("in.mp4", "out.mp4", "4k", "simple", "RealESRGAN_x4plus")
        idx = cmd.index("--target")
        self.assertEqual(cmd[idx + 1], "4k")


class TestFindVideoFiles(unittest.TestCase):

    def test_finds_only_video_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.mp4").touch()
            (d / "b.txt").touch()
            (d / "c.mkv").touch()
            files = upscaler_common.find_video_files(d, recursive=False)
            names = {f.name for f in files}
            self.assertEqual(names, {"a.mp4", "c.mkv"})

    def test_non_recursive_ignores_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sub = d / "sub"
            sub.mkdir()
            (d / "a.mp4").touch()
            (sub / "b.mp4").touch()
            files = upscaler_common.find_video_files(d, recursive=False)
            self.assertEqual({f.name for f in files}, {"a.mp4"})

    def test_recursive_includes_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            sub = d / "sub"
            sub.mkdir()
            (d / "a.mp4").touch()
            (sub / "b.mp4").touch()
            files = upscaler_common.find_video_files(d, recursive=True)
            self.assertEqual({f.name for f in files}, {"a.mp4", "b.mp4"})


# ─────────────────────────────────────────────────────────────────────────────
# batch_upscale.process_file  (mocked subprocess)
# ─────────────────────────────────────────────────────────────────────────────

class TestProcessFile(unittest.TestCase):

    def _make_args(self, mode="simple", target="1080p", model="RealESRGAN_x4plus"):
        args = MagicMock()
        args.mode   = mode
        args.target = target
        args.model  = model
        return args

    @patch("batch_upscale.subprocess.run")
    def test_success_returns_true(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        result = batch_upscale.process_file(Path("in.mp4"), Path("out.mp4"),
                                            self._make_args())
        self.assertTrue(result)

    @patch("batch_upscale.subprocess.run")
    def test_failure_returns_false(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1)
        result = batch_upscale.process_file(Path("in.mp4"), Path("out.mp4"),
                                            self._make_args())
        self.assertFalse(result)

    @patch("batch_upscale.subprocess.run")
    def test_simple_mode_no_model_arg(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        batch_upscale.process_file(Path("in.mp4"), Path("out.mp4"),
                                   self._make_args(mode="simple"))
        cmd = mock_run.call_args[0][0]
        self.assertNotIn("--model", cmd)

    @patch("batch_upscale.subprocess.run")
    def test_ai_mode_includes_model_arg(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        batch_upscale.process_file(Path("in.mp4"), Path("out.mp4"),
                                   self._make_args(mode="ai", model="RealESRGAN_x2plus"))
        cmd = mock_run.call_args[0][0]
        self.assertIn("--model", cmd)
        self.assertIn("RealESRGAN_x2plus", cmd)

    @patch("batch_upscale.subprocess.run")
    def test_target_forwarded_correctly(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        batch_upscale.process_file(Path("in.mp4"), Path("out.mp4"),
                                   self._make_args(target="4k"))
        cmd = mock_run.call_args[0][0]
        idx = cmd.index("--target")
        self.assertEqual(cmd[idx + 1], "4k")


# ─────────────────────────────────────────────────────────────────────────────
# Security / data-safety regressions
# ─────────────────────────────────────────────────────────────────────────────

class TestArgumentSafety(unittest.TestCase):

    def test_dash_filename_is_not_an_option(self):
        cmd = upscaler_common.build_upscale_cmd("-h.mp4", "-o.mp4", "1080p", "simple", "x")
        self.assertEqual(cmd[cmd.index("--"):], ["--", "-h.mp4", "-o.mp4"])

    def test_target_out_of_range_or_malformed_rejected(self):
        for bad in ("60000x60000", "0x0", "axb", "-2x4", "1921x1081", "1x2x3"):
            with self.assertRaises(ValueError, msg=bad):
                upscale.resolve_target(640, 360, bad)

    def test_preset_keeps_aspect_ratio(self):
        self.assertEqual(upscale.resolve_target(640, 480, "1080p")[:2], (1440, 1080))
        self.assertEqual(upscale.resolve_target(360, 640, "1080p")[:2], (1080, 1920))

    def test_ffmpeg_in_current_directory_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("ffmpeg.exe", "ffmpeg"):
                (Path(tmp) / name).write_bytes(b"MZ")
            old = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, {"PATH": os.pathsep.join([".", ""])}):
                    found = upscale.find_ffmpeg()
            finally:
                os.chdir(old)
        if found:
            self.assertTrue(os.path.isabs(found))
            self.assertNotIn(Path(tmp).name, found)


class TestBatchPlanning(unittest.TestCase):

    def test_outputs_unique_and_output_folder_not_reingested(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "sub").mkdir(); (d / "upscaled").mkdir()
            for rel in ("a.mp4", "a.mkv", "a.webm", "sub/a.mp4", "upscaled/a_upscaled.mp4"):
                (d / rel).touch()
            jobs = upscaler_common.plan_batch(d, d / "upscaled", recursive=True)
            self.assertEqual(len(jobs), 4)
            self.assertEqual(len({str(o).lower() for _, o in jobs}), 4)
            self.assertTrue(all(o.suffix != ".webm" for _, o in jobs))

    def test_output_into_input_folder_skips_previous_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.mp4").touch(); (d / "a_upscaled.mp4").touch()
            (d / "b.upscale-part99.mp4").touch(); (d / "folder.mp4").mkdir()
            self.assertEqual([s.name for s, _ in upscaler_common.plan_batch(d, d, False)], ["a.mp4"])


@unittest.skipUnless(upscale.find_ffmpeg(), "ffmpeg not available — skipping integration tests")
class TestDataSafety(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.clip = self.d / "v.mp4"
        shutil.copy(TEST_CLIP, self.clip)
        self.ffmpeg = upscale.find_ffmpeg()
        self.ffprobe = upscale.ffprobe_for(self.ffmpeg)

    def _simple(self, src, dst):
        upscale.upscale_simple(str(src), str(dst), 320, 180, self.ffmpeg, self.ffprobe)

    def test_input_is_never_overwritten(self):
        before = self.clip.read_bytes()
        for alias in (self.clip, self.d / "." / "V.MP4" if os.name == "nt" else self.clip):
            with self.assertRaises(ValueError):
                self._simple(self.clip, alias)
        self.assertEqual(self.clip.read_bytes(), before)

    def test_failed_job_keeps_existing_output(self):
        out = self.d / "keep.mp4"
        out.write_bytes(b"precious")
        with patch.object(upscale, "_encoder_args", return_value=["-c:v", "no_such_codec"]):
            with self.assertRaises(subprocess.CalledProcessError):
                self._simple(self.clip, out)
        self.assertEqual(out.read_bytes(), b"precious")
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), ["keep.mp4", "v.mp4"])

    def test_concat_script_disguised_as_video_rejected(self):
        evil = self.d / "evil.mp4"
        evil.write_text("ffconcat version 1.0\nfile v.mp4\n")
        with self.assertRaises(RuntimeError):
            self._simple(evil, self.d / "out.mp4")

    def test_audio_only_input_gives_clear_error(self):
        audio = self.d / "audio.mp4"
        subprocess.run([self.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(audio)],
                       check=True)
        with self.assertRaisesRegex(RuntimeError, "No video stream"):
            self._simple(audio, self.d / "out.mp4")


@unittest.skipUnless(_HAS_TORCH and upscale.find_ffmpeg(), "needs torch and ffmpeg")
class TestAiPipelineEndToEnd(unittest.TestCase):
    """Real decode → pipeline → encode, with a trivial network in place of Real-ESRGAN."""

    def test_frames_resolution_audio_and_pixel_format(self):
        class Nearest(_torch.nn.Module):
            def forward(self, x):
                return _torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        ffmpeg = upscale.find_ffmpeg()
        ffprobe = upscale.ffprobe_for(ffmpeg)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(ai_engine, "load_model", lambda name, dev: Nearest().to(dev)):
            out = Path(tmp) / "o.mp4"
            upscale.upscale_ai(str(TEST_CLIP), str(out), 960, 540, ffmpeg, ffprobe,
                               "RealESRGAN_x2plus")
            r = subprocess.run([ffprobe, "-v", "error", "-show_streams", "-of", "json", str(out)],
                               capture_output=True, text=True, check=True)
            streams = {x["codec_type"]: x for x in json.loads(r.stdout)["streams"]}
            v = streams["video"]
            self.assertEqual((v["width"], v["height"], v["pix_fmt"]), (960, 540, "yuv420p"))
            self.assertEqual(int(v["nb_frames"]), 150)
            self.assertIn("audio", streams)


if __name__ == "__main__":
    unittest.main(verbosity=2)
